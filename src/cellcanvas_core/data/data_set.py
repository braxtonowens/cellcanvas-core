from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Union

import dask.array as da
import numpy as np
import zarr
from zarr import Array

from cellcanvas_core.data._image import open_image
from cellcanvas_core.data._geometry import SpatialTransform, spatial_transform, validate_alignment


def _lazy(value):
    """A dask array over value, with a Zarr array's own storage chunks.

    da.asarray would rechunk a Zarr array to dask's chunk-size limit (128 MiB
    by default), and blocks that cut across storage chunks decode each storage
    chunk many times.
    """
    if isinstance(value, Array):
        return da.from_zarr(value)
    return da.asarray(value)


def _stride(value):
    """A feature stride as three positive integers (z, y, x)."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        value = (value,) * 3
    try:
        stride = tuple(int(v) for v in value)
        exact = all(int(v) == v and not isinstance(v, bool) for v in value)
    except (TypeError, ValueError):
        stride, exact = (), False
    if len(stride) != 3 or not exact or any(v < 1 for v in stride):
        raise ValueError("feature_stride must be one or three positive integers (z, y, x)")
    return stride


def _stored_stride(arrays):
    """The stride recorded in the feature arrays' attributes, or 1.

    A feature writer records it as ``attrs["cellcanvas"]["feature_stride"]``.
    """
    found = {
        _stride(a.attrs.get("cellcanvas", {}).get("feature_stride", 1)) for a in arrays
    }
    if len(found) > 1:
        raise ValueError("Feature arrays of one dataset must record the same feature_stride")
    return found.pop()


def _cell_labels(block, stride):
    """The painted label nearest the centre of each stride-sized cell of a block.

    0 where a cell has no positive voxel. Voxels at the same distance from the
    centre are taken in (z, y, x) order. The block must hold whole cells.
    """
    cells = tuple(n // s for n, s in zip(block.shape, stride, strict=True))
    if not (block > 0).any():  # most of a painting is empty
        return np.zeros(cells, block.dtype)
    shape = tuple(v for pair in zip(cells, stride, strict=True) for v in pair)
    # (cells, voxels of the cell), nearest to the centre first
    x = block.reshape(shape).transpose(0, 2, 4, 1, 3, 5).reshape(*cells, -1)
    offsets = np.indices(stride).reshape(3, -1).T
    distance = ((offsets - (np.asarray(stride) - 1) / 2) ** 2).sum(1)
    x = x[..., np.argsort(distance, kind="stable")]
    first = np.argmax(x > 0, axis=-1)  # 0 when none is positive: that voxel is 0
    return np.take_along_axis(x, first[..., None], axis=-1)[..., 0]


def _open_annotations(path, shape, create, level, expected, grouped=False):
    try:
        node = zarr.open(path, mode="r+")
    except FileNotFoundError:
        if not create:
            raise
        if grouped:
            node = zarr.open_group(path, mode="a", zarr_format=3)
        else:
            return zarr.open_array(path, mode="a", shape=shape, dtype="i4", zarr_format=3,
                                   dimension_names=("z", "y", "x"))
    if isinstance(node, zarr.Group):
        metadata = node.attrs.asdict()
        if "ome" in metadata or "multiscales" in metadata:
            node, metadata = open_image(path, level=level, axes=("z", "y", "x"), mode="r+")
            validate_alignment(metadata, level, expected)
        elif grouped:
            if "labels" in node:
                node = node["labels"]
            elif create:
                options = {"dimension_names": ("z", "y", "x")} if node.metadata.zarr_format == 3 else {}
                node = node.create_array("labels", shape=shape, dtype="i4", **options)
            else:
                raise ValueError("Annotation group has no labels array")
        else:
            node, _ = open_image(path, level=0, axes=("z", "y", "x"), mode="r+")
    if not isinstance(node, zarr.Array) or node.shape != shape:
        raise ValueError("Annotation spatial shape does not match the image")
    names = getattr(node.metadata, "dimension_names", None)
    if names is not None and names != ("z", "y", "x"):
        raise ValueError("Annotation dimension_names must be ordered z, y, x")
    return node

@dataclass
class DataSet:
    """CZYX image, feature-first DZYX arrays and shared ZYX annotations.

    D is the classifier feature width, distinct from image channels C.
    Two-dimensional images retain a singleton Z axis. No time or batch axis
    is stored here; model adapters add a leading batch axis to images.

    Features may lie on a coarser grid than the image. With
    ``feature_stride = (sz, sy, sx)``, feature cell ``(k, j, i)`` describes
    the image voxels ``[k*sz, (k+1)*sz) x [j*sy, (j+1)*sy) x [i*sx, (i+1)*sx)``
    and every feature array has ``ceil(image / stride)`` cells per axis (the
    last cell of an axis can cover fewer voxels). All feature arrays of a
    dataset share the stride. Labels and segmentation always have the image
    shape; training uses one row per painted cell (`feature_labels`: the
    painted label nearest the cell's centre) and
    `SemanticSegmentationManager.predict_to_segmentation` writes each cell's
    class to all of its voxels.
    """

    image: Array
    features: Dict[str, Array]
    labels: Array
    segmentation: Array
    feature_axis: int = 0
    image_metadata: Dict = field(default_factory=dict)
    image_level: int = 0
    feature_stride: Union[int, Sequence[int]] = 1

    def __post_init__(self):
        self.feature_stride = _stride(self.feature_stride)
        if self.image.ndim != 4 or any(size == 0 for size in self.image.shape):
            raise ValueError("Images must have nonempty (C, Z, Y, X) axes")
        spatial_shape = self.image.shape[1:]
        if not self.features:
            raise ValueError("At least one feature array is required")
        for name, values in self.features.items():
            if values.ndim != 4:
                raise ValueError(f"Feature {name} needs one channel axis and the image spatial axes")
            axis = self.feature_axis % values.ndim
            if not -values.ndim <= self.feature_axis < values.ndim:
                raise ValueError("feature_axis is outside the feature array")
            spatial = values.shape[:axis] + values.shape[axis + 1:]
            if spatial != self.feature_shape or values.shape[axis] == 0:
                raise ValueError(
                    f"Feature {name} does not match the image shape: spatial axes {spatial}, "
                    f"expected {self.feature_shape} for feature_stride {self.feature_stride}"
                )
        if self.labels.shape != spatial_shape or self.segmentation.shape != spatial_shape:
            raise ValueError("Labels and segmentation must match the image spatial shape (Z, Y, X)")

    @property
    def feature_shape(self):
        """(Z, Y, X) cells of the feature grid: ``ceil(image / feature_stride)``."""
        return tuple(-(-n // s) for n, s in zip(self.image.shape[1:], self.feature_stride, strict=True))

    @property
    def feature_labels(self) -> da.Array:
        """Lazy painted labels on the feature grid, one per feature cell.

        With ``feature_stride`` 1 these are the labels themselves. Otherwise a
        cell holds the painted label nearest its centre (0 where none of its
        voxels is painted), so a stroke on one slice or a thin stroke still
        labels the cells it crosses, and a class thinner than a cell keeps
        its share of the rows: it gets the cells whose centre it covers,
        where a majority vote would give them all to the class around it.
        """
        labels = _lazy(self.labels)
        if self.feature_stride == (1, 1, 1):
            return labels
        pad = [(0, c * s - n) for n, c, s in
               zip(labels.shape, self.feature_shape, self.feature_stride, strict=True)]
        if any(after for _, after in pad):
            labels = da.pad(labels, pad, mode="constant", constant_values=0)
        # every block must hold whole cells
        labels = labels.rechunk(tuple(
            max(s, -(-c[0] // s) * s) for c, s in zip(labels.chunks, self.feature_stride, strict=True)
        ))
        chunks = tuple(tuple(n // s for n in c)
                       for c, s in zip(labels.chunks, self.feature_stride, strict=True))
        return labels.map_blocks(_cell_labels, self.feature_stride, chunks=chunks,
                                 dtype=labels.dtype, meta=np.empty((0, 0, 0), labels.dtype))

    @property
    def spatial_transform(self) -> SpatialTransform:
        """Image scale, origin and units for aligning ZYX annotations."""
        return spatial_transform(self.image_metadata, self.image_level)

    @property
    def concatenated_features(self) -> da.Array:
        """Return lazy channel-first features in dictionary insertion order.

        Set feature_axis=-1 for prototype arrays with channels last. Reading
        this property builds a task graph without loading the whole volume.
        Zarr arrays keep their storage chunks as dask chunks, so each chunk
        is read once per pass however large it is.
        """
        features = [da.moveaxis(_lazy(value), self.feature_axis, 0)
                    for value in self.features.values()]
        return da.concatenate(features, axis=0)

    def __hash__(self):
        """Simple hash function, should updated in the future.

        Note: this might create issues if files are moved.
        """
        return hash(self.image.path)

    @classmethod
    def from_paths(
        cls,
        image_path: str,
        features_path: Union[List[str], str],
        labels_path: str,
        segmentation_path: str,
        make_missing_datasets: bool = False,
        feature_axis: int = 0,
        image_level: int = 0,
        feature_stride=None,
    ):
        """Create a DataSet from a set of paths.

        ``feature_stride`` None reads the stride the feature arrays record in
        ``attrs["cellcanvas"]["feature_stride"]`` (1 when they record none).

        todo: add ability to create missing labels/segmentations
        """
        # get the image
        image, image_metadata = open_image(image_path, level=image_level)
        geometry = spatial_transform(image_metadata, image_level)

        # get the features
        if isinstance(features_path, str):
            features_path = [features_path]
        features = {path: zarr.open_array(path, mode="r") for path in features_path}
        if feature_stride is None:
            feature_stride = _stored_stride(list(features.values()))

        # get the labels
        labels = _open_annotations(
            labels_path, image.shape[1:], make_missing_datasets, image_level, geometry
        )

        # get the segmentation
        segmentation = _open_annotations(
            segmentation_path, image.shape[1:], make_missing_datasets, image_level, geometry
        )

        return cls(
            image=image,
            features=features,
            labels=labels,
            segmentation=segmentation,
            feature_axis=feature_axis,
            image_metadata=image_metadata,
            image_level=image_level,
            feature_stride=feature_stride,
        )

    @classmethod
    def from_stores(
        cls,
        image_store,
        features_store,
        labels_store,
        segmentation_store,
        feature_axis: int = 0,
        image_level: int = 0,
        feature_stride=None,
    ):
        """Create a DataSet from a set of stores.

        ``feature_stride`` None reads the stride the feature array records in
        ``attrs["cellcanvas"]["feature_stride"]`` (1 when it records none).

        todo: add ability to create missing labels/segmentations
        """
        # TODO rewrite this to copy everything to be local
        
        # get the image
        image, image_metadata = open_image(image_store, level=image_level)
        geometry = spatial_transform(image_metadata, image_level)

        # get the features
        features = {"features": zarr.open_array(features_store, mode="r")}
        if feature_stride is None:
            feature_stride = _stored_stride(list(features.values()))

        # get the labels
        labels = _open_annotations(labels_store, image.shape[1:], True, image_level,
                                   geometry, grouped=True)

        # get the segmentation
        segmentation = _open_annotations(segmentation_store, image.shape[1:], True,
                                         image_level, geometry, grouped=True)

        # TODO start a background thread that triggers downloads of the zarrs
            
        return cls(
            image=image,
            features=features,
            labels=labels,
            segmentation=segmentation,
            feature_axis=feature_axis,
            image_metadata=image_metadata,
            image_level=image_level,
            feature_stride=feature_stride,
        )
