from typing import Protocol
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import sys
import logging
import numpy as np
import dask.array as da
from dask import delayed
from sklearn.exceptions import NotFittedError

from cellcanvas_core.data.data_manager import DataManager
from cellcanvas_core.data.data_set import DataSet
from tqdm import tqdm

class SegmentationModel(Protocol):
    """Protocol for semantic segmentations models that are
    compatible with the  SemanticSegmentationManager.
    """

    def fit(self, X, y): ...
    def predict(self, X): ...


class SemanticSegmentationManager:
    def __init__(self, data: DataManager, model: SegmentationModel):
        self.data = data
        self.model = model

        self._init_logging()

    def _init_logging(self):
        self.logger = logging.getLogger("cellcanvas")
        self.logger.setLevel(logging.DEBUG)
        streamHandler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        streamHandler.setFormatter(formatter)
        self.logger.addHandler(streamHandler)

    def update_data_manager(self, data: DataManager):
        self.data = data

    def fit(self):
        """Fit using the model using the data in the data manager."""
        self.logger.info("Starting to fit")
        # Get training data from the data manager
        features, labels = self.data.get_training_data()

        features_computed, labels_computed = features.compute(), labels.compute()

        self.logger.info("Starting the actual model fit")

        self.model.fit(features_computed, labels_computed)

    def predict(self, feature_image, batch_size=65536):
        """Predict using the trained model.

        Parameters
        ----------
        feature_image : array-like
            (c, z, y, x) NumPy, Dask or Zarr array.
        batch_size : int
            Maximum number of feature rows passed to the model per call.
            Source chunks and the complete output labels also occupy memory.

        Returns
        -------
        predicted_labels : Array
            Zero-based model classes. Add one before storing as painted labels,
            where zero means unannotated and positive values are classes.
        """
        features, shape = self._feature_rows(feature_image, batch_size)

        try:
            predicted_labels = None
            for start in range(0, features.shape[0], batch_size):
                stop = min(start + batch_size, features.shape[0])
                batch = np.asarray(self.model.predict(features[start:stop].compute()))
                if batch.shape != (stop - start,):
                    raise ValueError("Model must return one class per feature row")
                if predicted_labels is None:
                    predicted_labels = np.empty(features.shape[0], dtype=batch.dtype)
                predicted_labels[start:stop] = batch
        except NotFittedError:
            raise NotFittedError(
                "You must train the classifier `clf` first"
                "for example with the `fit_segmenter` function."
            ) from None

        return predicted_labels.reshape(shape)

    def predict_proba(self, feature_image, batch_size=65536):
        """Class probabilities of every voxel, for models with predict_proba.

        Parameters
        ----------
        feature_image : array-like
            (c, z, y, x) NumPy, Dask or Zarr array, as for `predict`.
        batch_size : int
            Maximum number of feature rows passed to the model per call.

        Returns
        -------
        probabilities : np.ndarray
            (n_classes, z, y, x) float32, one volume per class in
            ``model.classes_`` order. The stored label of volume i is
            ``model.classes_[i] + 1``.
        """
        features, shape = self._feature_rows(feature_image, batch_size)
        if not hasattr(self.model, "predict_proba"):
            raise TypeError("The model has no predict_proba")
        try:
            probabilities = None
            for start in range(0, features.shape[0], batch_size):
                stop = min(start + batch_size, features.shape[0])
                rows = features[start:stop].compute()
                batch = np.asarray(self.model.predict_proba(rows), dtype=np.float32)
                if batch.ndim != 2 or batch.shape[0] != stop - start:
                    raise ValueError("Model must return one probability row per feature row")
                if probabilities is None:
                    probabilities = np.empty((batch.shape[1], features.shape[0]), np.float32)
                probabilities[:, start:stop] = batch.T
        except NotFittedError:
            raise NotFittedError(
                "You must train the classifier `clf` first"
                "for example with the `fit_segmenter` function."
            ) from None

        return probabilities.reshape((-1, *shape))

    @staticmethod
    def _feature_rows(feature_image, batch_size):
        """Validated (c, z, y, x) features as lazy (n, c) rows, and (z, y, x)."""
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        feature_image = da.asarray(feature_image)
        if feature_image.ndim != 4 or any(size == 0 for size in feature_image.shape):
            raise ValueError("Features must have nonempty (c, z, y, x) axes")
        c = feature_image.shape[0]
        rows = feature_image.transpose(1, 2, 3, 0).reshape(-1, c)
        return rows, feature_image.shape[1:]

    def predict_to_segmentation(
        self, dataset: DataSet, batch_size=65536, probabilities=None, progress=None, first=None
    ):
        """Write positive class labels to the dataset in spatial blocks.

        Model calls contain at most batch_size feature rows. A row is one
        voxel, or with a ``feature_stride`` one cell, whose class is written
        to every voxel it covers, so a write can hold ``prod(stride)`` times
        batch_size voxels. Features are
        read in blocks that follow their dask chunks when a chunk is at most
        256 MiB (otherwise in blocks of about batch_size voxels), so feature
        arrays that share storage chunks have every chunk read once; the next
        block is read while the current one is predicted. Memory includes two
        feature blocks, their source chunks and batch_size predictions; no
        complete prediction volume is allocated.
        Model classes start at zero and are shifted by one for storage.
        Existing painting labels are left intact. A failure can leave already
        written blocks in place.

        ``probabilities``, a writable (n_classes, z, y, x) array on the feature
        grid (``dataset.feature_shape``), also receives the class
        probabilities of the same pass, in ``model.classes_`` order; the
        stored class is then the most probable one.

        ``progress(fraction)`` is called after every written block; an
        exception it raises stops the prediction. ``first``, a slice number,
        writes the blocks nearest to that slice first, for someone watching it.
        """
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        target = dataset.segmentation
        dtype = np.dtype(target.dtype)
        if dtype.kind not in "iu":
            raise ValueError("Segmentation storage must use an integer dtype")
        features = dataset.concatenated_features
        stride = dataset.feature_stride
        expected = tuple(-(-n // s) for n, s in zip(target.shape, stride, strict=True))
        if features.shape[1:] != expected:
            raise ValueError("Feature spatial axes must match segmentation storage")
        if probabilities is not None:
            if not hasattr(self.model, "predict_proba"):
                raise TypeError("The model has no predict_proba")
            if probabilities.shape != (len(self.model.classes_), *expected):
                raise ValueError(
                    "probabilities must have one volume per model class on the feature grid"
                )
        blocks = self._read_blocks(features, batch_size)
        if first is not None:
            cell = first // stride[0]
            blocks = iter(sorted(
                blocks, key=lambda b: max(b[0].start - cell, cell - b[0].stop + 1, 0)
            ))
        cells, written = int(np.prod(expected)), 0
        outer = next(blocks, None)
        if outer is None:
            return
        read = lambda region: features[(slice(None), *region)].compute()  # noqa: E731
        with ThreadPoolExecutor(max_workers=1) as reader:
            pending = reader.submit(read, outer)
            while outer is not None:
                block = pending.result()
                following = next(blocks, None)  # plan one region ahead only
                if following is not None:
                    pending = reader.submit(read, following)
                for inner in self._tiles(block.shape[1:], batch_size):
                    part = block[(slice(None), *inner)]
                    rows = np.moveaxis(part, 0, -1).reshape(-1, part.shape[0])
                    if probabilities is None:
                        classes = np.asarray(self.model.predict(rows))
                    else:
                        p = np.asarray(self.model.predict_proba(rows))
                        classes = np.asarray(self.model.classes_)[p.argmax(axis=1)]
                        inside = tuple(
                            slice(o.start + n.start, o.start + n.stop)
                            for o, n in zip(outer, inner, strict=True)
                        )
                        probabilities[(slice(None), *inside)] = p.T.reshape(
                            (-1, *part.shape[1:])
                        )
                    if classes.shape != (len(rows),):
                        raise ValueError(
                            "Model must return one class per feature row"
                        )
                    if classes.dtype.kind not in "iu" or np.any(classes < 0):
                        raise ValueError(
                            "Model classes must be nonnegative integers"
                        )
                    if np.any(classes > np.iinfo(dtype).max - 1):
                        raise ValueError(
                            "Model classes do not fit in segmentation storage "
                            "after adding one"
                        )
                    region = tuple(
                        slice((o.start + n.start) * s, min((o.start + n.stop) * s, size))
                        for o, n, s, size in zip(outer, inner, stride, target.shape, strict=True)
                    )
                    stored = (classes.astype(dtype) + 1).reshape(part.shape[1:])
                    for axis, s in enumerate(stride):
                        if s > 1:  # each cell's class goes to all of its voxels
                            stored = np.repeat(stored, s, axis=axis)
                    target[region] = stored[tuple(slice(0, r.stop - r.start) for r in region)]
                written += int(np.prod(block.shape[1:]))
                if progress is not None:
                    progress(written / cells)
                outer = following

    @classmethod
    def _read_blocks(cls, features, batch_size, max_bytes=256 * 2**20):
        """Spatial blocks of (c, z, y, x) features to read: chunks if small enough.

        An iterator: blocks are made as they are read, not planned up front.
        """
        chunks = features.chunks[1:]
        voxels = int(np.prod([max(c) for c in chunks]))  # bounds the largest chunk
        if voxels * features.shape[0] * features.dtype.itemsize > max_bytes:
            return cls._tiles(features.shape[1:], batch_size)
        edges = [np.cumsum((0, *c)) for c in chunks]
        return (
            tuple(
                slice(int(e[i]), int(e[i + 1]))
                for e, i in zip(edges, index, strict=True)
            )
            for index in product(*(range(len(c)) for c in chunks))
        )

    @staticmethod
    def _tiles(shape, batch_size):
        """(z, y, x) blocks of shape holding at most batch_size voxels, row-major.

        An iterator, so large volumes are not planned up front.
        """
        z, y, x = shape
        block_x = min(x, batch_size)
        block_y = min(y, max(1, batch_size // block_x))
        block_z = min(z, max(1, batch_size // (block_x * block_y)))
        return (
            (slice(start_z, min(z, start_z + block_z)),
             slice(start_y, min(y, start_y + block_y)),
             slice(start_x, min(x, start_x + block_x)))
            for start_z, start_y, start_x in product(
                range(0, z, block_z), range(0, y, block_y), range(0, x, block_x)
            )
        )
