
import dask
import dask.array as da
import numpy as np
from zarr import Array

from cellcanvas_core.data.data_set import DataSet


def _starts(chunks):
    """The first index of every chunk along each axis."""
    return [np.cumsum((0, *c))[:-1] for c in chunks]


@dask.delayed(pure=False)
def _positive(block, start, shape):
    """Flat indices into shape, and values, of the positive voxels of a block."""
    local = np.nonzero(block > 0)
    position = tuple(p + s for p, s in zip(local, start, strict=True))
    return np.ravel_multi_index(position, shape), block[local]


@dask.delayed(pure=False)
def _take(block, z, y, x):
    return block[:, z, y, x].T


def _painted_cells(labels):
    """Sorted flat indices of the positive labels, and their values."""
    starts = _starts(labels.chunks)
    blocks = labels.to_delayed()
    found = dask.compute(
        *(
            _positive(
                blocks[b],
                [int(s[i]) for s, i in zip(starts, b, strict=True)],
                labels.shape,
            )
            for b in np.ndindex(blocks.shape)
        )
    )
    indices = np.concatenate([f[0] for f in found])
    order = np.argsort(indices)
    return indices[order], np.concatenate([f[1] for f in found])[order]


def _read_rows(features, indices):
    """(n, c) rows of (c, z, y, x) features at flat spatial indices.

    Reads only the chunks that hold one of the cells.
    """
    rows = np.empty((len(indices), features.shape[0]), features.dtype)
    if len(indices) == 0:
        return rows
    starts = _starts(features.chunks)
    position = np.unravel_index(indices, features.shape[1:])
    block = [
        np.searchsorted(s, p, side="right") - 1
        for s, p in zip(starts[1:], position, strict=True)
    ]
    flat = np.ravel_multi_index(block, features.numblocks[1:])
    order = np.argsort(flat, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(flat[order])) + 1)
    blocks = features.to_delayed()
    where, parts = [], []
    for group in groups:
        b = tuple(int(axis[group[0]]) for axis in block)
        local = [
            p[group] - s[i] for p, s, i in zip(position, starts[1:], b, strict=True)
        ]
        for c, start in enumerate(starts[0]):
            where.append((group, slice(start, start + features.chunks[0][c])))
            parts.append(_take(blocks[(c, *b)], *local))
    for (group, columns), part in zip(where, dask.compute(*parts), strict=True):
        rows[group, columns] = part
    return rows


class DataManager:
    """The training rows of one or more datasets.

    The feature rows of the painted cells stay in memory between calls to
    `get_training_data`, so training again after more painting reads only the
    chunks that hold newly painted cells. Labels are always read again. Only
    rows of Zarr features are kept (others are in memory already or can
    change), and only the rows of the last call: erasing paint frees them.
    Feature arrays must not be rewritten in place while a manager uses them;
    call `clear_cache` if they were.

    Parameters
    ----------
    datasets : list of DataSet, optional
    cache_bytes : int
        Most bytes of feature rows kept between calls, over all datasets; the
        rows of a dataset that does not fit are read again each time. 0 keeps
        none.
    """

    def __init__(
        self, datasets: list[DataSet] | None = None, *, cache_bytes: int = 2 * 2**30
    ):
        if datasets is None:
            datasets = []
        elif isinstance(datasets, DataSet):
            datasets = [datasets]
        # TODO this used to be a napari SelectableEventedList
        self.datasets = list(datasets)
        self.cache_bytes = cache_bytes
        self._cache = []  # (feature arrays, feature axis, sorted cell indices, their rows)

    def clear_cache(self):
        """Forget the feature rows kept from earlier calls."""
        self._cache = []

    def _rows(self, dataset, indices):
        """The feature rows of a dataset's cells, and their cache entry or None."""
        arrays = list(getattr(dataset, "features", {}).values())
        if not arrays or not all(isinstance(a, Array) for a in arrays):
            return _read_rows(da.asarray(dataset.concatenated_features), indices), None
        axis = dataset.feature_axis
        for kept, kept_axis, old, old_rows in self._cache:
            if (
                kept_axis == axis
                and len(kept) == len(arrays)
                and all(a is b for a, b in zip(kept, arrays, strict=True))
            ):
                break
        else:
            rows = _read_rows(dataset.concatenated_features, indices)
            return rows, (arrays, axis, indices, rows)
        if np.array_equal(old, indices):
            return old_rows, (arrays, axis, old, old_rows)
        at = np.minimum(np.searchsorted(old, indices), len(old) - 1)
        known = old[at] == indices
        rows = np.empty((len(indices), old_rows.shape[1]), old_rows.dtype)
        rows[known] = old_rows[at[known]]
        rows[~known] = _read_rows(dataset.concatenated_features, indices[~known])
        return rows, (arrays, axis, indices, rows)

    # Normal version
    def get_training_data(self) -> tuple[da.Array, da.Array]:
        """Get the pixel-wise semantic segmentation training data for datasets.

        Returns
        -------
        features : Array
            (n, d) array of features where n is the number of pixels
            and d is the number feature dimensions.
        labels : Array
            (n,) array of labels for each feature.

        Both are dask arrays over rows already read into memory. For a
        dataset whose features lie on a coarser grid
        (``DataSet.feature_stride``), n counts painted feature cells: one row
        per cell, labelled as `DataSet.feature_labels`.
        """
        features = []
        labels = []
        cache = []
        room = self.cache_bytes
        if not self.datasets:
            raise ValueError("At least one dataset is required for training")
        for dataset in self.datasets:
            indices, painted = _painted_cells(da.asarray(dataset.feature_labels))
            if len(indices) == 0:
                continue
            rows, entry = self._rows(dataset, indices)
            if entry is not None and rows.nbytes <= room:
                room -= rows.nbytes
                rows.flags.writeable = False  # shared with later calls
                cache.append(entry)
            # name=False: do not hash the rows
            features.append(da.from_array(rows, name=False))
            labels.append(da.from_array(painted - 1, name=False))
        self._cache = cache

        if not features:
            raise ValueError("Paint at least one positive label before training")
        return da.concatenate(features), da.concatenate(labels)
