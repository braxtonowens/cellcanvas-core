"""Features on a coarser grid than the image (DataSet.feature_stride)."""

import numpy as np
import pytest
import zarr
from sklearn.tree import DecisionTreeClassifier

from cellcanvas_core.data.data_manager import DataManager
from cellcanvas_core.data.data_set import DataSet
from cellcanvas_core.data.seeding import SeededDataManager
from cellcanvas_core.semantic.segmentation_manager import SemanticSegmentationManager

SHAPE = (5, 6, 7)  # no axis is a multiple of the stride, so every axis ends in a partial cell


def cells(stride, shape=SHAPE):
    stride = (stride,) * 3 if isinstance(stride, int) else stride
    return tuple(-(-n // s) for n, s in zip(shape, stride, strict=True))


def coarse_dataset(stride=2, shape=SHAPE, labels=None, width=3, seed=0):
    grid = cells(stride, shape)
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(width, *grid)).astype(np.float32)
    labels = np.zeros(shape, "i4") if labels is None else labels
    return DataSet(np.zeros((1, *shape), np.float32), {"f": features}, labels,
                   np.zeros(shape, "i4"), feature_stride=stride)


def upsample(values, stride, shape):
    """Each cell's value on all of its voxels: the dense form of a coarse array."""
    stride = (stride,) * 3 if isinstance(stride, int) else stride
    for axis, s in enumerate(stride):
        values = np.repeat(values, s, axis=values.ndim - 3 + axis)
    return values[..., : shape[0], : shape[1], : shape[2]]


@pytest.mark.parametrize("stride", [1, 2, 4, (1, 2, 3), (4, 1, 2)])
def test_feature_shape_is_the_ceiling_of_image_over_stride(stride):
    dataset = coarse_dataset(stride)
    assert dataset.feature_shape == cells(stride)
    assert dataset.feature_stride == ((stride,) * 3 if isinstance(stride, int) else stride)
    assert dataset.concatenated_features.shape == (3, *cells(stride))


def test_wrong_grids_and_strides_are_rejected():
    image = np.zeros((1, *SHAPE), np.float32)
    labels = np.zeros(SHAPE, "i4")
    # the floor instead of the ceiling: the last partial cell is missing
    with pytest.raises(ValueError, match="expected"):
        DataSet(image, {"f": np.zeros((3, 2, 3, 3))}, labels, labels.copy(), feature_stride=2)
    # dense features with a stride
    with pytest.raises(ValueError, match="does not match"):
        DataSet(image, {"f": np.zeros((3, *SHAPE))}, labels, labels.copy(), feature_stride=2)
    # arrays of one dataset on different grids
    with pytest.raises(ValueError, match="does not match"):
        DataSet(image, {"f": np.zeros((3, *cells(2))), "g": np.zeros((3, *SHAPE))},
                labels, labels.copy(), feature_stride=2)
    for bad in (0, -1, 1.5, (2, 2), (2, 2, 0), "2", True, None):
        with pytest.raises(ValueError, match="feature_stride"):
            DataSet(image, {"f": np.zeros((3, *SHAPE))}, labels, labels.copy(), feature_stride=bad)
    # labels stay on the image grid
    with pytest.raises(ValueError, match="must match"):
        DataSet(image, {"f": np.zeros((3, *cells(2)))}, np.zeros(cells(2), "i4"),
                np.zeros(SHAPE, "i4"), feature_stride=2)


def test_feature_labels_take_the_painted_label_nearest_the_cell_centre():
    labels = np.zeros(SHAPE, "i4")
    labels[0, 0, 0] = 3            # one voxel of a thin stroke still labels its cell
    labels[0:2, 2:4, 0:2] = 1      # cell (0, 1, 0): painted class 1 ...
    labels[0, 2, 0] = 2            # ... but its first voxel (of 8 equally near) is class 2
    labels[2, 0:2, 2:4] = 5        # cell (1, 0, 1): only its first slice is painted
    labels[2, 0, 2] = 4            # -> the first voxel of that slice
    labels[4, 5, 6] = 6            # the corner cell holds one voxel only
    dataset = coarse_dataset(2, labels=labels)
    got = dataset.feature_labels.compute()
    expected = np.zeros(cells(2), "i4")
    expected[0, 0, 0], expected[0, 1, 0], expected[1, 0, 1], expected[2, 2, 3] = 3, 2, 4, 6
    np.testing.assert_array_equal(got, expected)
    assert got.dtype == labels.dtype


def test_a_painted_slice_is_read_at_the_cell_centres_in_plane():
    # stride 4, one whole slice painted: each cell takes the voxel at in-plane offset (1, 1),
    # one of the four nearest its centre, whatever the rest of the cell holds
    shape = (4, 8, 8)
    labels = np.zeros(shape, "i4")
    labels[0] = np.random.default_rng(0).integers(1, 5, shape[1:])
    dataset = coarse_dataset(4, shape=shape, labels=labels)
    np.testing.assert_array_equal(dataset.feature_labels.compute()[0], labels[0, 1::4, 1::4])
    # a class thinner than the cell keeps the cells whose centre it covers
    labels[0] = 1
    labels[0, :, 1] = 2  # a one-voxel line through the centres of the first column of cells
    dataset = coarse_dataset(4, shape=shape, labels=labels)
    np.testing.assert_array_equal(dataset.feature_labels.compute()[0], [[2, 1], [2, 1]])


def test_feature_labels_are_the_labels_without_a_stride():
    labels = np.random.default_rng(0).integers(0, 4, SHAPE).astype("i4")
    dataset = coarse_dataset(1, labels=labels)
    np.testing.assert_array_equal(dataset.feature_labels.compute(), labels)


@pytest.mark.parametrize("chunks", [(5, 6, 7), (1, 1, 1), (3, 5, 2)])
def test_feature_labels_do_not_depend_on_label_chunks(tmp_path, chunks):
    labels = np.random.default_rng(1).integers(0, 4, SHAPE).astype("i4")
    stored = zarr.open_array(str(tmp_path / "l.zarr"), mode="w", shape=SHAPE, chunks=chunks, dtype="i4")
    stored[:] = labels
    expected = coarse_dataset((2, 3, 2), labels=labels).feature_labels.compute()
    dataset = coarse_dataset((2, 3, 2), labels=stored)
    np.testing.assert_array_equal(dataset.feature_labels.compute(), expected)


def test_training_has_one_row_per_painted_cell():
    labels = np.zeros(SHAPE, "i4")
    labels[0:2, 0:2, 0:2] = 2      # a whole cell: 8 voxels, one row
    labels[4, 4, 6] = 1            # the corner cell
    dataset = coarse_dataset(2, labels=labels)
    features, y = DataManager([dataset]).get_training_data()
    features, y = features.compute(), y.compute()
    f = dataset.features["f"]
    np.testing.assert_array_equal(features, np.stack([f[:, 0, 0, 0], f[:, 2, 2, 3]]))
    np.testing.assert_array_equal(y, [1, 0])  # stored label - 1


@pytest.mark.parametrize("stride", [2, 4, (1, 2, 3), (4, 1, 2)])
@pytest.mark.parametrize("batch_size", [1, 7, 65536])
def test_prediction_writes_each_cell_to_all_of_its_voxels(tmp_path, stride, batch_size):
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 4, SHAPE).astype("i4")
    coarse = coarse_dataset(stride, labels=labels)
    coarse.segmentation = zarr.open_array(str(tmp_path / "s.zarr"), mode="w", shape=SHAPE,
                                          chunks=(2, 3, 4), dtype="i4")
    manager = SemanticSegmentationManager(DataManager([coarse]), DecisionTreeClassifier(random_state=0))
    manager.fit()
    manager.predict_to_segmentation(coarse, batch_size=batch_size)
    # the same model on the dense form of the same features gives the same volume
    dense = DataSet(coarse.image, {"f": upsample(np.asarray(coarse.features["f"]), stride, SHAPE)},
                    labels, np.zeros(SHAPE, "i4"))
    manager.predict_to_segmentation(dense)
    got = coarse.segmentation[:]
    np.testing.assert_array_equal(got, dense.segmentation)
    assert got.min() >= 1  # every voxel written, edge cells included
    # and it is the cell prediction, repeated
    cell = manager.predict(coarse.concatenated_features) + 1
    np.testing.assert_array_equal(got, upsample(cell, stride, SHAPE))


def test_prediction_rejects_a_dataset_whose_grid_changed():
    dataset = coarse_dataset(2)
    dataset.feature_stride = (1, 1, 1)  # e.g. set after construction
    manager = SemanticSegmentationManager(DataManager([dataset]), DecisionTreeClassifier())
    with pytest.raises(ValueError, match="must match segmentation"):
        manager.predict_to_segmentation(dataset)


def test_single_slice_2d_image_with_a_stride():
    shape = (1, 9, 10)
    labels = np.zeros(shape, "i4")
    labels[0, 0:4, 0:4], labels[0, 8, 8] = 1, 2
    dataset = coarse_dataset(4, shape=shape, labels=labels)
    assert dataset.feature_shape == (1, 3, 3)
    manager = SemanticSegmentationManager(DataManager([dataset]), DecisionTreeClassifier(random_state=0))
    manager.fit()
    manager.predict_to_segmentation(dataset)
    assert dataset.segmentation[0, 0, 0] == 1 and dataset.segmentation[0, 8, 9] == 2


def test_seeds_are_unpainted_cells_of_the_feature_grid():
    shape = (8, 16, 16)
    labels = np.zeros(shape, "i4")
    labels[:, :8] = 2  # half of the volume is painted
    dataset = coarse_dataset(2, shape=shape, labels=labels)
    manager = SeededDataManager([dataset], background_label=1, percentile=50, n_candidates=64)
    indices = manager.seed_indices(dataset)
    assert len(indices) > 0
    z, y, x = np.unravel_index(indices, dataset.feature_shape)  # in range for the feature grid
    assert (y >= 4).all()  # never a cell with painted voxels
    features, y_train = manager.get_training_data()
    assert features.shape[0] == 4 * 4 * 8 + len(indices)  # painted cells + seeds
    assert set(np.unique(y_train.compute())) == {0, 1}


@pytest.mark.parametrize("backend", ["paths", "stores"])
def test_the_stride_is_read_from_the_feature_array(tmp_path, backend):
    image = zarr.open_array(str(tmp_path / "image.zarr"), mode="w", shape=(1, *SHAPE), dtype="f4")
    image[:] = 0
    features = zarr.open_array(str(tmp_path / "features.zarr"), mode="w", shape=(3, *cells(2)), dtype="f4")
    features.attrs["cellcanvas"] = {"feature_stride": [2, 2, 2]}
    paths = [str(tmp_path / name) for name in ("image.zarr", "features.zarr", "labels.zarr", "seg.zarr")]
    if backend == "paths":
        dataset = DataSet.from_paths(*paths, make_missing_datasets=True)
        with pytest.raises(ValueError, match="does not match"):  # an explicit stride wins
            DataSet.from_paths(*paths, make_missing_datasets=True, feature_stride=1)
    else:
        dataset = DataSet.from_stores(*paths)
    assert dataset.feature_stride == (2, 2, 2)
    assert dataset.labels.shape == SHAPE and dataset.segmentation.shape == SHAPE


def test_feature_arrays_recording_different_strides_are_rejected(tmp_path):
    image = zarr.open_array(str(tmp_path / "image.zarr"), mode="w", shape=(1, *SHAPE), dtype="f4")
    image[:] = 0
    a = zarr.open_array(str(tmp_path / "a.zarr"), mode="w", shape=(3, *cells(2)), dtype="f4")
    a.attrs["cellcanvas"] = {"feature_stride": 2}
    zarr.open_array(str(tmp_path / "b.zarr"), mode="w", shape=(3, *cells(2)), dtype="f4")  # records none: 1
    with pytest.raises(ValueError, match="same feature_stride"):
        DataSet.from_paths(str(tmp_path / "image.zarr"), [str(tmp_path / "a.zarr"), str(tmp_path / "b.zarr")],
                           str(tmp_path / "l.zarr"), str(tmp_path / "s.zarr"), make_missing_datasets=True)


def test_batch_size_counts_feature_cells_not_voxels():
    calls = []

    class Recorder:
        def predict(self, X):
            calls.append(len(X))
            return np.zeros(len(X), np.int64)

    dataset = coarse_dataset(4, shape=(16, 16, 16))  # 64 cells, 4096 voxels
    manager = SemanticSegmentationManager(DataManager([dataset]), Recorder())
    manager.predict_to_segmentation(dataset, batch_size=64)
    assert calls == [64]
    calls.clear()
    manager.predict_to_segmentation(dataset, batch_size=16)
    assert sum(calls) == 64 and max(calls) <= 16
