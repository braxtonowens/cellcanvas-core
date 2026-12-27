"""DataManager keeps the feature rows of painted cells between trainings."""

import numpy as np
import pytest
import zarr

from cellcanvas_core.data import data_manager
from cellcanvas_core.data.data_manager import DataManager
from cellcanvas_core.data.data_set import DataSet

SHAPE = (9, 10, 11)


def zarr_dataset(path, stride=1, feature_axis=0, seed=0):
    """Two feature arrays with different chunks (also along channels)."""
    grid = tuple(-(-n // stride) for n in SHAPE)
    rng = np.random.default_rng(seed)
    features = {}
    for name, width, chunks in (("a", 5, (2, 2, 4, 3)), ("b", 3, (3, 3, 4, 5))):
        values = np.moveaxis(
            rng.normal(size=(width, *grid)).astype("f4"), 0, feature_axis
        )
        order = list(chunks[1:])
        order.insert(feature_axis % 4, chunks[0])
        array = zarr.create_array(
            str(path / name), shape=values.shape, chunks=tuple(order), dtype="f4"
        )
        array[:] = values
        features[name] = array
    labels = zarr.create_array(
        str(path / "labels"), shape=SHAPE, chunks=(4, 4, 4), dtype="i4"
    )
    return DataSet(
        np.zeros((1, *SHAPE), "f4"),
        features,
        labels,
        np.zeros(SHAPE, "i4"),
        feature_axis=feature_axis,
        feature_stride=stride,
    )


def expected(*datasets):
    """The training rows computed directly with NumPy."""
    rows, labels = [], []
    for dataset in datasets:
        painted = np.asarray(dataset.feature_labels).reshape(-1)
        values = np.asarray(dataset.concatenated_features)
        rows.append(values.reshape(len(values), -1).T[painted > 0])
        labels.append(painted[painted > 0] - 1)
    return np.concatenate(rows), np.concatenate(labels)


def check(manager):
    features, labels = manager.get_training_data()
    rows, classes = expected(*manager.datasets)
    np.testing.assert_array_equal(features.compute(), rows)
    np.testing.assert_array_equal(labels.compute(), classes)
    assert features.dtype == rows.dtype and labels.dtype == classes.dtype


@pytest.fixture
def reads(monkeypatch):
    """The number of cells of every feature read."""
    counts = []
    original = data_manager._read_rows

    def counted(features, indices):
        counts.append(len(indices))
        return original(features, indices)

    monkeypatch.setattr(data_manager, "_read_rows", counted)
    return counts


@pytest.mark.parametrize("feature_axis", [0, -1])
@pytest.mark.parametrize("stride", [1, 2])
def test_rounds_of_painting_match_a_full_read(tmp_path, stride, feature_axis):
    dataset = zarr_dataset(tmp_path, stride, feature_axis)
    manager = DataManager([dataset])
    rng = np.random.default_rng(1)
    for _ in range(6):  # add, relabel and erase at once
        at = tuple(rng.integers(0, n, 40) for n in SHAPE)
        painting = dataset.labels[:]
        painting[at] = rng.integers(0, 4, 40)
        dataset.labels[:] = painting
        check(manager)


def test_only_new_cells_are_read(tmp_path, reads):
    dataset = zarr_dataset(tmp_path)
    manager = DataManager([dataset])
    dataset.labels[1, 2, :4] = 1
    check(manager)
    check(manager)  # nothing changed
    dataset.labels[1, 2, :2] = 2  # new class, same cells
    check(manager)
    assert reads == [4]
    dataset.labels[7, 1, 3:6] = 1
    check(manager)
    assert reads == [4, 3]
    dataset.labels[1, 2, :4] = 0
    check(manager)
    dataset.labels[1, 2, 0] = 1  # erased cells are not kept
    check(manager)
    assert reads == [4, 3, 0, 1]


def test_new_paint_reads_only_its_chunks(tmp_path, monkeypatch):
    dataset = zarr_dataset(tmp_path)
    dataset.labels[0, 0, 0] = 1
    manager = DataManager([dataset])
    check(manager)
    for path in ("a", "b"):  # chunks along z are 2 and 3: the last ones hold z = 8
        for chunk in (tmp_path / path / "c").glob("*/*"):
            if chunk.name in ("0", "1") or (path == "a" and chunk.name in ("2", "3")):
                for file in chunk.rglob("*"):
                    if file.is_file():
                        file.write_bytes(b"unreadable")
    dataset.labels[8, 9, 10] = 2
    features, labels = manager.get_training_data()
    assert features.shape == (2, 8)
    np.testing.assert_array_equal(labels.compute(), [0, 1])
    manager.clear_cache()
    with pytest.raises(Exception):  # the corruption is real
        manager.get_training_data()


def test_datasets_are_kept_apart(tmp_path, reads):
    one, two = (zarr_dataset(tmp_path / str(i), seed=i) for i in range(2))
    one.labels[0, 0, :3] = 1
    two.labels[0, 0, :5] = 2
    manager = DataManager([one, two])
    check(manager)
    manager.datasets.reverse()
    check(manager)
    assert reads == [3, 5]
    manager.datasets = [two]
    check(manager)
    assert len(manager._cache) == 1


def test_replaced_feature_arrays_are_read_again(tmp_path):
    dataset = zarr_dataset(tmp_path / "0")
    dataset.labels[0, 0, :3] = 1
    manager = DataManager([dataset])
    check(manager)
    dataset.features = zarr_dataset(tmp_path / "1", seed=1).features
    check(manager)


def test_cache_limit(tmp_path, reads):
    dataset = zarr_dataset(tmp_path)
    dataset.labels[0, 0, :3] = 1  # 3 rows of 8 float32
    for limit, expected_reads in ((3 * 32, [3]), (3 * 32 - 1, [3, 3]), (0, [3, 3])):
        reads.clear()
        manager = DataManager([dataset], cache_bytes=limit)
        check(manager)
        check(manager)
        assert reads == expected_reads


def test_arrays_in_memory_are_not_kept(reads):
    features = np.zeros((2, *SHAPE), "f4")
    labels = np.zeros(SHAPE, "i4")
    labels[0, 0, :3] = 1
    dataset = DataSet(
        np.zeros((1, *SHAPE), "f4"), {"f": features}, labels, labels.copy()
    )
    manager = DataManager([dataset])
    check(manager)
    features += 1
    check(manager)
    assert reads == [3, 3]


def test_a_model_cannot_change_the_kept_rows(tmp_path):
    dataset = zarr_dataset(tmp_path)
    dataset.labels[0, 0, :3] = 1
    manager = DataManager([dataset])
    rows = manager.get_training_data()[0].compute()
    try:
        rows += 1
    except ValueError:  # read-only
        pass
    check(manager)
