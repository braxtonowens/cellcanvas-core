"""Feature extraction, with a stand-in network that averages 4 x 4 pixels."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

torch = pytest.importorskip("torch")
# tracing is deprecated in recent PyTorch versions; loading a trace is what we test
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

from cellcanvas_core.features import extract_features, filters, students  # noqa: E402
from cellcanvas_core.features.extract import missing_kinds, readiness  # noqa: E402

TILE = (16, 64, 64)


class Pool(torch.nn.Module):
    def forward(self, x):
        y = torch.nn.functional.avg_pool3d(x, (1, 4, 4))
        return torch.cat([y, 2 * y, y * 0 + 1], 1)


def write_model(path, voxel_size=10.0, tile=TILE):
    config = {
        "name": path.stem, "tile": tile, "overlap": (4, 16, 16),
        "voxel_size": voxel_size, "channels": 3,
    }  # fmt: skip
    traced = torch.jit.trace(Pool(), torch.zeros(1, 1, *tile))
    torch.jit.save(traced, str(path), _extra_files={"config.json": json.dumps(config)})


@pytest.fixture
def models(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    write_model(folder / "particle.pt")
    write_model(folder / "region.pt", voxel_size=14.0)
    return folder


def ramp(shape):
    """A volume linear along every axis, different along each."""
    z, y, x = np.indices(shape)
    return (3.0 * z + 1.0 * y + 0.5 * x).astype("f4")


@pytest.mark.parametrize("voxel_size", [10.0, 7.3, 14.0])
def test_student_features_are_read_at_the_cell_centers(tmp_path, voxel_size):
    """Across tiles, after resampling and in partial cells."""
    write_model(tmp_path / "m.pt")
    module, config = students.load_student(tmp_path / "m.pt", "cpu")
    volume = ramp((30, 150, 90)) / 300
    out = students.student_features(module, config, volume, voxel_size, 4, "cpu")
    assert out.shape == (3, 8, 38, 23) and out.dtype == np.float16
    z = np.array(
        [1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 28.5]
    )  # the last covers 28, 29
    y, x = 4 * np.arange(38) + 1.5, 4 * np.arange(23) + 1.5
    truth = (3 * z[:, None, None] + y[:, None] + 0.5 * x) / 300
    inner = (slice(1, -1), slice(2, -2), slice(2, -2))  # away from the padded faces
    np.testing.assert_allclose(out[0][inner], truth[inner], atol=0.006)
    np.testing.assert_allclose(out[1], 2 * out[0], atol=0.004)
    np.testing.assert_allclose(out[2], 1)


def test_z_slabs_match_the_whole_volume(tmp_path, monkeypatch):
    write_model(tmp_path / "m.pt", tile=(8, 64, 64))
    module, config = students.load_student(tmp_path / "m.pt", "cpu")
    volume = np.random.default_rng(0).random((200, 64, 64)).astype("f4")
    whole = students.student_features(module, config, volume, 10.0, 4, "cpu")
    monkeypatch.setattr(students, "MAX_VOXELS", 130 * 64 * 64)
    fractions = []
    slabs = students.student_features(
        module, config, volume, 10.0, 4, "cpu", fractions.append
    )
    np.testing.assert_allclose(slabs, whole, atol=0.005)
    assert fractions == sorted(fractions) and fractions[-1] == 1


@pytest.mark.parametrize("message", ["CUDA out of memory.", "NVML_SUCCESS == x ASSERT"])
def test_smaller_tiles_when_memory_runs_out(tmp_path, monkeypatch, message):
    write_model(tmp_path / "m.pt")
    module, config = students.load_student(tmp_path / "m.pt", "cpu")
    volume = np.random.default_rng(0).random((20, 90, 90)).astype("f4")
    whole = students.student_features(module, config, volume, 10.0, 4, "cpu")
    sizes, limit = [], 48

    def small_gpu(x):
        sizes.append(x.shape[-1])
        if x.shape[-1] > limit:
            raise RuntimeError(message)
        return module(x)

    monkeypatch.setattr(students, "SMALLER_TILES", (56, 48, 40))
    small = students.student_features(small_gpu, config, volume, 10.0, 4, "cpu")
    np.testing.assert_allclose(small, whole, atol=0.005)
    assert sizes[:3] == [64, 56, 48] and set(sizes[2:]) == {48}
    assert config["tile"] == list(TILE)
    limit = 8
    with pytest.raises(MemoryError, match="Close other programs"):
        students.student_features(small_gpu, config, volume, 10.0, 4, "cpu")
    message = "something else"
    with pytest.raises(RuntimeError, match="something else"):
        students.student_features(small_gpu, config, volume, 10.0, 4, "cpu")


def test_filters_match_skimage():
    feature = pytest.importorskip("skimage.feature")
    rng = np.random.default_rng(0)
    volume = rng.normal(size=(24, 30, 26)).astype("f4")
    truth = np.moveaxis(
        feature.multiscale_basic_features(volume, sigma_min=0.5, sigma_max=16), -1, 0
    )
    # stride 1: one cell per voxel
    got = filters.filter_features(volume, 10.0, 1, "cpu", slab=7)
    mean, std = (f(truth, axis=(1, 2, 3), keepdims=True) for f in (np.mean, np.std))
    np.testing.assert_allclose(got, (truth - mean) / std, atol=0.02)


def test_filters_average_whole_and_partial_cells():
    volume = np.random.default_rng(0).normal(size=(9, 10, 11)).astype("f4")
    fine = filters.filter_features(volume, 10.0, 1, "cpu").astype("f8")
    coarse = filters.filter_features(volume, 10.0, 4, "cpu", slab=4).astype("f8")
    assert coarse.shape == (30, 3, 3, 3)
    cells = np.array([
        [[fine[:, z:z + 4, y:y + 4, x:x + 4].mean((1, 2, 3)) for x in (0, 4, 8)]
         for y in (0, 4, 8)] for z in (0, 4, 8)
    ]).transpose(3, 0, 1, 2)  # fmt: skip
    cells -= cells.mean((1, 2, 3), keepdims=True)
    cells /= cells.std((1, 2, 3), keepdims=True)
    np.testing.assert_allclose(coarse, cells, atol=0.02)


def test_extract_writes_strided_arrays(tmp_path, models):
    volume = np.random.default_rng(0).normal(size=(18, 70, 66)).astype("f4")
    path, progress = tmp_path / "features.zarr", []
    seconds = extract_features(
        volume, 10.0, path, models=models, device="cpu",
        progress=lambda kind, f: progress.append((kind, f)),
    )  # fmt: skip
    assert list(seconds) == ["particle", "region", "filters"]
    assert progress[-1] == ("filters", 1.0)
    group = zarr.open_group(str(path), mode="r")
    for kind, width in (("particle", 3), ("region", 3), ("filters", 30)):
        assert group[kind].shape == (width, 5, 18, 17)
        assert group[kind].attrs["cellcanvas"]["feature_stride"] == [4, 4, 4]
        first = group[kind][0].astype("f8")
        assert abs(first.mean()) < 0.01 and abs(first.std() - 1) < 0.01
    assert missing_kinds(path) == []


def test_an_interrupted_kind_is_missing(tmp_path, models):
    path = tmp_path / "features.zarr"
    assert missing_kinds(path) == ["particle", "region", "filters"]
    volume = np.random.default_rng(0).normal(size=(8, 64, 64)).astype("f4")
    extract_features(volume, 10.0, path, kinds=["filters"], device="cpu")
    group = zarr.open_group(str(path), mode="a")
    group.create_array("region", shape=(3, 2, 16, 16), dtype="f2")  # no record
    assert missing_kinds(path) == ["particle", "region"]


def test_problems_are_reported_before_any_work(tmp_path, models, monkeypatch):
    volume = np.random.default_rng(0).normal(size=(8, 64, 64)).astype("f4")
    path = tmp_path / "features.zarr"
    monkeypatch.setenv("CELLCANVAS_MODELS", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="CELLCANVAS_MODELS"):
        extract_features(volume, 10.0, path, device="cpu")
    bad = volume.copy()
    bad[0, 0, 0] = np.nan
    for args, match in (
        ((bad, 10.0), "NaN"),
        ((volume, 0), "voxel_size"),
        ((volume[0], 10.0), "tomogram"),
    ):
        with pytest.raises(ValueError, match=match):
            extract_features(*args, path, models=models, device="cpu")
    with pytest.raises(ValueError, match="Unknown feature kinds"):
        extract_features(volume, 10.0, path, kinds=["sam"], device="cpu")
    assert not path.exists()
    with pytest.raises(ValueError, match="constant"):
        extract_features(volume * 0, 10.0, path, models=models, device="cpu")


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """An empty model folder, and a stand-in for Hugging Face."""
    hub = pytest.importorskip("huggingface_hub")
    folder = tmp_path / "cache"
    monkeypatch.delenv("CELLCANVAS_MODELS", raising=False)
    monkeypatch.setattr(students, "_model_folder", lambda: folder)
    state = {"content": b"model", "error": None, "calls": []}

    def download(repo, name, revision, local_dir):
        state["calls"].append((repo, name, revision))
        if state["error"]:
            raise state["error"]
        path = Path(local_dir) / name
        path.write_bytes(state["content"])
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    digest = hashlib.sha256(b"model").hexdigest()
    monkeypatch.setattr(students, "MODEL_SHA256", {"region": digest})
    return folder, state


def test_a_missing_model_is_downloaded_once(hub):
    folder, state = hub
    for _ in range(2):
        path = students.model_path("region")
        assert path == folder / "region.pt" and path.read_bytes() == b"model"
    version = (students.MODEL_REPO, "region.pt", students.MODEL_REVISION)
    assert state["calls"] == [version]
    assert [p.name for p in folder.iterdir()] == ["region.pt"]


def test_failed_downloads_leave_nothing(hub, tmp_path):
    folder, state = hub
    state["content"] = b"half"
    with pytest.raises(ValueError, match="damaged"):
        students.model_path("region")
    state["error"] = OSError("no network")
    with pytest.raises(ConnectionError, match="internet"):
        students.model_path("region")
    assert list(folder.iterdir()) == []
    # a folder that was asked for is not filled
    with pytest.raises(FileNotFoundError, match="No region model"):
        students.model_path("region", tmp_path)
    assert len(state["calls"]) == 2
    assert students.downloadable(folder / "region.pt")
    assert "No particle model" in readiness(tmp_path)[1]
    assert "No particle model" not in str(readiness()[1])
