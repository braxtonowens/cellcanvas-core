"""Projects from import to export, with synthetic features."""

import json
import shutil

import numpy as np
import pytest
import zarr

from cellcanvas_core import cli
from cellcanvas_core.features.extract import KINDS, _write
from cellcanvas_core.project import (
    MIN_SCORE,
    Project,
    pick_cells,
    read_coordinates,
    read_tomogram,
)

# from mrcfile, with recent NumPy versions
pytestmark = pytest.mark.filterwarnings("ignore:Setting the :DeprecationWarning")

SHAPE = (22, 64, 60)
VOXEL = 10.0


def volume(seed=0):
    return np.random.default_rng(seed).normal(size=SHAPE).astype("f4")


def truth():
    """Label 2: two balls. Label 3: a slab. Label 1: the rest."""
    z, y, x = np.indices(SHAPE)
    labels = np.ones(SHAPE, "i4")
    labels[:, 44:52] = 3
    for center in ((10, 14, 14), (10, 26, 42)):
        distance = sum((a - c) ** 2 for a, c in zip((z, y, x), center, strict=True))
        labels[distance <= 36] = 2
    return labels


def write_features(project, name, seed=0):
    """Features that separate the classes: the particle array only label 2."""
    labels = truth()[1::4, 1::4, 1::4]
    pad = [(0, -(-n // 4) - m) for n, m in zip(SHAPE, labels.shape, strict=True)]
    labels = np.pad(labels, pad, mode="edge")
    rng = np.random.default_rng(seed)
    group = zarr.open_group(
        str(project.path / "tomograms" / name / "features.zarr"),
        mode="a",
        zarr_format=3,
    )
    for kind in KINDS:
        values = rng.normal(0, 0.1, (6, *labels.shape))
        values[0] += labels == (2 if kind == "particle" else 3)
        _write(group, kind, values.astype("f2"), "test")


@pytest.fixture
def project(tmp_path):
    np.save(tmp_path / "one.npy", volume())
    project = Project.create(tmp_path / "project")
    project.add_class("ball", "particle", 120)
    project.add_class("slab", "region")
    project.add_tomogram(tmp_path / "one.npy", voxel_size=VOXEL)
    write_features(project, "one")
    return project


def paint(project, name, slices, labels=(1, 2, 3)):
    values = truth()
    values[~np.isin(values, labels)] = 0
    array = zarr.open_array(
        str(project.path / "tomograms" / name / "painting.zarr"), mode="r+"
    )
    for z in slices:
        array[z] = values[z]


def test_paint_train_predict_export(project, tmp_path):
    mrcfile = pytest.importorskip("mrcfile")
    paint(project, "one", [9, 10])
    manager = project.manager()
    manager.fit()
    dataset = project.dataset("one")
    manager.predict_to_segmentation(dataset)
    assert (np.asarray(dataset.segmentation) == truth()).mean() > 0.95

    picks = project.picks("one", MIN_SCORE)
    assert [p["class"] for p in picks] == ["ball", "ball"]
    found = sorted((p["z"], p["y"], p["x"]) for p in picks)
    np.testing.assert_allclose(found, [(10, 14, 14), (10, 26, 42)], atol=2)

    # a moved project works and exports
    moved = tmp_path / "moved"
    shutil.copytree(project.path, moved)
    written = Project(moved).export("one", tmp_path / "out")
    assert [p.name for p in written] == [
        "one_segmentation.mrc", "one_picks.csv", "one_ball.star",
    ]  # fmt: skip
    with mrcfile.open(written[0]) as file:
        np.testing.assert_array_equal(file.data, dataset.segmentation[:])
        assert file.voxel_size.x == pytest.approx(VOXEL)
    rows = [r.split() for r in written[2].read_text().splitlines() if r[:4] == "one "]
    assert len(rows) == 2
    assert float(rows[0][1]) == pytest.approx(picks[0]["x"] + 1, abs=0.01)


def test_paint_in_one_tomogram_segments_another(project, tmp_path):
    np.save(tmp_path / "two.npy", volume(1))
    project.add_tomogram(tmp_path / "two.npy", voxel_size=VOXEL)
    paint(project, "one", [9, 10])
    manager = project.manager()
    manager.fit()  # two has no features yet: ignored
    write_features(project, "two", seed=1)
    manager.fit()
    two = project.dataset("two")
    manager.predict_to_segmentation(two)
    assert (np.asarray(two.segmentation) == truth()).mean() > 0.95
    assert len(project.picks("two", MIN_SCORE)) == 2
    assert project.picks("one") == []  # not predicted


def test_training_explains_missing_paint(project):
    manager = project.manager()
    with pytest.raises(ValueError, match="Paint at least one"):
        manager.fit()
    paint(project, "one", [10], labels=(1,))
    with pytest.raises(ValueError, match="Only background"):
        manager.fit()
    painting = project.dataset("one").labels
    painting[:] = 0
    paint(project, "one", [10], labels=(2, 3))
    with pytest.raises(ValueError, match="background"):
        manager.fit()
    paint(project, "one", [10])
    painting[0, 0, :4] = 9
    with pytest.raises(ValueError, match=r"\[9\] are not project classes"):
        manager.fit()
    assert not manager.trained
    with pytest.raises(ValueError, match="Train"):
        manager.predict_to_segmentation(project.dataset("one"))


@pytest.mark.parametrize("only", [2, 3])
def test_one_kind_of_paint_is_enough(project, only):
    paint(project, "one", [9, 10], labels=(1, only))
    manager = project.manager()
    manager.fit()
    dataset = project.dataset("one")
    manager.predict_to_segmentation(dataset)
    expected = np.where(truth() == only, only, 1)
    assert (np.asarray(dataset.segmentation) == expected).mean() > 0.95
    assert len(project.picks("one", MIN_SCORE)) == (2 if only == 2 else 0)


def test_classes_added_elsewhere_are_used(project):
    manager = project.manager()
    paint(project, "one", [9, 10])
    project.dataset("one").labels[0, 60, :8] = 4
    other = Project(project.path)
    assert other.add_class("new", "region").label == 4
    manager.fit()
    assert manager.trained and len(project.classes) == 4


def test_class_rules(project):
    for args, match in (
        (("", "region"), "name"),
        (("Ball", "region"), "already"),
        (("x", "blob"), "kind"),
        (("x", "region", 100), "diameter"),
        (("x", "particle", -1), "positive"),
    ):
        with pytest.raises(ValueError, match=match):
            project.add_class(*args)
    assert [c.label for c in Project(project.path).classes] == [1, 2, 3]


def test_import_rules(project, tmp_path):
    with pytest.raises(ValueError, match="voxel size"):
        project.add_tomogram(tmp_path / "one.npy", name="new")
    assert project.tomograms == ["one"]
    with pytest.raises(FileExistsError):
        project.add_tomogram(tmp_path / "one.npy", voxel_size=VOXEL)
    for name in ("../up", "a/b", "", ".hidden"):
        with pytest.raises(ValueError, match="name"):
            project.add_tomogram(tmp_path / "one.npy", name=name, voxel_size=VOXEL)
    with pytest.raises(KeyError):
        project.dataset("../one")
    with pytest.raises(FileExistsError):
        Project.create(project.path)
    with pytest.raises(FileNotFoundError, match="not a CellCanvas project"):
        Project(tmp_path)


def test_invert_flips_the_contrast(project, tmp_path):
    name = project.add_tomogram(
        tmp_path / "one.npy", name="flipped", voxel_size=VOXEL, invert=True
    )
    image = zarr.open_group(str(project.folder(name) / "image.zarr"), mode="r")["0"]
    np.testing.assert_array_equal(image[0], -volume())


@pytest.mark.parametrize("dtype", ["i1", "i2", "f4"])
def test_mrc_import(project, tmp_path, dtype):
    mrcfile = pytest.importorskip("mrcfile")
    values = np.round(volume() * 20).astype(dtype)
    with mrcfile.new(tmp_path / "t.mrc", overwrite=True) as file:
        file.set_data(values)
        file.voxel_size = 7.5
    name = project.add_tomogram(tmp_path / "t.mrc")
    assert name == "t" and project.info("t")["voxel_size"] == 7.5
    image = zarr.open_group(str(project.folder("t") / "image.zarr"), mode="r")["0"]
    np.testing.assert_array_equal(image[0], values)
    # and back in from the project's own OME-Zarr
    again, voxel_size = read_tomogram(project.folder("t") / "image.zarr")
    assert voxel_size == 7.5 and again.shape == SHAPE


def test_preview_shares_the_storage_of_the_dataset(project):
    preview = project.preview("one")
    preview.labels[3, 4, 5] = 2
    dataset = project.dataset("one")
    assert dataset.labels[3, 4, 5] == 2
    assert preview.spatial_transform == dataset.spatial_transform
    assert preview.spatial_transform.scale == (VOXEL,) * 3
    assert preview.image.shape == dataset.image.shape


def test_pick_cells_returns_voxel_centers():
    probability = np.zeros((12, 12, 12), "f4")
    probability[5, 6, 7] = 1
    points, scores = pick_cells(probability, radius=8)
    np.testing.assert_allclose(points, [[21.5, 25.5, 29.5]])
    assert len(scores) == 1


def test_a_flat_peak_is_picked_once():
    probability = np.zeros((8, 8, 8), "f4")
    probability[3:5, 3:5, 3:5] = 1
    points, _ = pick_cells(probability, radius=4)
    np.testing.assert_allclose(points, [[15.5, 15.5, 15.5]])


def test_command_line(project, tmp_path, capsys):
    paint(project, "one", [9, 10])
    path = str(project.path)
    assert cli.main(["export", path, "--out", str(tmp_path / "out")]) == 1
    assert "cellcanvas predict" in capsys.readouterr().err
    assert cli.main(["predict", path]) == 0
    assert "2 particles" in capsys.readouterr().out
    assert cli.main(["info", path]) == 0
    assert "ball (particle, 120 A)" in capsys.readouterr().out
    assert cli.main(["features", path]) == 0
    assert "complete" in capsys.readouterr().out
    new = str(tmp_path / "new")
    assert (
        cli.main(["create", new, "--class", "a:particle:90", "--class", "b:region"])
        == 0
    )
    classes = json.loads((tmp_path / "new" / "project.json").read_text())["classes"]
    assert [(c["name"], c["diameter"]) for c in classes] == [
        ("background", None), ("a", 90.0), ("b", None),
    ]  # fmt: skip
    assert (
        cli.main(
            [
                "add",
                new,
                str(tmp_path / "one.npy"),
                "--voxel-size",
                "10",
                "--no-features",
            ]
        )
        == 0
    )
    assert cli.main(["predict", new]) == 1
    assert "features" in capsys.readouterr().err
    assert cli.main(["info", str(tmp_path / "none")]) == 1
    with pytest.raises(SystemExit):
        cli.main(["create", new, "--class", "a:blob"])


def predict(project, name="one", **options):
    manager = project.manager()
    manager.fit()
    manager.predict_to_segmentation(project.dataset(name), **options)
    return manager


def test_edit_a_class(project):
    paint(project, "one", [9, 10])
    predict(project)
    changed = project.edit_class(
        "ball", name="ribosome", color="#123456", min_score=1.0
    )
    assert Project(project.path).get_class("Ribosome") == changed
    assert {p["class"] for p in project.picks("one")} == {"ribosome"}
    assert project.picks("one", None) == []  # the cutoff of the class
    assert project.edit_class(1, color="#000000").label == 1
    for key, changes, message in (
        ("ribosome", {"name": "slab"}, "already"),
        ("ribosome", {"color": "red"}, "#rrggbb"),
        ("ribosome", {"min_score": 2}, "between"),
        ("background", {"name": "x"}, "background"),
        ("slab", {"diameter": 10}, "Only particles"),
        ("slab", {"label": 9}, "label"),
    ):
        with pytest.raises(ValueError, match=message):
            project.edit_class(key, **changes)
    with pytest.raises(KeyError, match="No class"):
        project.edit_class("nothing", name="x")


def test_removing_a_class_removes_its_paint_and_particles(project):
    paint(project, "one", [9, 10])
    predict(project)
    assert set(project.painted("one")) == {1, 2, 3}
    slab = project.painted("one")[3]
    project.remove_class("ball")
    assert project.painted("one")[3] == slab
    assert set(project.painted("one")) == {1, 3}
    assert not (project.preview("one").segmentation[:] == 2).any()
    assert project.picks("one") == []
    assert [c.label for c in project.classes] == [1, 3]
    predict(project)  # the rest still trains
    with pytest.raises(ValueError, match="background"):
        project.remove_class("background")


def test_a_removed_tomogram_is_kept(project, tmp_path):
    paint(project, "one", [9])
    kept = project.remove_tomogram("one")
    assert project.tomograms == []
    assert kept.parent == project.path / "removed"
    assert (kept / "painting.zarr").is_dir()
    for _ in range(2):  # the name is free again
        project.add_tomogram(tmp_path / "one.npy", voxel_size=VOXEL)
        assert project.remove_tomogram("one").is_dir()


def test_painted_counts_follow_the_paint(project):
    assert project.painted("one") == {}
    paint(project, "one", [9])
    values, counts = np.unique(truth()[9], return_counts=True)
    expected = dict(zip(values.tolist(), counts.tolist(), strict=True))
    assert project.painted("one") == expected
    project.preview("one").labels[9] = 0
    assert project.painted("one") == {}


def test_outdated_predictions(project):
    paint(project, "one", [9, 10])
    assert not project.outdated("one")
    manager = project.manager()
    manager.fit()
    manager.predict_to_segmentation(project.dataset("one"))
    assert not project.outdated("one")
    paint(project, "one", [11])
    assert project.outdated("one")
    project.write_picks("one", project.picks("one")[:1])
    assert project.outdated("one")  # editing particles does not renew it
    assert len(project.picks("one")) == 1
    # paint added after training is not in this prediction
    manager.predict_to_segmentation(project.dataset("one"))
    assert project.outdated("one")


def test_progress_and_stop(project):
    paint(project, "one", [9, 10])
    seen = []
    manager = predict(project, progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert project.predicted("one")

    class Stop(Exception):
        pass

    def stop(fraction):
        raise Stop

    segmentation = project.preview("one").segmentation
    segmentation[:] = 0
    with pytest.raises(Stop):
        manager.predict_to_segmentation(
            project.dataset("one"), progress=stop, first=SHAPE[0] - 1
        )
    assert not project.predicted("one")
    # the slice asked for came first
    assert segmentation[-1].all() and not segmentation[0].any()
    manager.predict_to_segmentation(project.dataset("one"))
    assert project.predicted("one")


def test_a_stopped_import_leaves_no_tomogram(project, tmp_path):
    def stop(fraction):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        project.add_tomogram(
            tmp_path / "one.npy", name="two", voxel_size=VOXEL, progress=stop
        )
    assert project.tomograms == ["one"]
    project.add_tomogram(tmp_path / "one.npy", name="two", voxel_size=VOXEL)
    assert project.tomograms == ["one", "two"]


def test_painting_known_particles(project, tmp_path):
    pytest.importorskip("mrcfile")
    paint(project, "one", [9, 10])
    predict(project)
    project.export("one", tmp_path / "out", masks=True)
    picks = project.picks("one", None)
    places = [(p["z"], p["y"], p["x"]) for p in picks]
    star = read_coordinates(tmp_path / "out" / "one_ball.star", "one")
    np.testing.assert_allclose(star, places, atol=0.02)
    table = read_coordinates(tmp_path / "out" / "one_picks.csv")
    np.testing.assert_allclose(table[: len(places)], places, atol=0.02)
    assert (tmp_path / "out" / "one_ball_mask.mrc").exists()

    before = project.preview("one").labels[:]
    assert project.paint_balls("one", "ball", [*places, (500, 0, 0)]) == 2
    after = project.preview("one").labels[:]
    np.testing.assert_array_equal(after[before > 0], before[before > 0])
    assert (after == 2)[truth() == 2].mean() > 0.8
    assert (truth() == 2)[after == 2].mean() > 0.7
    with pytest.raises(ValueError, match="diameter"):
        project.paint_balls("one", "slab", places)
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="no z, y, x column"):
        read_coordinates(tmp_path / "bad.csv")


def test_new_commands(project, tmp_path, capsys):
    path = str(project.path)
    (tmp_path / "p.csv").write_text("z,y,x\n10,14,14\n10,26,42\n")
    args = ["paint", path, str(tmp_path / "p.csv"), "--tomogram", "one"]
    assert cli.main([*args, "--class", "ball"]) == 0
    assert "Painted 2 of 2" in capsys.readouterr().out
    assert cli.main([*args, "--class", "nothing"]) == 1
    assert "No class" in capsys.readouterr().err
    assert cli.main(["info", path]) == 0
    assert "ready, painted" in capsys.readouterr().out
    assert cli.main(["remove", path, "one"]) == 0
    assert project.tomograms == []
