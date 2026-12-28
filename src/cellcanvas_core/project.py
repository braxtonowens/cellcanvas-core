"""A folder of tomograms segmented with one set of classes.

Layout::

    project.json                 classes
    tomograms/NAME/
        tomogram.json            voxel size and source
        image.zarr               the tomogram (OME-Zarr)
        features.zarr            particle, region and filters arrays
        painting.zarr            painted labels
        prediction.zarr          predicted labels
        picks.csv                predicted particles
    removed/                     tomograms taken out of the project

One model is trained on the paint of every tomogram and can predict them all.
The folder holds no absolute paths, so it can be moved or copied.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import zarr
from scipy.spatial import cKDTree

from cellcanvas_core.data._geometry import spatial_transform
from cellcanvas_core.data._image import open_image
from cellcanvas_core.data.data_manager import DataManager
from cellcanvas_core.data.data_set import DataSet
from cellcanvas_core.features.extract import (
    KINDS,
    STRIDE,
    extract_features,
    missing_kinds,
)
from cellcanvas_core.semantic.picking import pick
from cellcanvas_core.semantic.routing import Route, RoutedClassifier
from cellcanvas_core.semantic.segmentation_manager import SemanticSegmentationManager

BACKGROUND = 1  # label value of the background in every project
# the feature arrays each kind of class is predicted from
ROUTES = {"particle": ("particle",), "region": ("region", "filters")}
COLORS = (
    "#8c8c8c", "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990", "#ffe119",
)  # fmt: skip
PICK_THRESHOLD = 0.05  # lowest score written to picks.csv
MIN_SCORE = 0.35  # lowest score shown and exported by default (best F1 on CZII)
_CHUNKS = (16, 256, 256)  # of the image and label arrays


@dataclass(frozen=True)
class ProjectClass:
    """A class to segment.

    Parameters
    ----------
    label : int
        Its value in the painting and the prediction.
    name : str
        Display name.
    kind : str
        "particle" (compact, repeated objects such as ribosomes), "region"
        (membranes, filaments, organelles) or "background".
    diameter : float or None
        Particle diameter in angstrom; particles are picked when it is set.
    color : str
        Display color, ``#rrggbb``.
    min_score : float or None
        Lowest score of the particles shown and exported; None for `MIN_SCORE`.
    """

    label: int
    name: str
    kind: str
    diameter: float | None = None
    color: str = COLORS[0]
    min_score: float | None = None

    @property
    def cutoff(self):
        """The lowest score that counts for this class."""
        return MIN_SCORE if self.min_score is None else self.min_score


def _write_json(path, value):
    """Replace a JSON file in one step, so a crash cannot leave half of it."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def read_tomogram(path):
    """The (z, y, x) values of a tomogram file and its voxel size.

    Reads MRC (.mrc, .rec, .map), NumPy (.npy) and Zarr (an array, or level 0
    of an OME-Zarr image). The voxel size is in angstrom, or None if the file
    does not say.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"No tomogram at {path}")
    voxel_size = None
    if path.suffix.lower() in (".mrc", ".rec", ".map"):
        try:
            import mrcfile
        except ImportError as error:
            raise ImportError(
                "Reading MRC files needs mrcfile: pip install cellcanvas-core[features]"
            ) from error
        file = mrcfile.mmap(path, mode="r", permissive=True)
        values = file.data
        voxel_size = float(file.voxel_size.x) or None
    elif path.suffix.lower() == ".npy":
        values = np.load(path, mmap_mode="r")
    else:
        node = zarr.open(str(path), mode="r")
        if isinstance(node, zarr.Group):
            attributes = node.attrs.asdict()
            scales = attributes.get("ome", attributes).get("multiscales")
            if scales:
                level = scales[0]["datasets"][0]
                voxel_size = _ngff_voxel_size(scales[0], level)
                node = node[level["path"]]
            elif "0" in node:
                node = node["0"]
            else:
                raise ValueError(f"{path} holds no image")
        values = node
    if values is None or values.ndim not in (3, 4) or 0 in values.shape:
        raise ValueError(f"{path} is not a (z, y, x) tomogram")
    if values.ndim == 4:
        if values.shape[0] != 1:
            raise ValueError(f"{path} has {values.shape[0]} channels; expected one")
        values = values[0]
    return values, voxel_size


def read_coordinates(path, name=None):
    """The (n, 3) z, y, x voxel coordinates in a particle file.

    Reads RELION STAR files (``rlnCoordinateX/Y/Z``, voxels counted from one)
    and CSV files with z, y and x columns (voxels counted from zero, as in
    ``picks.csv``). Rows of other tomograms are skipped when the file names
    tomograms (``rlnTomoName``) and ``name`` is one of them.
    """
    path = Path(path).expanduser()
    if path.suffix.lower() == ".star":
        columns, rows = {}, []
        for line in path.read_text().splitlines():
            words = line.split()
            if not words or words[0].startswith("#"):
                continue
            if words[0].startswith("data_") or words[0] == "loop_":
                if "_rlnCoordinateX" in columns and rows:
                    break
                columns, rows = {}, []
            elif words[0].startswith("_"):
                columns[words[0]] = len(columns)
            elif len(words) >= len(columns):
                rows.append(words)
        axes, first = [f"_rlnCoordinate{a}" for a in "ZYX"], 1
        tomogram = "_rlnTomoName"
    else:
        with path.open(newline="") as file:
            header, *rows = list(csv.reader(file)) or [[]]
        columns = {c.strip().lower(): i for i, c in enumerate(header)}
        axes, first, tomogram = ["z", "y", "x"], 0, "tomogram"
    missing = [a.lstrip("_") for a in axes if a not in columns]
    if missing:
        raise ValueError(f"{path.name} has no {', '.join(missing)} column")
    if tomogram in columns:
        own = [r for r in rows if r[columns[tomogram]] == name]
        rows = own or rows
    points = [[float(r[columns[a]]) - first for a in axes] for r in rows if r]
    if not points:
        raise ValueError(f"{path.name} holds no particles")
    return np.array(points)


def _ngff_voxel_size(multiscale, level):
    """The x voxel size of a resolution level in angstrom, or None."""
    unit = multiscale["axes"][-1].get("unit") if multiscale.get("axes") else None
    factor = {"angstrom": 1.0, "nanometer": 10.0, "micrometer": 1e4}.get(unit)
    if factor is None:
        return None
    for source in (level, multiscale):
        for transform in source.get("coordinateTransformations", []):
            if transform.get("type") == "scale":
                factor *= transform["scale"][-1]
    return float(factor)


class Project:
    """The classes and tomograms of a project folder.

    Open an existing folder with ``Project(path)`` or make one with
    `Project.create`.
    """

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self._datasets = {}
        self._counts = {}
        self.reload()

    @classmethod
    def create(cls, path):
        """Make an empty project folder; fails if the folder holds a project."""
        path = Path(path).expanduser()
        if (path / "project.json").exists():
            raise FileExistsError(f"{path} already holds a project")
        (path / "tomograms").mkdir(parents=True, exist_ok=True)
        background = ProjectClass(BACKGROUND, "background", "background")
        _write_json(
            path / "project.json", {"version": 1, "classes": [asdict(background)]}
        )
        return cls(path)

    def reload(self):
        """Read the classes again, as another program may have changed them."""
        try:
            data = json.loads((self.path / "project.json").read_text())
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{self.path} is not a CellCanvas project (it has no project.json)"
            ) from None
        if data.get("version") != 1:
            raise ValueError(f"Unsupported project version {data.get('version')!r}")
        self.classes = tuple(ProjectClass(**c) for c in data["classes"])

    # ------------------------------------------------------------- classes
    def add_class(self, name, kind, diameter=None):
        """Add a class and return it."""
        self.reload()
        label = max(c.label for c in self.classes) + 1
        used = {c.color for c in self.classes}
        free = [c for c in COLORS[1:] if c not in used]
        color = free[0] if free else COLORS[1 + (label - 2) % (len(COLORS) - 1)]
        added = self._checked(ProjectClass(label, name, kind, diameter, color))
        self._save_classes((*self.classes, added))
        return added

    def get_class(self, key):
        """The class with a label (int) or a name."""
        for c in self.classes:
            if key == c.label or (
                isinstance(key, str) and key.lower() == c.name.lower()
            ):
                return c
        raise KeyError(
            f"No class {key!r}; the project has {[c.name for c in self.classes]}"
        )

    def edit_class(self, key, **changes):
        """Change the name, kind, diameter, color or min_score of a class.

        A new kind or diameter counts from the next training and prediction.
        Returns the changed class.
        """
        self.reload()
        old = self.get_class(key)
        if "label" in changes:
            raise ValueError("The label of a class cannot change")
        if old.label == BACKGROUND and set(changes) - {"color"}:
            raise ValueError("Only the color of the background can change")
        new = replace(old, **changes)
        if old.label != BACKGROUND:
            new = self._checked(new)
        elif not re.fullmatch("#[0-9a-fA-F]{6}", new.color):
            raise ValueError(f"{new.color!r} is not a #rrggbb color")
        self._save_classes(new if c.label == old.label else c for c in self.classes)
        return new

    def remove_class(self, key):
        """Delete a class with its paint and particles in every tomogram."""
        self.reload()
        old = self.get_class(key)
        if old.label == BACKGROUND:
            raise ValueError("The background cannot be removed")
        # the arrays first: a crash leaves a class without paint, not paint
        # without a class, and a later class can have the label again
        for name in self.tomograms:
            folder = self.folder(name)
            for file, value in (("painting", 0), ("prediction", BACKGROUND)):
                path = folder / f"{file}.zarr"
                array = zarr.open_array(str(path), mode="r+")
                for _, index in list(self._stored_chunks(path)):
                    values = array.blocks[index]
                    if (values == old.label).any():
                        array.blocks[index] = np.where(
                            values == old.label, value, values
                        )
            if self.predicted(name):
                self.write_picks(
                    name, [p for p in self.picks(name) if p["label"] != old.label]
                )
        self._save_classes(c for c in self.classes if c.label != old.label)
        return old

    def _checked(self, new):
        name = new.name.strip()
        if not name:
            raise ValueError("A class needs a name")
        if name.lower() in (
            c.name.lower() for c in self.classes if c.label != new.label
        ):
            raise ValueError(f"The project already has a class {name!r}")
        if new.kind not in ROUTES:
            raise ValueError(f"Unknown kind {new.kind!r}; choose from {sorted(ROUTES)}")
        if not re.fullmatch("#[0-9a-fA-F]{6}", new.color):
            raise ValueError(f"{new.color!r} is not a #rrggbb color")
        if new.min_score is not None and not 0 <= new.min_score <= 1:
            raise ValueError("The lowest score must be between 0 and 1")
        diameter = new.diameter
        if diameter is not None:
            if new.kind != "particle":
                raise ValueError("Only particles have a diameter")
            if not diameter > 0:
                raise ValueError("The diameter must be positive (angstrom)")
            diameter = float(diameter)
        return replace(new, name=name, diameter=diameter)

    def _save_classes(self, classes):
        classes = tuple(classes)
        _write_json(
            self.path / "project.json",
            {"version": 1, "classes": [asdict(c) for c in classes]},
        )
        self.classes = classes

    # ----------------------------------------------------------- tomograms
    @property
    def tomograms(self):
        """Names of the tomograms, sorted."""
        return sorted(
            p.parent.name for p in self.path.glob("tomograms/*/tomogram.json")
        )

    def folder(self, name):
        """The folder of a tomogram."""
        folder = self.path / "tomograms" / name
        if name not in self.tomograms:
            raise KeyError(f"No tomogram {name!r}; the project has {self.tomograms}")
        return folder

    def info(self, name):
        """The contents of ``tomogram.json``: voxel_size, shape and source."""
        return json.loads((self.folder(name) / "tomogram.json").read_text())

    def add_tomogram(
        self, source, name=None, voxel_size=None, invert=False, progress=None
    ):
        """Copy a tomogram into the project and return its name.

        Parameters
        ----------
        source : path-like
            See `read_tomogram`.
        name : str, optional
            Defaults to the file name.
        voxel_size : float, optional
            In angstrom; read from the file when omitted.
        invert : bool
            Set when density is bright in the file: the features expect dark
            density.
        progress : callable, optional
            Called as ``progress(fraction)``; an exception it raises stops
            the import and leaves no tomogram.
        """
        source = Path(source).expanduser()
        name = source.stem if name is None else name
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", name):
            raise ValueError(
                f"Tomogram name {name!r} may hold only letters, digits and _ . + -"
            )
        folder = self.path / "tomograms" / name
        if (folder / "tomogram.json").exists():
            raise FileExistsError(f"The project already has a tomogram {name!r}")
        values, found = read_tomogram(source)
        voxel_size = voxel_size or found
        if not voxel_size or not voxel_size > 0:
            raise ValueError(f"{source} has no voxel size; give it in angstrom")
        dtype = np.dtype(values.dtype).newbyteorder("=")
        if dtype.kind not in "iuf":
            raise ValueError(f"Tomograms of type {dtype} are not supported")
        if invert or dtype.itemsize > 4:
            dtype = np.dtype("f4")
        folder.mkdir(parents=True, exist_ok=True)
        group = zarr.open_group(str(folder / "image.zarr"), mode="w", zarr_format=3)
        array = group.create_array(
            "0",
            shape=(1, *values.shape),
            chunks=(1, *map(min, _CHUNKS, values.shape)),
            dtype=dtype,
            dimension_names=("c", "z", "y", "x"),
        )
        for start in range(0, values.shape[0], _CHUNKS[0]):
            part = np.asarray(values[start : start + _CHUNKS[0]]).astype(dtype)
            array[0, start : start + _CHUNKS[0]] = -part if invert else part
            if progress is not None:
                progress(min(1.0, (start + _CHUNKS[0]) / values.shape[0]))
        space = [{"name": a, "type": "space", "unit": "angstrom"} for a in "zyx"]
        scale = [1.0, *[float(voxel_size)] * 3]
        group.attrs["ome"] = {
            "version": "0.5",
            "multiscales": [
                {
                    "axes": [{"name": "c", "type": "channel"}, *space],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": scale}
                            ],
                        }
                    ],
                }
            ],
        }
        for label in ("painting", "prediction"):
            zarr.create_array(
                str(folder / f"{label}.zarr"),
                shape=values.shape,
                chunks=tuple(map(min, _CHUNKS, values.shape)),
                dtype="i4",
                dimension_names=("z", "y", "x"),
                overwrite=True,  # leftovers of an interrupted import
            )
        # written last: a folder without it is not a tomogram of the project
        _write_json(
            folder / "tomogram.json",
            {
                "voxel_size": float(voxel_size),
                "shape": [int(n) for n in values.shape],
                "source": source.name,
                "inverted": bool(invert),
            },
        )
        return name

    def remove_tomogram(self, name):
        """Take a tomogram out of the project; returns where it was moved.

        Its files, paint included, are kept in the ``removed`` folder.
        """
        folder = self.folder(name)
        target = self.path / "removed" / name
        if target.exists():
            target = target.with_name(f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
        target.parent.mkdir(exist_ok=True)
        shutil.move(folder, target)
        self._datasets.pop(name, None)
        return target

    # --------------------------------------------------------------- paint
    @staticmethod
    def _stored_chunks(path):
        """(file, index) of the chunks of a label array that are on disk."""
        for file in (path / "c").glob("*/*/*"):
            if file.name.isdigit():  # not one being written
                yield file, tuple(int(i) for i in file.relative_to(path / "c").parts)

    def painted(self, name):
        """Painted voxels per label of a tomogram; unpainted labels are left out.

        Only chunks written since the last call are read.
        """
        path = self.folder(name) / "painting.zarr"
        array = zarr.open_array(str(path), mode="r")
        old, new, total = self._counts.get(name, {}), {}, {}
        for file, index in self._stored_chunks(path):
            stat = file.stat()
            state = (stat.st_mtime_ns, stat.st_size)
            entry = old.get(file)
            if entry is None or entry[0] != state:
                values = array.blocks[index]
                labels, counts = np.unique(values[values > 0], return_counts=True)
                entry = (
                    state,
                    dict(zip(labels.tolist(), counts.tolist(), strict=True)),
                )
            new[file] = entry
            for label, count in entry[1].items():
                total[label] = total.get(label, 0) + count
        self._counts[name] = new
        return total

    def paint_balls(self, name, label, points, diameter=None):
        """Paint a ball at each (z, y, x) voxel position; keeps existing paint.

        ``diameter`` in angstrom defaults to that of the class. Returns the
        number of balls inside the tomogram.
        """
        c = self.get_class(label)
        diameter = diameter or c.diameter
        if not diameter:
            raise ValueError(f"Set a diameter for {c.name} first")
        radius = max(diameter / 2 / self.info(name)["voxel_size"], 0.5)
        array = zarr.open_array(str(self.folder(name) / "painting.zarr"), mode="r+")
        painted = 0
        for point in np.asarray(points, float).reshape(-1, 3):
            if (point < -0.5).any() or (point > np.array(array.shape) - 0.5).any():
                continue
            low = np.maximum(np.floor(point - radius), 0).astype(int)
            high = np.minimum(np.ceil(point + radius) + 1, array.shape).astype(int)
            region = tuple(map(slice, low.tolist(), high.tolist()))
            grid = np.ogrid[region]
            ball = (
                sum((g - p) ** 2 for g, p in zip(grid, point, strict=True)) <= radius**2
            )
            values = array[region]
            array[region] = np.where(ball & (values == 0), c.label, values)
            painted += 1
        return painted

    def outdated(self, name):
        """Whether paint of the project is newer than a tomogram's prediction."""
        if not self.predicted(name):
            return False
        since = (self.folder(name) / "picks.csv").stat().st_mtime_ns
        return any(
            file.stat().st_mtime_ns > since
            for file in self.path.glob("tomograms/*/painting.zarr/c/*/*/*")
        )

    # ------------------------------------------------------------ features
    def missing_features(self, name):
        """The feature kinds not computed yet for a tomogram."""
        return missing_kinds(self.folder(name) / "features.zarr")

    def compute_features(self, name, **options):
        """Compute the missing features of a tomogram.

        Options (``models``, ``device``, ``progress``) are those of
        `cellcanvas_core.features.extract_features`. Returns the seconds
        spent per kind.
        """
        missing = self.missing_features(name)
        if not missing:
            return {}
        folder = self.folder(name)
        image = zarr.open_group(str(folder / "image.zarr"), mode="r")["0"]
        self._datasets.pop(name, None)
        return extract_features(
            image[0],
            self.info(name)["voxel_size"],
            folder / "features.zarr",
            kinds=missing,
            **options,
        )

    def dataset(self, name):
        """The `DataSet` of a tomogram, the same object on every call."""
        if name not in self._datasets:
            folder = self.folder(name)
            missing = self.missing_features(name)
            if missing:
                raise ValueError(
                    f"Compute the features of {name} first "
                    f"(missing: {', '.join(missing)})"
                )
            self._datasets[name] = DataSet.from_paths(
                str(folder / "image.zarr"),
                [str(folder / "features.zarr" / kind) for kind in KINDS],
                str(folder / "painting.zarr"),
                str(folder / "prediction.zarr"),
            )
        return self._datasets[name]

    def preview(self, name):
        """The arrays of a tomogram for display and painting, features or not.

        Has the ``image``, ``labels``, ``segmentation`` and
        ``spatial_transform`` of its `DataSet`, on the same storage.
        """
        folder = self.folder(name)
        image, metadata = open_image(str(folder / "image.zarr"))
        return SimpleNamespace(
            image=image,
            labels=zarr.open_array(str(folder / "painting.zarr"), mode="r+"),
            segmentation=zarr.open_array(str(folder / "prediction.zarr"), mode="r+"),
            spatial_transform=spatial_transform(metadata, 0),
        )

    # ------------------------------------------------- training, prediction
    def model(self):
        """An unfitted classifier for the current classes: MLP + kNN heads.

        Particle classes are predicted from the particle features, region
        classes from the region features and the filters.
        """
        start, columns = 0, {}
        dataset = self.dataset(self._ready()[0])
        for kind, values in zip(KINDS, dataset.features.values(), strict=True):
            columns[kind] = (start, start + values.shape[0])
            start += values.shape[0]
        routes = {}
        for kind, arrays in ROUTES.items():
            labels = [c.label for c in self.classes if c.kind == kind]
            if labels:
                routes[kind] = Route(labels, [columns[a] for a in arrays])
        if not routes:
            raise ValueError("Add at least one class besides the background")
        return RoutedClassifier(routes, background_label=BACKGROUND)

    def _ready(self):
        """Names of the tomograms with features."""
        ready = [n for n in self.tomograms if not self.missing_features(n)]
        if not ready:
            raise ValueError("Compute the features of a tomogram first")
        return ready

    def manager(self):
        """A `ProjectManager` that trains on every tomogram of the project."""
        return ProjectManager(self)

    # -------------------------------------------------------------- results
    def predicted(self, name):
        """Whether a tomogram has a finished prediction."""
        return (self.folder(name) / "picks.csv").exists()

    def picks(self, name, min_score=0.0):
        """Predicted particles, best first within each class.

        Dicts of class, label, z, y, x (voxels) and score (0 to 1). The file
        holds candidates down to a low score; ``min_score`` drops the weak
        ones, with None at the lowest score set for each class.
        """
        path = self.folder(name) / "picks.csv"
        if not path.exists():
            return []
        classes = {c.label: c for c in self.classes}
        picks = []
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                c, score = classes.get(int(row["label"])), float(row["score"])
                if c is None or score < (c.cutoff if min_score is None else min_score):
                    continue
                place = {k: float(row[k]) for k in ("z", "y", "x")}
                # the name of now: the class may have been renamed since
                picks.append(
                    {"class": c.name, "label": c.label, **place, "score": score}
                )
        return picks

    def write_picks(self, name, picks):
        """Replace the particles of a tomogram, in the form `picks` returns."""
        path = self.folder(name) / "picks.csv"
        # an edit does not make the prediction newer (see `outdated`)
        times = path.stat() if path.exists() else None
        temporary = path.with_name(f".{path.name}.{os.getpid()}")
        with temporary.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["class", "label", "z", "y", "x", "score"])
            for p in picks:
                place = (f"{p[k]:.2f}" for k in ("z", "y", "x"))
                writer.writerow([p["class"], p["label"], *place, f"{p['score']:.4f}"])
        if times is not None:
            os.utime(temporary, ns=(times.st_atime_ns, times.st_mtime_ns))
        os.replace(temporary, path)

    def export(self, name, folder, min_score=None, masks=False):
        """Write the prediction and the picks for other programs.

        ``NAME_segmentation.mrc`` holds the class labels at the tomogram's
        voxel size, ``NAME_picks.csv`` every candidate particle, and
        ``NAME_CLASS.star`` those of one class scoring at least ``min_score``
        (default: the lowest score set for the class), for RELION (coordinates
        in voxels, from one). With ``masks``, ``NAME_CLASS_mask.mrc`` is one
        where the class was predicted and zero elsewhere. Returns the written
        paths.
        """
        source, info = self.folder(name), self.info(name)
        if not self.predicted(name):
            raise ValueError(f"Predict {name} before exporting it")
        try:
            import mrcfile
        except ImportError as error:
            raise ImportError(
                "Exporting needs mrcfile: pip install cellcanvas-core[features]"
            ) from error
        folder = Path(folder).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        prediction = zarr.open_array(str(source / "prediction.zarr"), mode="r")
        written = []

        def write_volume(file_name, mode, convert):
            written.append(folder / file_name)
            shape = tuple(prediction.shape)
            with mrcfile.new_mmap(written[-1], shape, mode, overwrite=True) as file:
                for start in range(0, shape[0], _CHUNKS[0]):
                    part = slice(start, start + _CHUNKS[0])
                    file.data[part] = convert(prediction[part])
                file.voxel_size = info["voxel_size"]
                file.update_header_stats()

        def safe(c):
            return re.sub(r"[^A-Za-z0-9_.+-]+", "_", c.name)

        # mode 6 (uint16) is not read everywhere: use int8 whenever it is enough
        wide = max(c.label for c in self.classes) > 127
        write_volume(f"{name}_segmentation.mrc", 1 if wide else 0, lambda v: v)
        for c in self.classes if masks else ():
            if c.label != BACKGROUND:
                write_volume(
                    f"{name}_{safe(c)}_mask.mrc", 0, lambda v, k=c.label: v == k
                )
        written.append(folder / f"{name}_picks.csv")
        written[-1].write_bytes((source / "picks.csv").read_bytes())
        picks = self.picks(name, min_score)
        columns = (
            "TomoName", "CoordinateX", "CoordinateY", "CoordinateZ",
            "AutopickFigureOfMerit",
        )  # fmt: skip
        header = ["", "data_particles", "", "loop_"]
        header += [f"_rln{column} #{i}" for i, column in enumerate(columns, 1)]
        for c in self.classes:
            if c.diameter is None:
                continue
            rows = [
                f"{name} {p['x'] + 1:.2f} {p['y'] + 1:.2f} {p['z'] + 1:.2f} "
                f"{p['score']:.4f}"
                for p in picks
                if p["label"] == c.label
            ]
            written.append(folder / f"{name}_{safe(c)}.star")
            written[-1].write_text("\n".join([*header, *rows]) + "\n")
        return written


class ProjectManager:
    """Trains one model on the paint of a project and predicts its tomograms.

    Has the methods of `SemanticSegmentationManager` that the service and the
    napari plugin call. Classes and tomograms added after its creation are
    used from the next `fit`.
    """

    def __init__(self, project):
        self.project = project
        self.data = DataManager()
        self.trained = False
        self._segmentation = None
        self._fitted_at = None  # ns

    def fit(self):
        """Train on every painted cell of every tomogram with features."""
        self.trained = False
        self._fitted_at = time.time_ns()
        self.project.reload()
        self.data.datasets = [self.project.dataset(n) for n in self.project._ready()]
        features, labels = self.data.get_training_data()
        labels = labels.compute()
        painted = {int(v) + 1 for v in np.unique(labels)}
        unknown = painted - {c.label for c in self.project.classes}
        if unknown:
            raise ValueError(
                f"Painted labels {sorted(unknown)} are not project classes"
            )
        if BACKGROUND not in painted:
            raise ValueError(
                "Paint some background too: the model needs examples of it"
            )
        if painted == {BACKGROUND}:
            raise ValueError("Only background is painted; paint at least one class")
        model = self.project.model()
        model.fit(features.compute(), labels)
        self._segmentation = SemanticSegmentationManager(self.data, model)
        self.trained = True

    def predict_to_segmentation(
        self, dataset, batch_size=65536, progress=None, first=None
    ):
        """Predict one tomogram: its segmentation, and picks of its particles.

        ``progress`` and ``first`` are those of `SemanticSegmentationManager`.
        A stopped prediction leaves the tomogram without picks.
        """
        if not self.trained:
            raise ValueError("Train the model first")
        for name in self.project.tomograms:
            if self.project._datasets.get(name) is dataset:
                break
        else:
            raise ValueError("This dataset is not a tomogram of the project")
        labels = [int(c) + 1 for c in self._segmentation.model.classes_]
        probabilities = np.zeros((len(labels), *dataset.feature_shape), np.float32)
        path = self.project.folder(name) / "picks.csv"
        path.unlink(missing_ok=True)  # picks of an earlier prediction
        self._segmentation.predict_to_segmentation(
            dataset, batch_size=batch_size, probabilities=probabilities,
            progress=progress, first=first,
        )  # fmt: skip
        self._write_picks(name, labels, probabilities)
        # dated when the paint was read: later paint makes it outdated
        os.utime(path, ns=(self._fitted_at, self._fitted_at))

    def _write_picks(self, name, labels, probabilities):
        info, picks = self.project.info(name), []
        for c in self.project.classes:
            if c.diameter is None or c.label not in labels:
                continue
            points, scores = pick_cells(
                probabilities[labels.index(c.label)],
                c.diameter / 2 / info["voxel_size"],
            )
            points = np.clip(points, 0, np.array(info["shape"]) - 1)
            for (z, y, x), score in zip(points.tolist(), scores.tolist(), strict=True):
                picks.append(
                    {
                        "class": c.name,
                        "label": c.label,
                        "z": z,
                        "y": y,
                        "x": x,
                        "score": score,
                    }
                )
        self.project.write_picks(name, picks)


def pick_cells(probability, radius, stride=STRIDE, threshold=PICK_THRESHOLD):
    """Ranked picks from a probability volume on the feature grid.

    Parameters
    ----------
    probability : np.ndarray
        (z, y, x) probability of one class, one value per cell.
    radius : float
        Particle radius in voxels.
    stride : int
        Voxels per cell.
    threshold : float
        As `cellcanvas_core.semantic.picking.pick`.

    Returns
    -------
    points : np.ndarray
        (n, 3) z, y, x in voxels, best first.
    scores : np.ndarray
        (n,) smoothed probability at each pick.
    """
    points, scores = pick(probability, radius / stride, threshold=threshold)
    points = points * stride + (stride - 1) / 2
    # cells that share a flat peak are refined to the same place: keep the best
    keep = np.ones(len(points), bool)
    if len(points):
        for i, near in enumerate(cKDTree(points).query_ball_point(points, radius / 2)):
            if keep[i]:
                keep[[j for j in near if j > i]] = False
    return points[keep], scores[keep]
