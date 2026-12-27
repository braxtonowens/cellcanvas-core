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

One model is trained on the paint of every tomogram and can predict them all.
The folder holds no absolute paths, so it can be moved or copied.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import asdict, dataclass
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
    """

    label: int
    name: str
    kind: str
    diameter: float | None = None
    color: str = COLORS[0]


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
        """Add a class and return it; labels are never reused."""
        self.reload()
        name = name.strip()
        if not name:
            raise ValueError("A class needs a name")
        if name.lower() in (c.name.lower() for c in self.classes):
            raise ValueError(f"The project already has a class {name!r}")
        if kind not in ROUTES:
            raise ValueError(f"Unknown kind {kind!r}; choose from {sorted(ROUTES)}")
        if diameter is not None:
            if kind != "particle":
                raise ValueError("Only particles have a diameter")
            if not diameter > 0:
                raise ValueError("The diameter must be positive (angstrom)")
            diameter = float(diameter)
        label = max(c.label for c in self.classes) + 1
        color = COLORS[1 + (label - 2) % (len(COLORS) - 1)]
        added = ProjectClass(label, name, kind, diameter, color)
        classes = (*self.classes, added)
        _write_json(
            self.path / "project.json",
            {"version": 1, "classes": [asdict(c) for c in classes]},
        )
        self.classes = classes
        return added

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

    def add_tomogram(self, source, name=None, voxel_size=None, invert=False):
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
                    f"Compute the features of {name} first (missing: {', '.join(missing)})"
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
        holds candidates down to a low score; ``min_score`` drops the weak ones.
        """
        path = self.folder(name) / "picks.csv"
        if not path.exists():
            return []
        with path.open(newline="") as file:
            return [
                {
                    "class": row["class"],
                    "label": int(row["label"]),
                    **{k: float(row[k]) for k in ("z", "y", "x", "score")},
                }
                for row in csv.DictReader(file)
                if float(row["score"]) >= min_score
            ]

    def export(self, name, folder, min_score=MIN_SCORE):
        """Write the prediction and the picks for other programs.

        ``NAME_segmentation.mrc`` holds the class labels at the tomogram's
        voxel size, ``NAME_picks.csv`` every candidate particle, and
        ``NAME_CLASS.star`` those of one class scoring at least ``min_score``,
        for RELION (coordinates in voxels, from one). Returns the written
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
        written = [folder / f"{name}_segmentation.mrc"]
        wide = max(c.label for c in self.classes) > 127
        # mode 6 (uint16) is not read everywhere: use int8 whenever it is enough
        with mrcfile.new_mmap(
            written[0], tuple(prediction.shape), 1 if wide else 0, overwrite=True
        ) as file:
            for start in range(0, prediction.shape[0], _CHUNKS[0]):
                file.data[start : start + _CHUNKS[0]] = prediction[
                    start : start + _CHUNKS[0]
                ]
            file.voxel_size = info["voxel_size"]
            file.update_header_stats()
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
            safe = re.sub(r"[^A-Za-z0-9_.+-]+", "_", c.name)
            written.append(folder / f"{name}_{safe}.star")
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

    def fit(self):
        """Train on every painted cell of every tomogram with features."""
        self.trained = False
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

    def predict_to_segmentation(self, dataset, batch_size=65536):
        """Predict one tomogram: its segmentation, and picks of its particles."""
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
            dataset, batch_size=batch_size, probabilities=probabilities
        )
        self._write_picks(path, name, labels, probabilities)

    def _write_picks(self, path, name, labels, probabilities):
        voxel_size = self.project.info(name)["voxel_size"]
        shape = np.array(self.project.info(name)["shape"])
        temporary = path.with_name(f".{path.name}.{os.getpid()}")
        with temporary.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["class", "label", "z", "y", "x", "score"])
            for c in self.project.classes:
                if c.diameter is None or c.label not in labels:
                    continue
                points, scores = pick_cells(
                    probabilities[labels.index(c.label)], c.diameter / 2 / voxel_size
                )
                points = np.clip(points, 0, shape - 1)
                for (z, y, x), score in zip(points, scores, strict=True):
                    writer.writerow(
                        [
                            c.name,
                            c.label,
                            f"{z:.2f}",
                            f"{y:.2f}",
                            f"{x:.2f}",
                            f"{score:.4f}",
                        ]
                    )
        os.replace(temporary, path)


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
