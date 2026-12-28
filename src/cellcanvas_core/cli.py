"""The ``cellcanvas`` command: make projects, compute features, predict, export."""

from __future__ import annotations

import argparse
import sys
import time

from cellcanvas_core.project import Project, read_coordinates


def _class(value):
    """``NAME:KIND[:DIAMETER]`` as the arguments of `Project.add_class`."""
    name, *rest = value.split(":")
    if len(rest) not in (1, 2) or rest[0] not in ("particle", "region"):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not NAME:particle[:DIAMETER] or NAME:region"
        )
    try:
        diameter = float(rest[1]) if len(rest) == 2 else None
    except ValueError:
        raise argparse.ArgumentTypeError(f"{rest[1]!r} is not a diameter") from None
    return name, rest[0], diameter


def _parser():
    parser = argparse.ArgumentParser(prog="cellcanvas", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, function, text):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(function=function)
        sub.add_argument("project", help="project folder")
        return sub

    create = command("create", _create, "Make a project.")
    add_class = command("add-class", _add_class, "Add classes to a project.")
    for sub, required in ((create, False), (add_class, True)):
        sub.add_argument(
            "--class", dest="classes", type=_class, action="append", default=[],
            required=required, metavar="NAME:KIND[:DIAMETER]",
            help="KIND is particle or region; particles with a diameter in "
            "angstrom are picked. Repeat for more classes",
        )  # fmt: skip
    add = command("add", _add, "Add tomograms and compute their features.")
    add.add_argument("tomograms", nargs="+", help=".mrc, .rec, .npy or Zarr")
    add.add_argument(
        "--voxel-size", type=float, help="angstrom; default: from the file"
    )
    add.add_argument("--name", help="name in the project (one tomogram only)")
    add.add_argument("--invert", action="store_true", help="density is bright")
    add.add_argument(
        "--no-features", action="store_true", help="only copy the tomograms"
    )
    remove = command("remove", _remove, "Take a tomogram out of the project.")
    remove.add_argument("tomogram")
    paint = command("paint", _paint, "Paint particles from a STAR or CSV file.")
    paint.add_argument("coordinates", help="RELION .star, or .csv with z, y, x")
    paint.add_argument("--tomogram", required=True)
    paint.add_argument("--class", dest="label", required=True, metavar="NAME")
    features = command("features", _features, "Compute missing features.")
    for sub in (add, features):
        sub.add_argument("--models", help="folder of the feature models")
        sub.add_argument("--device", help="PyTorch device, such as cuda:1")
    predict = command("predict", _predict, "Train on all paint and predict.")
    export = command("export", _export, "Write MRC, CSV and STAR files.")
    export.add_argument("--out", required=True, help="output folder")
    for sub in (predict, export):
        sub.add_argument(
            "--min-score", type=float,
            help="lowest particle score to count (default: that of each class)",
        )  # fmt: skip
    export.add_argument("--masks", action="store_true", help="also a mask per class")
    for sub in (features, predict, export):
        sub.add_argument("--tomogram", action="append", help="default: all")
    command("info", _info, "Show the classes and tomograms.")
    return parser


def _create(args):
    project = Project.create(args.project)
    _classes(project, args.classes)
    print(f"Created {project.path}")


def _add_class(args):
    _classes(Project(args.project), args.classes)


def _classes(project, classes):
    for name, kind, diameter in classes:
        added = project.add_class(name, kind, diameter)
        print(f"  class {added.label}: {added.name} ({added.kind})")


def _add(args):
    if args.name and len(args.tomograms) > 1:
        raise ValueError("--name needs a single tomogram")
    project = Project(args.project)
    names = []
    for path in args.tomograms:
        names.append(
            project.add_tomogram(
                path, name=args.name, voxel_size=args.voxel_size, invert=args.invert
            )
        )
        print(f"Added {names[-1]}", flush=True)
    if not args.no_features:
        _compute(project, names, args)


def _remove(args):
    print(f"Moved to {Project(args.project).remove_tomogram(args.tomogram)}")


def _paint(args):
    project = Project(args.project)
    points = read_coordinates(args.coordinates, args.tomogram)
    count = project.paint_balls(args.tomogram, args.label, points)
    print(f"Painted {count} of {len(points)} particles")


def _features(args):
    project = Project(args.project)
    _compute(project, args.tomogram or project.tomograms, args)


def _compute(project, names, args):
    for name in names:
        missing = project.missing_features(name)
        if not missing:
            print(f"{name}: features are complete")
            continue
        print(f"{name}: computing {', '.join(missing)}", flush=True)
        seconds = project.compute_features(name, models=args.models, device=args.device)
        spent = ", ".join(f"{k} {s:.0f} s" for k, s in seconds.items())
        print(f"{name}: {spent}", flush=True)


def _predict(args):
    project = Project(args.project)
    names = args.tomogram or project._ready()
    datasets = [project.dataset(n) for n in names]
    manager = project.manager()
    start = time.perf_counter()
    manager.fit()
    print(f"Trained in {time.perf_counter() - start:.0f} s", flush=True)
    for name, dataset in zip(names, datasets, strict=True):
        start = time.perf_counter()
        manager.predict_to_segmentation(dataset)
        print(
            f"{name}: predicted in {time.perf_counter() - start:.0f} s, "
            f"{len(project.picks(name, args.min_score))} particles",
            flush=True,
        )


def _export(args):
    project = Project(args.project)
    names = args.tomogram or [n for n in project.tomograms if project.predicted(n)]
    if not names:
        raise ValueError("Nothing is predicted yet; run: cellcanvas predict PROJECT")
    for name in names:
        for path in project.export(name, args.out, args.min_score, args.masks):
            print(path)


def _info(args):
    project = Project(args.project)
    print(project.path)
    for c in project.classes:
        size = f", {c.diameter:g} A" if c.diameter else ""
        print(f"  class {c.label}: {c.name} ({c.kind}{size})")
    for name in project.tomograms:
        info, missing = project.info(name), project.missing_features(name)
        state = f"missing features: {', '.join(missing)}" if missing else "ready"
        if project.painted(name):
            state += ", painted"
        if project.predicted(name):
            state += ", predicted"
        shape = " x ".join(map(str, info["shape"]))
        print(f"  tomogram {name}: {shape}, {info['voxel_size']:g} A, {state}")


def main(argv=None):
    """Run the command line; returns the exit status."""
    args = _parser().parse_args(argv)
    try:
        args.function(args)
    except (ValueError, KeyError, OSError, ImportError) as error:
        message = error.args[0] if isinstance(error, KeyError) else error
        print(f"cellcanvas: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
