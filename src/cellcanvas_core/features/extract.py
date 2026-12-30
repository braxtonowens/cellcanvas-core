"""Write the features of one tomogram for training and prediction."""

from __future__ import annotations

import time
import warnings

import numpy as np
import zarr

STRIDE = 4  # voxels per feature cell along every axis
KINDS = ("particle", "region", "filters")
_MODELS = ("particle", "region")  # the kinds that need a model file


def _write(group, name, values, source):
    d, z, y, x = values.shape
    if name in group:
        del group[name]
    array = group.create_array(
        name,
        shape=values.shape,
        dtype=values.dtype,
        # thin in z: a painted slice needs one layer of cells
        chunks=(d, min(z, 2), min(y, 256), min(x, 256)),
        compressors=zarr.codecs.BloscCodec(cname="zstd", clevel=3),
        dimension_names=("d", "z", "y", "x"),
    )
    array[:] = values
    # last: features without this record are incomplete (`missing_kinds`)
    array.attrs["cellcanvas"] = {"feature_stride": [STRIDE] * 3, "source": source}


def _standardize(values):
    """Zero mean and unit variance per channel, in place.

    Makes tomograms comparable, which training on one and predicting another
    relies on, and the feature arrays of a route alike in scale.
    """
    for i, channel in enumerate(values):
        v = channel.astype(np.float32)
        values[i] = (v - v.mean()) / (v.std() + 1e-6)


def missing_kinds(path, kinds=KINDS):
    """The kinds not (completely) written yet to a feature group."""
    try:
        group = zarr.open_group(str(path), mode="r")
    except FileNotFoundError:
        return list(kinds)
    return [k for k in kinds if k not in group or "cellcanvas" not in group[k].attrs]


def readiness(models=None):
    """What features would be computed with here: (gpu, problem).

    ``gpu`` is the name of the GPU, or None when the CPU would be used.
    ``problem`` says why features cannot be computed, or why the GPU is not
    used although there is one; None when all is well.
    """
    try:
        import torch

        from cellcanvas_core.features import students
        from cellcanvas_core.semantic.fewshot import gpu_works
    except ImportError:
        return None, "PyTorch is missing: pip install cellcanvas-core[features]"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gpu = torch.cuda.get_device_name() if gpu_works() else None
    for kind in _MODELS:
        path, found = students.find_model(kind, models)
        if not found and not students.downloadable(path):
            return gpu, f"No {kind} model at {path}"
    caught = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    return gpu, str(caught[-1].message) if caught and gpu is None else None


def extract_features(
    volume, voxel_size, path, kinds=KINDS, models=None, device=None, progress=None
):
    """Compute feature arrays of a tomogram and write them as Zarr.

    - ``particle``: 256 features of the particle network,
    - ``region``: 256 features of the region network,
    - ``filters``: 30 multiscale filter maps.

    Each is a (d, z, y, x) float16 array in the group ``path``, one cell per
    4 x 4 x 4 voxels, standardized per channel over the tomogram, and records
    its ``feature_stride``.

    Parameters
    ----------
    volume : array-like
        (z, y, x) tomogram, raw values, density dark.
    voxel_size : float
        In angstrom.
    path : path-like
        The Zarr group to write to; other arrays in it are kept.
    kinds : sequence of str
        Which of `KINDS` to compute.
    models : path-like, optional
        Folder of ``particle.pt`` and ``region.pt``; see
        `cellcanvas_core.features.students.model_path`.
    device : str, optional
        PyTorch device; the GPU when there is one. The networks are far too
        slow on a CPU for a full tomogram.
    progress : callable, optional
        Called as ``progress(kind, fraction)``; an exception it raises stops
        the computation. Kinds already finished are kept.

    Returns
    -------
    seconds : dict
        Time spent on each kind.
    """
    try:
        import torch

        from cellcanvas_core.features import filters, students
        from cellcanvas_core.semantic.fewshot import gpu_works
    except ImportError as error:
        raise ImportError(
            "Computing features needs PyTorch: pip install cellcanvas-core[features]"
        ) from error
    unknown = set(kinds) - set(KINDS)
    if unknown:
        raise ValueError(
            f"Unknown feature kinds {sorted(unknown)}; choose from {KINDS}"
        )
    if not voxel_size > 0:
        raise ValueError("voxel_size must be positive (angstrom)")
    volume = np.asarray(volume)
    if volume.ndim != 3 or 0 in volume.shape:
        raise ValueError("Expected a nonempty (z, y, x) tomogram")
    if volume.dtype.kind == "f" and not np.isfinite(volume).all():
        raise ValueError("The tomogram contains NaN or infinite values")
    device = device or ("cuda" if gpu_works() else "cpu")
    # find every model file before the first long computation
    files = {k: students.model_path(k, models) for k in kinds if k in _MODELS}
    group = zarr.open_group(str(path), mode="a", zarr_format=3)
    seconds, normalized = {}, None
    for kind in kinds:
        start = time.perf_counter()
        report = (lambda f, kind=kind: progress(kind, f)) if progress else None
        if report:
            report(0.0)
        if kind in files:
            if normalized is None:
                normalized = students.normalize(volume)
            module, config = students.load_student(files[kind], device)
            values = students.student_features(
                module, config, normalized, voxel_size, STRIDE, device, report
            )
            _standardize(values)
            source = config.get("name", files[kind].name)
            del module
        else:
            values = filters.filter_features(volume, voxel_size, STRIDE, device)
            source = "multiscale filters, sigma 0.5 to 16 at 10 angstrom"
        if not np.isfinite(values).all():
            raise ValueError(f"The {kind} features contain NaN or infinite values")
        _write(group, kind, values, source)
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        seconds[kind] = round(time.perf_counter() - start, 1)
        if report:
            report(1.0)
    return seconds
