"""Embed a tomogram with a distilled network ("student") stored as TorchScript.

A model file maps one (1, 1, z, y, x) tile of the tomogram at the model's
voxel size to (1, c, z, y / 4, x / 4) features. Its extra file ``config.json``
holds ``tile`` (z, y, x), ``overlap`` (z, y, x), ``voxel_size`` (angstrom) and
``channels``, so nothing else is needed to run it.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL_REPO = "braxtonowens/cellcanvas-features"  # on Hugging Face
MODEL_REVISION = "39c640385561649007b6b5bbe2d4c412190bde01"  # commit: a later upload changes nothing here
MODEL_SHA256 = {
    "particle": "86bced68049b080c5719b850d501fa04b316a2871bfd34b9afa56b4a0c70dddb",
    "region": "002a46eeeacb093b56a5dd03c84e30692d2dce50999c25a2cfaa45e16971eb9d",
}
READOUT = 4  # y/x voxels of the resampled tile per output cell
MAX_VOXELS = 1.0e9  # resampled voxels embedded at once: larger volumes go in z slabs
SMALLER_TILES = (320, 256, 192)  # in-plane, tried when memory runs out
MARGIN = 48  # extra slices on both sides of a slab


def _model_folder():
    return Path.home() / ".cache" / "cellcanvas" / "models"


def find_model(name, models=None):
    """Where the file of a named model is or would be, and whether it is there.

    Looked up in ``models``, else in the directory ``$CELLCANVAS_MODELS``,
    else in ``~/.cache/cellcanvas/models``.
    """
    folder = Path(models or os.environ.get("CELLCANVAS_MODELS") or _model_folder())
    path = folder.expanduser() / f"{name}.pt"
    return path, path.is_file()


def downloadable(path):
    """Whether a missing model file would be downloaded: only the default ones."""
    return path.parent == _model_folder() and find_spec("huggingface_hub") is not None


def model_path(name, models=None):
    """The file of a named model, downloaded on first use.

    See `find_model` for where it is looked up. Only a file missing from the
    default folder is downloaded, from `MODEL_REPO` on Hugging Face.
    """
    path, found = find_model(name, models)
    if found:
        return path
    if path.parent != _model_folder():
        raise FileNotFoundError(
            f"No {name} model at {path}. Put it there, or unset CELLCANVAS_MODELS "
            "to have it downloaded."
        )
    return _download(name, path)


def _download(name, path):
    """Fetch the pinned version of a model file and check its contents."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
    )

    where = f"huggingface.co/{MODEL_REPO}"
    by_hand = f"or put {path.name} in {path.parent}."
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".download-") as folder:
        try:
            file = hf_hub_download(
                MODEL_REPO, path.name, revision=MODEL_REVISION, local_dir=folder
            )
        except (RepositoryNotFoundError, GatedRepoError) as error:
            raise PermissionError(
                f"No access to the {name} model at {where}. Ask its owner for "
                f"access and log in with: hf auth login, {by_hand}"
            ) from error
        except (LocalEntryNotFoundError, HfHubHTTPError, OSError) as error:
            raise ConnectionError(
                f"Could not download the {name} model from {where}. Check the "
                f"internet connection, {by_hand}"
            ) from error
        with open(file, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != MODEL_SHA256[name]:
            raise ValueError(
                f"The downloaded {name} model is damaged. Try again, {by_hand}"
            )
        os.replace(file, path)  # in one step: never half a file
    return path


def load_student(path, device):
    """The TorchScript module of a model file and its configuration."""
    extra = {"config.json": ""}
    module = torch.jit.load(str(path), map_location=device, _extra_files=extra)
    if not extra["config.json"]:
        raise ValueError(f"{path} is not a CellCanvas model file (no configuration)")
    return module.eval(), json.loads(extra["config.json"])


def normalize(volume):
    """Density bright, the 0.1 to 99.9 percentile range mapped to [0, 1]."""
    v = -np.asarray(volume, np.float32)
    low, high = np.percentile(v[:, ::4, ::4], [0.1, 99.9])
    if not high > low:
        raise ValueError("The tomogram is constant")
    return np.clip((v - low) / (high - low), 0, 1).astype(np.float16)


def _resample(volume, factor, device, chunk=32):
    """Volume scaled by factor (area when shrinking, trilinear when growing).

    In-plane, then along z, a few slices at a time on the device: both modes
    are separable, and the whole volume may not fit there. Returns the volume,
    in main memory, and the exact scale of each axis.
    """
    nz = volume.shape[0]
    size = [max(1, round(n * factor)) for n in volume.shape]
    plane = {"mode": "area"}
    depth = {"mode": "area"}
    if factor >= 1:
        plane = {"mode": "bilinear", "align_corners": False}
        depth = {"mode": "linear", "align_corners": False}
    slices = torch.empty((nz, *size[1:]))
    for a in range(0, nz, chunk):
        part = torch.from_numpy(np.asarray(volume[a : a + chunk])).to(device).float()
        part = F.interpolate(part[:, None], size=size[1:], **plane)[:, 0]
        slices[a : a + chunk] = part.cpu()
    out = torch.empty(size)
    for a in range(0, size[1], chunk):
        t = slices[:, a : a + chunk].to(device).permute(1, 2, 0)
        y, x = t.shape[:2]
        t = F.interpolate(t.reshape(1, y * x, nz), size=size[0], **depth)
        out[:, a : a + chunk] = t.reshape(y, x, size[0]).permute(2, 0, 1).cpu()
    return out, [s / n for s, n in zip(size, volume.shape, strict=True)]


def _tiles(n, tile, overlap):
    """(start, first, last) of the tiles of an axis.

    Each tile supplies the output in [first, last): the ranges meet midway
    through the overlaps.
    """
    if n <= tile:
        return [(0, 0, n)]
    starts = list(range(0, n - tile + 1, tile - overlap))
    if starts[-1] + tile < n:
        starts.append(n - tile)
    middle = [(a + tile + b) / 2 for a, b in pairwise(starts)]
    return list(zip(starts, [0, *middle], [*middle, n], strict=True))


def _out_of_memory(error):
    """Whether an error means that the GPU memory ran out.

    TorchScript reports it as a plain RuntimeError, and after a driver update
    without a reboot PyTorch fails while composing the message.
    """
    text = str(error)
    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, RuntimeError)
        and ("out of memory" in text or "nvmlInit" in text or "NVML_SUCCESS" in text)
    )


def _embed_fitting(module, config, *args):
    """`_embed` with the largest tiles that fit; also returns their size.

    Other programs may use most of the GPU. Smaller tiles see less context,
    which changes the features slightly.
    """
    full = config["tile"]
    tiles = [full, *([full[0], n, n] for n in SMALLER_TILES if n < full[1])]
    for tile in tiles:
        try:
            return _embed(module, {**config, "tile": tile}, *args), tile
        except (torch.OutOfMemoryError, RuntimeError) as error:
            if not _out_of_memory(error):
                raise
        # outside of the except block, whose error holds on to the tensors
        torch.cuda.empty_cache()
    raise MemoryError(
        "The GPU has too little free memory. Close other programs that use it, "
        "and try again."
    )


@torch.no_grad()
def _embed(module, config, volume, zs, ys, xs, voxel_size, device, progress):
    resampled, scale = _resample(volume, voxel_size / config["voxel_size"], device)
    tile, overlap = config["tile"], config["overlap"]
    multiple = (8, 32, 32)  # the networks' total downsampling
    padded = [
        max(t, -(-n // m) * m)
        for t, n, m in zip(tile, resampled.shape, multiple, strict=True)
    ]
    pad = []
    for size, n in zip(padded[::-1], resampled.shape[::-1], strict=True):
        pad += [0, size - n]
    resampled = F.pad(resampled[None, None], pad, mode="replicate")[0, 0]
    # the requested positions, in resampled voxels
    where = [
        (np.asarray(p, np.float64) + 0.5) * f - 0.5
        for p, f in zip((zs, ys, xs), scale, strict=True)
    ]
    out = np.zeros((config["channels"], len(zs), len(ys), len(xs)), np.float16)
    kind = torch.device(device).type
    axes = [_tiles(n, t, o) for n, t, o in zip(padded, tile, overlap, strict=True)]
    total, done = len(axes[0]) * len(axes[1]) * len(axes[2]), 0
    for tz in axes[0]:
        for ty in axes[1]:
            for tx in axes[2]:
                done += 1
                inside = [
                    np.flatnonzero((w >= a) & (w < b))
                    for w, (_, a, b) in zip(where, (tz, ty, tx), strict=True)
                ]
                if all(len(i) for i in inside):
                    region = tuple(
                        slice(s, s + t)
                        for (s, _, _), t in zip((tz, ty, tx), tile, strict=True)
                    )
                    with torch.autocast(kind, dtype=torch.bfloat16):
                        maps = module(resampled[region][None, None].to(device))
                    grid = []
                    for axis, (i, (start, _, _)) in enumerate(
                        zip(inside, (tz, ty, tx), strict=True)
                    ):
                        p = where[axis][i] - start
                        if axis:  # an output cell is centered between its voxels
                            p = (p - (READOUT - 1) / 2) / READOUT
                        p = p / (maps.shape[2 + axis] - 1) * 2 - 1
                        grid.append(
                            torch.as_tensor(p, dtype=torch.float32, device=device)
                        )
                    z, y, x = torch.meshgrid(*grid, indexing="ij")
                    values = F.grid_sample(
                        maps.float(),
                        torch.stack([x, y, z], -1)[None],
                        mode="bilinear",
                        padding_mode="border",  # centers just outside the map
                        align_corners=True,
                    )[0]
                    span = tuple(slice(i[0], i[-1] + 1) for i in inside)
                    out[(slice(None), *span)] = values.half().cpu().numpy()
                if progress:
                    progress(done / total)
    return out


def student_features(module, config, volume, voxel_size, stride, device, progress=None):
    """(c, z, y, x) float16 features at the cells of the feature grid.

    Read out by trilinear interpolation at the cell centers; along z the
    center of a partial cell is that of the slices it covers.

    Parameters
    ----------
    module, config
        From `load_student`.
    volume : np.ndarray
        (z, y, x) tomogram from `normalize`.
    voxel_size : float
        In angstrom.
    stride : int
        Voxels per cell along every axis.
    device : str or torch.device
        Where to compute.
    progress : callable, optional
        Called with the finished fraction.
    """
    nz, ny, nx = volume.shape
    first = stride * np.arange(-(-nz // stride))
    zs = (first + np.minimum(first + stride, nz) - 1) / 2
    ys, xs = (stride * np.arange(-(-n // stride)) + (stride - 1) / 2 for n in (ny, nx))
    factor = voxel_size / config["voxel_size"]
    per_slice = factor**3 * ny * nx
    if nz * per_slice <= MAX_VOXELS:
        return _embed_fitting(
            module, config, volume, zs, ys, xs, voxel_size, device, progress
        )[0]
    core = max(16, int(MAX_VOXELS / per_slice) - 2 * MARGIN)
    out = None
    for a in range(0, nz, core):
        b = min(nz, a + core)
        inside = np.flatnonzero((zs >= a) & (zs < b))
        if not len(inside):
            continue
        low, high = max(0, a - MARGIN), min(nz, b + MARGIN)
        part, tile = _embed_fitting(
            module, config, volume[low:high], zs[inside] - low, ys, xs, voxel_size,
            device,
            (lambda f, a=a, b=b: progress((a + f * (b - a)) / nz)) if progress else None,
        )  # fmt: skip
        config = {**config, "tile": tile}  # do not try the larger ones again
        if out is None:
            out = np.zeros((part.shape[0], len(zs), len(ys), len(xs)), np.float16)
        out[:, inside] = part
    return out
