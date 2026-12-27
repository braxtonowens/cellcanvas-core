"""Multiscale filter features (intensity, edges, texture) in PyTorch.

The 30 maps of ``skimage.feature.multiscale_basic_features`` in 3D with
sigmas 0.5 to 16, taken at a fixed physical scale and averaged over the cells
of the feature grid.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

SIGMAS = tuple(0.5 * 2**k for k in range(6))
N_FEATURES = 5 * len(SIGMAS)
SLAB_VOXELS = 8e6  # voxels computed at once, bounds the memory on the device
SIGMA_VOXEL = 10.0  # angstrom: the sigmas are in units of this voxel size


def _convolve_all(volume, kernel, axis):
    """`_convolve` a part of the volume at a time, on the kernel's device."""
    other = 0 if axis else 1  # cut across an axis that is not convolved
    n = volume.shape[other]
    step = max(1, int(SLAB_VOXELS * n / volume.numel()))
    out = torch.empty(volume.shape, device=kernel.device)
    for start in range(0, n, step):
        part = volume.narrow(other, start, min(step, n - start)).to(kernel.device)
        out.narrow(other, start, part.shape[other]).copy_(_convolve(part, kernel, axis))
    return out


def _convolve(volume, kernel, axis):
    """1D convolution along one axis of (z, y, x), edges replicated."""
    r = len(kernel) // 2
    shape = [1] * 5
    shape[2 + axis] = len(kernel)
    pad = [0] * 6
    pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
    padded = F.pad(volume[None, None], pad, mode="replicate")
    return F.conv3d(padded, kernel.view(shape))[0, 0]


def gaussian(volume, sigma, device):
    """``skimage.filters.gaussian``: nearest edges, truncated at 4 sigma.

    The volume can be in main memory; the result is on the device.
    """
    r = int(4.0 * sigma + 0.5)
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * x**2 / (sigma * sigma))
    kernel = kernel / kernel.sum()
    for axis in (2, 1, 0):
        volume = _convolve_all(volume, kernel, axis)
    return volume


def _sobel(volume):
    """``skimage.filters.sobel`` in 3D."""
    difference = torch.tensor([1.0, 0.0, -1.0], device=volume.device)
    smooth = torch.tensor([1.0, 2.0, 1.0], device=volume.device) / 4
    total = torch.zeros_like(volume)
    for axis in range(3):
        g = volume
        for other in range(3):
            g = _convolve(g, difference if other == axis else smooth, other)
        total = total + g * g
    return torch.sqrt(total / 3)


def _eigenvalues(hzz, hzy, hzx, hyy, hyx, hxx):
    """Decreasing eigenvalues of symmetric 3x3 matrices, in closed form."""
    a, b, c, d, e, f = (t.double() for t in (hzz, hzy, hzx, hyy, hyx, hxx))
    q = (a + d + f) / 3
    off = b * b + c * c + e * e
    p = torch.sqrt(((a - q) ** 2 + (d - q) ** 2 + (f - q) ** 2 + 2 * off) / 6)
    s = torch.where(p > 0, p, torch.ones_like(p))
    a, d, f = (a - q) / s, (d - q) / s, (f - q) / s
    b, c, e = b / s, c / s, e / s
    det = a * (d * f - e * e) - b * (b * f - e * c) + c * (b * e - d * c)
    phi = torch.acos(torch.clamp(det / 2, -1, 1)) / 3
    first = q + 2 * p * torch.cos(phi)
    last = q + 2 * p * torch.cos(phi + 2 * math.pi / 3)
    return first.float(), (3 * q - first - last).float(), last.float()


def _edges_and_texture(smoothed, start, stop):
    """Sobel edges and Hessian eigenvalues of the slices [start, stop).

    A halo of two slices makes the result that of the whole volume.
    """
    a, b = max(0, start - 2), min(smoothed.shape[0], stop + 2)
    g = smoothed[a:b]
    inner = slice(start - a, stop - a)
    gz, gy, gx = torch.gradient(g)
    hzz, hzy, hzx = torch.gradient(gz)
    _, hyy, hyx = torch.gradient(gy)
    hxx = torch.gradient(gx, dim=2)[0]
    hessian = (hzz, hzy, hzx, hyy, hyx, hxx)
    return _sobel(g)[inner], *_eigenvalues(*(h[inner] for h in hessian))


def _cell_means(maps, stride):
    """(c, z, y, x) means over cells; a partial cell averages what it covers."""
    pad, counts = [], []
    for n in maps.shape[:0:-1]:  # x, y, z
        cells = -(-n // stride)
        pad += [0, cells * stride - n]
        count = torch.full((cells,), float(stride), device=maps.device)
        count[-1] = n - (cells - 1) * stride
        counts.append(count)
    x, y, z = counts
    share = z[:, None, None] * y[:, None] * x / stride**3
    return F.avg_pool3d(F.pad(maps, pad)[None], stride, stride)[0] / share


@torch.no_grad()
def filter_features(volume, voxel_size, stride, device, slab=None):
    """(30, z, y, x) float16 filter maps averaged over cells, standardized.

    Parameters
    ----------
    volume : array-like
        (z, y, x) tomogram with at least 5 slices, raw values.
    voxel_size : float
        In angstrom.
    stride : int
        Voxels per cell along every axis.
    device : str or torch.device
        Where to compute.
    slab : int, optional
        Slices whose maps are held at full resolution at once, a multiple of
        ``stride``; chosen from the slice size when omitted.
    """
    if min(volume.shape) < 5:
        raise ValueError("Filter features need at least 5 voxels along every axis")
    nz = volume.shape[0]
    if slab is None:
        slab = stride * max(1, int(SLAB_VOXELS / np.prod(volume.shape[1:]) / stride))
    values = torch.from_numpy(np.array(volume, np.float32))
    # an offset changes no standardized map, but costs precision in the differences
    values -= values.mean(dtype=torch.float64).float()
    cells = tuple(-(-n // stride) for n in volume.shape)
    out = np.empty((N_FEATURES, *cells), np.float32)
    for j, sigma in enumerate(SIGMAS):
        smoothed = gaussian(values, sigma * SIGMA_VOXEL / voxel_size, device)
        for start in range(0, nz, slab):
            stop = min(nz, start + slab)
            maps = torch.stack(
                [smoothed[start:stop], *_edges_and_texture(smoothed, start, stop)]
            )
            pooled = _cell_means(maps, stride)
            first = start // stride
            out[5 * j : 5 * j + 5, first : first + pooled.shape[1]] = pooled.cpu()
        del smoothed
    out -= out.mean(axis=(1, 2, 3), keepdims=True)
    out /= out.std(axis=(1, 2, 3), keepdims=True) + 1e-12
    return out.astype(np.float16)
