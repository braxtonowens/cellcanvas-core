# cellcanvas-core

[![License](https://img.shields.io/pypi/l/cellcanvas-core.svg?color=green)](https://github.com/cellcanvas/cellcanvas-core/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/cellcanvas-core.svg?color=green)](https://pypi.org/project/cellcanvas-core)
[![Python Version](https://img.shields.io/pypi/pyversions/cellcanvas-core.svg?color=green)](https://python.org)
[![CI](https://github.com/cellcanvas/cellcanvas-core/actions/workflows/ci.yml/badge.svg)](https://github.com/cellcanvas/cellcanvas-core/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/cellcanvas/cellcanvas-core/branch/main/graph/badge.svg)](https://codecov.io/gh/cellcanvas/cellcanvas-core)

Core components for CellCanvas

Requires Python 3.11+ and Zarr 3. New annotations use Zarr format 3.

## Array dimensions

- Images: **CZYX** (channel, depth, row, column); **BCZYX** with a batch axis.
- 2D images keep **Z=1**. Add a channel axis to legacy ZYX images.
- Labels: **ZYX**, shared across channels; zero is unannotated. Add one to
  classifier predictions before saving as labels.
- Features: **DZYX**, where D is feature width. Use `feature_axis=-1` for
  ZYXD inputs. Keep feature order consistent between training and prediction.
  Features may lie on a coarser grid than the image: pass `feature_stride`
  (one integer or `(z, y, x)`), or record it in the feature array as
  `attrs["cellcanvas"]["feature_stride"]`. Each feature array then has
  `ceil(image / stride)` cells per axis; training uses one row per painted
  cell (the painted label nearest its centre) and prediction writes a cell's class to every voxel it covers.

## Projects

A project is a folder of tomograms segmented with one set of classes. Paint a
few slices, train, and predict every tomogram; one model learns from the paint
of all of them.

    pip install 'cellcanvas-core[features]'

    cellcanvas create demo --class ribosome:particle:250 --class membrane:region
    cellcanvas add demo TS_001.mrc TS_002.mrc     # copies them and computes features
    # paint in napari: the "CellCanvas Project" widget of napari-cellcanvas
    cellcanvas predict demo                       # trains on all paint, predicts all
    cellcanvas export demo --out results          # MRC labels, CSV and STAR particles
    cellcanvas paint demo known.star --tomogram TS_001 --class ribosome
                                                  # start from known positions

- **Particle** classes are compact, repeated objects. Give their diameter in
  angstrom to get ranked particle positions. **Region** classes are membranes,
  filaments and organelles.
- Always paint some background: the model needs examples of it.
- Tomograms are expected with dark density; use `--invert` otherwise.
- Computing features needs an NVIDIA GPU, best with 11 GB free. With less, down
  to about 6 GB, smaller tiles are used, which changes the region features
  slightly. It takes about half a
  minute for 180 x 630 x 630 voxels, ten minutes for 1000 x 928 x 960 (on an
  A100, voxels of 10 to 13.5 angstrom). The networks work at 10 angstrom, so
  much larger voxels are upsampled and take longer. The two network files
  (180 MB) are downloaded from Hugging Face on first use, to
  `~/.cache/cellcanvas/models`. While that repository is private, ask for access and run
  `hf auth login` once. For a machine without internet, copy `particle.pt` and
  `region.pt` there, or set `CELLCANVAS_MODELS` to a folder that holds them.
- Features take about 1 GB for a 180 x 630 x 630 tomogram.
- A project holds no absolute paths: compute features on a cluster and copy the
  folder to a workstation to paint.

From Python, use `cellcanvas_core.project.Project`.
