# OpenFCD

[![Tests](https://github.com/xunhe730/OpenFCD/actions/workflows/tests.yml/badge.svg)](https://github.com/xunhe730/OpenFCD/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25628088.svg)](https://doi.org/10.5281/zenodo.25628088)

OpenFCD measures the height of a liquid surface, η(x, y, t), from video of a
checkerboard seen through the liquid. It implements fast checkerboard
demodulation (FCD), a synthetic schlieren method, as a desktop application and
a command-line tool that share one processing pipeline.

It suits any experiment that films a patterned backdrop through a transparent
liquid: capillary and gravity waves, sloshing, thin films, and wakes of small
floating or swimming bodies.

![Height map of a synthetic circular wave around an opaque body](https://raw.githubusercontent.com/xunhe730/OpenFCD/main/docs/images/main-window.png)

## Features

- **Whole workflow in one window.** Import frames, set the optics, choose a
  reference, mark opaque bodies, preview single frames, run the sequence and
  inspect the results.
- **Scriptable.** Every run can be started from the command line. The desktop
  application and the CLI write identical numbers.
- **Layered optics.** The effective optical depth accounts for windows and
  other layers between the pattern and the surface.
- **Opaque bodies.** Draw body outlines by hand, or propagate a few outlines
  through the sequence with SAM 2, then review them before use.
- **Quality control.** Each frame is stored with diagnostic maps and a `PASS`,
  `WARN` or `FAIL` verdict.
- **Wave analysis.** Extract line profiles, wave heights, wavelengths and
  amplitude maps, and export figures.
- **Reproducible projects.** Settings are kept in a readable `project.yaml`;
  each run is a separate snapshot in HDF5.

## Installation

OpenFCD requires Python 3.11 or later.

```bash
# Desktop application and command line
pip install "openfcd[gui] @ git+https://github.com/xunhe730/OpenFCD@v0.1.0"

# Command line only
pip install "openfcd @ git+https://github.com/xunhe730/OpenFCD@v0.1.0"
```

Automatic mask propagation additionally needs
[SAM 2](https://github.com/facebookresearch/sam2), PyTorch and a model
checkpoint, which are installed separately. Everything else works without them.

## Quick start

### Desktop application

```bash
python -m openfcd.gui
```

1. Choose **File → New Project** and select the folder of recorded frames.
2. Enter the side length of one checkerboard cell and the thickness and
   refractive index of each layer, ordered from the pattern to the surface.
3. Set the reference: an image of the flat surface recorded in the same session.
4. Draw a region of interest and outline any opaque body.
5. Click **Compute This Frame** to check one frame, then **Run All Frames**.

### Command line

```bash
openfcd new waves --image-folder /path/to/frames --pattern "Img*.jpg"
```

This creates `waves.ofcd/`. Edit the optics and the reference in
`waves.ofcd/project.yaml`:

```yaml
geometry:
  pattern_period_mm: 1.2        # side length of one checkerboard cell
  optical_stack:
    preset: custom
    layers:                     # from the pattern to the surface
      - {thickness_mm: 4.0, medium: acrylic, n: 1.49}
      - {thickness_mm: 10.0, medium: water, n: 1.333}
reference:
  mode: use_existing
  source: /path/to/flat_surface.jpg
```

Then run the sequence and check its quality:

```bash
openfcd validate waves.ofcd
openfcd run waves.ofcd
openfcd qc-summary waves.ofcd --all --output-dir qc/
```

`openfcd --help` lists all commands, and `openfcd COMMAND --help` describes one.

### Reading the results

Each run is saved as `waves.ofcd/runs/<run-id>/results.h5`.

```python
import h5py

with h5py.File("waves.ofcd/runs/<run-id>/results.h5") as f:
    batch = f["batches/default"]
    eta = batch["frames/0"][:]                      # surface height, mm
    px_per_mm = batch.attrs["pixel_per_mm_median"]
```

Pixels that could not be measured, such as those behind an opaque body, are `NaN`.

## Accuracy

The absolute height scales inversely with the effective optical depth and with
the square of the image scale, so an error of 1% in the checkerboard cell size
changes the height by about 2%. Measure the printed pattern rather than relying
on its nominal size.

The method assumes small surface slopes and a camera far above the surface, and
it measures height relative to the mean level of the field of view. Record the
reference in the same session as the experiment: a reference taken with a
different camera position or water depth biases the result.

The test suite reconstructs a synthetic surface of known height through one and
two optical layers and requires the amplitude to agree within 2%. See
[docs/method.md](docs/method.md) for the equations.

> **Upgrading from 0.0.x:** earlier versions used an inverted refractive-index
> ratio for layers other than the liquid. Heights measured through a window were
> too small, by about 6% for 4 mm of acrylic under 10 mm of water. Recompute
> those runs. Setups without a window are not affected.

## Documentation

- [Method](docs/method.md): from images to surface height
- [Parallel execution](docs/parallel-execution.md): workers, storage and reproducibility
- [Changelog](CHANGELOG.md)

## Citing OpenFCD

If OpenFCD contributes to a publication, please cite the software version you
used and the method paper by Wildeman (2018). GitHub's **Cite this repository**
button provides the software reference, taken from [CITATION.cff](CITATION.cff).
Every release is archived on [Zenodo](https://doi.org/10.5281/zenodo.25628088)
with its own DOI; version 0.1.0 is
[10.5281/zenodo.25628089](https://doi.org/10.5281/zenodo.25628089).

- S. Wildeman, *Real-time quantitative Schlieren imaging by fast Fourier
  demodulation of a checkered backdrop*, Experiments in Fluids **59**, 97 (2018).
  [doi:10.1007/s00348-018-2553-9](https://doi.org/10.1007/s00348-018-2553-9)
- F. Moisy, M. Rabaud, K. Salsac, *A synthetic Schlieren method for the
  measurement of the topography of a liquid interface*, Experiments in Fluids
  **46**, 1021–1036 (2009).
  [doi:10.1007/s00348-008-0608-z](https://doi.org/10.1007/s00348-008-0608-z)

## Contributing

Bug reports and pull requests are welcome on
[GitHub](https://github.com/xunhe730/OpenFCD/issues).

```bash
git clone https://github.com/xunhe730/OpenFCD.git
cd OpenFCD
pip install -e ".[gui,dev]"
pytest
ruff check . && ruff format --check .
```

## License

OpenFCD is released under the [MIT License](LICENSE). The demodulation core is
adapted from [pyfcd](https://github.com/kasper64/pyfcd); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The desktop application uses
PyQt6, which has its own license (GPLv3 or commercial).
