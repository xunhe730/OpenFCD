# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## 0.1.0

### Results that change

- **Heights measured through a window.** The refractive-index ratio in the
  effective optical depth was inverted, so these heights were too small, by
  about 6% for 4 mm of acrylic under 10 mm of water. Setups with a single liquid
  layer are not affected.
- **Median and RMS maps of long runs.** For runs of more than about 50 frames,
  both maps were copies of the mean, and the stored frame count was a number of
  pixels. The heights of the individual frames were correct.
- **Integration.** Two index errors in the Fourier integration are corrected.
  This changes the outermost pixels at the right and bottom border, and slightly
  a few pixels beside masked or repaired areas.
- **Large images.** Runs always use the full resolution. Images of 5000 px or
  more were previously reconstructed at half resolution.
- **Body margin.** The margin around a body is converted to pixels with the
  scale measured from the checkerboard instead of a fixed scale.
- **Frame selection.** `openfcd run --frames` keeps the position in the whole
  sequence as frame ID, and frames disabled in the project are skipped.
- **Quality control.** A small camera shift between reference and frame no
  longer counts as an integration error.
- **Storage.** Height fields and diagnostic maps are saved as compressed
  `float32` by default. Set `run.hdf5_storage_dtype: float64` for full precision.
  The computation itself always uses `float64`.

### Added

- Guided masking of opaque bodies: outline a few frames, propagate the masks
  with SAM 2, review and accept.
- Reference candidates that are imported or built from the sequence, checked for
  compatibility and activated explicitly.
- Exact multi-threaded runs, with `openfcd benchmark` to choose the number of
  workers for a machine.
- `openfcd attach-results` to add runs computed on another machine.
- `--image-folder` and `--pattern` options for `openfcd new`.
- Management of saved runs in the desktop application, and Ctrl+S (Cmd+S on
  macOS) to save the project.

### Fixed

- A failed or cancelled run leaves an earlier result with the same ID in place,
  and never publishes a partial one.
- Changes made to a project while a run is in progress are kept.
- A computed frame is shown on the frame it belongs to, and exported figures
  show the same frame, limits, colormap and labels as the screen.
- The heatmap of the profile figure has the orientation of the camera image; it
  was mirrored.
- A newly chosen or rebuilt reference takes effect immediately.
- Controls follow the light or dark theme of the application when the system uses
  the other one.
- RMS maps use a color scale that starts at zero.
- Small regions of interest no longer fail when the reference contains
  occluders.
- Images with an alpha channel and 16-bit images are read correctly.
- Runs are marked as stale when the mask mode or the accepted automatic masks
  change.
- `results.h5` records the version of OpenFCD that produced it. Earlier files
  always state `0.0.1`.
- Invalid input gives a short message instead of a traceback, and `openfcd new`
  no longer overwrites an existing project.

### Removed

- Controls and options without effect, among them Fast Compute, Export CSV and
  the variable `OPENFCD_BLAS_THREADS`.
- Unused modules and functions in `openfcd.core` and `openfcd.gui`.

## 0.0.3

- Wave statistics for several segments per frame, with radiation stress.
- Annotations persist when switching between scenes.

## 0.0.2

- Multiple frame selection, quality-control commands and interface refinements.

## 0.0.1

- First public version.
