# Parallel execution

Frames are independent, so OpenFCD computes several at once. The number of
workers affects speed only: every setting produces the same numbers as a serial
run, including the diagnostic maps.

## Choosing the number of workers

| Setting | Behaviour |
|---|---|
| `--workers 1` | One frame at a time |
| `--workers N` | N frames at a time |
| `--workers -1` (default) | The benchmarked value for this machine if available, otherwise a conservative estimate |

`openfcd benchmark PROJECT` measures the fastest setting on sample frames. A
setting is accepted only if its height field, diagnostic maps and `NaN`
positions equal those of the serial computation exactly. The result is saved in
the project and is used only while the machine, reference and settings are
unchanged.

## How it works

Worker threads share one read-only reference. A single writer stores the frames
in their original order, so the layout of `results.h5` does not depend on which
frame finishes first. Quantities that depend only on the reference are computed
once per run.

`runs/<run-id>/progress.json` reports the progress of a run. A run that fails or
is cancelled leaves an earlier result with the same ID in place. If the process
is killed, a temporary file remains that is never read as a result. Start the run
again to complete it.

## Storage

Height fields and diagnostic maps are large at full resolution. These settings
under `run` in `project.yaml`, also available as options of `openfcd run`,
control their size:

| Setting | Default | Effect |
|---|---|---|
| `hdf5_compression` | `gzip` | Lossless compression |
| `hdf5_storage_dtype` | `float32` | Precision of the saved arrays; the computation uses `float64` |
| `qc_map_policy` | `all` | `sampled` keeps the diagnostic maps of a uniform sample of frames. Verdicts and scalar diagnostics are kept for every frame |

The settings used are recorded in the run manifest.
