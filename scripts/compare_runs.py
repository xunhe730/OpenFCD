"""Compare the eta fields of two ``results.h5`` files frame by frame.

Reports NaN-aware exact equality for every frame present in both files and for
the ``eta_mean`` summary. The exit status is 0 if everything compared matches, 2
if anything differs and 1 if the files share no frame.

Usage::

    python scripts/compare_runs.py \
        --baseline /path/to/runs/<run-id>/results.h5 \
        --candidate /path/to/runs/<run-id>/results.h5 \
        [--frames 0,7,42] [--batch default]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from openfcd.io.result import HDF5ResultStore


def _nan_aware_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    nan_a = np.isnan(a)
    nan_b = np.isnan(b)
    if not np.array_equal(nan_a, nan_b):
        return False
    return bool(np.array_equal(a[~nan_a], b[~nan_b]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--frames", default="", help="comma-separated frame ids (default: all common)")
    ap.add_argument("--batch", default="default")
    args = ap.parse_args()

    base = HDF5ResultStore.open(args.baseline, "r")
    cand = HDF5ResultStore.open(args.candidate, "r")
    try:
        base_ids = set(base.list_frames(args.batch))
        cand_ids = set(cand.list_frames(args.batch))
        common = sorted(base_ids & cand_ids)
        if args.frames.strip():
            wanted = {int(x) for x in args.frames.split(",") if x.strip()}
            common = [i for i in common if i in wanted]
        if not common:
            print("no common frames found")
            return 1

        n_equal = 0
        n_diff = 0
        for fid in common:
            a = base.read_frame(args.batch, fid)
            b = cand.read_frame(args.batch, fid)
            equal = _nan_aware_equal(np.asarray(a), np.asarray(b))
            print(f"frame {fid:>5}: equal={equal}")
            n_equal += int(equal)
            n_diff += int(not equal)

        means = []
        for store in (base, cand):
            try:
                means.append(np.asarray(store.read_summary(args.batch, "eta_mean")))
            except KeyError:
                means.append(None)
        if means[0] is None and means[1] is None:
            mean_equal = True
            print("eta_mean: absent in both files")
        else:
            mean_equal = all(m is not None for m in means) and _nan_aware_equal(*means)
            print(f"eta_mean: equal={mean_equal}")

        print(f"summary: {n_equal} equal, {n_diff} differ")
        return 0 if n_diff == 0 and mean_equal else 2
    finally:
        base.close()
        cand.close()


if __name__ == "__main__":
    raise SystemExit(main())
