"""Readout for any sweep, one block per cell: IQM over seeds of the sweep's
key metrics at each alpha, then paired contrasts against alpha = 0 (same
seed = same PRNGKey; * = 95% CI excludes zero, uncorrected).

Usage::  python scripts/readout_series.py --sweep e6 [--out results] [--name DIR]
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from bdquad.analysis.figures import E6_METRICS, E7_METRICS, load_cells, paired_ci
from bdquad.analysis.stats import iqm
from bdquad.experiments import E1A, E1B, E2, E3, E5, E6, E7, E8

SWEEPS = {"e1a": E1A, "e1b": E1B, "e2": E2, "e3": E3, "e5": E5, "e6": E6,
          "e7": E7, "e8": E8}
GENERIC = ("return_iqm", "crash_frac", "settled_pos_rmse", "settle_time_mean",
           "recovered_frac", "alt_lost_mean", "tilt_max_mean", "inverted_frac",
           "rev_frac", "sat_lo_frac", "sat_hi_frac", "power_mean")
METRICS = {"e6": E6_METRICS, "e7": E7_METRICS}
PCT = {"crash_frac", "success_frac", "rev_frac", "sat_lo_frac", "sat_hi_frac",
       "crash_at_1m", "crash_at_3m", "recovered_frac", "inverted_frac",
       "infeasible_frac", "imp_crash_down", "imp_crash_level", "imp_crash_up"}


def short(m):
    return (m.replace("_frac", "%").replace("_mean", "").replace("imp_", "i.")
             .replace("excursion", "exc").replace("settle", "stl")
             .replace("recovered", "recov").replace("alt_lost", "alt")
             .replace("tilt_max", "tiltmax").replace("inverted", "inv")
             .replace("return_iqm", "return"))[:9]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=list(SWEEPS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default=None, help="sweep directory name override")
    ap.add_argument("--contrasts", type=int, default=6,
                    help="paired contrasts for the first N metrics")
    args = ap.parse_args()
    spec = SWEEPS[args.sweep]
    cells = load_cells(pathlib.Path(args.out) / (args.name or spec.name))
    metrics = [m for m in METRICS.get(args.sweep, GENERIC)]
    for label, d in cells.items():
        al = np.asarray(d["alphas"])
        present = [m for m in metrics if f"eval_{m}" in d
                   and np.isfinite(d[f"eval_{m}"]).any()]
        print(f"\n=== {label}: IQM over {d['eval_return_iqm'].shape[1]} seeds, "
              f"{int(d['timesteps']):,} steps ===")
        print("alpha " + " ".join(f"{short(m):>9}" for m in present))
        for ai, a in enumerate(al):
            cells_ = []
            for m in present:
                v = d[f"eval_{m}"][ai]
                v = v[np.isfinite(v)]
                x = iqm(v) if len(v) else np.nan
                cells_.append(f"{100 * x:9.2f}" if m in PCT else f"{x:9.3f}")
            print(f"{a:5.2f} " + " ".join(cells_))
        print("paired vs alpha=0 (mean [95% CI]):")
        print("alpha " + " ".join(f"{short(m):>24}" for m in present[:args.contrasts]))
        for ai, a in enumerate(al[1:], start=1):
            row = []
            for m in present[:args.contrasts]:
                mm, lo, hi = paired_ci(d[f"eval_{m}"][ai] - d[f"eval_{m}"][0])
                k = 100 if m in PCT else 1
                flag = "*" if (lo > 0 or hi < 0) else " "
                row.append(f"{k * mm:+7.2f} [{k * lo:+6.2f},{k * hi:+6.2f}]{flag}")
            print(f"{a:5.2f} " + " ".join(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
