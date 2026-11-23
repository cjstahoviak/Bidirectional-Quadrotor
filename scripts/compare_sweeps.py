"""Compare two runs of the same sweep cell-by-cell (e.g. E1a at two
training budgets). Same alphas, same seeds, same PRNGKeys, so the
difference is paired per (alpha, seed) and reported with a paired bootstrap
CI; the within-run alpha=1 vs alpha=0 contrast is shown for both runs so the
question "did the change move the alpha effect?" is answered directly.

Usage::

    python scripts/compare_sweeps.py results/e1a_alpha_sweep \\
        results/e1a_alpha_sweep_100m --label-a "30 M" --label-b "100 M"
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from bdquad.analysis.figures import load_cells, paired_ci
from bdquad.analysis.stats import iqm

METRICS = ("return_iqm", "crash_frac", "success_frac", "crash_at_1m",
           "crash_at_3m", "alt_lost_p90", "settled_pos_rmse", "rev_frac",
           "sat_lo_frac", "omega_min_mean", "power_mean", "smooth_mean")


def fmt(m, lo, hi, star=True):
    s = f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"
    return s + ("  *" if star and (lo > 0 or hi < 0) else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a"); ap.add_argument("run_b")
    ap.add_argument("--label-a", default="A"); ap.add_argument("--label-b", default="B")
    args = ap.parse_args()
    A, B = load_cells(args.run_a), load_cells(args.run_b)

    for task in A:
        if task not in B:
            continue
        da, db = A[task], B[task]
        assert np.allclose(da["alphas"], db["alphas"]) and np.array_equal(da["seeds"], db["seeds"])
        alphas = da["alphas"]
        print(f"\n=== {task} ===")
        print(f"{'metric':18s} {'alpha':>5} {args.label_a:>12} {args.label_b:>12}   "
              f"paired B-A (mean [95% CI])")
        for m in METRICS:
            ka = f"eval_{m}"
            if ka not in da or ka not in db:
                continue
            va, vb = da[ka], db[ka]
            if np.allclose(np.nan_to_num(va), 0) and np.allclose(np.nan_to_num(vb), 0):
                continue
            for ai, a in enumerate(alphas):
                if ai not in (0, len(alphas) - 1):
                    continue
                mu, lo, hi = paired_ci(vb[ai] - va[ai])
                print(f"{m:18s} {a:5.2f} {iqm(va[ai]):12.4f} {iqm(vb[ai]):12.4f}   {fmt(mu, lo, hi)}")
            # alpha effect within each run
            ea = paired_ci(va[-1] - va[0]); eb = paired_ci(vb[-1] - vb[0])
            print(f"{'':18s} {'a1-a0':>5} {fmt(*ea):>34}   {fmt(*eb)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
