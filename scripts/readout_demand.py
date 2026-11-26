"""E2 readout: per demand level, the alpha curve of tracking error split by
whether the reference's downward demand exceeds g, the envelope and tilt
diagnostics, paired contrasts against alpha = 0, and a knee estimate.

Knee estimate: the smallest alpha at which the paired contrast of the
infeasible-phase RMSE against alpha = 1 (the fully bidirectional reference)
has a 95% CI covering zero -- i.e. where adding more reverse authority
stops helping. Compared with the prediction alpha* = (a_req/g - 1)/TWR.

Usage::  python scripts/readout_demand.py --budget 100 [--out results] [--twr 4]
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from bdquad.analysis.figures import load_cells, paired_ci
from bdquad.analysis.stats import iqm
from bdquad.experiments import E2, run_name
from bdquad.experiments.registry import demand_of

COLS = ("return_iqm", "settled_pos_rmse", "err_rms_infeasible", "err_rms_feasible",
        "infeasible_frac", "tilt_max_mean", "inverted_frac", "rev_frac",
        "sat_lo_frac", "sat_hi_frac", "power_mean", "crash_frac")
SHORT = {"return_iqm": "return", "settled_pos_rmse": "rmse", "err_rms_infeasible": "rms_inf",
         "err_rms_feasible": "rms_feas", "infeasible_frac": "inf%", "tilt_max_mean": "tiltmax",
         "inverted_frac": "inv%", "rev_frac": "rev%", "sat_lo_frac": "floor%",
         "sat_hi_frac": "ceil%", "power_mean": "power", "crash_frac": "crash%"}
PCT = {"infeasible_frac", "inverted_frac", "rev_frac", "sat_lo_frac", "sat_hi_frac", "crash_frac"}


def knee(v, alphas):
    """Smallest alpha whose paired contrast against alpha=1 covers zero."""
    for ai, a in enumerate(alphas):
        m, lo, hi = paired_ci(v[ai] - v[-1])
        if lo <= 0 <= hi:
            return float(a)
    return float(alphas[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--budget", required=True, type=int,
                    help="training budget of the run, in millions of steps "
                         "(30 or 100)")
    ap.add_argument("--twr", type=float, default=4.0)
    args = ap.parse_args()
    cells = load_cells(
        pathlib.Path(args.out) / run_name(E2, args.budget * 1_000_000))
    levels = sorted(((demand_of(k.split(":")[1]), k) for k in cells if ":" in k))

    for g, lbl in levels:
        d = cells[lbl]
        alphas = d["alphas"]
        pred = max(0.0, (g - 1.0) / args.twr)
        print(f"\n=== demand {g:g} g   predicted knee alpha* = {pred:.3f} ===")
        print(f"{'alpha':>5} " + " ".join(f"{SHORT[c]:>8}" for c in COLS))
        for ai, a in enumerate(alphas):
            row = []
            for c in COLS:
                v = d[f"eval_{c}"][ai]
                v = v[np.isfinite(v)]
                x = iqm(v) if len(v) >= 2 else np.nan
                row.append(f"{100*x:8.2f}" if c in PCT else f"{x:8.3f}")
            print(f"{a:5.2f} " + " ".join(row))
        print("paired vs alpha=0 (mean [95% CI]; * = excludes 0):")
        for c in ("settled_pos_rmse", "err_rms_infeasible", "err_rms_feasible",
                  "return_iqm", "tilt_max_mean", "power_mean"):
            v = d[f"eval_{c}"]
            if not np.isfinite(v).any():
                continue
            parts = []
            for ai in range(1, len(alphas)):
                m, lo, hi = paired_ci(v[ai] - v[0])
                parts.append(f"a{alphas[ai]:.2f}: {m:+.3f}{'*' if lo > 0 or hi < 0 else ' '}")
            print(f"   {SHORT[c]:9s} " + "  ".join(parts))
        for c in ("err_rms_infeasible", "settled_pos_rmse"):
            v = d[f"eval_{c}"]
            if np.isfinite(v).all():
                print(f"   knee({SHORT[c]}) = {knee(v, alphas):.2f}   (predicted {pred:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
