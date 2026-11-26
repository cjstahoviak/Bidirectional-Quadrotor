"""E5 readout: waypoints per episode, segment time by segment elevation,
capture speed and the envelope / attitude diagnostics against alpha, then
paired contrasts against alpha = 0 (same seed = same PRNGKey).

Usage::  python scripts/readout_waypoints.py --budget 100 [--out results]
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from bdquad.analysis.figures import load_cells, paired_ci
from bdquad.analysis.stats import iqm
from bdquad.experiments import E5, run_name

COLS = ("waypoints_mean", "seg_time_down", "seg_time_level", "seg_time_up",
        "capture_speed_mean", "return_iqm", "crash_frac", "rev_frac",
        "sat_lo_frac", "sat_hi_frac", "tilt_max_mean", "inverted_frac", "power_mean")
SHORT = {"waypoints_mean": "wpts", "seg_time_down": "t_down", "seg_time_level": "t_lvl",
         "seg_time_up": "t_up", "capture_speed_mean": "v_cap", "return_iqm": "return",
         "crash_frac": "crash%", "rev_frac": "rev%", "sat_lo_frac": "floor%",
         "sat_hi_frac": "ceil%", "tilt_max_mean": "tiltmax", "inverted_frac": "inv%",
         "power_mean": "power"}
PCT = {"crash_frac", "rev_frac", "sat_lo_frac", "sat_hi_frac", "inverted_frac"}
CONTRAST = ("waypoints_mean", "seg_time_down", "seg_time_level", "seg_time_up",
            "capture_speed_mean", "return_iqm", "crash_frac")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--budget", required=True, type=int,
                    help="training budget of the run, in millions of steps "
                         "(30 or 100)")
    args = ap.parse_args()
    d = load_cells(
        pathlib.Path(args.out) / run_name(E5, args.budget * 1_000_000))["waypoints"]
    alphas = np.asarray(d["alphas"])
    print(f"E5 waypoints: IQM over {d['eval_waypoints_mean'].shape[1]} seeds, "
          f"{int(d['eval_envs'])} eval envs, {int(d['timesteps']):,} steps")
    print("alpha " + " ".join(f"{SHORT[c]:>8}" for c in COLS))
    for ai, a in enumerate(alphas):
        cells = []
        for c in COLS:
            v = d[f"eval_{c}"][ai]
            v = v[np.isfinite(v)]
            x = iqm(v) if len(v) else np.nan
            cells.append(f"{100 * x:8.2f}" if c in PCT else f"{x:8.3f}")
        print(f"{a:5.2f} " + " ".join(cells))
    print("\npaired contrasts vs alpha=0: mean [95% CI]; * = CI excludes 0")
    print("alpha " + " ".join(f"{SHORT[c]:>22}" for c in CONTRAST))
    for ai, a in enumerate(alphas[1:], start=1):
        cells = []
        for c in CONTRAST:
            m, lo, hi = paired_ci(d[f"eval_{c}"][ai] - d[f"eval_{c}"][0])
            k = 100 if c in PCT else 1
            flag = "*" if (lo > 0 or hi < 0) else " "
            cells.append(f"{k * m:+7.2f} [{k * lo:+6.2f},{k * hi:+6.2f}]{flag}")
        print(f"{a:5.2f} " + " ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
