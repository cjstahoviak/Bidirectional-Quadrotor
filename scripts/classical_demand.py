"""Classical controller on E5's demand levels: the capability row.

The geometric controller + constrained allocator does not learn, so its
tracking error vs alpha at each demand level tests the physics prediction
alpha* = (a_req/g - 1)/TWR directly, without the optimisation floor that
limited the learned rows. Eval-only; seconds per point.

Writes results/e5_track_demand/classical.json and
docs/figures/e5_track_demand/classical_demand.png.

Usage::  python scripts/classical_demand.py [--levels 0.5 1.5 2 3] [--envs 4096]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import jax

from bdquad.analysis.figures import classical_demand
from bdquad.control import evaluate_classical
from bdquad.dynamics.params import ALPHA_SWEEP
from bdquad.experiments import E5, make_env, make_env_params

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--levels", nargs="*", type=float, default=[0.5, 1.5, 2.0, 3.0])
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--key", type=int, default=42)
    args = ap.parse_args()

    env = make_env("track")
    rows = []
    print(f"{'g':>4} {'alpha':>5} {'rmse':>7} {'rms_inf':>8} {'rms_feas':>9} "
          f"{'crash%':>7} {'rev%':>6} {'floor%':>7} {'ceil%':>6} {'tiltmax':>8} {'power':>6}")
    for g in args.levels:
        for a in ALPHA_SWEEP:
            p = make_env_params("track", float(a), variant=f"demand{g:g}g")
            ev = evaluate_classical(env, p, jax.random.PRNGKey(args.key),
                                    num_envs=args.envs)
            rows.append((g, float(a), ev))
            print(f"{g:4.1f} {a:5.2f} {ev['settled_pos_rmse']:7.3f} "
                  f"{ev['err_rms_infeasible']:8.3f} {ev['err_rms_feasible']:9.3f} "
                  f"{100*ev['crash_frac']:7.2f} {100*ev['rev_frac']:6.2f} "
                  f"{100*ev['sat_lo_frac']:7.2f} {100*ev['sat_hi_frac']:6.2f} "
                  f"{ev['tilt_max_mean']:8.1f} {ev['power_mean']:6.3f}", flush=True)
    out = pathlib.Path(args.out) / E5.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "classical.json").write_text(json.dumps(
        [dict(g=g, alpha=a, **{k: v for k, v in e.items() if k != "omega_hist"})
         for g, a, e in rows], indent=1))
    fig = classical_demand(rows, FIG / E5.name / "classical_demand.png")
    print(f"wrote {out / 'classical.json'} and {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
