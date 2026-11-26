"""The classical controller on the task experiments: the capability rows.

The geometric controller + constrained allocator does not learn, so its
outcome against alpha is a statement about what the envelope makes possible
for a fixed control law, without the optimisation floor that limits the
learned rows. It is flown on every cell of E2 (demand), E3 (upset), E4
(impulse) and E5 (waypoints) with the sweeps' own evaluator. Eval-only;
seconds per point.

The classical controller has no training budget, so its rows live outside
the run directories: ``results/classical/<experiment>.json``, one row per
(cell, alpha). E2's rows are also drawn, to
``docs/figures/classical/e2_demand.png``.

Usage::  python scripts/classical_rows.py [--sweeps e2 e3 e4 e5] [--envs 4096]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import jax

from bdquad.analysis.figures import classical_demand
from bdquad.control import evaluate_classical
from bdquad.experiments import SWEEPS, make_env, make_env_params
from bdquad.experiments.registry import demand_of

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures" / "classical"
CLASSICAL = ("e2", "e3", "e4", "e5")
COLS = (("settled_pos_rmse", "rmse", 1), ("recovered_frac", "recov%", 100),
        ("settle_time_mean", "settle", 1), ("alt_lost_mean", "alt", 1),
        ("waypoints_mean", "wpts", 1), ("crash_frac", "crash%", 100),
        ("rev_frac", "rev%", 100), ("sat_lo_frac", "floor%", 100),
        ("tilt_max_mean", "tiltmax", 1), ("power_mean", "power", 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="*", default=list(CLASSICAL), choices=CLASSICAL)
    ap.add_argument("--out", default="results")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--key", type=int, default=42)
    args = ap.parse_args()

    out = pathlib.Path(args.out) / "classical"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.sweeps:
        spec = SWEEPS[name]
        rows = []
        print(f"\n[{spec.name}] classical controller, {args.envs} envs per point")
        print(f"{'cell':>18} {'alpha':>5} " + " ".join(f"{s:>8}" for _, s, _ in COLS))
        for cell in spec.cells:
            env = make_env(cell.task)
            label = f"{cell.task}:{cell.variant}" if cell.variant else cell.task
            for a in spec.alphas:
                p = make_env_params(cell.task, float(a), variant=cell.variant)
                ev = evaluate_classical(env, p, jax.random.PRNGKey(args.key),
                                        num_envs=args.envs)
                rows.append(dict(
                    task=cell.task, variant=cell.variant, alpha=float(a),
                    **{k: v for k, v in ev.items() if k != "omega_hist"}))
                print(f"{label:>18} {a:5.2f} " + " ".join(
                    f"{k * ev[m]:8.3f}" for m, _, k in COLS), flush=True)
        path = out / f"{spec.name}.json"
        path.write_text(json.dumps(rows, indent=1))
        print(f"wrote {path}")
        if name == "e2":
            fig = classical_demand(
                [(demand_of(r["variant"]), r["alpha"], r) for r in rows],
                FIG / "e2_demand.png")
            print(f"wrote {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
