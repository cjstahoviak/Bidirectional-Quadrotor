"""Draw the diagnostic figure family for a finished sweep.

Writes ``docs/figures/<sweep_name>/*.png``: training curves, time-to-
threshold, per-seed strips, the full metric grid, paired contrasts against
alpha = 0, envelope usage, rotor-rate histograms, and (with ``--baseline``)
the learned hover row against the classical baseline evaluated at every
alpha of the sweep with the same env count.

Usage::

    python scripts/plot_sweep.py --sweep e1a --out results --baseline
"""

from __future__ import annotations

import argparse
import pathlib

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"


def baseline_rows(alphas, eval_envs: int):
    """Classical baseline on hover at each alpha, phase-4 protocol (key 42)."""
    import jax

    from bdquad.control import evaluate_classical
    from bdquad.envs import HOVER, QuadEnv, default_env_params

    env = QuadEnv(HOVER)
    rows = []
    for a in alphas:
        ev = evaluate_classical(
            env, default_env_params(alpha=float(a)), jax.random.PRNGKey(42),
            num_envs=eval_envs,
        )
        rows.append((float(a), ev))
        print(f"  classical alpha={a:.2f}: crash {ev['crash_frac']:.4f} "
              f"return {ev['return_iqm']:.1f} rev {ev['rev_frac']:.4f}")
    return rows


def main() -> int:
    from bdquad.analysis.figures import all_figures, load_cells
    from bdquad.experiments import E1A, E1B, E2, E3, E5, E6, E7, E8

    sweeps = {"e1a": E1A, "e1b": E1B, "e2": E2, "e3": E3, "e5": E5, "e6": E6,
              "e7": E7, "e8": E8}
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=list(sweeps))
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default=None,
                    help="sweep directory name override (e.g. e8_waypoints_100m)")
    ap.add_argument("--baseline", action="store_true",
                    help="add the classical baseline hover comparison")
    ap.add_argument("--algo", default="ppo")
    ap.add_argument("--mechanism", default="blade")
    ap.add_argument("--authority", default="free")
    args = ap.parse_args()

    spec = sweeps[args.sweep]
    name = args.name or spec.name
    sweep_dir = pathlib.Path(args.out) / name
    filt = dict(algo=args.algo, mechanism=args.mechanism,
                authority=args.authority)
    cells = load_cells(sweep_dir, **filt)
    if not cells:
        raise SystemExit(f"no cells matching {filt} in {sweep_dir}")
    rows = None
    if args.baseline and "hover" in cells:
        d = cells["hover"]
        n = int(d["eval_envs"]) if "eval_envs" in d else spec.eval_envs
        print(f"[{spec.name}] classical baseline on hover, {n} envs")
        rows = baseline_rows(d["alphas"], n)
    paths = all_figures(sweep_dir, FIG / name, baseline_rows=rows, **filt)
    for p in paths:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
