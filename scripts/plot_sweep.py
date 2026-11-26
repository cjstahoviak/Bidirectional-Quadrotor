"""Draw the diagnostic figure family for a finished sweep.

Writes ``docs/figures/<run_name>/*.png`` (in a subfolder per algorithm or
mechanism where the run has several): training curves, time-to-
threshold, per-seed strips, the full metric grid, paired contrasts against
alpha = 0, envelope usage, rotor-rate histograms, and (with ``--baseline``)
the learned hover row against the classical baseline evaluated at every
alpha of the sweep with the same env count.

Usage::

    python scripts/plot_sweep.py --sweep e1 --budget 30 --out results --baseline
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
    from bdquad.experiments import SWEEPS as sweeps, run_name

    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=list(sweeps))
    ap.add_argument("--out", default="results")
    ap.add_argument("--budget", required=True, type=int,
                    help="training budget of the run, in millions of steps "
                         "(30 or 100)")
    ap.add_argument("--baseline", action="store_true",
                    help="add the classical baseline hover comparison")
    ap.add_argument("--algo", default=None, help="default: every algorithm in the run")
    ap.add_argument("--mechanism", default=None, help="default: every mechanism in the run")
    ap.add_argument("--authority", default=None, help="default: free and/or matched, as run")
    args = ap.parse_args()

    spec = sweeps[args.sweep]
    name = run_name(spec, args.budget * 1_000_000)
    sweep_dir = pathlib.Path(args.out) / name
    # A family is drawn per (algorithm, mechanism, authority) of the run. Most
    # runs have one; E6 has two algorithms and E8 two mechanisms, and each of
    # those gets its own subfolder named by what distinguishes it.
    combos = sorted({(c.algo, c.mechanism, "matched" if c.matched_authority else "free")
                     for c in spec.cells})
    wanted = [c for c in combos
              if args.algo in (None, c[0]) and args.mechanism in (None, c[1])
              and args.authority in (None, c[2])]
    if not wanted:
        raise SystemExit(f"{name} has no cells with those options; it has {combos}")
    varies = [len({c[i] for c in combos}) > 1 for i in range(3)]
    for combo in wanted:
        filt = dict(zip(("algo", "mechanism", "authority"), combo))
        cells = load_cells(sweep_dir, **filt)
        if not cells:
            raise SystemExit(f"no cells matching {filt} in {sweep_dir}")
        sub = "_".join(v for v, differs in zip(combo, varies) if differs)
        fig_dir = FIG / name / sub if sub else FIG / name
        rows = None
        if args.baseline and "hover" in cells and combo == ("ppo", "blade", "free"):
            d = cells["hover"]
            n = int(d["eval_envs"]) if "eval_envs" in d else spec.eval_envs
            print(f"[{name}] classical baseline on hover, {n} envs")
            rows = baseline_rows(d["alphas"], n)
        paths = all_figures(sweep_dir, fig_dir, baseline_rows=rows, **filt)
        for p in paths:
            print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
