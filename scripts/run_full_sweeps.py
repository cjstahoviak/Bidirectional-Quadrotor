"""Run the paper's experiment grids (E1a, E1b, E2, E3) and the analyses.

This is the GPU-machine entry point. Each sweep resumes nothing -- rerunning
overwrites its own directory -- but sweeps are independent, so run them in
any order or subset. After the sweeps, ``--analyze`` summarises whatever is
present and draws the headline figures; ``--e4`` runs the eval-only
robustness suite on E1a's saved policies.

Examples::

    python scripts/run_full_sweeps.py --sweeps e1a --out results
    python scripts/run_full_sweeps.py --sweeps e1b e2 e3 --out results
    python scripts/run_full_sweeps.py --analyze --e4 --out results

Rough budgets (env steps, free-authority grids):
  e1a  6 alphas x {30M, 30M, 75M} x 10 seeds  = 8.1B
  e1b  3 alphas x {2-8M} x 2 algos x 10 seeds = 0.8B
  e2   3 alphas x {30M, 30M, 75M} x 10 seeds  = 4.05B
  e3   3 alphas x 30M x 2 mechanisms x 10 seeds = 1.8B
At >= 1M env-steps/s aggregate on a desktop GPU this is hours, not weeks.
Chunk sizes are conservative; raise them if GPU memory allows.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from bdquad.analysis import alpha_curves, summarize_sweep
from bdquad.experiments import E1A, E1B, E2, E3, run_sweep

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
SWEEPS = {"e1a": E1A, "e1b": E1B, "e2": E2, "e3": E3}


def analyze(out_root: pathlib.Path):
    for name, spec in SWEEPS.items():
        d = out_root / spec.name
        if not d.exists():
            continue
        rows = summarize_sweep(d)
        fig = alpha_curves(
            rows, FIG / f"{spec.name}.png",
            title=f"{spec.name}: IQM with 95% stratified bootstrap CI, "
                  f"{spec.n_seeds} seeds",
            authority="matched" if name == "e2" else "free",
        )
        print(f"[{spec.name}] {len(rows)} summary rows -> {fig}")


def run_e4(out_root: pathlib.Path):
    """Eval-only robustness on E1a's saved policies (nominal, wind, mass,
    rotor-out), written to <out>/e4_robustness.json."""
    import jax

    from bdquad.algos.ppo import ActorCritic
    from bdquad.dynamics.actuators import hover_action
    from bdquad.dynamics.params import hover_omega
    from bdquad.experiments import (
        evaluate_perturbed,
        load_policies,
        make_env,
        make_env_params,
    )

    sweep_dir = out_root / E1A.name
    results = []
    for task in ("hover", "track", "intercept"):
        pol_path = sweep_dir / f"{task}__ppo__blade__free_policies.msgpack"
        npz_path = sweep_dir / f"{task}__ppo__blade__free.npz"
        if not pol_path.exists():
            print(f"[e4] skipping {task}: {pol_path} not found")
            continue
        pol = load_policies(pol_path)
        d = np.load(npz_path)
        env = make_env(task)
        n_seeds = len(d["seeds"])
        for ai, alpha in enumerate(d["alphas"]):
            p = make_env_params(task, float(alpha))
            bias = tuple(float(b) for b in np.asarray(
                hover_action(hover_omega(p.body, p.act), p.act)))
            net = ActorCritic(action_dim=4, hidden=(128, 128),
                              action_bias=bias, init_log_std=-1.0)
            act = lambda pr, o: net.apply(pr, o)[0]
            for s in range(n_seeds):
                params = jax.tree.map(lambda x: x[ai * n_seeds + s], pol)
                pert = evaluate_perturbed(
                    env, p, act, params,
                    jax.random.PRNGKey(200_000 + s), num_envs=256,
                )
                for name, ev in pert.items():
                    results.append(
                        dict(task=task, alpha=float(alpha), seed=int(s),
                             perturbation=name, **ev)
                    )
        print(f"[e4] {task}: {len(d['alphas'])} alphas x {n_seeds} seeds done")
    (out_root / "e4_robustness.json").write_text(json.dumps(results, indent=1))
    print(f"[e4] wrote {out_root / 'e4_robustness.json'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="*", default=[], choices=list(SWEEPS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--e4", action="store_true")
    args = ap.parse_args()

    out_root = pathlib.Path(args.out)
    for name in args.sweeps:
        run_sweep(SWEEPS[name], out_root)
    if args.analyze or args.sweeps:
        analyze(out_root)
    if args.e4:
        run_e4(out_root)
    if not (args.sweeps or args.analyze or args.e4):
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
