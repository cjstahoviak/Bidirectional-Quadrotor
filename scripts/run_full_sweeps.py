"""Run the paper's experiment grids (E1a, E1b, E2, E3, E5-E8) and the analyses.

This is the GPU-machine entry point. Sweeps are independent, so run them in
any order or subset. Each one **resumes**: a cell whose results are already
in the target directory is skipped, so a crashed run continues from the
first unfinished cell -- and a rerun after a code or config change keeps the
old numbers unless ``--no-resume`` is passed or the directory is moved
aside. After the sweeps, ``--analyze`` summarises whatever is present and
draws the headline figures; ``--e4`` runs the eval-only robustness suite on
the saved policies of the directories given by ``--e4-dirs``.

Examples::

    python scripts/run_full_sweeps.py --sweeps e1a --out results
    python scripts/run_full_sweeps.py --sweeps e1b e2 e3 --out results
    python scripts/run_full_sweeps.py --analyze --e4 --out results
    python scripts/run_full_sweeps.py --steps 100000000 --sweeps e1a e6 e7 e8   # -> <name>_100m/
    python scripts/run_full_sweeps.py --scale 3.3333 --sweeps e1b            # -> <name>_x3.3333/
    python scripts/run_full_sweeps.py --e4 --e4-dirs results/e1a_alpha_sweep_100m --e4-envs 2048

Rough budgets (env steps, free-authority grids):
  e1a  6 alphas x {30M, 30M, 75M} x 10 seeds  = 8.1B
  e1b  3 alphas x {2-8M} x 2 algos x 10 seeds = 0.8B
  e2   3 alphas x {30M, 30M, 75M} x 10 seeds  = 4.05B
  e3   3 alphas x 30M x 2 mechanisms x 10 seeds = 1.8B
  e5   6 alphas x 30M x 4 demand levels x 10 seeds = 7.2B
  e6   6 alphas x 30M x 3 severities x 10 seeds = 5.4B  (upset recovery)
  e7   6 alphas x 30M x 4 cells x 10 seeds      = 7.2B  (impulse)
  e8   6 alphas x 30M x 10 seeds (waypoints)    = 1.8B
Measured on an RTX 4070 SUPER: ~5.5M env-steps/s for PPO cells, flat in
chunk size (DECISIONS D33), so a 6-alpha x 10-seed cell takes ~10 min at 30M
steps and ~23 min at 100M. Leave ``chunk_size`` at its default.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import time

import numpy as np

from bdquad.analysis import alpha_curves, summarize_sweep
from bdquad.experiments import E1A, E1B, E2, E3, E5, E6, E7, E8, run_sweep

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
SWEEPS = {"e1a": E1A, "e1b": E1B, "e2": E2, "e3": E3, "e5": E5, "e6": E6,
          "e7": E7, "e8": E8}


def budget_specs(names, steps: int | None, scale: float | None):
    """The specs to run, renamed when the budget is overridden so a rerun
    lands in its own directory: ``<name>_<N>m`` for a uniform ``--steps``,
    ``<name>_x<scale>`` for ``--scale``."""
    out = []
    for name in names:
        spec = SWEEPS[name]
        if steps:
            spec = dataclasses.replace(
                spec, name=f"{spec.name}_{steps // 1_000_000}m", timesteps=steps)
        elif scale:
            spec = dataclasses.replace(
                spec, name=f"{spec.name}_x{scale:g}", scale=scale)
        out.append(spec)
    return out


def analyze(out_root: pathlib.Path, specs=None):
    for spec in (specs or SWEEPS.values()):
        d = out_root / spec.name
        if not d.exists():
            continue
        rows = summarize_sweep(d)
        matched = all(c.matched_authority for c in spec.cells)
        fig = alpha_curves(
            rows, FIG / f"{spec.name}.png",
            title=f"{spec.name}: IQM with 95% stratified bootstrap CI, "
                  f"{spec.n_seeds} seeds",
            authority="matched" if matched else "free",
        )
        print(f"[{spec.name}] {len(rows)} summary rows -> {fig}")


def run_e4(sweep_dirs, num_envs: int = 2048, resume: bool = True):
    """Eval-only robustness (nominal, wind, mass, rotor-out) on every saved
    policy of the given sweep directories, written to
    ``<dir>/e4_robustness.json``. Any task or variant cell works: the env
    and policy are rebuilt from the cell key exactly as the sweep did."""
    import jax

    from bdquad.dynamics.actuators import hover_action
    from bdquad.dynamics.params import hover_omega
    from bdquad.experiments import (
        evaluate_perturbed, load_policies, make_algo, make_env, make_env_params,
        parse_cell_key,
    )

    for sweep_dir in map(pathlib.Path, sweep_dirs):
        if not sweep_dir.exists():
            print(f"[e4] skipping {sweep_dir}: not found")
            continue
        if resume and (sweep_dir / "e4_robustness.json").exists():
            print(f"[e4] {sweep_dir.name}: e4_robustness.json found, skipped (resume)")
            continue
        results = []
        for npz_path in sorted(sweep_dir.glob("*.npz")):
            meta = parse_cell_key(npz_path.stem)
            pol_path = sweep_dir / f"{npz_path.stem}_policies.msgpack"
            if not pol_path.exists():
                print(f"[e4] skipping {npz_path.stem}: no saved policies")
                continue
            pol = load_policies(pol_path)
            d = np.load(npz_path)
            env = make_env(meta["task"])
            matched = meta["authority"] == "matched"
            n_seeds = len(d["seeds"])
            t0 = time.perf_counter()
            for ai, alpha in enumerate(d["alphas"]):
                p = make_env_params(meta["task"], float(alpha), meta["mechanism"],
                                    matched, meta["variant"])
                bias = tuple(float(b) for b in np.asarray(
                    hover_action(hover_omega(p.body, p.act), p.act)))
                act = make_algo(meta["algo"], env, p, bias, int(d["timesteps"])).act
                for s in range(n_seeds):
                    params = jax.tree.map(lambda x: x[ai * n_seeds + s], pol)
                    pert = evaluate_perturbed(
                        env, p, act, params,
                        jax.random.PRNGKey(200_000 + int(d["seeds"][s])),
                        num_envs=num_envs,
                    )
                    for name, ev in pert.items():
                        results.append(dict(
                            task=meta["task"], variant=meta["variant"],
                            algo=meta["algo"], alpha=float(alpha),
                            seed=int(d["seeds"][s]), perturbation=name,
                            **{k: v for k, v in ev.items() if k != "omega_hist"},
                        ))
            print(f"[e4] {sweep_dir.name}/{npz_path.stem}: {len(d['alphas'])} alphas "
                  f"x {n_seeds} seeds x {len(pert)} perturbations in "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        out = sweep_dir / "e4_robustness.json"
        out.write_text(json.dumps(results, indent=1))
        print(f"[e4] wrote {out} ({len(results)} rows)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="*", default=[], choices=list(SWEEPS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=None,
                    help="uniform training budget for every cell (renames the "
                         "sweep directory to <name>_<N>m)")
    ap.add_argument("--scale", type=float, default=None,
                    help="multiply the registry budgets (renames to <name>_x<scale>)")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--e4", action="store_true")
    ap.add_argument("--e4-dirs", nargs="*", default=None,
                    help="sweep directories whose saved policies E4 evaluates "
                         "(default: <out>/e1a_alpha_sweep)")
    ap.add_argument("--e4-envs", type=int, default=2048)
    ap.add_argument("--no-resume", action="store_true",
                    help="retrain cells that already exist on disk")
    args = ap.parse_args()

    out_root = pathlib.Path(args.out)
    specs = budget_specs(args.sweeps, args.steps, args.scale)
    for spec in specs:
        run_sweep(spec, out_root, resume=not args.no_resume)
    if args.sweeps:
        analyze(out_root, specs)
    elif args.analyze:
        analyze(out_root)
    if args.e4:
        run_e4(args.e4_dirs or [out_root / E1A.name], args.e4_envs,
               resume=not args.no_resume)
    if not (args.sweeps or args.analyze or args.e4):
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
