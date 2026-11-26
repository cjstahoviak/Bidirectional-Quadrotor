"""Run the experiment grids (E1-E8) and the eval-only robustness suite (E9).

This is the GPU-machine entry point. An experiment is run at an explicit
training budget, and each (experiment, budget) pair is one run with its own
directory, ``<out>/<experiment>_<N>m/``. ``scripts/run_all.sh`` is the whole
pipeline; this script is its building block.

Runs are independent, so any order or subset works. Each one **resumes**: a
cell whose results are already in the run's directory is skipped, so a
crashed run continues from the first unfinished cell -- and a rerun after a
code or config change keeps the old numbers unless ``--no-resume`` is passed
or the directory is deleted. After training, the run is summarised and its
headline figure drawn; ``--analyze`` redoes that for every run on disk.
``--e9`` evaluates saved policies under wind, mass error and a rotor out.

Examples::

    python scripts/run_full_sweeps.py --sweeps e1 e2 --budget 30 --out results
    python scripts/run_full_sweeps.py --sweeps e7 e8 --budget 30 100 --out results
    python scripts/run_full_sweeps.py --e9 --out results
    python scripts/run_full_sweeps.py --analyze --out results

Env steps per run of 6 alphas x 10 seeds, at budget B per training run:
  e1  tasks              3 cells  = 180 B     e5  waypoints          1 cell   = 60 B
  e2  demand             4 cells  = 240 B     e6  algorithms (off-policy) 6 cells = 360 B
  e3  upset              3 cells  = 180 B     e7  matched authority  3 cells  = 180 B
  e4  impulse            4 cells  = 240 B     e8  mechanism          2 cells  = 120 B
Measured on an RTX 4070 SUPER: ~5.5M env-steps/s for PPO cells, flat in
chunk size (DECISIONS D33), so a PPO cell takes ~10 min at 30M steps and
~23 min at 100M. SAC/TD3 cells run at ~0.25M env-steps/s: ~2 h at 30M and
~7 h at 100M each.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from bdquad.analysis import alpha_curves, summarize_sweep
from bdquad.experiments import (
    BUDGETS, E9_SOURCES, SWEEPS, at_budget, run_sweep,
)

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"


def analyze(out_root: pathlib.Path, runs=None):
    """Summarise runs and draw their headline figures. ``runs`` defaults to
    every experiment at every standard budget that exists on disk."""
    if runs is None:
        runs = [at_budget(spec, b) for spec in SWEEPS.values() for b in BUDGETS]
    for run in runs:
        d = out_root / run.name
        if not d.exists():
            continue
        rows = summarize_sweep(d)
        if not rows:  # a run that has started but finished no cell yet
            continue
        matched = all(c.matched_authority for c in run.cells)
        fig = alpha_curves(
            rows, FIG / f"{run.name}.png",
            title=f"{run.name}: IQM with 95% stratified bootstrap CI, "
                  f"{run.n_seeds} seeds",
            authority="matched" if matched else "free",
        )
        print(f"[{run.name}] {len(rows)} summary rows -> {fig}")


def run_e9(sweep_dirs, num_envs: int = 2048, resume: bool = True):
    """Eval-only robustness (nominal, wind, mass, rotor-out) on every saved
    policy of the given sweep directories, written to
    ``<dir>/e9_robustness.json``. Any task or variant cell works: the env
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
            print(f"[e9] skipping {sweep_dir}: not found")
            continue
        if resume and (sweep_dir / "e9_robustness.json").exists():
            print(f"[e9] {sweep_dir.name}: e9_robustness.json found, skipped (resume)")
            continue
        results = []
        for npz_path in sorted(sweep_dir.glob("*.npz")):
            meta = parse_cell_key(npz_path.stem)
            pol_path = sweep_dir / f"{npz_path.stem}_policies.msgpack"
            if not pol_path.exists():
                print(f"[e9] skipping {npz_path.stem}: no saved policies")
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
            print(f"[e9] {sweep_dir.name}/{npz_path.stem}: {len(d['alphas'])} alphas "
                  f"x {n_seeds} seeds x {len(pert)} perturbations in "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        out = sweep_dir / "e9_robustness.json"
        out.write_text(json.dumps(results, indent=1))
        print(f"[e9] wrote {out} ({len(results)} rows)")



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="*", default=[], choices=list(SWEEPS))
    ap.add_argument("--budget", nargs="+", type=int, default=None,
                    help="training budget(s) per run, in millions of env "
                         "steps (the study uses 30 and 100); required with "
                         "--sweeps")
    ap.add_argument("--out", default="results")
    ap.add_argument("--analyze", action="store_true",
                    help="summarise and redraw the headline figure of every "
                         "run on disk")
    ap.add_argument("--e9", action="store_true",
                    help="eval-only robustness on saved policies")
    ap.add_argument("--e9-dirs", nargs="*", default=None,
                    help="run directories whose saved policies E9 evaluates "
                         f"(default: {', '.join(E9_SOURCES)} under --out)")
    ap.add_argument("--e9-envs", type=int, default=2048)
    ap.add_argument("--no-resume", action="store_true",
                    help="retrain cells that already exist on disk")
    args = ap.parse_args()
    if args.sweeps and not args.budget:
        ap.error("--sweeps needs --budget (millions of steps, e.g. 30 100)")

    out_root = pathlib.Path(args.out)
    runs = [at_budget(SWEEPS[name], b * 1_000_000)
            for b in (args.budget or []) for name in args.sweeps]
    for run in runs:
        run_sweep(run, out_root, resume=not args.no_resume)
    if runs:
        analyze(out_root, runs)
    elif args.analyze:
        analyze(out_root)
    if args.e9:
        run_e9(args.e9_dirs or [out_root / name for name in E9_SOURCES],
               args.e9_envs, resume=not args.no_resume)
    if not (args.sweeps or args.analyze or args.e9):
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
