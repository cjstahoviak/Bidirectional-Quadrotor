"""Re-evaluate a finished sweep's saved policies with the current
``evaluate`` (more envs, more metrics) without retraining.

Each cell's ``.npz`` is rewritten in place: training curves, alphas, seeds
and budget are carried over; every ``eval_*`` key is replaced by the fresh
evaluation and ``eval_envs`` records the new resolution. The original file
is kept once as ``<cell>.npz.bak`` (never overwritten by a later rerun), so
the evaluation the sweep itself produced remains on disk.

Evaluation keys are the sweep's own (``PRNGKey(100_000 + seed)``, held out
from training and shared across alpha), so a re-evaluation differs from the
original only in env count and metric set, not in protocol.

Usage::

    python scripts/reeval_sweep.py --sweep e1 --budget 30 --out results [--eval-envs 4096]
"""

from __future__ import annotations

import argparse
import pathlib
import time

import jax
import numpy as np

from bdquad.algos.ppo import evaluate
from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.experiments import (
    SWEEPS, load_policies, make_algo, make_env, make_env_params, run_name,
)


def reeval_cell(npz_path: pathlib.Path, eval_envs: int, hist_bins: int):
    from bdquad.experiments.sweep import parse_cell_key

    k = parse_cell_key(npz_path.stem)
    task, algo, mech, variant = k["task"], k["algo"], k["mechanism"], k["variant"]
    matched = k["authority"] == "matched"
    d = dict(np.load(npz_path))
    pol = load_policies(npz_path.with_name(npz_path.stem + "_policies.msgpack"))
    alphas, seeds = d["alphas"], d["seeds"]
    n_a, n_s = len(alphas), len(seeds)
    timesteps = int(d["timesteps"])
    env = make_env(task)

    rows = []
    t0 = time.perf_counter()
    for ai, alpha in enumerate(alphas):
        p = make_env_params(task, float(alpha), mech, matched, variant)
        bias = tuple(float(b) for b in np.asarray(
            hover_action(hover_omega(p.body, p.act), p.act)))
        act = make_algo(algo, env, p, bias, timesteps).act
        for si, seed in enumerate(seeds):
            params = jax.tree.map(lambda x: x[ai * n_s + si], pol)
            rows.append(evaluate(
                env, p, None, params, jax.random.PRNGKey(100_000 + int(seed)),
                num_envs=eval_envs, act_fn=act, hist_bins=hist_bins,
            ))
    evals = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}

    bak = npz_path.with_suffix(".npz.bak")
    if not bak.exists():
        bak.write_bytes(npz_path.read_bytes())
    out = {k: v for k, v in d.items() if not k.startswith("eval_")}
    out["eval_envs"] = np.asarray(eval_envs)
    out.update({
        f"eval_{k}": v.reshape(n_a, n_s, *v.shape[1:]) for k, v in evals.items()
    })
    np.savez_compressed(npz_path, **out)
    print(f"  {npz_path.stem}: {n_a} alphas x {n_s} seeds re-evaluated at "
          f"{eval_envs} envs in {time.perf_counter() - t0:.0f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=list(SWEEPS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--budget", required=True, type=int,
                    help="training budget of the run, in millions of steps "
                         "(30 or 100)")
    ap.add_argument("--eval-envs", type=int, default=4096)
    ap.add_argument("--hist-bins", type=int, default=40)
    args = ap.parse_args()

    name = run_name(SWEEPS[args.sweep], args.budget * 1_000_000)
    sweep_dir = pathlib.Path(args.out) / name
    cells = sorted(sweep_dir.glob("*.npz"))
    if not cells:
        raise SystemExit(f"no cells in {sweep_dir}")
    print(f"[{name}] re-evaluating {len(cells)} cells")
    for f in cells:
        reeval_cell(f, args.eval_envs, args.hist_bins)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
