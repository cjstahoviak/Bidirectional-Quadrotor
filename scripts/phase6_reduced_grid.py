"""Phase 6 gate: the full experiment pipeline, validated on a reduced grid.

Four parts, in order of what they de-risk:

1. **E1a-reduced** -- hover x PPO x alpha {0, 0.5, 1} x 3 seeds at 30% budget,
   through the real sweep driver, summarised with the real statistics, drawn
   with the real figure code. This is the pipeline the GPU machine runs at
   full scale; only the spec differs.
2. **The alpha = 0 reachability check** (flagged when Phase 6 was planned):
   the reward and init distribution were tuned at alpha = 1, so verify a
   *unidirectional* vehicle can actually learn each task under them before
   the full grid is spent. Hover comes from part 1; track and intercept get
   single-seed direction probes.
3. **E2-reduced smoke** -- the matched-authority compile path (static
   per-alpha hover bias) runs end to end.
4. **E4 smoke** -- the robustness evaluations run on part 1's trained
   policies, previewing the rotor-failure-vs-alpha comparison.

Gate criteria are mechanical (files exist, everything finite, alpha = 0
*learns*); scientific observations are printed, never gated on -- at 30%
budget the numbers are mid-training and only directions are meaningful.

Run: ``python scripts/phase6_reduced_grid.py [--out results]``
"""

from __future__ import annotations

import argparse
import pathlib

import jax
import numpy as np

from bdquad.analysis import alpha_curves, summarize_sweep
from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.experiments import (
    E1A,
    E2,
    load_policies,
    make_algo,
    make_env,
    make_env_params,
    evaluate_perturbed,
    reduced,
    run_sweep,
)

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"


def probe(task: str, alpha: float, timesteps: int) -> dict:
    """Single-seed learning-direction probe: does return move up at alpha?"""
    env = make_env(task)
    p = make_env_params(task, alpha)
    bias = tuple(
        float(b)
        for b in np.asarray(hover_action(hover_omega(p.body, p.act), p.act))
    )
    bundle = make_algo("ppo", env, p, bias, timesteps)
    out = jax.jit(bundle.train)(jax.random.PRNGKey(0))
    m = jax.tree.map(np.asarray, out["metrics"])
    q = max(len(m["ep_return"]) // 4, 1)
    return {
        "first_q": float(m["ep_return"][:q].mean()),
        "last_q": float(m["ep_return"][-q:].mean()),
        "success_last_q": float(m["success_frac"][-q:].mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    failures: list[str] = []

    # ------------------------------------------------- 1. E1a-reduced sweep
    spec = reduced(
        E1A, alphas=(0.0, 0.5, 1.0), n_seeds=3, scale=0.3, chunk_size=9
    )
    spec = spec.__class__(**{**spec.__dict__, "cells": (spec.cells[0],)})  # hover only
    out = run_sweep(spec, args.out)
    rows = summarize_sweep(out)
    fig = alpha_curves(
        rows, FIG / "phase6_reduced_grid.png",
        title="Reduced-grid validation: hover, PPO, 30% budget, 3 seeds",
    )
    print(f"wrote {fig}")

    d = np.load(out / "hover__ppo__blade__free.npz")
    # Return only: task-specific metrics (reference acceleration, segment
    # time, impulse recovery) are NaN by design on tasks that lack them.
    if not all(np.isfinite(d[k]).all() for k in d.files if k.startswith("eval_return")):
        failures.append("non-finite eval returns in reduced sweep")

    # ---------------------------------------- 2. alpha = 0 reachability
    # Criteria are budget-RELATIVE. At a reduced budget the deterministic
    # policy is mid-training at every alpha (the first run of this gate
    # measured eval crash 0.71 at alpha=0 and 0.85 at alpha=1 at 20% budget
    # -- alpha=0 the *better* of the two), so absolute crash thresholds test
    # the budget, not reachability. Reachability = alpha=0 learns, and is not
    # collapsing relative to alpha=1 under the identical setup.
    print("\nalpha=0 reachability -- hover (from the sweep):")
    a0 = list(d["alphas"]).index(0.0)
    a1 = list(d["alphas"]).index(1.0)
    tr = d["train_ep_return"]
    q = max(tr.shape[-1] // 4, 1)
    hover_first = tr[a0, :, :q].mean()
    hover_last = tr[a0, :, -q:].mean()
    hover_last_a1 = tr[a1, :, -q:].mean()
    crash0 = d["eval_crash_frac"][a0].mean()
    crash1 = d["eval_crash_frac"][a1].mean()
    print(f"  training return {hover_first:.0f} -> {hover_last:.0f} "
          f"(alpha=1 reaches {hover_last_a1:.0f}); "
          f"eval crash_frac {crash0:.3f} vs alpha=1 {crash1:.3f}")
    if not (hover_last > hover_first + 50):
        failures.append("alpha=0 hover shows no learning")
    if hover_last < 0.5 * hover_last_a1:
        failures.append(
            f"alpha=0 hover collapses relative to alpha=1 "
            f"({hover_last:.0f} vs {hover_last_a1:.0f})"
        )
    if crash0 > crash1 + 0.3:
        failures.append(
            f"alpha=0 eval crash far above alpha=1 at equal budget "
            f"({crash0:.2f} vs {crash1:.2f})"
        )

    for task, steps in (("track", 6_000_000), ("intercept", 15_000_000)):
        r = probe(task, 0.0, steps)
        line = (f"  {task} @ alpha=0, {steps/1e6:.0f}M: return "
                f"{r['first_q']:.0f} -> {r['last_q']:.0f}")
        if task == "intercept":
            line += f", capture rate last quarter {r['success_last_q']:.2f}"
        print(line)
        if r["last_q"] <= r["first_q"]:
            failures.append(f"alpha=0 {task} shows no learning direction")

    # ------------------------------------------------- 3. E2-reduced smoke
    e2 = reduced(E2, alphas=(0.0, 1.0), n_seeds=1, scale=0.05)
    e2 = e2.__class__(**{**e2.__dict__, "cells": (e2.cells[0],)})
    out2 = run_sweep(e2, args.out)
    d2 = np.load(out2 / "hover__ppo__blade__matched.npz")
    if not np.isfinite(d2["eval_return_mean"]).all():
        failures.append("matched-authority smoke produced non-finite evals")
    print(f"\nE2 smoke (matched authority, 5% budget): eval return by alpha "
          f"{np.round(d2['eval_return_mean'][:, 0], 0)}")

    # --------------------------------------------------------- 4. E4 smoke
    print("\nE4 smoke -- perturbed evaluation of the reduced-grid policies:")
    pol = load_policies(out / "hover__ppo__blade__free_policies.msgpack")
    env = make_env("hover")
    from bdquad.algos.ppo import ActorCritic

    n_seeds = len(d["seeds"])
    hdr = f"  {'':>8} " + "".join(f"{k:>12}" for k in
                                  ("nominal", "wind_2ms", "mass_p20", "rotor_out"))
    print(hdr + "   (crash_frac, seed 0, 30% budget)")
    for ai, aval in ((a0, 0.0), (a1, 1.0)):
        p_i = make_env_params("hover", aval)
        bias = tuple(float(b) for b in np.asarray(
            hover_action(hover_omega(p_i.body, p_i.act), p_i.act)))
        net = ActorCritic(action_dim=4, hidden=(128, 128), action_bias=bias,
                          init_log_std=-1.0)
        act = lambda pr, o: net.apply(pr, o)[0]
        params_i = jax.tree.map(lambda x: x[ai * n_seeds + 0], pol)
        pert = evaluate_perturbed(env, p_i, act, params_i,
                                  jax.random.PRNGKey(5), num_envs=64)
        row = "".join(f"{pert[k]['crash_frac']:>12.3f}" for k in
                      ("nominal", "wind_2ms", "mass_p20", "rotor_out"))
        print(f"  alpha={aval:3.1f} " + row)
        if not all(np.isfinite(v["return_mean"]) for v in pert.values()):
            failures.append(f"E4 produced non-finite values at alpha={aval}")

    # ------------------------------------------------------------- verdict
    if failures:
        print("\nGATE FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nGATE PASSED: pipeline end-to-end on the reduced grid; "
          "alpha=0 learns every task under the shared reward and init.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
