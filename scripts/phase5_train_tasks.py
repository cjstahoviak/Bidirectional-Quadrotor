"""Phase 5 gate, part 1: PPO learns track and intercept.

Trains PPO on each task at alpha = 1 and evaluates deterministically. The
track gate mirrors hover (survive + follow); the intercept gate is capture
rate. Writes ``docs/figures/phase5_tasks_ppo.png``.

Run: ``python scripts/phase5_train_tasks.py [--timesteps N]``
"""

from __future__ import annotations

import argparse
import pathlib
import time

import jax
import numpy as np

from bdquad.algos import PPOConfig, evaluate, make_train
from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.envs import INTERCEPT, TRACK, QuadEnv, task_env_params

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
BLUE, ORANGE, INK, INK2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def run(task, name, timesteps):
    env = QuadEnv(task)
    p = task_env_params(name, alpha=1.0)
    bias = hover_action(hover_omega(p.body, p.act), p.act)
    cfg = PPOConfig(total_timesteps=timesteps)
    train, net = make_train(cfg, env, p, bias)
    t0 = time.perf_counter()
    out = jax.jit(train)(jax.random.PRNGKey(0))
    jax.block_until_ready(out)
    wall = time.perf_counter() - t0
    m = jax.tree.map(np.asarray, out["metrics"])
    ev = evaluate(env, p, net, out["params"], jax.random.PRNGKey(100),
                  num_envs=256)
    print(f"\n{name}: {timesteps:,} steps in {wall:.0f}s "
          f"({timesteps / wall:,.0f} steps/s)")
    for k, v in ev.items():
        print(f"  {k:20s} {v:10.3f}")
    return m, ev, cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track-timesteps", type=int, default=30_000_000)
    # Intercept converges more slowly: at 30M the capture rate was still
    # climbing ~linearly (see the phase 5 notes in DECISIONS.md).
    ap.add_argument("--intercept-timesteps", type=int, default=75_000_000)
    args = ap.parse_args()

    m_tr, ev_tr, cfg = run(TRACK, "track", args.track_timesteps)
    m_in, ev_in, _ = run(INTERCEPT, "intercept", args.intercept_timesteps)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
        "grid.color": "#e5e4e0", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    steps_tr = (np.arange(len(m_tr["ep_return"])) + 1) * cfg.batch_size / 1e6
    steps_in = (np.arange(len(m_in["ep_return"])) + 1) * cfg.batch_size / 1e6
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(steps_tr, m_tr["ep_return"], color=BLUE, lw=2)
    axes[0].set(xlabel="env steps [millions]", ylabel="episodic return",
                title="Track: training return")

    axes[1].plot(steps_in, m_in["ep_return"], color=BLUE, lw=2)
    axes[1].set(xlabel="env steps [millions]", ylabel="episodic return",
                title="Intercept: training return")

    axes[2].plot(steps_in, m_in["success_frac"] * 100, color=BLUE, lw=2)
    axes[2].set(xlabel="env steps [millions]", ylabel="captures [% of episodes]",
                title="Intercept: capture rate")

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "phase5_tasks_ppo.png"
    fig.savefig(path, dpi=140)
    print(f"\nwrote {path}")

    # Settled error is an RMSE over the last tenth of the horizon (DECISIONS
    # D33), which a few unsettled envs dominate: the ten alpha = 1 seeds of
    # E1a's track cell span 0.10-0.50 m. 0.6 m passes every one of them and
    # still fails a policy that does not track (the target wanders +-2.4 m).
    ok_track = (ev_tr["crash_frac"] <= 0.05
                and ev_tr["settled_pos_rmse"] < 0.6
                and ev_tr["ep_len_mean"] > 0.9 * 1000)
    ok_int = ev_in["success_frac"] >= 0.80
    print(f"\nGATE {'PASSED' if ok_track and ok_int else 'FAILED'}: "
          f"track crash={ev_tr['crash_frac']:.3f} (<=0.05) "
          f"settled={ev_tr['settled_pos_rmse']:.3f} m (<0.6); "
          f"intercept success={ev_in['success_frac']:.3f} (>=0.80)")
    return 0 if ok_track and ok_int else 1


if __name__ == "__main__":
    raise SystemExit(main())
