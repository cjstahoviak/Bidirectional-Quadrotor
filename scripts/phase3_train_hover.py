"""Phase 3 gate: PPO learns hover, end-to-end jitted, vmappable over seeds.

Runs a single-seed training at the requested budget, evaluates the result
deterministically, then a multi-seed vmapped run at a reduced budget to
demonstrate seed-parallel training and measure aggregate throughput.

Writes ``docs/figures/phase3_hover_ppo.png`` and prints the gate verdict.

Run: ``python scripts/phase3_train_hover.py [--timesteps N] [--alpha A]
[--seeds K] [--seed-timesteps N]``
"""

from __future__ import annotations

import argparse
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from bdquad.algos import PPOConfig, evaluate, make_train
from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.envs import HOVER, QuadEnv, default_env_params

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"

# dataviz reference palette (light surface), fixed slot order
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2 = "#0b0b0b", "#52514e"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=30_000_000)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--mechanism", default="blade")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed-timesteps", type=int, default=2_000_000)
    args = ap.parse_args()

    env = QuadEnv(HOVER)
    env_params = default_env_params(alpha=args.alpha, mechanism=args.mechanism)
    bias = hover_action(hover_omega(env_params.body, env_params.act), env_params.act)

    # ---------------------------------------------------------- single seed
    cfg = PPOConfig(total_timesteps=args.timesteps)
    train, net = make_train(cfg, env, env_params, bias)
    train_jit = jax.jit(train)

    print(f"single seed: {args.timesteps:,} steps, {cfg.num_updates} updates, "
          f"{cfg.num_envs} envs x {cfg.num_steps} steps/rollout, "
          f"alpha={args.alpha} {args.mechanism}, backend={jax.default_backend()}")
    t0 = time.perf_counter()
    out = train_jit(jax.random.PRNGKey(0))
    jax.block_until_ready(out)
    wall = time.perf_counter() - t0
    sps = args.timesteps / wall
    print(f"trained in {wall:.0f}s = {sps:,.0f} env-steps/s (incl. compile)")

    m = jax.tree.map(np.asarray, out["metrics"])
    steps_axis = (np.arange(cfg.num_updates) + 1) * cfg.batch_size
    q = max(cfg.num_updates // 4, 1)
    print("  entropy first/mid/last quarter: "
          f"{m['entropy'][:q].mean():.2f} / {m['entropy'][q:3*q].mean():.2f} / "
          f"{m['entropy'][-q:].mean():.2f}   (sigma per dim: "
          f"{np.exp(m['entropy'][-q:].mean()/4 - 0.5*(np.log(2*np.pi)+1)):.3f})")

    ev = evaluate(env, env_params, net, out["params"], jax.random.PRNGKey(100),
                  num_envs=256)
    print("\ndeterministic eval (256 envs, full horizon):")
    for k, v in ev.items():
        print(f"  {k:16s} {v:10.3f}")

    # -------------------------------------------------------- vmapped seeds
    cfg_s = PPOConfig(total_timesteps=args.seed_timesteps)
    train_s, _ = make_train(cfg_s, env, env_params, bias)
    seeds = jax.random.split(jax.random.PRNGKey(7), args.seeds)
    t0 = time.perf_counter()
    out_s = jax.jit(jax.vmap(train_s))(seeds)
    jax.block_until_ready(out_s)
    wall_s = time.perf_counter() - t0
    agg = args.seeds * args.seed_timesteps / wall_s
    m_s = jax.tree.map(np.asarray, out_s["metrics"])
    finals = m_s["ep_return"][:, -5:].mean(axis=1)
    print(f"\n{args.seeds} vmapped seeds x {args.seed_timesteps:,} steps: "
          f"{wall_s:.0f}s = {agg:,.0f} aggregate env-steps/s")
    print(f"  final ep_return per seed: {np.round(finals, 1)}")

    # ---------------------------------------------------------------- figure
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
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.plot(steps_axis / 1e6, m["ep_return"], color=BLUE, lw=2)
    ax.set(xlabel="env steps [millions]", ylabel="episodic return",
           title="Training return (hover, single seed)")

    ax = axes[1]
    ax.plot(steps_axis / 1e6, m["ep_len"], color=BLUE, lw=2, label="episode length")
    ax.axhline(int(env_params.horizon), color=INK2, lw=1, ls=":")
    ax.annotate("horizon", (0.02, 0.93), xycoords="axes fraction",
                fontsize=9, color=INK2)
    ax.set(xlabel="env steps [millions]", ylabel="steps",
           title="Episode length")

    ax = axes[2]
    steps_s = (np.arange(cfg_s.num_updates) + 1) * cfg_s.batch_size / 1e6
    for i in range(args.seeds):
        ax.plot(steps_s, m_s["ep_return"][i], color=BLUE, lw=1.2,
                alpha=0.35 if i else 1.0)
    ax.set(xlabel="env steps [millions]", ylabel="episodic return",
           title=f"{args.seeds} seeds, vmapped (reduced budget)")

    fig.suptitle("")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "phase3_hover_ppo.png"
    fig.savefig(path, dpi=140)
    print(f"\nwrote {path}")

    # ------------------------------------------------------------------ gate
    ok = (ev["crash_frac"] <= 0.02 and ev["settled_pos_rmse"] < 0.25
          and ev["ep_len_mean"] > 0.95 * int(env_params.horizon))
    print(f"\nGATE {'PASSED' if ok else 'FAILED'}: "
          f"crash_frac={ev['crash_frac']:.3f} (<=0.02), "
          f"settled_pos_rmse={ev['settled_pos_rmse']:.3f} m (<0.25), "
          f"ep_len={ev['ep_len_mean']:.0f} (>950)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
