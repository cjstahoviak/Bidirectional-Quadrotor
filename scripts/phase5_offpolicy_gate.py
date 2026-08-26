"""Phase 5 gate, part 2: SAC and TD3 train stably and learn hover.

Off-policy algorithms are the "the effect is not algorithm-specific" check of
the study (E1b), so the bar here is stable learning to a competent hover, not
parity with PPO's converged score. Both use the same env, the same
hover-biased initialisation, and the same evaluation path as PPO.

Run: ``python scripts/phase5_offpolicy_gate.py [--timesteps N]``
"""

from __future__ import annotations

import argparse
import pathlib
import time

import jax
import numpy as np

from bdquad.algos import (
    SACConfig,
    TD3Config,
    evaluate,
    make_train_sac,
    make_train_td3,
    sac_act,
    td3_act,
)
from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.envs import HOVER, QuadEnv, default_env_params

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
BLUE, ORANGE, INK, INK2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def run(kind, timesteps):
    env = QuadEnv(HOVER)
    p = default_env_params(alpha=1.0)
    bias = hover_action(hover_omega(p.body, p.act), p.act)
    if kind == "sac":
        cfg = SACConfig(total_timesteps=timesteps)
        train, actor = make_train_sac(cfg, env, p, bias)
        act = sac_act(actor)
    else:
        cfg = TD3Config(total_timesteps=timesteps)
        train, actor = make_train_td3(cfg, env, p, bias)
        act = td3_act(actor)

    t0 = time.perf_counter()
    out = jax.jit(train)(jax.random.PRNGKey(0))
    jax.block_until_ready(out)
    wall = time.perf_counter() - t0
    m = jax.tree.map(np.asarray, out["metrics"])
    ev = evaluate(env, p, None, out["actor_params"], jax.random.PRNGKey(100),
                  num_envs=256, act_fn=act)
    print(f"\n{kind}: {timesteps:,} steps in {wall:.0f}s "
          f"({timesteps / wall:,.0f} steps/s)")
    for k, v in ev.items():
        print(f"  {k:20s} {v:10.3f}")
    return m, ev, cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    args = ap.parse_args()

    m_sac, ev_sac, cfg = run("sac", args.timesteps)
    m_td3, ev_td3, _ = run("td3", args.timesteps)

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

    def smooth(x, k=51):
        return np.convolve(x, np.ones(k) / k, mode="valid")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    steps = (np.arange(len(m_sac["ep_return"])) + 1) * cfg.num_envs / 1e6
    for m, color, label in ((m_sac, BLUE, "SAC"), (m_td3, ORANGE, "TD3")):
        y = smooth(m["ep_return"])
        ax.plot(steps[: len(y)], y, color=color, lw=2, label=label)
    ax.set(xlabel="env steps [millions]", ylabel="episodic return (smoothed)",
           title="Off-policy hover learning")
    ax.legend()
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "phase5_offpolicy_hover.png"
    fig.savefig(path, dpi=140)
    print(f"\nwrote {path}")

    def ok(ev):
        return ev["crash_frac"] <= 0.10 and ev["ep_len_mean"] > 0.85 * 1000

    good = ok(ev_sac) and ok(ev_td3)
    print(f"\nGATE {'PASSED' if good else 'FAILED'}: "
          f"sac crash={ev_sac['crash_frac']:.3f} len={ev_sac['ep_len_mean']:.0f}; "
          f"td3 crash={ev_td3['crash_frac']:.3f} len={ev_td3['ep_len_mean']:.0f} "
          f"(crash<=0.10, len>850)")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
