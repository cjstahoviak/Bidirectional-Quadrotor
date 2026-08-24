"""Phase 2 exit gate: 4096 environments under a random policy.

Criteria (DESIGN.md section 8): no NaN anywhere, reward bounded, and correct
reset semantics (per-env clocks zeroed on done, alpha = 0 never spins a rotor
backwards). Also reports throughput.

Runs in float32 deliberately -- that is the training configuration, so this is
the numerically honest gate. The test suite covers the same semantics at
float64 with smaller batches.

Run: ``python scripts/phase2_env_gate.py [n_envs] [n_steps]``
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp

from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.dynamics.rigidbody import WR
from bdquad.envs import HOVER, QuadEnv, default_env_params
from bdquad.envs.types import InitBounds

CONFIGS = [(0.0, "blade"), (0.3, "blade"), (0.3, "rate"), (1.0, "blade")]


def run_random(env, params, n_envs, n_steps, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), n_envs)
    obs0, state0 = jax.vmap(env.reset, (0, None))(keys, params)

    def step(carry, _):
        key, state = carry
        key, ka, ks = jax.random.split(key, 3)
        a = jax.random.uniform(ka, (n_envs, 4), minval=-1.0, maxval=1.0)
        obs, state, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
            jax.random.split(ks, n_envs), state, a, params
        )
        stats = (
            jnp.isfinite(obs).all() & jnp.isfinite(r).all(),
            r.min(), r.max(),
            done.sum(),
            jnp.where(done, state.t, 1).max(),  # must stay <= 1... 0 where done
            state.x[:, WR].min(),
        )
        return (key, state), stats

    @jax.jit
    def rollout(state):
        return jax.lax.scan(step, (jax.random.PRNGKey(seed + 1), state), None,
                            length=n_steps)

    (_, _), stats = rollout(state0)  # compile + run
    jax.block_until_ready(stats)
    t0 = time.perf_counter()
    (_, _), stats = rollout(state0)
    jax.block_until_ready(stats)
    dt_wall = time.perf_counter() - t0

    ok, r_min, r_max, dones, t_at_done, wr_min = stats
    return {
        "finite": bool(ok.all()),
        "r_min": float(r_min.min()),
        "r_max": float(r_max.max()),
        "term_rate": float(dones.sum()) / (n_envs * n_steps),
        "clock_ok": int(t_at_done.max()) <= 1,
        "wr_min": float(wr_min.min()),
        "steps_per_s": n_envs * n_steps / dt_wall,
    }


def run_hover_sanity(env, params, n_envs=64):
    """Zero-noise init + hover action: every env must reach the horizon."""
    p = params.replace(init=InitBounds(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    keys = jax.random.split(jax.random.PRNGKey(2), n_envs)
    _, state = jax.vmap(env.reset, (0, None))(keys, p)
    a = jnp.broadcast_to(
        hover_action(hover_omega(p.body, p.act), p.act), (n_envs, 4)
    )

    def step(carry, _):
        key, state = carry
        key, ks = jax.random.split(key)
        _, state, _, done, info = jax.vmap(env.step, (0, 0, 0, None))(
            jax.random.split(ks, n_envs), state, a, p
        )
        return (key, state), (info["terminated"].any(), info["truncated"].sum())

    (_, _), (term, trunc) = jax.jit(
        lambda s: jax.lax.scan(step, (jax.random.PRNGKey(3), s), None,
                               length=int(p.horizon))
    )(state)
    return bool(~term.any()), int(trunc.sum()) == n_envs


def main() -> int:
    n_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    env = QuadEnv(HOVER)
    print(f"gate: {n_envs} envs x {n_steps} steps, random policy, "
          f"dtype={jnp.zeros(1).dtype}, backend={jax.default_backend()}\n")

    hdr = (f"| {'alpha':>5} | {'mech':>5} | {'finite':>6} | {'r_min':>9} "
           f"| {'r_max':>6} | {'term/step':>9} | {'clock':>5} | {'wr_min':>9} "
           f"| {'steps/s':>10} |")
    print(hdr)
    print("|" + "---|" * 9)

    failures = []
    for alpha, mech in CONFIGS:
        params = default_env_params(alpha=alpha, mechanism=mech)
        s = run_random(env, params, n_envs, n_steps)
        print(f"| {alpha:5.2f} | {mech:>5} | {str(s['finite']):>6} "
              f"| {s['r_min']:9.2f} | {s['r_max']:6.3f} | {s['term_rate']:9.4f} "
              f"| {str(s['clock_ok']):>5} | {s['wr_min']:9.1f} "
              f"| {s['steps_per_s']:10.0f} |")
        if not s["finite"]:
            failures.append(f"non-finite values at alpha={alpha} {mech}")
        if not s["clock_ok"]:
            failures.append(f"clock not zeroed on done at alpha={alpha} {mech}")
        if s["r_max"] > params.reward.max_step_reward + 1e-6:
            failures.append(f"reward above kernel peak at alpha={alpha} {mech}")
        if alpha == 0.0 and s["wr_min"] < -1e-3:
            failures.append(f"reverse rotation at alpha=0 ({s['wr_min']})")

    no_term, all_trunc = run_hover_sanity(env, default_env_params(1.0))
    print(f"\nhover sanity (equilibrium init, hover action, full horizon): "
          f"no terminations={no_term}, all truncate at horizon={all_trunc}")
    if not (no_term and all_trunc):
        failures.append("hover sanity failed")

    if failures:
        print("\nGATE FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nGATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
