"""PPO, end-to-end jitted, derived from the purejaxrl pattern.

The whole training run -- rollouts, GAE, minibatch updates, metrics -- is one
compiled program. ``make_train`` returns a pure ``train(rng)`` that can be
``jax.vmap``ped over seeds, which is what makes the study's >=10-seeds-per-cell
reporting affordable (DECISIONS.md D1).

Two deliberate departures from stock purejaxrl:

**Truncation-aware GAE.** Stock purejaxrl treats every ``done`` alike, which
silently bootstraps the *next episode's first* observation at time-limit
boundaries. Here the TD target uses the true successor observation exposed by
the environment::

    delta_t = r_t + gamma * V(final_obs_t) * (1 - terminated_t) - V(obs_t)

``final_obs`` is the true successor even at autoreset boundaries, so a
truncated episode bootstraps its terminal state's value while a genuinely
terminated one does not. The advantage recursion still resets at every done
(no credit flows across episode boundaries). This is the mechanics D13/D22
exist for. Cost: one extra batched critic pass per rollout.

**Hover-biased actor initialisation.** The actor's final layer is
near-zero-weight with its bias set to the hover action, which is identical at
every alpha by construction of the action encoding (D7). Every configuration
therefore starts training from the same physical condition -- hovering with
exploration noise around it -- instead of free-falling until the mean output
drifts up. Without D7's encoding this trick would itself be a confound; with
it, it is the fairness control.

Hyperparameter defaults are provisional pending the Phase 3 slice; the two
properties above are not.
"""

from __future__ import annotations

import dataclasses
from typing import Any, NamedTuple, Sequence

import flax.linen as nn
import jax
import numpy as np
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from jax import Array

from ..dynamics import quaternion as quat
from ..dynamics.actuators import omega_limits
from ..dynamics.rigidbody import Q, WR
from ..envs.obs import POS_SCALE
from ..envs.tasks.waypoints import elevation_bin

__all__ = [
    "PPOConfig",
    "ActorCritic",
    "compute_gae",
    "make_train",
    "evaluate",
    "gaussian_log_prob",
    "gaussian_entropy",
]

_LOG_2PI = 1.8378770664093453


def gaussian_log_prob(x: Array, mean: Array, log_std: Array) -> Array:
    """Diagonal Gaussian log-density, summed over the last axis."""
    z = (x - mean) / jnp.exp(log_std)
    return -0.5 * jnp.sum(z**2 + 2.0 * log_std + _LOG_2PI, axis=-1)


def gaussian_entropy(log_std: Array) -> Array:
    return jnp.sum(log_std + 0.5 * (_LOG_2PI + 1.0), axis=-1)


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs; state-independent learned log-std."""

    action_dim: int
    hidden: Sequence[int]
    action_bias: Sequence[float]  # hover action; identical across alpha (D7)
    init_log_std: float = -0.5

    @nn.compact
    def __call__(self, x: Array) -> tuple[Array, Array, Array]:
        ortho = nn.initializers.orthogonal

        a = x
        for h in self.hidden:
            a = nn.tanh(nn.Dense(h, kernel_init=ortho(jnp.sqrt(2.0)))(a))
        mean = nn.Dense(self.action_dim, kernel_init=ortho(0.01))(a)
        mean = mean + jnp.asarray(self.action_bias)

        log_std = self.param(
            "log_std",
            lambda _key, shape: jnp.full(shape, self.init_log_std),
            (self.action_dim,),
        )

        c = x
        for h in self.hidden:
            c = nn.tanh(nn.Dense(h, kernel_init=ortho(jnp.sqrt(2.0)))(c))
        value = nn.Dense(1, kernel_init=ortho(1.0))(c)

        return mean, log_std, value[..., 0]


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    """Defaults are the recipe validated on hover in Phase 3 (30M steps,
    single seed: eval return 94% of theoretical max, zero crashes, 4.5 cm
    settled error). Change them per-experiment, not here."""

    total_timesteps: int = 30_000_000
    num_envs: int = 1024
    num_steps: int = 32
    num_minibatches: int = 8
    update_epochs: int = 4
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 1e-3
    lr_floor_frac: float = 0.1  # anneal to this fraction of lr, not to zero
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = (128, 128)
    init_log_std: float = -1.0

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.batch_size

    @property
    def minibatch_size(self) -> int:
        return self.batch_size // self.num_minibatches


class Transition(NamedTuple):
    obs: Array
    action: Array
    log_prob: Array
    value: Array
    reward: Array
    terminated: Array
    done: Array
    final_obs: Array
    success: Array
    captured: Array  # terminal or non-terminal capture this step (info["captured"])
    ep_return_at_done: Array  # completed-episode return where done, else 0
    ep_len_at_done: Array


def compute_gae(
    reward: Array,
    value: Array,
    next_value: Array,
    terminated: Array,
    done: Array,
    gamma: float,
    lam: float,
) -> tuple[Array, Array]:
    """Truncation-aware GAE. All inputs ``(T, N)``; returns (advantages, targets).

    ``next_value`` is V(final_obs), the value of the *true* successor state.
    Termination zeroes the bootstrap; truncation keeps it; either resets the
    advantage recursion.
    """
    delta = reward + gamma * next_value * (1.0 - terminated) - value

    def scan_fn(gae, inputs):
        d, dn = inputs
        gae = d + gamma * lam * (1.0 - dn) * gae
        return gae, gae

    _, adv = jax.lax.scan(
        scan_fn, jnp.zeros_like(delta[0]), (delta, done), reverse=True
    )
    return adv, adv + value


def make_train(config: PPOConfig, env, env_params, action_bias):
    """Build the pure ``train(rng) -> {"params", "metrics"}`` function.

    ``action_bias`` is the hover action for these env params (see module
    docstring). The returned function is jit-compatible and vmappable over
    seeds.
    """
    network = ActorCritic(
        action_dim=env.action_dim,
        hidden=tuple(config.hidden),
        action_bias=tuple(float(b) for b in action_bias),
        init_log_std=config.init_log_std,
    )

    total_grad_steps = (
        config.num_updates * config.update_epochs * config.num_minibatches
    )
    if config.anneal_lr:
        # Anneal to a floor rather than zero: annealing to zero wastes the
        # tail of the budget (approx_kl was measured collapsing to ~0 there).
        lr = optax.linear_schedule(
            config.lr, config.lr * config.lr_floor_frac, total_grad_steps
        )
    else:
        lr = config.lr
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm), optax.adam(lr, eps=1e-5)
    )

    reset_batch = jax.vmap(env.reset, (0, None))
    step_batch = jax.vmap(env.step, (0, 0, 0, None))

    def train(rng: Array) -> dict[str, Any]:
        rng, k_net, k_reset = jax.random.split(rng, 3)
        params = network.init(k_net, jnp.zeros((1, env.obs_dim)))
        train_state = TrainState.create(
            apply_fn=network.apply, params=params, tx=tx
        )

        obs, env_state = reset_batch(
            jax.random.split(k_reset, config.num_envs), env_params
        )
        ep_ret = jnp.zeros(config.num_envs)
        ep_len = jnp.zeros(config.num_envs)

        runner = (train_state, env_state, obs, ep_ret, ep_len, rng)

        def _env_step(runner, _):
            train_state, env_state, obs, ep_ret, ep_len, rng = runner
            rng, k_act, k_step = jax.random.split(rng, 3)

            mean, log_std, value = network.apply(train_state.params, obs)
            noise = jax.random.normal(k_act, mean.shape)
            action = mean + jnp.exp(log_std) * noise
            log_prob = gaussian_log_prob(action, mean, log_std)

            next_obs, env_state, reward, done, info = step_batch(
                jax.random.split(k_step, config.num_envs),
                env_state,
                action,
                env_params,
            )

            ep_ret_now = ep_ret + reward
            ep_len_now = ep_len + 1.0
            t = Transition(
                obs=obs,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=reward,
                terminated=info["terminated"].astype(jnp.float32),
                done=done.astype(jnp.float32),
                final_obs=info["final_obs"],
                success=info["success"].astype(jnp.float32),
                captured=info["captured"].astype(jnp.float32),
                ep_return_at_done=jnp.where(done, ep_ret_now, 0.0),
                ep_len_at_done=jnp.where(done, ep_len_now, 0.0),
            )
            ep_ret = jnp.where(done, 0.0, ep_ret_now)
            ep_len = jnp.where(done, 0.0, ep_len_now)
            return (train_state, env_state, next_obs, ep_ret, ep_len, rng), t

        def _loss_fn(params, mb, adv, targets):
            mean, log_std, value = network.apply(params, mb.obs)
            log_prob = gaussian_log_prob(mb.action, mean, log_std)

            ratio = jnp.exp(log_prob - mb.log_prob)
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg1 = ratio * adv_n
            pg2 = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv_n
            policy_loss = -jnp.minimum(pg1, pg2).mean()

            v_clipped = mb.value + jnp.clip(
                value - mb.value, -config.clip_eps, config.clip_eps
            )
            value_loss = 0.5 * jnp.maximum(
                (value - targets) ** 2, (v_clipped - targets) ** 2
            ).mean()

            entropy = gaussian_entropy(log_std).mean()
            total = (
                policy_loss + config.vf_coef * value_loss - config.ent_coef * entropy
            )
            aux = {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "approx_kl": (mb.log_prob - log_prob).mean(),
                "clip_frac": (jnp.abs(ratio - 1.0) > config.clip_eps).mean(),
            }
            return total, aux

        def _update_step(runner, _):
            runner, traj = jax.lax.scan(
                _env_step, runner, None, length=config.num_steps
            )
            train_state, env_state, obs, ep_ret, ep_len, rng = runner

            # Value of the true successor of every transition (D22): this is
            # where truncation bootstrapping happens.
            flat_final = traj.final_obs.reshape(-1, traj.final_obs.shape[-1])
            _, _, next_value = network.apply(train_state.params, flat_final)
            next_value = next_value.reshape(config.num_steps, config.num_envs)

            adv, targets = compute_gae(
                traj.reward,
                traj.value,
                next_value,
                traj.terminated,
                traj.done,
                config.gamma,
                config.gae_lambda,
            )

            batch = jax.tree.map(
                lambda x: x.reshape(config.batch_size, *x.shape[2:]),
                (traj, adv, targets),
            )

            def _update_epoch(carry, _):
                train_state, rng = carry
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, config.batch_size)
                shuffled = jax.tree.map(lambda x: x[perm], batch)
                minibatches = jax.tree.map(
                    lambda x: x.reshape(
                        config.num_minibatches, config.minibatch_size, *x.shape[1:]
                    ),
                    shuffled,
                )

                def _update_minibatch(train_state, mb):
                    mb_traj, mb_adv, mb_targets = mb
                    (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                        train_state.params, mb_traj, mb_adv, mb_targets
                    )
                    return train_state.apply_gradients(grads=grads), aux

                train_state, aux = jax.lax.scan(
                    _update_minibatch, train_state, minibatches
                )
                return (train_state, rng), aux

            (train_state, rng), aux = jax.lax.scan(
                _update_epoch, (train_state, rng), None, length=config.update_epochs
            )

            n_eps = traj.done.sum()
            safe_n = jnp.maximum(n_eps, 1.0)
            metrics = {
                "ep_return": traj.ep_return_at_done.sum() / safe_n,
                "ep_len": traj.ep_len_at_done.sum() / safe_n,
                "n_episodes": n_eps,
                "term_frac": traj.terminated.sum() / safe_n,
                "success_frac": traj.success.sum() / safe_n,
                "captures_per_ep": traj.captured.sum() / safe_n,
                "reward_mean": traj.reward.mean(),
                **jax.tree.map(jnp.mean, aux),
            }
            runner = (train_state, env_state, obs, ep_ret, ep_len, rng)
            return runner, metrics

        runner, metrics = jax.lax.scan(
            _update_step, runner, None, length=config.num_updates
        )
        train_state = runner[0]
        return {"params": train_state.params, "metrics": metrics}

    return train, network


def evaluate(env, env_params, network, params, rng, num_envs: int = 128,
             act_fn=None, state_act_fn=None, settle_band: float = 0.15,
             hist_bins: int = 0):
    """Deterministic evaluation: mean action, no exploration, episodes masked
    after their first done so autoreset cannot contaminate the statistics.

    ``act_fn(params, obs) -> action`` overrides the default (the ActorCritic
    mean head), letting SAC/TD3 actors share this exact measurement path.
    ``state_act_fn(state) -> action`` instead drives the loop from the full
    ``EnvState`` (physical state plus task state, so a controller can follow
    the task's target), which is how the classical baseline shares it too.

    Beyond return and crash/success rates, this reports the DESIGN section 9
    metrics as per-episode means over the envs that are still alive at each
    step, using the *pre-step* state so autoreset never leaks in:

    * ``settled_pos_rmse``  RMS position error over the last tenth of the
      horizon, uncrashed envs (RMSE, not mean: the tail is the signal).
    * ``settle_time_mean``  seconds until the error last leaves
      ``settle_band``, over uncrashed envs that end inside the band.
    * ``power_mean`` / ``energy_total_mean``  the reward's rotor-power proxy
      ``sum|w|^3 / (4 w_norm^3)`` per alive step, and its episode sum
      (``w_norm`` is ``w_max`` except under matched authority, D40).
    * ``smooth_mean``  ``|a - a_prev|^2`` per alive step, in the reward's
      command units (D40).
    * ``rev_frac``  fraction of alive rotor-steps with ``w < 0``.
    * ``sat_lo_frac`` / ``sat_hi_frac``  fraction of alive rotor-steps within
      2% of ``w_max`` of the envelope floor / ceiling (the floor is ``0`` at
      alpha = 0 and ``-w_max`` under the blade mechanism otherwise), i.e.
      whether the alpha constraint is *binding*.
    * ``omega_min_mean``  episode minimum of ``w / w_max`` (most-reversed
      rotor), mean over envs.
    * ``alt_lost_*``  deepest dip below the *starting* altitude (m): mean,
      90th percentile, max over envs. ``crash_at_1m`` / ``crash_at_3m`` are
      the fraction of envs whose dip exceeds that height -- a ground plane
      applied after the fact (D34: the env has none).
    * ``excursion_max_mean``  episode maximum of position error, mean over
      envs (the arena is a divergence guard; this is the task-shaped view).
    * ``recovered_frac``  fraction of envs that end the horizon uncrashed
      and inside ``settle_band``.
    * ``tilt_mean`` / ``tilt_max_mean`` / ``inverted_frac``  body-z tilt from
      world-z in degrees (per alive step mean; per-episode max, mean over
      envs) and the fraction of alive steps past 90 degrees. Detects a
      policy that follows a >1 g downward demand by flipping.
    * ``ref_acc_down_max``, ``infeasible_frac``, ``err_rms_infeasible``,
      ``err_rms_feasible``  for tasks whose state carries ``target_acc``
      (track): the realised peak downward reference acceleration [m/s^2],
      the fraction of alive steps where it exceeds g (unreachable upright at
      alpha = 0), and RMS position error inside / outside those steps -- the
      E2 mechanism split. NaN for other tasks.
    * ``waypoints_mean``, ``seg_time_mean``, ``seg_time_down`` /
      ``seg_time_level`` / ``seg_time_up``  for tasks whose state carries a
      capture ``count`` (waypoints, D36): captures per episode, and seconds
      per completed segment overall and by the segment's elevation bin
      (``elevation_bin``: z-component below -0.5, within, above 0.5). NaN
      for other tasks. ``capture_speed_mean`` averages over every capture,
      terminal (intercept) or not.
    * ``imp_settle_{down,level,up}``, ``imp_excursion_{...}``,
      ``imp_crash_{...}``  when ``env_params.impulse`` has a nonzero
      magnitude (E4, D37): seconds from the impulse to the last exit of the
      settle band (envs that end inside it), the largest position error
      after the impulse (uncrashed envs), and the crash fraction, each by
      the impulse's vertical direction bin (``elevation_bin`` of the
      velocity impulse's unit z). NaN otherwise, and NaN for an empty bin.

    ``hist_bins > 0`` adds ``omega_hist``, an ``(hist_bins,)`` density of
    ``w / w_max`` on ``[-1, 1]`` over alive rotor-steps. It is an array, so
    only callers that can store one should ask for it.
    """
    if state_act_fn is not None:
        policy = lambda p_, o_, s_: state_act_fn(s_)
    else:
        if act_fn is None:
            act_fn = lambda p_, o_: network.apply(p_, o_)[0]
        policy = lambda p_, o_, s_: act_fn(p_, o_)
    horizon = int(env_params.horizon)
    dt = float(env_params.dt)
    w_max = env_params.act.omega_max
    w_norm = env_params.act.omega_norm  # the reward's normalisation (D40)
    scale_cmd = env_params.act.omega_ref is not None  # matched authority
    k_cmd = env_params.act.command_scale
    lo, hi = omega_limits(env_params.act)
    lo_n, hi_n = lo / w_max, hi / w_max
    edges = jnp.linspace(-1.0, 1.0, max(hist_bins, 1) + 1)
    g_abs = jnp.abs(env_params.body.gravity)
    ts0 = env.task.reset(jax.random.PRNGKey(0), env_params)
    has_acc = hasattr(ts0, "target_acc")
    has_wp = hasattr(ts0, "count")
    has_imp = (float(env_params.impulse.dv) > 0.0
               or float(env_params.impulse.domega) > 0.0)

    @jax.jit
    def _run(rng):
        k_reset, k_run = jax.random.split(rng)
        obs, state = jax.vmap(env.reset, (0, None))(
            jax.random.split(k_reset, num_envs), env_params
        )

        def step(carry, _):
            (rng, obs, state, ret, length, alive, crashed, succeeded, cap_v,
             w_min, hist, alt_lost, exc_max, tilt_max, tilt_sum, inv_cnt,
             ref_max, se_inf, n_inf, se_feas, n_feas, n_cap, seg_t, seg_n) = carry
            rng, k = jax.random.split(rng)
            action = policy(params, obs, state)
            a = jnp.clip(action, -1.0, 1.0)

            # pre-step rotor state and action rate: the reward's definitions
            w = state.x[:, WR] / w_max                          # [N, 4]
            power = (jnp.abs(state.x[:, WR] / w_norm) ** 3).sum(-1) / 4.0
            da = a - state.prev_action
            if scale_cmd:
                da = da * k_cmd
            da2 = (da ** 2).sum(-1)
            rev = (w < -1e-3).mean(-1)
            sat_lo = (w < lo_n + 0.02).mean(-1)
            sat_hi = (w > hi_n - 0.02).mean(-1)
            w_min = jnp.where(alive > 0.5, jnp.minimum(w_min, w.min(-1)), w_min)
            alt_lost = jnp.where(
                alive > 0.5, jnp.maximum(alt_lost, z0 - state.x[:, 2]), alt_lost
            )
            c_tilt = jax.vmap(quat.q2R)(state.x[:, Q])[:, 2, 2]
            tilt = jnp.degrees(jnp.arccos(jnp.clip(c_tilt, -1.0, 1.0)))
            tilt_max = jnp.where(alive > 0.5, jnp.maximum(tilt_max, tilt), tilt_max)
            tilt_sum = tilt_sum + tilt * alive
            inv_cnt = inv_cnt + (tilt > 90.0) * alive
            if has_acc:
                a_down = -state.task.target_acc[:, 2]
                ref_max = jnp.where(alive > 0.5, jnp.maximum(ref_max, a_down), ref_max)
                infeas = (a_down > g_abs) & (alive > 0.5)
            else:
                infeas = jnp.zeros_like(alive, dtype=bool)
            if has_wp:
                # the segment that a capture on THIS step would complete
                seg_s = (state.task.t + 1 - state.task.t_last).astype(jnp.float32) * dt
                seg_b = elevation_bin(state.task.cur_cos)
            if hist_bins:
                m4 = jnp.broadcast_to(alive[:, None], w.shape).ravel()
                hist = hist + jnp.histogram(w.ravel(), bins=edges, weights=m4)[0]

            obs, state, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
                jax.random.split(k, num_envs), state, action, env_params
            )
            ret = ret + r * alive
            length = length + alive
            first = alive > 0.5
            succeeded = succeeded | (info["success"] & first)
            cap = info["captured"] & first
            cap_v = cap_v + jnp.where(cap, info["capture_speed"], 0.0)
            n_cap = n_cap + cap
            if has_wp:
                seg_t = seg_t + jax.ops.segment_sum(
                    jnp.where(cap, seg_s, 0.0), seg_b, num_segments=3)
                seg_n = seg_n + jax.ops.segment_sum(
                    cap.astype(jnp.float32), seg_b, num_segments=3)
            crashed = crashed | (info["terminated"] & ~info["success"] & first)
            # position error of the true successor state, in metres
            pos_err = (
                jnp.linalg.norm(info["final_obs"][:, :3], axis=-1) * POS_SCALE
            )
            exc_max = jnp.where(alive > 0.5, jnp.maximum(exc_max, pos_err), exc_max)
            feas = (~infeas) & (alive > 0.5)
            se_inf = se_inf + jnp.where(infeas, pos_err ** 2, 0.0)
            n_inf = n_inf + infeas
            se_feas = se_feas + jnp.where(feas, pos_err ** 2, 0.0)
            n_feas = n_feas + feas
            out = (pos_err, alive, power, da2, rev, sat_lo, sat_hi)
            alive = alive * (1.0 - done)
            return (
                rng, obs, state, ret, length, alive, crashed, succeeded, cap_v,
                w_min, hist, alt_lost, exc_max, tilt_max, tilt_sum, inv_cnt,
                ref_max, se_inf, n_inf, se_feas, n_feas, n_cap, seg_t, seg_n,
            ), out

        z0 = state.x[:, 2]  # starting altitude, per env
        imp_t0 = state.imp_t.astype(jnp.float32)  # first episode's impulse step
        imp_bin = elevation_bin(state.imp_dv[:, 2])
        zeros = lambda: jnp.zeros(num_envs)
        init = (
            k_run, obs, state,
            zeros(), zeros(), jnp.ones(num_envs),
            jnp.zeros(num_envs, bool), jnp.zeros(num_envs, bool),
            zeros(),
            jnp.full(num_envs, jnp.inf),
            jnp.zeros(max(hist_bins, 1)),
            zeros(), zeros(),                       # alt_lost, exc_max
            zeros(), zeros(), zeros(),              # tilt_max, tilt_sum, inv_cnt
            zeros(), zeros(), zeros(), zeros(), zeros(),  # ref_max, se/n inf, se/n feas
            zeros(), jnp.zeros(3), jnp.zeros(3),    # n_cap, seg_t, seg_n (by bin)
        )
        (_, _, _, ret, length, _, crashed, succeeded, cap_v, w_min, hist,
         alt_lost, exc_max, tilt_max, tilt_sum, inv_cnt,
         ref_max, se_inf, n_inf, se_feas, n_feas, n_cap, seg_t, seg_n), (
            pos_err, alive, power, da2, rev, sat_lo, sat_hi
        ) = jax.lax.scan(step, init, None, length=horizon)

        # ---- per-episode aggregates over alive steps -------------------
        n_alive = jnp.maximum(alive.sum(0), 1.0)                 # [N]
        per_step = lambda x: (x * alive).sum(0) / n_alive
        ok = ~crashed
        n_ok = jnp.maximum(ok.sum(), 1.0)
        over_ok = lambda x: (x * ok).sum() / n_ok

        tail = slice(int(0.9 * horizon), None)
        tail_w = alive[tail] * ok[None, :]
        settled = jnp.sqrt(
            (pos_err[tail] ** 2 * tail_w).sum() / jnp.maximum(tail_w.sum(), 1.0)
        )
        settled = jnp.where(tail_w.sum() > 0, settled, jnp.nan)

        # settling time: last step outside the band, over uncrashed envs
        # that finish the horizon inside it
        t_idx = jnp.arange(horizon, dtype=jnp.float32)[:, None]
        outside = (pos_err > settle_band) & (alive > 0.5)
        t_last = jnp.where(outside, t_idx, -1.0).max(0)         # [N]
        ends_inside = ok & (alive[-1] > 0.5) & (pos_err[-1] <= settle_band)
        n_settle = jnp.maximum(ends_inside.sum(), 1.0)
        settle_t = jnp.where(
            ends_inside.any(),
            (((t_last + 1.0) * dt) * ends_inside).sum() / n_settle, jnp.nan,
        )

        n_capt = jnp.maximum(n_cap.sum(), 1.0)

        def seg_time(b):
            if not has_wp:
                return jnp.nan
            n = seg_n[b] if b is not None else seg_n.sum()
            t = seg_t[b] if b is not None else seg_t.sum()
            return jnp.where(n > 0, t / jnp.maximum(n, 1.0), jnp.nan)

        res = {
            "return_mean": ret.mean(),
            "return_iqm": jnp.mean(
                jnp.sort(ret)[num_envs // 4 : (3 * num_envs) // 4]
            ),
            "ep_len_mean": length.mean(),
            "crash_frac": crashed.mean(),
            "success_frac": succeeded.mean(),
            "capture_speed_mean": cap_v.sum() / n_capt,
            "waypoints_mean": n_cap.mean() if has_wp else jnp.nan,
            "seg_time_mean": seg_time(None),
            "seg_time_down": seg_time(0),
            "seg_time_level": seg_time(1),
            "seg_time_up": seg_time(2),
            "settled_pos_rmse": settled,
            "settle_time_mean": settle_t,
            "power_mean": per_step(power).mean(),
            "energy_total_mean": (power * alive).sum(0).mean(),
            "smooth_mean": per_step(da2).mean(),
            "rev_frac": per_step(rev).mean(),
            "sat_lo_frac": per_step(sat_lo).mean(),
            "sat_hi_frac": per_step(sat_hi).mean(),
            "omega_min_mean": over_ok(jnp.where(jnp.isfinite(w_min), w_min, 0.0)),
            "alt_lost_mean": alt_lost.mean(),
            "alt_lost_p90": jnp.quantile(alt_lost, 0.9),
            "alt_lost_max": alt_lost.max(),
            "crash_at_1m": (alt_lost > 1.0).mean(),
            "crash_at_3m": (alt_lost > 3.0).mean(),
            "excursion_max_mean": exc_max.mean(),
            "recovered_frac": ends_inside.mean(),
            "tilt_mean": (tilt_sum.sum() / jnp.maximum(alive.sum(), 1.0)),
            "tilt_max_mean": tilt_max.mean(),
            "inverted_frac": inv_cnt.sum() / jnp.maximum(alive.sum(), 1.0),
            "ref_acc_down_max": ref_max.mean() if has_acc else jnp.nan,
            "infeasible_frac": (n_inf.sum() / jnp.maximum(alive.sum(), 1.0))
            if has_acc else jnp.nan,
            "err_rms_infeasible": jnp.where(
                n_inf.sum() > 0, jnp.sqrt(se_inf.sum() / jnp.maximum(n_inf.sum(), 1.0)),
                jnp.nan) if has_acc else jnp.nan,
            "err_rms_feasible": jnp.where(
                n_feas.sum() > 0, jnp.sqrt(se_feas.sum() / jnp.maximum(n_feas.sum(), 1.0)),
                jnp.nan) if has_acc else jnp.nan,
        }
        if has_imp:
            # pos_err[i] is the state at time (i + 1) dt; the impulse lands at
            # time imp_t dt, so post-impulse rows are i + 1 >= imp_t
            post = (t_idx + 1.0 >= imp_t0[None, :]) & (alive > 0.5)
            post_exc = jnp.where(post, pos_err, 0.0).max(0)               # [N]
            imp_settle = jnp.maximum(t_last + 1.0 - imp_t0, 0.0) * dt      # [N]

            def by_bin(val, mask, b):
                sel = mask & (imp_bin == b)
                n = sel.sum()
                return jnp.where(n > 0, (val * sel).sum() / jnp.maximum(n, 1.0),
                                 jnp.nan)

            for b, name in enumerate(("down", "level", "up")):
                res[f"imp_settle_{name}"] = by_bin(imp_settle, ends_inside, b)
                res[f"imp_excursion_{name}"] = by_bin(post_exc, ok, b)
                res[f"imp_crash_{name}"] = by_bin(
                    crashed.astype(jnp.float32), jnp.ones_like(ok), b)
        else:
            for name in ("down", "level", "up"):
                for k in ("imp_settle", "imp_excursion", "imp_crash"):
                    res[f"{k}_{name}"] = jnp.nan
        if hist_bins:
            res["omega_hist"] = hist / jnp.maximum(hist.sum(), 1.0)
        return res

    out = jax.device_get(_run(rng))
    res = {k: float(v) for k, v in out.items() if k != "omega_hist"}
    if hist_bins:
        res["omega_hist"] = np.asarray(out["omega_hist"])
    return res
