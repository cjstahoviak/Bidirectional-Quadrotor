"""Phase 5: track and intercept task semantics.

The properties pinned are the ones the experiment's validity rests on: the
track reference is self-consistent (analytic derivatives match the motion);
capture is a *successful* termination -- no bootstrap, no crash penalty, a
capture bonus, and a reported capture speed; a miss fails ordinarily; and the
fairness controls (shared obs structure, alpha-independent scales, identical
actuation costs) extend to the new tasks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.envs import (
    INTERCEPT,
    TRACK,
    WAYPOINTS,
    QuadEnv,
    default_env_params,
    task_env_params,
)
from bdquad.envs.tasks.intercept import InterceptTaskState
from bdquad.envs.tasks.track import track_reference

TRACK_ENV = QuadEnv(TRACK)
INT_ENV = QuadEnv(INTERCEPT)
WP_ENV = QuadEnv(WAYPOINTS)
X0 = jnp.zeros(17)  # a vehicle state for tasks whose step ignores it


# ------------------------------------------------------------------- track

def test_track_reference_derivatives_are_consistent():
    """Finite differences of the analytic position must match the analytic
    velocity and acceleration -- the reference cannot drift from itself."""
    key = jax.random.PRNGKey(0)
    p = task_env_params("track")
    ts = TRACK.reset(key, p)
    h = 1e-6
    for t in (0.0, 1.234, 7.9):
        t = jnp.asarray(t)
        pos_m, vel, acc = track_reference(ts.amp, ts.omega, ts.phase, t)
        pos_p, _, _ = track_reference(ts.amp, ts.omega, ts.phase, t + h)
        pos_mm, _, _ = track_reference(ts.amp, ts.omega, ts.phase, t - h)
        assert jnp.abs((pos_p - pos_mm) / (2 * h) - vel).max() < 1e-5
        assert jnp.abs((pos_p - 2 * pos_m + pos_mm) / h**2 - acc).max() < 1e-2


def test_track_step_advances_the_reference_exactly():
    p = task_env_params("track")
    ts = TRACK.reset(jax.random.PRNGKey(1), p)
    for _ in range(250):
        ts = TRACK.step(ts, X0, p)
    want, want_v, _ = track_reference(ts.amp, ts.omega, ts.phase, jnp.asarray(2.5))
    assert jnp.abs(ts.target_pos - want).max() < 1e-9
    assert jnp.abs(ts.target_vel - want_v).max() < 1e-9


def test_track_speed_is_bounded_by_config():
    p = task_env_params("track")
    cap = 2 * 3**0.5 * p.track.amp_max * p.track.omega_max  # 3-axis worst case
    keys = jax.random.split(jax.random.PRNGKey(2), 64)
    for k in keys[:8]:
        ts = TRACK.reset(k, p)
        t = jnp.linspace(0.0, 10.0, 500)
        _, vel, _ = jax.vmap(
            lambda ti: track_reference(ts.amp, ts.omega, ts.phase, ti)
        )(t)
        assert float(jnp.linalg.norm(vel, axis=-1).max()) <= cap + 1e-9


def test_track_uses_the_default_kernel_reward_and_relative_obs():
    """Perfectly riding the reference must score like a perfect hover."""
    p = task_env_params("track")
    obs, state = TRACK_ENV.reset(jax.random.PRNGKey(3), p)
    # position error block is relative: placing the vehicle ON the target
    # with matched velocity zeroes the error blocks
    x = state.x.at[0:3].set(state.task.target_pos).at[3:6].set(
        state.task.target_vel
    )
    state = state.replace(x=x)
    o = TRACK_ENV._obs(state, p)
    assert jnp.abs(o[:6]).max() < 1e-9


# --------------------------------------------------------------- intercept

def equilibrium_intercept_params(**kw):
    p = task_env_params("intercept", **kw)
    return p.replace(init=p.init.replace(
        pos_scale=0.0, vel_scale=0.0, max_tilt=0.0, max_yaw=0.0,
        rate_scale=0.0, rotor_scale=0.0,
    ))


def _place(state, pos, vel=None):
    x = state.x.at[0:3].set(jnp.asarray(pos))
    if vel is not None:
        x = x.at[3:6].set(jnp.asarray(vel))
    return state.replace(x=x)


def test_capture_is_success_not_crash():
    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(0), p)
    # teleport the vehicle just outside capture range, closing fast
    tgt = state.task.target_pos
    state = _place(state, tgt - jnp.array([0.21, 0.0, 0.0]),
                   state.task.target_vel + jnp.array([3.0, 0.0, 0.0]))
    _, _, r, done, info = INT_ENV.step(jax.random.PRNGKey(1), state,
                                       state.prev_action, p)
    assert bool(done) and bool(info["success"]) and bool(info["terminated"])
    assert not bool(info["truncated"])
    assert float(r) > p.intercept.capture_bonus * 0.9  # bonus, no crash penalty
    assert abs(float(info["capture_speed"]) - 3.0) < 0.15
    assert float(info["discount"]) == 0.0  # success is a true terminal


def test_miss_terminates_as_ordinary_failure():
    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(2), p)
    # teleport the vehicle beyond the arena (relative to the target)
    state = _place(state, state.task.target_pos
                   + jnp.array([p.term.pos + 1.0, 0.0, 0.0]))
    _, _, r, done, info = INT_ENV.step(jax.random.PRNGKey(3), state,
                                       state.prev_action, p)
    assert bool(done) and bool(info["terminated"])
    assert not bool(info["success"])
    assert float(r) < 0.0  # crash penalty applies to a miss
    assert float(info["capture_speed"]) == 0.0


def test_closing_speed_shaping_has_the_right_sign():
    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(4), p)
    tgt, tv = state.task.target_pos, state.task.target_vel
    toward = _place(state, jnp.zeros(3), tv + 2.0 * tgt / jnp.linalg.norm(tgt))
    away = _place(state, jnp.zeros(3), tv - 2.0 * tgt / jnp.linalg.norm(tgt))
    _, _, r_to, _, _ = INT_ENV.step(jax.random.PRNGKey(5), toward,
                                    toward.prev_action, p)
    _, _, r_aw, _, _ = INT_ENV.step(jax.random.PRNGKey(5), away,
                                    away.prev_action, p)
    assert float(r_to) > float(r_aw)


def test_intercept_vehicle_spawns_near_origin_not_target():
    p = task_env_params("intercept")
    keys = jax.random.split(jax.random.PRNGKey(6), 256)
    _, states = jax.vmap(INT_ENV.reset, (0, None))(keys, p)
    d_origin = jnp.linalg.norm(states.x[:, 0:3], axis=1)
    d_target = jnp.linalg.norm(states.x[:, 0:3] - states.task.target_pos, axis=1)
    assert float(d_origin.max()) < 2.5
    assert float(d_target.min()) > p.intercept.spawn_r_min - 2.5
    # and no episode is born captured or born out of bounds
    assert float(d_target.min()) > p.intercept.r_capture
    assert float(d_target.max()) < p.term.pos


def test_intercept_target_flies_a_straight_line():
    p = task_env_params("intercept")
    ts = INTERCEPT.reset(jax.random.PRNGKey(7), p)
    p0, v0 = ts.target_pos, ts.target_vel
    for _ in range(300):
        ts = INTERCEPT.step(ts, X0, p)
    assert jnp.abs(ts.target_pos - (p0 + 3.0 * v0)).max() < 1e-9
    assert jnp.array_equal(ts.target_vel, v0)


def test_intercept_actuation_costs_match_the_default_reward():
    """The fairness controls (D10) must be identical across tasks: same
    action, action-rate and power weights as the kernel reward."""
    from bdquad.envs.rewards import reward_terms

    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(8), p)
    a1 = jnp.array([0.9, -0.4, 0.6, 0.1])
    a0 = state.prev_action
    f = jnp.zeros((), bool)

    r_base = INTERCEPT.reward(state.x, a0, a0, state.task, f, f, p)
    r_act = INTERCEPT.reward(state.x, a1, a0, state.task, f, f, p)
    terms0 = reward_terms(state.x, a0, a0, state.task, f, f, p)
    terms1 = reward_terms(state.x, a1, a0, state.task, f, f, p)
    d_int = float(r_act - r_base)
    d_def = float(
        (terms1["action"] + terms1["action_rate"])
        - (terms0["action"] + terms0["action_rate"])
    )
    assert abs(d_int - d_def) < 1e-9


# ------------------------------------------------------- batch cleanliness

@pytest.mark.parametrize("task,name", [(TRACK, "track"), (INTERCEPT, "intercept"),
                                       (WAYPOINTS, "waypoints")])
@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_batched_random_rollout_is_clean(task, name, alpha):
    env = QuadEnv(task)
    p = task_env_params(name, alpha=alpha)
    n_envs, n_steps = 128, 200
    keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
    obs, state = jax.vmap(env.reset, (0, None))(keys, p)

    def step(carry, _):
        key, state = carry
        key, ka, ks = jax.random.split(key, 3)
        a = jax.random.uniform(ka, (n_envs, 4), minval=-1.0, maxval=1.0)
        obs, state, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
            jax.random.split(ks, n_envs), state, a, p
        )
        ok = jnp.isfinite(obs).all() & jnp.isfinite(r).all()
        return (key, state), (ok, state.t, done)

    (_, _), (ok, t_after, done) = jax.lax.scan(
        step, (jax.random.PRNGKey(1), state), None, length=n_steps
    )
    assert bool(ok.all())
    assert int(t_after[done].max(initial=0)) == 0


# ------------------------------------------------------- track demand (E2)

def _demand_params(g):
    from bdquad.experiments import make_env_params
    return make_env_params("track", 1.0, variant=f"demand{g:g}g")


def test_track_demand_peak_acceleration_is_exact_and_downward():
    """Every axis peaks at exactly a_req; on z the extreme is downward."""
    p = _demand_params(2.0)
    a_req = float(p.track.a_req)
    assert abs(a_req - 2.0 * 9.81) < 1e-6
    keys = jax.random.split(jax.random.PRNGKey(11), 64)
    ts = jax.vmap(TRACK.reset, (0, None))(keys, p)
    t = jnp.linspace(0.0, float(p.horizon * p.dt), 4001)
    _, _, acc = jax.vmap(
        lambda amp, om, ph: jax.vmap(
            lambda ti: track_reference(amp, om, ph, ti))(t)
    )(ts.amp, ts.omega, ts.phase)                      # [64, T, 3]
    peak = jnp.abs(acc).max(1)                          # [64, 3]
    assert jnp.allclose(peak, a_req, rtol=2e-2), peak
    down = (-acc[..., 2]).max(1)
    up = acc[..., 2].max(1)
    # the reset decides orientation on a 1024-point grid; on this finer grid a
    # near-symmetric reference can tip the other way by the grid error (~0.2%)
    assert bool((down >= up - 1e-2 * a_req).all()), "z extreme must be downward"
    assert jnp.allclose(down, a_req, rtol=2e-2)
    # and the frequency range is the demand one, amplitudes stay modest
    assert bool((ts.omega >= 3.0 - 1e-9).all() and (ts.omega <= 6.0 + 1e-9).all())
    assert float(jnp.abs(ts.amp).sum(-1).max()) < 5.0  # excursion bound per axis


def test_track_demand_zero_is_the_plain_reference():
    p = task_env_params("track")
    assert float(p.track.a_req) == 0.0
    keys = jax.random.split(jax.random.PRNGKey(12), 64)
    ts = jax.vmap(TRACK.reset, (0, None))(keys, p)
    assert bool((ts.amp >= p.track.amp_min - 1e-9).all())
    assert bool((ts.amp <= p.track.amp_max + 1e-9).all())


def test_variant_registry_and_cell_key_round_trip():
    import pytest as _pt
    from bdquad.experiments import Cell, cell_key, make_env_params, parse_cell_key
    from bdquad.experiments.registry import demand_of
    assert demand_of("demand1.5g") == 1.5 and demand_of("demand3g") == 3.0
    assert demand_of("") is None and demand_of("bogus") is None
    with _pt.raises(ValueError):
        make_env_params("track", 1.0, variant="bogus")
    c = Cell("track", "ppo", variant="demand1.5g")
    k = cell_key(c)
    assert k == "track__ppo__blade__free__demand1.5g"
    assert parse_cell_key(k)["variant"] == "demand1.5g"
    assert parse_cell_key("hover__ppo__blade__free")["variant"] == ""
    # alpha-independence of the reference: same key, same trajectory at any alpha
    p0 = make_env_params("track", 0.0, variant="demand2g")
    p1 = make_env_params("track", 1.0, variant="demand2g")
    t0 = TRACK.reset(jax.random.PRNGKey(3), p0)
    t1 = TRACK.reset(jax.random.PRNGKey(3), p1)
    assert jnp.array_equal(t0.amp, t1.amp) and jnp.array_equal(t0.phase, t1.phase)


def test_evaluate_reports_demand_split_on_track_only():
    """evaluate's reference-stratified keys are finite on track and NaN on
    hover; the infeasible fraction is >0 at 2 g and 0 at 0.5 g."""
    from bdquad.algos.ppo import evaluate
    from bdquad.dynamics.actuators import hover_action
    from bdquad.dynamics.params import hover_omega
    from bdquad.envs import HOVER, QuadEnv
    # equilibrium init: the constant hover action then holds the spawn point
    # for the whole horizon, so every env stays alive and sees the reference's
    # peak (from a tilted init it would drift out of the arena in ~2 s)
    still = dict(pos_scale=0.0, vel_scale=0.0, max_tilt=0.0, max_yaw=0.0,
                 rate_scale=0.0, rotor_scale=0.0)
    for g, want_inf in ((2.0, True), (0.5, False)):
        p = _demand_params(g)
        p = p.replace(init=p.init.replace(**still))
        a_h = hover_action(hover_omega(p.body, p.act), p.act)
        ev = evaluate(TRACK_ENV, p, None, None, jax.random.PRNGKey(5), num_envs=16,
                      act_fn=lambda _, o: jnp.broadcast_to(a_h, (o.shape[0], 4)))
        assert np.isfinite(ev["tilt_max_mean"]) and np.isfinite(ev["ref_acc_down_max"])
        assert abs(ev["ref_acc_down_max"] - float(p.track.a_req)) < 0.05 * float(p.track.a_req)
        assert (ev["infeasible_frac"] > 0) == want_inf
        assert np.isfinite(ev["err_rms_feasible"])
        assert np.isfinite(ev["err_rms_infeasible"]) == want_inf
    ph = task_env_params("hover")
    ph = ph.replace(init=ph.init.replace(**still))
    a_h = hover_action(hover_omega(ph.body, ph.act), ph.act)
    ev = evaluate(QuadEnv(HOVER), ph, None, None, jax.random.PRNGKey(5), num_envs=16,
                  act_fn=lambda _, o: jnp.broadcast_to(a_h, (o.shape[0], 4)))
    assert np.isnan(ev["ref_acc_down_max"]) and np.isnan(ev["err_rms_infeasible"])
    assert 0 <= ev["inverted_frac"] <= 1 and ev["tilt_max_mean"] >= 0


# --------------------------------------------------------------- waypoints

def equilibrium_waypoints_params(**kw):
    p = task_env_params("waypoints", **kw)
    return p.replace(init=p.init.replace(
        pos_scale=0.0, vel_scale=0.0, max_tilt=0.0, max_yaw=0.0,
        rate_scale=0.0, rotor_scale=0.0,
    ))


def test_waypoints_first_segment_is_isotropic_from_the_origin():
    """The first waypoint is a segment like every other: length in
    [seg_min, seg_max], isotropic direction (a quarter of segments in each
    of the up and down bins), from the origin where the vehicle spawns."""
    p = task_env_params("waypoints")
    keys = jax.random.split(jax.random.PRNGKey(20), 2048)
    _, states = jax.vmap(WP_ENV.reset, (0, None))(keys, p)
    tgt = states.task.target_pos
    r = jnp.linalg.norm(tgt, axis=1)
    assert float(r.min()) >= p.waypoints.seg_min - 1e-6
    assert float(r.max()) <= p.waypoints.seg_max + 1e-6
    u = tgt / r[:, None]
    assert float(jnp.abs(u.mean(0)).max()) < 0.06  # no preferred direction
    assert abs(float((u[:, 2] < -0.5).mean()) - 0.25) < 0.04
    assert abs(float((u[:, 2] > 0.5).mean()) - 0.25) < 0.04
    assert jnp.allclose(states.task.cur_cos, u[:, 2])
    assert int(states.task.count.max()) == 0
    assert float(jnp.linalg.norm(states.x[:, 0:3], axis=1).max()) < 2.5
    d = jnp.linalg.norm(tgt - states.x[:, 0:3], axis=1)
    assert float(d.min()) > p.waypoints.r_capture  # none born captured
    assert float(d.max()) < p.term.pos  # none born out of bounds


def test_waypoints_capture_teleports_and_does_not_terminate():
    p = equilibrium_waypoints_params()
    _, state = WP_ENV.reset(jax.random.PRNGKey(21), p)
    old = state.task.target_pos
    state = _place(state, old - jnp.array([0.1, 0.0, 0.0]))  # inside r_capture
    obs, s2, r, done, info = WP_ENV.step(jax.random.PRNGKey(22), state,
                                         state.prev_action, p)
    assert bool(info["captured"]) and not bool(info["success"])
    assert not bool(done) and float(info["discount"]) == 1.0
    assert float(r) > p.intercept.capture_bonus * 0.9
    assert int(s2.task.count) == 1
    assert int(s2.task.t_last) == int(s2.task.t) == 1
    d = s2.task.target_pos - old
    n = float(jnp.linalg.norm(d))
    assert p.waypoints.seg_min <= n <= p.waypoints.seg_max
    assert abs(float(s2.task.cur_cos) - float(d[2]) / n) < 1e-6
    assert float(jnp.linalg.norm(s2.task.target_pos - s2.x[0:3])) > p.waypoints.r_capture
    assert bool(jnp.isfinite(obs).all())
    _, s3, _, done3, info3 = WP_ENV.step(jax.random.PRNGKey(23), s2,
                                         s2.prev_action, p)
    assert not bool(info3["captured"]) and not bool(done3)
    assert int(s3.task.count) == 1 and int(s3.task.t_last) == 1


def test_waypoints_teleports_are_reproducible_from_the_reset_key():
    p = equilibrium_waypoints_params()

    def next_target(key):
        _, state = WP_ENV.reset(key, p)
        state = _place(state, state.task.target_pos)
        _, s2, _, _, info = WP_ENV.step(jax.random.PRNGKey(99), state,
                                        state.prev_action, p)
        assert bool(info["captured"])
        return s2.task.target_pos

    a = next_target(jax.random.PRNGKey(30))
    b = next_target(jax.random.PRNGKey(30))
    c = next_target(jax.random.PRNGKey(31))
    assert jnp.array_equal(a, b) and not jnp.array_equal(a, c)


def test_waypoints_reward_is_intercepts_with_a_still_target():
    """Same state, same action: the per-step reward equals intercept's for a
    still target (same shaping, same actuation costs); the bonus is paid per
    capture and the crash penalty on failure termination."""
    p = equilibrium_waypoints_params()
    _, state = WP_ENV.reset(jax.random.PRNGKey(40), p)
    a1 = jnp.array([0.5, -0.2, 0.3, 0.1])
    a0 = state.prev_action
    f, t = jnp.zeros((), bool), jnp.ones((), bool)
    ts_int = InterceptTaskState(target_pos=state.task.target_pos,
                                target_vel=jnp.zeros(3))
    r_wp = WAYPOINTS.reward(state.x, a1, a0, state.task, f, f, p)
    r_int = INTERCEPT.reward(state.x, a1, a0, ts_int, f, f, p)
    assert abs(float(r_wp - r_int)) < 1e-9
    r_cap = WAYPOINTS.reward(state.x, a1, a0, state.task.replace(captured=t), f, f, p)
    assert abs(float(r_cap - r_wp) - p.intercept.capture_bonus) < 1e-9
    r_crash = WAYPOINTS.reward(state.x, a1, a0, state.task, t, f, p)
    assert abs(float(r_wp - r_crash) - p.reward.crash) < 1e-9


def test_evaluate_counts_waypoints_and_splits_segment_time():
    """The classical controller flown at the waypoints captures several per
    episode; evaluate reports the count, segment times by elevation bin and
    the capture speed, and NaN for those keys on a task without waypoints."""
    from bdquad.algos.ppo import evaluate
    from bdquad.control import evaluate_classical
    from bdquad.dynamics.actuators import hover_action
    from bdquad.dynamics.params import hover_omega
    from bdquad.envs import HOVER

    p = task_env_params("waypoints")
    ev = evaluate_classical(WP_ENV, p, jax.random.PRNGKey(50), num_envs=8)
    assert ev["waypoints_mean"] > 1.0
    assert ev["success_frac"] == 0.0  # capture never terminates
    assert np.isfinite(ev["seg_time_mean"]) and ev["seg_time_mean"] > 0
    assert ev["capture_speed_mean"] > 0
    for k in ("seg_time_down", "seg_time_level", "seg_time_up"):
        assert np.isnan(ev[k]) or ev[k] > 0
    ph = task_env_params("hover")
    a_h = hover_action(hover_omega(ph.body, ph.act), ph.act)
    evh = evaluate(QuadEnv(HOVER), ph, None, None, jax.random.PRNGKey(5),
                   num_envs=4,
                   act_fn=lambda _, o: jnp.broadcast_to(a_h, (o.shape[0], 4)))
    assert np.isnan(evh["waypoints_mean"]) and np.isnan(evh["seg_time_down"])
