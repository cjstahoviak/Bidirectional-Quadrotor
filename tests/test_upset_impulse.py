"""E6/E7 (D37): the upset variants widen the initial state and nothing
else; the impulse lands once, with the configured magnitude, from draws
that are reproducible, isotropic, alpha-independent, and that leave the
pre-existing initial-state streams untouched; evaluate stratifies the
recovery by the impulse direction."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.dynamics.quaternion import q2R
from bdquad.dynamics.rigidbody import Q, V, WB
from bdquad.envs import HOVER, ImpulseConfig, QuadEnv, task_env_params
from bdquad.experiments import Cell, cell_key, make_env_params, parse_cell_key
from bdquad.experiments.registry import (
    IMPULSE_RATE_PER_DV, UPSET_LEVELS, apply_variant, impulse_of, upset_of,
)

ENV = QuadEnv(HOVER)
STILL = dict(pos_scale=0.0, vel_scale=0.0, max_tilt=0.0, max_yaw=0.0,
             rate_scale=0.0, rotor_scale=0.0)


def _rollout(p, key, n=1000):
    """Hover action throughout; returns per-step (v, wb, impulse flag)."""
    _, state = ENV.reset(key, p)
    a_h = hover_action(hover_omega(p.body, p.act), p.act)

    def step(carry, _):
        state, k = carry
        k, ks = jax.random.split(k)
        _, s2, _, done, info = ENV.step(ks, state, a_h, p)
        return (s2, k), (state.x[V], state.x[WB], info["impulse"], done)

    _, out = jax.lax.scan(step, (state, jax.random.PRNGKey(99)), None, n)
    return [np.asarray(o) for o in out]


# ------------------------------------------------------------------ upset

def test_upset_variants_widen_only_the_initial_state():
    base = task_env_params("hover")
    for name, want in UPSET_LEVELS.items():
        p = make_env_params("hover", 1.0, variant=name)
        for k, v in want.items():
            assert float(getattr(p.init, k)) == float(v)
        assert p.init.pos_scale == base.init.pos_scale
        assert p.reward == base.reward and p.term == base.term
        assert p.impulse.dv == 0.0
    assert upset_of("upset180")["max_tilt"] == math.pi
    assert upset_of("") is None and upset_of("upset90") is None


def test_upset180_reaches_inversion_and_no_episode_is_born_dead():
    p = make_env_params("hover", 0.0, variant="upset180")
    keys = jax.random.split(jax.random.PRNGKey(3), 2048)
    _, states = jax.vmap(ENV.reset, (0, None))(keys, p)
    cos_tilt = jax.vmap(q2R)(states.x[:, Q])[:, 2, 2]
    assert float(cos_tilt.min()) < -0.95  # inverted starts exist
    # rotation about a random axis by an angle in [0, 180 deg] bounds the
    # body-z tilt by the angle without being uniform in it (InitBounds):
    # about 30% of starts are past 90 deg, the median is ~60 deg
    assert 0.2 < float((cos_tilt < 0).mean()) < 0.4
    a_h = jnp.broadcast_to(hover_action(hover_omega(p.body, p.act), p.act), (2048, 4))
    _, _, _, done, info = jax.vmap(ENV.step, (0, 0, 0, None))(
        jax.random.split(jax.random.PRNGKey(4), 2048), states, a_h, p)
    assert not bool(info["terminated"].any())


# ---------------------------------------------------------------- impulse

def test_impulse_default_is_a_noop_and_leaves_the_init_streams_alone():
    p0 = task_env_params("hover")
    p1 = p0.replace(impulse=ImpulseConfig(dv=3.0, domega=6.0))
    assert p0.impulse.dv == 0.0 and p0.impulse.domega == 0.0
    keys = jax.random.split(jax.random.PRNGKey(5), 64)
    _, s0 = jax.vmap(ENV.reset, (0, None))(keys, p0)
    _, s1 = jax.vmap(ENV.reset, (0, None))(keys, p1)
    assert jnp.array_equal(s0.x, s1.x)  # same initial states either way
    assert jnp.array_equal(s0.imp_t, s1.imp_t)  # draws do not depend on magnitude
    v, wb, imp, done = _rollout(p0.replace(init=p0.init.replace(**STILL)),
                                jax.random.PRNGKey(6))
    assert not imp.any()  # no impulse event at zero magnitude
    assert np.abs(v).max() < 1e-3  # equilibrium hover stays put


def test_impulse_lands_once_with_the_configured_magnitude():
    p = task_env_params("hover")
    p = p.replace(init=p.init.replace(**STILL),
                  impulse=ImpulseConfig(dv=3.0, domega=6.0))
    v, wb, imp, done = _rollout(p, jax.random.PRNGKey(7))
    hits = np.flatnonzero(imp)
    assert len(hits) == 1
    t = int(hits[0])
    assert 100 <= t + 1 <= 800  # inside [t_min, t_max] in steps
    # v, wb recorded PRE-step: the jump shows between rows t and t + 1
    assert abs(np.linalg.norm(v[t + 1] - v[t]) - 3.0) < 0.05
    assert abs(np.linalg.norm(wb[t + 1] - wb[t]) - 6.0) < 0.3
    assert np.linalg.norm(v[t]) < 1e-2  # nothing happened before it


def test_impulse_draws_are_reproducible_isotropic_and_alpha_independent():
    keys = jax.random.split(jax.random.PRNGKey(8), 4096)
    p0 = make_env_params("hover", 0.0, variant="impulse4")
    p1 = make_env_params("hover", 1.0, variant="impulse4")
    _, s0 = jax.vmap(ENV.reset, (0, None))(keys, p0)
    _, s1 = jax.vmap(ENV.reset, (0, None))(keys, p1)
    assert jnp.array_equal(s0.imp_dv, s1.imp_dv) and jnp.array_equal(s0.imp_t, s1.imp_t)
    u = np.asarray(s0.imp_dv)
    assert np.allclose(np.linalg.norm(u, axis=1), 1.0, atol=1e-6)
    assert np.abs(u.mean(0)).max() < 0.05
    assert abs((u[:, 2] > 0.5).mean() - 0.25) < 0.03
    t = np.asarray(s0.imp_t)
    assert t.min() >= 100 and t.max() <= 800 and abs(t.mean() - 450) < 15
    _, s0b = ENV.reset(keys[0], p0)
    assert jnp.array_equal(s0b.imp_dv, s0.imp_dv[0])


def test_impulse_variant_registry_and_specs():
    from bdquad.experiments import E6, E7
    assert impulse_of("impulse4") == 4.0 and impulse_of("impulse2.5") == 2.5
    assert impulse_of("") is None and impulse_of("impulse") is None
    p = apply_variant(task_env_params("hover"), "impulse6")
    assert p.impulse.dv == 6.0 and p.impulse.domega == IMPULSE_RATE_PER_DV * 6.0
    c = Cell("hover", "ppo", variant="impulse4")
    assert parse_cell_key(cell_key(c))["variant"] == "impulse4"
    assert [c.variant for c in E6.cells] == ["", "upset120", "upset180"]
    assert [c.variant for c in E7.cells] == ["", "impulse2", "impulse4", "impulse6"]
    assert len(E6.alphas) == len(E7.alphas) == 6


def test_evaluate_stratifies_recovery_by_impulse_direction():
    """The classical controller recovers from a 4 m/s impulse: settle time,
    excursion and crash are finite per direction bin; plain hover gives NaN."""
    from bdquad.algos.ppo import evaluate
    from bdquad.control import evaluate_classical

    p = make_env_params("hover", 1.0, variant="impulse4")
    ev = evaluate_classical(ENV, p, jax.random.PRNGKey(9), num_envs=32)
    bins = ("down", "level", "up")
    assert sum(np.isfinite(ev[f"imp_excursion_{b}"]) for b in bins) >= 2
    for b in bins:
        if np.isfinite(ev[f"imp_excursion_{b}"]):
            assert ev[f"imp_excursion_{b}"] > 0.2  # a 4 m/s kick moves it
            assert 0.0 <= ev[f"imp_crash_{b}"] <= 1.0
        if np.isfinite(ev[f"imp_settle_{b}"]):
            assert ev[f"imp_settle_{b}"] >= 0.0
    assert ev["recovered_frac"] > 0.5
    ph = task_env_params("hover")
    ph = ph.replace(init=ph.init.replace(**STILL))
    a_h = hover_action(hover_omega(ph.body, ph.act), ph.act)
    evh = evaluate(ENV, ph, None, None, jax.random.PRNGKey(5), num_envs=4,
                   act_fn=lambda _, o: jnp.broadcast_to(a_h, (o.shape[0], 4)))
    assert all(np.isnan(evh[f"imp_settle_{b}"]) for b in bins)
