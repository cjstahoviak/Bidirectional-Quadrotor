"""Phase 0 gate: the JAX dynamics must reproduce the reference numpy env.

Three levels, deliberately separated so a failure localises:

1. :func:`test_derivative_matches_reference` -- the state derivative alone,
   at random states, to machine precision. Isolates the equations of motion.
2. :func:`test_controller_matches_reference` -- the geometric controller alone.
3. :func:`test_trajectory_matches_reference` -- closed loop, 10k Euler steps.
   Integrated, so it accumulates round-off; it catches ordering and state
   bookkeeping errors the pointwise checks cannot.

The trajectory check uses **Euler**, matching the reference integrator. RK4 is
the production choice and is verified separately in ``test_integrate.py``.

Once Phase 1 is signed off these tests and ``tests/reference/`` can be deleted.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.control.geometric import control as jax_control
from bdquad.dynamics.integrate import euler
from bdquad.dynamics.params import ActuatorParams, BodyParams
from bdquad.dynamics.rigidbody import f13

from .reference.quad_gym_quat import QuadGymQuat

N_SIMS = 16
INIT_SCALE = 0.3


@pytest.fixture
def ref_env():
    np.random.seed(12345)
    return QuadGymQuat(N_SIMS, init_scale=INIT_SCALE)


@pytest.fixture
def params():
    return BodyParams(), ActuatorParams()


def test_reference_env_is_undisturbed_by_stubbing(ref_env):
    """Guard: the vendored copy must not have been altered beyond the renderer."""
    assert ref_env.num_states == 13 and ref_env.num_actions == 4
    assert ref_env.term_pos_bound is None  # no resets during validation
    assert ref_env.dt == 0.01


def test_mixing_matrix_matches_reference(ref_env, params):
    from bdquad.dynamics.rigidbody import mixing_matrix

    got = np.asarray(mixing_matrix(*params))
    assert np.abs(got - ref_env.G1).max() < 1e-18


def test_derivative_matches_reference(ref_env, params):
    """State derivative at random states and random signed thrusts."""
    body, act = params
    rng = np.random.default_rng(7)
    for _ in range(8):
        x = rng.normal(scale=0.5, size=(N_SIMS, 13))
        x[:, 6:10] /= np.linalg.norm(x[:, 6:10], axis=-1, keepdims=True)
        u = rng.normal(scale=5.0, size=(N_SIMS, 4))  # signed: bidirectional

        ref_env.x = x[..., None].copy()
        want = ref_env.dynamics(u[..., None])[..., 0]
        got = np.asarray(f13(jnp.asarray(x), jnp.asarray(u), body, act))

        assert np.abs(got - want).max() < 1e-12


def test_controller_matches_reference(ref_env, params):
    body, act = params
    rng = np.random.default_rng(11)
    for _ in range(8):
        x = rng.normal(scale=0.5, size=(N_SIMS, 13))
        x[:, 6:10] /= np.linalg.norm(x[:, 6:10], axis=-1, keepdims=True)

        ref_env.x = x[..., None].copy()
        want = ref_env.control()[..., 0]
        got = np.asarray(jax_control(jnp.asarray(x), body, act))

        assert np.abs(got - want).max() < 1e-10


@pytest.mark.slow
@pytest.mark.parametrize("n_steps", [10_000])
def test_trajectory_matches_reference(ref_env, params, n_steps):
    """Closed-loop rollout with the geometric controller in the loop.

    The JAX side runs under ``lax.scan`` -- both because it is the form the
    training loop will use, and because an uncompiled 10k-step Python loop is
    far slower than the numpy reference it is being compared against.
    """
    body, act = params
    dt = ref_env.dt
    x0 = jnp.asarray(ref_env.get_state().copy())

    @jax.jit
    def rollout(x0):
        def step(x, _):
            u = jax_control(x, body, act)
            x = euler(lambda s: f13(s, u, body, act), x, dt)
            return x, x

        return jax.lax.scan(step, x0, None, length=n_steps)[1]

    jax_traj = np.asarray(rollout(x0))

    ref_traj = np.empty_like(jax_traj)
    for i in range(n_steps):
        ref_env.step(ref_env.control()[..., 0])
        ref_traj[i] = ref_env.get_state()

    assert np.all(np.isfinite(jax_traj))
    worst = np.abs(jax_traj - ref_traj).max()
    assert worst < 1e-9, f"max divergence over {n_steps} steps: {worst:.3e}"


def test_controller_stabilises_hover(ref_env, params):
    """Sanity: the ported loop actually flies, so the gate is not vacuous."""
    body, act = params
    x = jnp.asarray(ref_env.get_state().copy())
    for _ in range(2_000):
        u = jax_control(x, body, act)
        x = euler(lambda s: f13(s, u, body, act), x, ref_env.dt)
    assert jnp.linalg.norm(x[:, 0:3], axis=-1).max() < 1e-2
