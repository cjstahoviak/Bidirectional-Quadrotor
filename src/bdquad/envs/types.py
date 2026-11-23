"""Environment parameter and state containers.

All numeric containers are ``flax.struct`` pytrees so they can be traced,
`vmap`ped and swept. ``Task`` is a plain frozen dataclass of callables -- it
selects code paths, so it is static by construction and is closed over by the
environment rather than passed through ``jit``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import jax.numpy as jnp
from flax import struct
from jax import Array

from ..dynamics.params import ActuatorParams, BodyParams, alpha_config


@struct.dataclass
class RewardWeights:
    """Weights for the controller-free reward (DESIGN.md section 5, D9/D24).

    The tracking terms are **bounded positive kernels**, not quadratic
    penalties. The first quadratic-penalty-plus-alive-bonus formulation had a
    measured failure mode: expected per-step reward was negative over most of
    the initial-state distribution, which made early termination the
    return-maximising policy -- the trained agent crashed *sooner* than the
    untrained one. Positive kernels remove the incentive by construction:
    surviving anywhere earns more than dying, and reward still peaks at the
    target (the fine position kernel is locally quadratic there, so the
    LQR-like interpretation survives where it matters).

    The action and power costs are fairness controls for the alpha comparison
    (DECISIONS.md D10) and must not be zeroed to "help training" without
    recording a decision. Kernel widths are part of the task definition and
    are identical across alpha.
    """

    pos: float = 1.0
    pos_sigma: float = 0.8  # m; fine kernel, locally quadratic at the target
    pos_sigma_coarse: float = 4.0  # m; keeps gradient alive across the init ball
    vel: float = 0.25
    vel_sigma: float = 2.0  # m/s
    upright: float = 0.25
    rate: float = 5e-4
    action: float = 0.01
    action_rate: float = 0.02
    power: float = 0.05
    crash: float = 10.0

    @property
    def max_step_reward(self) -> float:
        """Upper bound on the per-step reward (all kernels at their peak)."""
        return self.pos + self.vel + self.upright


@struct.dataclass
class TerminationBounds:
    """True-termination bounds (distinct from time-limit truncation).

    Termination exists to bound the value target and to reset diverged
    episodes, not to express preference -- reward does that (D24). There is
    **no attitude clause** and **no ground plane** (D34): the 120-degree
    tilt clause ended intercept episodes in exactly the regime where reverse
    authority matters, and a ground at any height is a post-hoc threshold on
    the altitude-loss distribution that ``evaluate`` measures. ``pos`` is an
    arena radius about the target sized as a divergence guard (about two
    seconds of free fall), not a task bound. The observation's position
    scale is decoupled from it (``obs.POS_SCALE``).
    """

    pos: float = 20.0  # m, arena radius about the target (divergence guard)
    rate: float = 50.0  # rad/s


@struct.dataclass
class InitBounds:
    """Initial-state distribution.

    Attitude is *not* uniform on SO(3): the tilt is bounded by ``max_tilt``
    (rotation about a uniformly random axis by an angle drawn uniformly
    below it, which bounds body-z tilt by that angle) and yaw is separately
    uniform in ``[-max_yaw, max_yaw]``. The bound is the task's upset
    severity: the default is the hover reference level, and the ``upset120``
    / ``upset180`` variants widen it up to full inversion (D37).

    Rotor rates start near hover and are clipped into the alpha envelope, so
    the distribution is identical across alpha wherever the envelopes overlap.
    """

    pos_scale: float = 1.0  # m, Gaussian; clipped to 0.8 * term.pos
    vel_scale: float = 0.5  # m/s, Gaussian
    max_tilt: float = 1.0  # rad, uniform in [0, max_tilt]
    max_yaw: float = 3.141592653589793  # rad, uniform in [-max_yaw, max_yaw]
    rate_scale: float = 1.0  # rad/s, Gaussian
    rotor_scale: float = 100.0  # rad/s, Gaussian about hover, clipped to envelope


@struct.dataclass
class TrackConfig:
    """Sum-of-sinusoids reference for the track task (two harmonics/axis).

    Per-episode randomised amplitudes, frequencies and phases give a smooth,
    persistently-changing target with analytic velocity and acceleration --
    no per-step randomness, so trajectories are reproducible from the reset
    key alone. Peak per-axis speed is bounded by ``2 * amp_max * omega_max``.
    """

    amp_min: float = 0.2  # m
    amp_max: float = 1.2
    omega_min: float = 0.3  # rad/s
    omega_max: float = 2.0
    #: Demand variant (E5, D35). ``a_req > 0`` [m/s^2] keeps the drawn
    #: amplitudes as *shape* but rescales each axis so its peak acceleration
    #: over the horizon equals ``a_req`` exactly, and orients the vertical
    #: axis so its extreme is *downward* -- the direction a unidirectional
    #: vehicle cannot follow beyond 1 g. ``0`` is the E1a reference.
    a_req: float = 0.0


@struct.dataclass
class InterceptConfig:
    """Constant-velocity target; capture on proximity (DESIGN.md section 7).

    Capture is a purely geometric test -- no contact simulation. The relative
    speed at capture is reported (``info["capture_speed"]``) so the implied
    impulse is available as a metric.

    Reward shape: closing-speed shaping plus a proximity kernel and a capture
    bonus. The bonus must dominate the discounted value of shadowing the
    target without capturing (~ proximity_peak / (1 - gamma) ~ 100), or
    "hover next to it forever" outscores capture -- the D24 lesson applied
    in reverse.
    """

    r_capture: float = 0.2  # m
    spawn_r_min: float = 3.0  # m from origin
    spawn_r_max: float = 4.5
    speed_min: float = 0.5  # m/s
    speed_max: float = 2.5
    w_close: float = 0.3  # closing-speed shaping weight
    close_scale: float = 4.0  # m/s normalisation
    w_prox: float = 0.5
    prox_sigma: float = 1.0  # m
    capture_bonus: float = 200.0


@struct.dataclass
class WaypointsConfig:
    """Still target that teleports on capture (DESIGN.md section 7, D36).

    Each new waypoint is the captured one plus an isotropic random vector of
    length uniform in ``[seg_min, seg_max]``; the first is placed the same way
    from the origin, where the vehicle spawns. Capture is intercept's
    proximity test and the reward is intercept's (``InterceptConfig``
    weights) with the bonus paid per capture; the episode runs to the
    horizon, so the count is the score and time is priced by the horizon.
    """

    r_capture: float = 0.2  # m, intercept's
    seg_min: float = 2.0  # m
    seg_max: float = 6.0


@struct.dataclass
class ImpulseConfig:
    """One isotropic wrench impulse per episode (E7, D37).

    At a step drawn uniformly in ``[t_min, t_max]`` seconds the velocity
    jumps by ``dv`` along a random unit vector and the body rate by
    ``domega`` along another, in training and evaluation alike. The default
    magnitudes are zero, a no-op that leaves every other task untouched.
    The policy cannot observe the impulse before it lands -- it sees the
    resulting velocity and rate -- so the recovery is reactive by
    construction, and the draws come from the reset key, so they are the
    same at every alpha (the paired-seed protocol extends to them).
    """

    dv: float = 0.0  # m/s
    domega: float = 0.0  # rad/s
    t_min: float = 1.0  # s
    t_max: float = 8.0


@struct.dataclass
class EnvParams:
    body: BodyParams = struct.field(default_factory=BodyParams)
    act: ActuatorParams = struct.field(default_factory=ActuatorParams)
    reward: RewardWeights = struct.field(default_factory=RewardWeights)
    term: TerminationBounds = struct.field(default_factory=TerminationBounds)
    init: InitBounds = struct.field(default_factory=InitBounds)
    track: TrackConfig = struct.field(default_factory=TrackConfig)
    intercept: InterceptConfig = struct.field(default_factory=InterceptConfig)
    waypoints: WaypointsConfig = struct.field(default_factory=WaypointsConfig)
    impulse: ImpulseConfig = struct.field(default_factory=ImpulseConfig)
    dt: float = 0.01  # 100 Hz, undecimated: a reversal spans ~9 policy steps
    horizon: int = 1000  # 10 s episodes


@struct.dataclass
class EnvState:
    """Per-environment state. Unbatched; batching is `vmap` outside.

    ``t`` is the per-environment step counter -- the reference environment's
    single global clock is wrong under autoreset for any time-varying task
    (DECISIONS.md D14). ``prev_action`` feeds the action-rate penalty and the
    observation; at reset it is the hover action, so the first step carries no
    spurious action-rate cost.
    """

    x: Array  # (17,) physical state
    prev_action: Array  # (4,) last applied (clipped) action
    t: Array  # () int32 step counter
    task: Any  # task-specific state; must expose target_pos / target_vel
    imp_t: Array  # () int32, step at which this episode's impulse lands
    imp_dv: Array  # (3,) unit direction of the velocity impulse (ImpulseConfig)
    imp_dw: Array  # (3,) unit direction of the body-rate impulse


def _never_succeeds(task_state, x, params) -> Array:
    del task_state, params
    return jnp.zeros((), bool)


def _center_on_target(task_state) -> Array:
    return task_state.target_pos


def _never_captures(task_state) -> Array:
    del task_state
    return jnp.zeros((), bool)


@dataclasses.dataclass(frozen=True)
class Task:
    """A task is data plus pure callables; the env core never branches on
    task identity.

    ``reset(key, params) -> task_state``; ``step(task_state, x, params) ->
    task_state`` advances any time-varying reference by one dt given the
    vehicle's *new* physical state ``x`` (waypoints teleports on contact;
    the other tasks ignore it); ``obs``
    returns the task-specific observation block (may be empty). ``task_state``
    must expose ``target_pos`` and ``target_vel`` -- the shared relative-error
    interface that lets hover, track and intercept use one observation
    structure.

    ``success(task_state, x, params) -> bool`` is a task-defined *successful*
    termination (intercept's capture). It terminates the episode -- no value
    bootstrap, like any true terminal -- but is reported separately in
    ``info`` and never draws the crash penalty.

    ``captured(task_state) -> bool`` is a *non-terminal* capture event on
    this step (waypoints). The env core folds it, with ``success``, into
    ``info["captured"]`` and the reported capture speed; the episode goes on.

    ``reward`` overrides the default kernel reward when set; signature
    ``(x, action, prev_action, task_state, term_fail, success, params)``.

    ``vehicle_center(task_state) -> (3,)`` is where the *vehicle's* initial
    position distribution is centred. Hover and track centre on the target;
    intercept centres on the origin with the target spawned away from it.
    """

    name: str
    reset: Callable[[Array, EnvParams], Any]
    step: Callable[[Any, EnvParams], Any]
    obs: Callable[[Any, Array], Array]
    obs_dim: int
    success: Callable[[Any, Array, EnvParams], Array] = _never_succeeds
    reward: Callable | None = None
    vehicle_center: Callable[[Any], Array] = _center_on_target
    captured: Callable[[Any], Array] = _never_captures


def default_env_params(
    alpha: float = 1.0, mechanism: str = "blade", **overrides
) -> EnvParams:
    """EnvParams for one point on the alpha axis, defaults elsewhere."""
    return EnvParams(act=alpha_config(alpha, mechanism), **overrides)


def task_env_params(
    task_name: str, alpha: float = 1.0, mechanism: str = "blade", **overrides
) -> EnvParams:
    """Per-task EnvParams. One place, so experiment code cannot drift.

    Hover and track use the defaults. Intercept and waypoints tighten the
    initial position scatter around the origin spawn. (Intercept used to
    widen the relative arena to 8 m; since D34 every task shares the 20 m
    divergence guard.)
    """
    p = default_env_params(alpha, mechanism, **overrides)
    if task_name in ("intercept", "waypoints"):
        p = p.replace(init=p.init.replace(pos_scale=0.5))
    return p
