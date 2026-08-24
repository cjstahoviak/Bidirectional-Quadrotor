"""Vectorized quadrotor environment with a geometric controller.

State (per sim, shape (13, 1)):
    [0:3]   p   - position, expressed in inertial frame
    [3:6]   v   - velocity wrt inertial, expressed in inertial frame
    [6:10]  q   - orientation quaternion (JPL, vector-first,
                  global-to-local) of body wrt inertial frame
    [10:13] wb  - angular velocity wrt inertial, expressed in body frame

Action (per sim, shape (4,)):
    Per-motor thrust in newtons. The target hardware supports both
    positive and negative thrust, so actions are unbounded and step()
    applies no clipping.

Reference:
    Sun, S., Romero, A., Foehn, P., Kaufmann, E., & Scaramuzza, D. (2022).
    A comparative study of nonlinear MPC and differential-flatness-based
    control for quadrotor agile flight.
    IEEE Transactions on Robotics, 38(6), 3357-3373.
"""

import numpy as np

from . import quaternions_numpy as quat


class RigidBodyRenderQuat:  # rendering is not vendored; unused in tests
    def __init__(self, n): self.n = n
    def render(self, x): raise NotImplementedError


EPS = np.finfo(np.float64).eps

class QuadGymQuat:
    """Vectorized quadrotor sim. See module docstring for state/action."""

    def __init__(self, 
                 n_sims, 
                 term_pos_bound=None, 
                 init_scale=1.0):
        # number of parallel sims
        self.n = n_sims
        self.init_scale = init_scale

        # early termination: sims whose position norm exceeds this
        # radius [m] are flagged done and reset. None (default)
        # disables it, preserving the previous run-to-horizon
        # behavior. Collection envs may enable it; eval envs must
        # leave it None so mid-rollout resets never corrupt eval
        # metrics.
        self.term_pos_bound = term_pos_bound
        self.one = np.ones((self.n,))
        self.zero = np.zeros((self.n,))
        self.zvec = np.array([[0.0], [0.0], [1.0]])
        self.render_vectorized = RigidBodyRenderQuat(self.n)

        # physical properties
        self.num_states = 13
        self.num_actions = 4
        self.m = 1  # mass [kg]
        self.J = np.array([
            [0.005,     0,      0],
            [0,     0.005,      0],
            [0,     0,      0.009]
        ])
        self.Jinv = np.linalg.inv(self.J)
        # motor: arm length [m], rotor placement angle [rad],
        # torque-to-thrust ratio, thrust coefficient, prop inertia
        self.l = 0.14
        self.beta = np.deg2rad(56)
        self.cq = 2.37e-8
        self.ct = 1.51e-6
        self.Ip = 0.0
        # motor mixing: [T; tau_x; tau_y; tau_z] = G1 @ motor_thrusts
        self.G1, self.G2 = self.g12()
        self.G1inv = np.linalg.inv(self.G1)
        self.g = -9.81  # gravity [m/s^2], z-up convention
        self.vw = np.zeros((3,))  # external wind velocity (inertial)
        self.kd = np.array([0.26, 0.28, 0.42])  # body-axis drag coeffs
        self.kh = 0.01  # quadratic vertical drag coeff
        self.dt = .01

        # NOTE: no actuator limits. The target hardware supports
        # bidirectional (positive and negative) per-motor thrust, so the
        # action space is intentionally unbounded.

        # geometric controller gains
        self.kr = 200.0  # attitude
        self.kw = 15     # body rate
        self.kp = 5.0    # position
        self.kv = 5.0    # velocity

        # LQR-like reward weighting on [ex, ev, eq_vec, ew] (12-dim)
        self.Q = np.identity(12)

        # state buffer and bookkeeping
        self.x = np.empty((self.n, self.num_states, 1))
        self.time = 0.0
        self.qdLast = np.empty((self.n, 4, 1))
        self.wdLast = np.empty((self.n, 3, 1))
        self.reset()

        # OpenAI Gym-style attribute
        self.num_inputs_num_outputs = self.num_states, self.num_actions

    def g12(self):
        """Build the motor mixing matrices.

        G1 maps the four motor thrusts to [total_thrust, tau_x, tau_y, tau_z].
        G2 captures the propeller gyroscopic moment (zero if Ip == 0).
        """
        lsinb = self.l * np.sin(self.beta)
        lcosb = self.l * np.cos(self.beta)
        cqt = self.cq / self.ct

        G1 = np.array([
            [1.0,    1.0,     1.0,    1.0],
            [lsinb, -lsinb,  -lsinb,  lsinb],
            [-lcosb, -lcosb,  lcosb,  lcosb],
            [cqt,   -cqt,     cqt,   -cqt],
        ])

        G2 = np.array([
            [0,        0,         0,        0],
            [0,        0,         0,        0],
            [0,        0,         0,        0],
            [self.Ip, -self.Ip,   self.Ip, -self.Ip],
        ])

        return G1, G2

    def selective_reset(self, done_, count):
        """Reset only the sims flagged in `done_` (boolean mask)."""
        if count > 0:
            self.x[done_] = np.random.normal(
                loc=0, scale=self.init_scale, size=(count, self.num_states, 1),
            )
            # normalize quaternion to unit length
            self.x[done_, 6:10] /= np.linalg.norm(
                self.x[done_, 6:10], axis=-2,
            )[..., np.newaxis, :]
            self.qdLast[done_] = self.x[done_, 6:10]
            self.wdLast[done_] = self.x[done_, 10:13]

    def reset(self):
        self.selective_reset([True] * self.n, self.n)
        self.time = 0.0
        return self.get_state()

    def get_state(self):
        return self.x[..., 0]

    def render(self):
        self.render_vectorized.render(self.x)

    def des(self):
        """Compute desired trajectory and reference values.

        Returns desired position, velocity, attitude quaternion, body-frame
        angular velocity, body-frame angular acceleration, and total thrust
        magnitude. Configured for a static hover at the origin.

        For trajectory tracking the desired-position block and the
        wbd/ad feedforward computations (currently zero) would be turned
        on. Keeping the static-hover path is enough for IL.
        """
        # static-hover reference
        pd = np.zeros((3,))
        vd = np.zeros((3,))
        vdDt = np.zeros((3,))
        vdDDt = np.zeros((3,))
        psid = 0.0

        # current state
        p = self.x[..., 0:3, :]
        v = self.x[..., 3:6, :]
        q = self.x[..., 6:10, :]

        # PD on position -> desired thrust vector in inertial frame
        # (geometric controller from Lee et al / Sun et al.)
        ex = pd[..., np.newaxis] - p
        ev = vd[..., np.newaxis] - v
        vec = self.kp * ex + self.kv * ev + vdDDt[..., np.newaxis]
        fa = self.aero()
        gvec = self.g * self.zvec
        Tdzbd = (vec - gvec) * self.m - fa
        Tdzbdmag = np.linalg.norm(Tdzbd, axis=-2)
        zbd = Tdzbd / Tdzbdmag[..., np.newaxis, :]
        # avoid div-by-zero: when thrust vector vanishes, point body-z up
        zbd[Tdzbdmag[:, 0] < 2 * EPS, :, :] = np.array(
            [[0.0], [0.0], [1.0]],
        )
        # total thrust = projection of desired force onto desired body-z
        Td = np.sum(Tdzbd * zbd, axis=-2)[..., np.newaxis, :]

        # build desired rotation: body-z = zbd, body-x in yaw direction
        b1d = np.array([[np.cos(psid)], [np.sin(psid)], [0.0]])
        b3d = zbd
        b3cb1 = np.cross(b3d, b1d, axis=-2)
        b2d = b3cb1 / np.linalg.norm(b3cb1, axis=-2)[..., np.newaxis, :]
        b1d = np.cross(b2d, b3d, axis=-2)
        # columns are body axes in inertial -> transpose to JPL g2l
        Rd = np.concatenate((b1d, b2d, b3d), axis=-1)
        Rd = Rd.transpose(tuple(range(Rd.ndim - 2)) + (-1, -2))
        qd = quat.R2q(Rd)

        # keep qd in same hemisphere as q (q and -q represent same rotation)
        flip = (np.sum(q[..., 0] * qd, axis=-1) < 0)
        qd[flip, :] = -1 * qd[flip, :]

        # feedforward angular vel / accel are zero for static hover
        wbd = np.zeros((3,))
        ad = np.zeros((3,))

        # rotate wbd/ad from world-frame intent into body-relative reference
        qbd = quat.qmult(q[..., 0], quat.qinv(qd))
        return (
            pd, vd, qd,
            quat.rotate_vecs(qbd, wbd),
            quat.rotate_vecs(qbd, ad),
            Td,
        )

    def state_error(self):
        """Compute the tracking-error tuple used by both controller
        and reward.

        Returns
        -------
        ex, ev : (n, 3, 1) position and velocity errors (desired - actual)
        eq     : (n, 4, 1) attitude error quaternion (qd * inv(q))
        ew     : (n, 3, 1) body angular-velocity error (wbd - wb)
        ad     : (n, 3, 1) feedforward angular acceleration
        Td     : (n, 1, 1) total commanded thrust
        """
        p = self.x[..., 0:3, :]
        v = self.x[..., 3:6, :]
        q = self.x[..., 6:10, :]
        wb = self.x[..., 10:13, :]

        pd, vd, qd, wbd, ad, Td = self.des()

        ex = pd[..., np.newaxis] - p
        ev = vd[..., np.newaxis] - v
        eq = quat.qmult(qd, quat.qinv(q[..., 0]))[..., np.newaxis]
        ew = wbd[..., np.newaxis] - wb

        return ex, ev, eq, ew, ad[..., np.newaxis], Td

    def control(self):
        """Geometric attitude + position controller.

        Returns per-motor thrust commands with shape (n, 4, 1). Commands
        may be negative; the target hardware supports bidirectional
        thrust.
        """
        wb = self.x[..., 10:13, :]
        _, _, eq, ew, ad, Td = self.state_error()

        # PD on attitude (vector part of error quat) and body rates
        eqv = eq[..., 0:3, :]
        ar = self.kr * eqv + self.kw * ew + ad

        # Inverse dynamics: tau = J*ar + wb x (J*wb)
        tau = self.J @ ar + np.cross(wb, self.J @ wb, axis=-2)

        # Mix into per-motor thrusts
        cntl = self.G1inv @ np.concatenate((Td, tau), axis=-2)
        return cntl

    def aero(self):
        """Aerodynamic drag force in the inertial frame, shape (n, 3, 1)."""
        v = self.x[..., 3:6, :]
        q = self.x[..., 6:10, :]

        # relative wind velocity, expressed in body frame
        vrb = quat.rotate_vecs(q[..., 0], (v[..., 0] - self.vw))

        # body-frame drag force (anisotropic + vertical quadratic term)
        fab = np.stack([
            -self.kd[0] * vrb[..., 0],
            -self.kd[1] * vrb[..., 1],
            -self.kd[2] * vrb[..., 2]
            + self.kh * (vrb[..., 0]**2 + vrb[..., 1]**2),
        ], axis=-1)

        # rotate body-frame force back to inertial frame
        fa = quat.rotate_vecs(quat.qinv(q[..., 0]), fab)[..., np.newaxis]
        return fa

    def exogenous(self):
        """Aerodynamic forces and external torque disturbances.

        Hook point for wind/disturbance injection. Returns (fa, dtau).
        """
        fa = self.aero()
        dtau = np.zeros((3, 1))
        return fa, dtau

    def dynamics(self, u):
        """Continuous-time state derivative xDot = f(x, u).

        u is per-motor thrust with shape (n, 4, 1).
        """
        # net z-force (scalar) and body-frame torque from motor mixing
        ftau = self.G1 @ u
        f = ftau[..., 0:1, :]
        M = ftau[..., 1:4, :]

        v = self.x[..., 3:6, :]
        q = self.x[..., 6:10, :]
        wb = self.x[..., 10:13, :]

        # body z-axis expressed in inertial frame
        zbi = quat.rotate_vecs(
            quat.qinv(q[..., 0]), self.zvec[..., 0],
        )[..., np.newaxis]

        # external forces / torques
        fa, dtau = self.exogenous()

        # equations of motion
        pDot = v
        vDot = (f * zbi + fa) / self.m + self.g * self.zvec
        qDot = 0.5 * (quat.W(q[..., 0]) @ wb)
        wDot = self.Jinv @ (
            -np.cross(wb, self.J @ wb, axis=-2) + M + dtau
        )

        xDot = np.concatenate((pDot, vDot, qDot, wDot), axis=-2)
        return xDot

    def step(self, action):
        """Advance the simulation by dt using the given motor thrusts.

        action : (n, 4) per-motor thrust commands, unbounded. The target
            hardware supports bidirectional thrust, so no clipping is
            applied.
        """
        # action = np.clip(action, -10.0, 10.0)  # clip motor thrust limits
        action = action[:, :, np.newaxis]

        # Euler integrate
        x_dot = self.dynamics(action)
        self.x += x_dot * self.dt

        # renormalize quaternion to absorb integration drift
        self.x[..., 6:10, :] /= np.linalg.norm(
            self.x[..., 6:10, :], axis=-2,
        )[..., np.newaxis, :]

        # reward + done bookkeeping
        reward_ = self.reward()
        done_, count, reward_ = self.is_done(reward_)
        self.selective_reset(done_, count)

        self.time += self.dt
        return self.get_state(), reward_, done_, None

    def reward(self):
        """LQR-style quadratic cost on the 12-dim error vector."""
        ex, ev, eq, ew, _, _ = self.state_error()
        x = np.concatenate((ex, ev, eq[..., 0:3, :], ew), axis=-2)
        x_ = np.transpose(x, (0, 2, 1))
        return np.squeeze(-x_ @ self.Q @ x)

    def is_done(self, r):
        """Termination predicate.

        When `term_pos_bound` is set, flags (and thereby resets)
        any sim whose position norm exceeds the bound, plus any
        sim whose position has gone non-finite so it cannot poison
        a training dataset. With the default term_pos_bound=None
        this is a no-op and trajectories run the full horizon.
        Reward is passed through unchanged.
        """
        if self.term_pos_bound is None:
            return np.array([False] * self.n), 0, r
        p = self.x[..., 0:3, 0]
        done_ = np.linalg.norm(p, axis=-1) > self.term_pos_bound
        done_ |= ~np.isfinite(p).all(axis=-1)
        return done_, int(done_.sum()), r


if __name__ == "__main__":
    # For a headless evaluation rollout (GIF + error plot), run instead:
    #     python -m envs.Quad.rollout_video
    print(
        "QuadGymQuat: this module no longer ships an interactive demo.\n"
        "Run a headless rollout with:\n"
        "    python -m envs.Quad.rollout_video --help"
    )