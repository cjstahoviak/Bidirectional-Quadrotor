"""E5 diagnostics on the classical controller (eval-only, minutes).

Two questions the E5 grid raised (docs/RESULTS.md, E5):

1. Is the demand variant's 3-6 rad/s band inside the closed loop's bandwidth?
   ``classical_bandwidth.png`` holds the demand level fixed and sweeps the
   frequency band; a controller that tracks 0.5 g at 1-2 rad/s but not at
   4-6 rad/s is bandwidth-limited, not authority-limited.
2. How does a controller meet a downward demand beyond 1 g? The time series
   (``classical_ts_*.png``) show tilt, rotor rates and the reference's
   vertical acceleration on one paired episode at alpha 0 and 1.

Usage::

    python scripts/e5_diagnostics.py            # figures only
    python scripts/e5_diagnostics.py --envs 1024 --seed 3
"""

from __future__ import annotations

import argparse
import pathlib

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bdquad.control import Reference, classical_action, evaluate_classical  # noqa: E402
from bdquad.dynamics import quaternion as quat  # noqa: E402
from bdquad.dynamics.actuators import omega_limits  # noqa: E402
from bdquad.dynamics.rigidbody import P, Q, WR  # noqa: E402
from bdquad.experiments import make_env, make_env_params  # noqa: E402

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures" / "e5_track_demand"
G = 9.81
BANDS = ((0.3, 2.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0))


def demand_params(alpha: float, a_g: float, band: tuple[float, float]):
    p = make_env_params("track", alpha)
    return p.replace(track=p.track.replace(
        a_req=a_g * G, omega_min=band[0], omega_max=band[1]))


def bandwidth_figure(env, num_envs: int, key) -> pathlib.Path:
    metrics = (("settled_pos_rmse", "settled position RMSE [m]"),
               ("tilt_mean", "mean tilt [deg]"),
               ("sat_hi_frac", "rotor-steps at envelope ceiling"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(BANDS))
    print(f"{'a_req':>6} {'band':>10} {'alpha':>5} {'settled':>8} {'tilt':>6} {'ceil':>6} {'rev':>6}")
    for a_g, ls in ((0.5, "-"), (1.5, "--")):
        for alpha, c in ((0.0, "C0"), (1.0, "C3")):
            rows = []
            for band in BANDS:
                ev = evaluate_classical(env, demand_params(alpha, a_g, band), key,
                                        num_envs=num_envs)
                rows.append(ev)
                print(f"{a_g:6.1f} {f'[{band[0]},{band[1]}]':>10} {alpha:5.1f} "
                      f"{ev['settled_pos_rmse']:8.3f} {ev['tilt_mean']:6.1f} "
                      f"{ev['sat_hi_frac']:6.3f} {ev['rev_frac']:6.3f}")
            for ax, (k, _) in zip(axes, metrics):
                ax.plot(x, [r[k] for r in rows], ls=ls, c=c, marker="o",
                        label=f"{a_g:g} g, alpha={alpha:g}")
    for ax, (_, lab) in zip(axes, metrics):
        ax.set_xticks(x, [f"[{lo:g},{hi:g}]" for lo, hi in BANDS])
        ax.set_xlabel("reference frequency band [rad/s]")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("classical controller vs reference frequency at fixed peak demand "
                 "(paired references; E5 used [3,6])")
    fig.tight_layout()
    out = FIG / "classical_bandwidth.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def rollout(env, p, key, n_steps: int = 1000):
    _, state = env.reset(key, p)

    def body(carry, _):
        state, key = carry
        ts = state.task
        ref = Reference(pos=ts.target_pos, vel=ts.target_vel, acc=ts.target_acc)
        a = classical_action(state.x, p.body, p.act, None, ref)
        key, k = jax.random.split(key)
        _, s2, _, done, _ = env.step(k, state, a, p)
        c = quat.q2R(state.x[Q])[2, 2]
        out = dict(err=jnp.linalg.norm(state.x[P] - ts.target_pos),
                   tilt=jnp.degrees(jnp.arccos(jnp.clip(c, -1.0, 1.0))),
                   wr=state.x[WR], acc=ts.target_acc, done=done)
        return (s2, key), out

    _, out = jax.lax.scan(body, (state, key), None, n_steps)
    return jax.tree.map(np.asarray, out)


def timeseries_figure(env, a_g: float, band, seed: int) -> pathlib.Path:
    fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex=True, sharey="row")
    for j, alpha in enumerate((0.0, 1.0)):
        p = demand_params(alpha, a_g, band)
        o = rollout(env, p, jax.random.PRNGKey(seed))
        t = np.arange(len(o["err"])) * float(p.dt)
        lo_w, hi_w = omega_limits(p.act)
        lo_w, hi_w = float(np.min(lo_w)), float(np.max(hi_w))
        rms = np.sqrt(np.mean(o["err"][300:] ** 2))
        ax = axes[0, j]
        ax.plot(t, o["err"])
        ax.set_ylabel("|position error| [m]")
        ax.set_title(f"alpha={alpha:g}   a_req={a_g:g} g   omega in [{band[0]:g},{band[1]:g}] rad/s"
                     f"   (RMS after 3 s: {rms:.2f} m)")
        ax = axes[1, j]
        ax.plot(t, o["tilt"])
        ax.axhline(90, ls="--", c="k", lw=0.8)
        ax.set_ylabel("tilt [deg]")
        ax = axes[2, j]
        for r in range(4):
            ax.plot(t, o["wr"][:, r], lw=0.8)
        ax.axhline(lo_w, ls="--", c="r", lw=0.8)
        ax.axhline(hi_w, ls="--", c="r", lw=0.8)
        ax.axhline(0, c="k", lw=0.5)
        ax.set_ylabel("rotor rate [rad/s]")
        ax = axes[3, j]
        ax.plot(t, o["acc"][:, 2] / G, label="reference a_z / g")
        ax.plot(t, np.linalg.norm(o["acc"], axis=1) / G, lw=0.8, label="|reference a| / g")
        ax.axhline(-1, ls="--", c="k", lw=0.8)
        ax.set_ylabel("reference accel [g]")
        ax.set_xlabel("t [s]")
        ax.legend(loc="upper right")
        for k in np.flatnonzero(o["done"]):
            for row in range(4):
                axes[row, j].axvline(t[k], c="gray", lw=0.5)
    fig.tight_layout()
    out = FIG / f"classical_ts_{a_g:g}g_{band[0]:g}-{band[1]:g}.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=3, help="episode shown in the time series")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    env = make_env("track")
    print("wrote", bandwidth_figure(env, args.envs, jax.random.PRNGKey(42)))
    for a_g, band in ((1.5, (3.0, 6.0)), (1.5, (1.0, 2.0)), (0.5, (3.0, 6.0))):
        print("wrote", timeseries_figure(env, a_g, band, args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
