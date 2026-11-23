"""Render one GIF per (task, alpha) of a sweep's best seed.

For each task cell the best seed at each alpha (highest eval IQM return;
highest capture rate for intercept) flies ONE shared episode: the reset key
is the same at every alpha and the initial-state distribution is alpha-
independent (DECISIONS D7), so the six clips of a task start from the same
position, velocity and attitude and differ only in the policy and the
envelope. The episode chosen is the largest-initial-tilt draw from the key,
where recovery matters most.

Left panel: 3D vehicle, arms coloured by rotor thrust (blue forward, red
reverse, disc size ~ |T| / T_max), body-z axis, trail, target. Right panels:
the four normalised rotor rates against the alpha envelope, and position
error / speed, with a time cursor. Hover clips stop one second
after the vehicle settles (the side panels still show the whole
episode); pass ``--no-settle-cut`` for the full horizon. Written with matplotlib's Pillow writer,
no external encoder.

Usage::

    python scripts/render_sweep.py --sweep e1a --out results [--tasks hover]
"""

from __future__ import annotations

import argparse
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from bdquad.dynamics.actuators import hover_action, omega_limits, thrust_from_omega
from bdquad.dynamics.params import hover_omega
from bdquad.dynamics.quaternion import q2R
from bdquad.dynamics.rigidbody import P, Q, V, WR
from bdquad.experiments import (
    E1A, E1B, E2, E3, E5, E6, E7, E8, load_policies, make_algo, make_env,
    make_env_params,
)

SWEEPS = {"e1a": E1A, "e1b": E1B, "e2": E2, "e3": E3, "e5": E5, "e6": E6,
          "e7": E7, "e8": E8}
BLUE, RED, ORANGE, INK, INK2 = "#2a78d6", "#d64a2a", "#eb6834", "#0b0b0b", "#52514e"


def best_seed(d, ai):
    if "eval_waypoints_mean" in d and np.isfinite(d["eval_waypoints_mean"][ai]).any():
        return int(np.nanargmax(d["eval_waypoints_mean"][ai]))
    if "eval_success_frac" in d and d["eval_success_frac"][ai].max() > 0:
        s = d["eval_success_frac"][ai]
        best = np.flatnonzero(s == s.max())
        return int(best[np.argmax(d["eval_return_iqm"][ai][best])])
    return int(np.argmax(d["eval_return_iqm"][ai]))


def rollout(env, p, act, params, key, n_envs):
    """Deterministic rollout of all ``n_envs`` from ``key``; per-step arrays
    are the PRE-step state (what the policy saw), plus the post-step done."""
    H = int(p.horizon)

    @jax.jit
    def run(key):
        k0, k1 = jax.random.split(key)
        obs, st = jax.vmap(env.reset, (0, None))(jax.random.split(k0, n_envs), p)

        def step(c, _):
            obs, st = c
            a = jnp.clip(act(params, obs), -1.0, 1.0)
            obs2, st2, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
                jax.random.split(k1, n_envs), st, a, p)
            rec = (st.x, st.task.target_pos, a, done, info["success"],
                   info["captured"], info["impulse"])
            return (obs2, st2), rec

        _, rec = jax.lax.scan(step, (obs, st), None, H)
        return rec

    return [np.asarray(r) for r in run(key)]


def episode(x, tgt, a, done, succ, cap, imp, i, task):
    """Slice env ``i`` up to and including its first done step."""
    t_end = int(np.argmax(done[:, i])) if done[:, i].any() else done.shape[0] - 1
    sl = slice(0, t_end + 1)
    if task == "waypoints":
        n = int(cap[sl, i].sum())
        crashed = done[t_end, i] and t_end < done.shape[0] - 1
        outcome = f"{n} waypoints" + (", then crash" if crashed else "")
    else:
        outcome = "capture" if succ[t_end, i] else (
            "crash" if done[t_end, i] and t_end < done.shape[0] - 1 else "full horizon")
    return x[sl, i], tgt[sl, i], a[sl, i], cap[sl, i], imp[sl, i], outcome


def rotor_body(body):
    l, b = float(body.arm_length), float(body.beta)
    sx, sy = np.array([1, 1, -1, -1]), np.array([1, -1, -1, 1])
    return np.stack([sx * l * np.cos(b), sy * l * np.sin(b), np.zeros(4)], -1)


def render_gif(path, task, alpha, seed, x, tgt, a, p, outcome, fps, stride,
               settle_cut=False, cap=None, imp=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    dt = float(p.dt)
    T = x.shape[0]
    t = np.arange(T) * dt
    pos, vel = x[:, P], x[:, V]
    R = np.asarray(jax.vmap(q2R)(jnp.asarray(x[:, Q])))     # global -> local
    Rw = R.transpose(0, 2, 1)                                # body -> world
    rb = rotor_body(p.body)
    rotors = pos[:, None, :] + np.einsum("tij,kj->tki", Rw, rb)
    zaxis = Rw[:, :, 2]
    w_n = x[:, WR] / float(p.act.omega_max)
    thr = np.asarray(jax.vmap(lambda w: thrust_from_omega(w, p.act))(
        jnp.asarray(x[:, WR])))
    t_max = float(p.act.ct_fwd) * float(p.act.omega_max) ** 2
    lo, hi = (np.asarray(v) / float(p.act.omega_max) for v in omega_limits(p.act))
    err = np.linalg.norm(pos - tgt, axis=-1)
    spd = np.linalg.norm(vel, axis=-1)

    T_anim = T
    if settle_cut:
        settled = (err < 0.10) & (spd < 0.25)
        win = int(1.0 / dt)
        run = np.convolve(settled.astype(float), np.ones(win), "valid") >= win
        if run.any():
            T_anim = min(T, int(np.argmax(run)) + 2 * win)

    allpts = np.concatenate([pos, tgt], 0)
    c = (allpts.min(0) + allpts.max(0)) / 2
    half = max(0.6, (allpts.max(0) - allpts.min(0)).max() / 2 + 0.3)
    lim = [(c[k] - half, c[k] + half) for k in range(3)]

    fig = plt.figure(figsize=(11.5, 4.8))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    axw = fig.add_subplot(2, 2, 2)
    axe = fig.add_subplot(2, 2, 4)

    for k in range(4):
        axw.plot(t, w_n[:, k], lw=1.1, label=f"rotor {k}")
    axw.axhspan(lo[0], hi[0], color=BLUE, alpha=0.06, lw=0)
    axw.axhline(0, color=INK2, lw=0.7, ls="--")
    axw.axhline(lo[0], color=RED, lw=0.9)
    axw.axhline(hi[0], color=BLUE, lw=0.9)
    axw.set(ylabel=r"$\omega/\omega_{max}$", ylim=(-1.08, 1.08), xlim=(0, t[-1] + dt))
    axw.legend(fontsize=7, ncol=4, frameon=False, loc="upper right")
    cur_w = axw.axvline(0, color=INK, lw=1)
    axe.plot(t, err, color=ORANGE, lw=1.2, label="position error [m]")
    axe.plot(t, spd, color=BLUE, lw=1.0, label="speed [m/s]")
    axe.set(xlabel="time [s]", xlim=(0, t[-1] + dt))
    axe.set_ylim(bottom=0)
    axe.legend(fontsize=7, frameon=False, loc="upper right")
    cur_e = axe.axvline(0, color=INK, lw=1)

    imp_note = ""
    if imp is not None and imp.any():
        t_imp = t[int(np.argmax(imp))]
        for axx in (axw, axe):
            axx.axvline(t_imp, color=RED, lw=0.9, ls=":")
        imp_note = f"   impulse @ {t_imp:.2f}s"

    ttl = fig.text(0.02, 0.965, "", fontsize=10, color=INK)

    def draw(i):
        ax3.cla()
        ax3.set(xlim=lim[0], ylim=lim[1], zlim=lim[2])
        ax3.set_box_aspect((1, 1, 1))
        ax3.set_xlabel("x [m]", fontsize=8); ax3.set_ylabel("y [m]", fontsize=8)
        ax3.set_zlabel("z [m]", fontsize=8)
        ax3.tick_params(labelsize=7)
        j0 = max(0, i - 150)
        ax3.plot(pos[j0:i + 1, 0], pos[j0:i + 1, 1], pos[j0:i + 1, 2],
                 color=BLUE, lw=0.8, alpha=0.6)
        if task == "waypoints":
            hit = np.flatnonzero(cap[:i + 1])
            if len(hit):
                ax3.scatter(tgt[hit, 0], tgt[hit, 1], tgt[hit, 2], s=30,
                            color=ORANGE, marker="*", alpha=0.5, zorder=4)
        elif task != "hover":
            ax3.plot(tgt[:i + 1, 0], tgt[:i + 1, 1], tgt[:i + 1, 2],
                     color=ORANGE, lw=0.8, ls="--", alpha=0.6)
        ax3.scatter(*tgt[i], s=60, color=ORANGE, marker="*", zorder=5)
        for k in range(4):
            col = RED if thr[i, k] < 0 else BLUE
            ax3.plot([pos[i, 0], rotors[i, k, 0]], [pos[i, 1], rotors[i, k, 1]],
                     [pos[i, 2], rotors[i, k, 2]], color=INK, lw=1.5)
            ax3.scatter(*rotors[i, k], s=25 + 160 * abs(thr[i, k]) / t_max,
                        color=col, alpha=0.85, zorder=6)
        za = pos[i] + 0.12 * zaxis[i]
        ax3.plot([pos[i, 0], za[0]], [pos[i, 1], za[1]], [pos[i, 2], za[2]],
                 color="#1baf7a", lw=1.5)
        ttl.set_text(f"{task}   α={alpha:g}   seed {seed}   t={t[i]:.2f}s   "
                     f"[{outcome}]{imp_note}")
        cur_w.set_xdata([t[i], t[i]]); cur_e.set_xdata([t[i], t[i]])
        return ()

    frames = list(range(0, T_anim, stride))
    if frames[-1] != T_anim - 1:
        frames.append(T_anim - 1)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=list(SWEEPS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default=None,
                    help="sweep directory name override (e.g. e8_waypoints_100m)")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="default: every task in the sweep's cells")
    ap.add_argument("--algo", default="ppo")
    ap.add_argument("--mechanism", default="blade")
    ap.add_argument("--authority", default="free")
    ap.add_argument("--variant", default=None,
                    help='one variant, e.g. "demand2g"; default: every cell')
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--key", type=int, default=7, help="render reset key")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--stride", type=int, default=4, help="sim steps per frame")
    ap.add_argument("--no-settle-cut", action="store_true",
                    help="hover: animate the full horizon, not settle + 1 s")
    args = ap.parse_args()

    spec = SWEEPS[args.sweep]
    sweep_dir = pathlib.Path(args.out) / (args.name or spec.name)
    out_dir = sweep_dir / "renders"
    tag = "matched" if args.authority == "matched" else "free"
    matched = tag == "matched"
    cells = [c for c in spec.cells
             if (not args.tasks or c.task in args.tasks)
             and (args.variant is None or c.variant == args.variant)]
    print(f"{'cell':20s} {'alpha':>5} {'seed':>4} {'tilt0':>6} {'steps':>5}  outcome")
    for cell in cells:
        task, variant = cell.task, cell.variant
        label = f"{task}:{variant}" if variant else task
        key = f"{task}__{args.algo}__{args.mechanism}__{tag}"
        if variant:
            key += f"__{variant}"
        d = np.load(sweep_dir / f"{key}.npz")
        pol = load_policies(sweep_dir / f"{key}_policies.msgpack")
        env = make_env(task)
        n_s = len(d["seeds"])
        idx = None
        for ai, alpha in enumerate(d["alphas"]):
            s = best_seed(d, ai)
            p = make_env_params(task, float(alpha), args.mechanism, matched,
                                variant)
            bias = tuple(float(b) for b in np.asarray(
                hover_action(hover_omega(p.body, p.act), p.act)))
            act = make_algo(args.algo, env, p, bias, int(d["timesteps"])).act
            params = jax.tree.map(lambda v: v[ai * n_s + s], pol)
            x, tgt, a, done, succ, cap, imp = rollout(
                env, p, act, params, jax.random.PRNGKey(args.key), args.n_envs)
            if idx is None:  # same initial state at every alpha: choose once
                R0 = np.asarray(jax.vmap(q2R)(jnp.asarray(x[0, :, Q])))
                tilt0 = np.degrees(np.arccos(np.clip(R0[:, 2, 2], -1, 1)))
                idx = int(np.argmax(tilt0))
            xe, te, ae, ce, ie, outcome = episode(x, tgt, a, done, succ, cap, imp,
                                                  idx, task)
            stem = f"{task}__{variant}" if variant else task
            gif = out_dir / f"{stem}__alpha{alpha:.2f}.gif"
            render_gif(gif, task, float(alpha), int(d["seeds"][s]), xe, te, ae,
                       p, outcome, args.fps, args.stride,
                       settle_cut=(task == "hover" and not args.no_settle_cut),
                       cap=ce, imp=ie)
            print(f"{label:20s} {alpha:5.2f} {int(d['seeds'][s]):4d} "
                  f"{tilt0[idx]:5.1f}° {xe.shape[0]:5d}  {outcome}   -> {gif.name}",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
