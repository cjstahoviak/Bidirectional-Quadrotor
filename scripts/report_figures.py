"""The two figures the README and docs/REPORT.md lead with.

``docs/figures/report/upward_kick.gif``
    The study's one clean physical effect, on a single episode: the same
    upward 4 m/s kick taken by a unidirectional (alpha = 0) and a fully
    bidirectional (alpha = 1) policy of the same training seed (E4, 100 M
    steps). The episode is chosen by rule, not by eye: of 512 resets from
    the render key, the one whose kick is most nearly straight up; of the
    ten paired seeds, the one whose difference in peak height on that
    episode is the median. A straight-up kick is the best case for reverse
    thrust -- the caption that goes with the figure must say so.

``docs/figures/report/contrasts.png``
    Every headline contrast of the study on one axis: what full reverse
    authority (alpha = 1) changes relative to none (alpha = 0), as a
    percentage of the alpha = 0 value and oriented so that right of zero
    means reverse authority helped. Paired per seed, mean with a 95%
    bootstrap CI over the ten seeds, 100 M runs. Nothing is selected: the
    rows are fixed below, and a seed that failed to learn is included.

Both read the 100 M runs under ``results/``. Evaluating a saved policy is
exactly reproducible, so the GIF does not change from run to run.

Usage::  python scripts/report_figures.py [--out results] [--only kick|contrasts]
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures" / "report"
BUDGET = 100_000_000
BLUE, RED, VIOLET, INK, INK2 = "#2a78d6", "#d64a2a", "#8a56c9", "#0b0b0b", "#52514e"
ORANGE, FAINT = "#eb6834", "#b9b8b3"


# ---------------------------------------------------------------- the kick
def _kick_episodes(run_dir, variant, n_envs, key):
    """Fly the most nearly straight-up kick of ``n_envs`` resets with every
    seed's policy at alpha = 0 and alpha = 1. Returns per alpha the states
    ``[seed, T, 17]`` and the env params, plus the kick step and target."""
    import jax
    import jax.numpy as jnp

    from bdquad.dynamics.actuators import hover_action
    from bdquad.dynamics.params import hover_omega
    from bdquad.experiments import load_policies, make_algo, make_env, make_env_params

    cell = f"hover__ppo__blade__free__{variant}"
    d = np.load(run_dir / f"{cell}.npz")
    pol = load_policies(run_dir / f"{cell}_policies.msgpack")
    env = make_env("hover")
    alphas = [float(a) for a in d["alphas"]]
    n_s = len(d["seeds"])
    # the render key and its reset split, as scripts/render_sweep.py uses them
    keys = jax.random.split(jax.random.split(jax.random.PRNGKey(key))[0], n_envs)

    out, meta = {}, None
    for alpha in (0.0, 1.0):
        p = make_env_params("hover", alpha, variant=variant)
        bias = tuple(float(b) for b in np.asarray(
            hover_action(hover_omega(p.body, p.act), p.act)))
        act = make_algo("ppo", env, p, bias, int(d["timesteps"])).act
        _, st0 = jax.vmap(env.reset, (0, None))(keys, p)
        i = int(np.argmax(np.asarray(st0.imp_dv)[:, 2]))  # most upward kick

        def fly(params, i=i, p=p, act=act):
            obs, st = env.reset(keys[i], p)

            def step(c, _):
                obs, st = c
                a = jnp.clip(act(params, obs[None])[0], -1.0, 1.0)
                obs2, st2, _, done, _ = env.step(keys[i], st, a, p)
                return (obs2, st2), (st.x, done)

            _, (x, done) = jax.lax.scan(step, (obs, st), None, int(p.horizon))
            return x, done

        ai = alphas.index(alpha)
        stack = jax.tree.map(lambda v: v[ai * n_s:(ai + 1) * n_s], pol)
        x, done = jax.jit(jax.vmap(fly))(stack)
        this = (i, int(st0.imp_t[i]), np.asarray(st0.imp_dv[i]),
                np.asarray(st0.task.target_pos[i]))
        # the kicks are drawn from the reset key alone: identical across alpha
        assert meta is None or (meta[0] == this[0] and meta[1] == this[1])
        meta = this
        out[alpha] = (np.asarray(x), np.asarray(done), p)
    return out, meta, [int(s) for s in d["seeds"]]


def kick_gif(out_root, path, variant="impulse4", n_envs=512, key=7,
             pre=0.3, post=1.7, stride=2, fps=25, scale=2.5):
    import jax
    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import PolyCollection

    from bdquad.analysis.plots import STYLE
    from bdquad.dynamics.actuators import thrust_from_omega
    from bdquad.dynamics.quaternion import q2R
    from bdquad.dynamics.rigidbody import P, Q, WR
    from bdquad.experiments import SWEEPS, run_name
    from render_sweep import rotor_body

    run_dir = pathlib.Path(out_root) / run_name(SWEEPS["e4"], BUDGET)
    eps, (env_i, t0, dv, tgt), seeds = _kick_episodes(run_dir, variant, n_envs, key)
    dt = float(eps[0.0][2].dt)
    n_pre, n_post = int(round(pre / dt)), int(round(post / dt))

    def peaks(x):  # highest point above the target in the second after the kick
        return (x[:, t0:t0 + int(1.0 / dt), 2] - tgt[2]).max(1)

    diff = peaks(eps[1.0][0]) - peaks(eps[0.0][0])
    s = int(np.argmin(np.abs(diff - np.median(diff))))  # the median seed pair
    assert not any(eps[a][1][s, t0 - n_pre:t0 + n_post].any() for a in eps)

    # ---- per-panel geometry: true height, side view; the vehicle itself is
    # drawn obliquely and enlarged so the rotors and their thrust are visible
    az, el = np.radians(35.0), np.radians(20.0)
    right = np.array([np.cos(az), np.sin(az), 0.0])
    depth = np.array([-np.sin(az), np.cos(az), 0.0])

    def oblique(q):  # [..., 3] offset from the vehicle centre -> screen [..., 2]
        return np.stack([q @ right, q[..., 2] * np.cos(el) + (q @ depth) * np.sin(el)], -1)

    panels = {}
    for alpha, (x, _, p) in eps.items():
        xs = x[s, t0 - n_pre:t0 + n_post]
        rel = xs[:, P] - tgt
        Rw = np.asarray(jax.vmap(q2R)(jnp.asarray(xs[:, Q]))).transpose(0, 2, 1)
        t_max = float(p.act.ct_fwd) * float(p.act.omega_max) ** 2
        thr = np.asarray(jax.vmap(lambda w: thrust_from_omega(w, p.act))(
            jnp.asarray(xs[:, WR]))) / t_max                     # [T, 4], of T_max
        centre = np.stack([rel @ right, rel[:, 2]], -1)          # [T, 2]
        rb = rotor_body(p.body)                                  # [4, 3], body frame
        rot = centre[:, None] + scale * oblique(
            np.einsum("tij,kj->tki", Rw, rb))                    # [T, 4, 2]
        ring = 0.4 * float(p.body.arm_length) * np.stack(
            [np.cos(th := np.linspace(0, 2 * np.pi, 25)), np.sin(th), 0 * th], -1)
        discs = centre[:, None, None] + scale * oblique(np.einsum(
            "tij,kpj->tkpi", Rw, rb[:, None] + ring[None]))      # [T, 4, 25, 2]
        arrow = 0.5 * thr[..., None] * oblique(Rw[:, :, 2])[:, None]   # [T, 4, 2]
        panels[alpha] = dict(centre=centre, rot=rot, discs=discs, arrow=arrow,
                             thr=thr, z=rel[:, 2], peak=float(rel[:, 2].max()),
                             t_peak=int(rel[:, 2].argmax()))
    t = (np.arange(n_pre + n_post) - n_pre) * dt

    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(9.6, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.25), left=0.055, right=0.985,
                          top=0.815, bottom=0.175, wspace=0.17)
    look = {0.0: ("Unidirectional", INK2), 1.0: ("Bidirectional", VIOLET)}
    art = {}
    for col, alpha in enumerate((0.0, 1.0)):
        ax = fig.add_subplot(gs[col])
        name, colour = look[alpha]
        ax.set_title(f"{name}  (α = {alpha:g})", color=colour, fontsize=12,
                     fontweight="bold", pad=8)
        ax.set(xlim=(-0.78, 0.78), ylim=(-0.36, 1.20), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.tick_params(labelsize=8, length=0)
        ax.grid(axis="x", visible=False)
        for side in ("bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.axhline(0.0, color=FAINT, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.text(0.76, -0.025, "target height", fontsize=7.5, color=INK2, va="top",
                ha="right")
        if col == 0:
            ax.set_ylabel("height [m]", fontsize=9)
        a = dict(ax=ax, colour=colour)
        a["trail"], = ax.plot([], [], color=colour, lw=1.3, alpha=0.45, zorder=2)
        a["arms"], = ax.plot([], [], color=INK, lw=2.0, solid_capstyle="round", zorder=4)
        a["discs"] = PolyCollection([], edgecolors=INK, linewidths=0.8, zorder=3)
        ax.add_collection(a["discs"])
        a["quiver"] = ax.quiver(np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4),
                                angles="xy", scale_units="xy", scale=1, width=0.011,
                                headwidth=2.8, headlength=3.0, headaxislength=2.7,
                                minlength=0.0, zorder=5)
        a["peakline"] = ax.axhline(0.0, color=colour, lw=1.0, ls=":", visible=False, zorder=1)
        a["peaktext"] = ax.text(0.75, 0.0, "", color=colour, fontsize=9.5, ha="right",
                                va="bottom", fontweight="bold")
        a["note"] = ax.text(0.0, -0.31, "", fontsize=9.5, ha="center", va="bottom")
        art[alpha] = a

    axz = fig.add_subplot(gs[2])
    axz.set_title("height above the target", fontsize=11, color=INK, pad=8)
    axz.set(xlim=(t[0], t[-1]), ylim=(-0.12, 1.0), xlabel="time since the kick [s]")
    axz.set_ylabel("[m]", fontsize=9)
    axz.tick_params(labelsize=8)
    axz.axhline(0.0, color=FAINT, lw=1.0, ls=(0, (4, 3)))
    axz.axvline(0.0, color=FAINT, lw=1.0)
    axz.text(0.02, 0.96, "kick", fontsize=8, color=INK2, va="top")
    for alpha in (0.0, 1.0):
        a, pn = art[alpha], panels[alpha]
        axz.plot(t, pn["z"], color=a["colour"], lw=1.0, alpha=0.22)
        a["zline"], = axz.plot([], [], color=a["colour"], lw=2.2)
        a["zdot"], = axz.plot([], [], "o", color=a["colour"], ms=6)
        a["ztext"] = axz.text(t[pn["t_peak"]] + 0.06, pn["peak"] + 0.02, "",
                              color=a["colour"], fontsize=9.5, fontweight="bold",
                              va="bottom")

    fig.suptitle("The same upward 4 m/s kick, without and with reverse thrust",
                 fontsize=13.5, color=INK, x=0.055, y=0.975, ha="left",
                 fontweight="bold")
    fig.text(0.055, 0.03, "rotor thrust:", fontsize=8.5, color=INK2)
    fig.text(0.138, 0.03, "forward", fontsize=8.5, color=BLUE, fontweight="bold")
    fig.text(0.198, 0.03, "reverse", fontsize=8.5, color=RED, fontweight="bold")
    fig.text(0.985, 0.03, f"learned policies (PPO, 100 M steps, seed {seeds[s]}) · "
             f"vehicle drawn at {scale:g}× · half speed", fontsize=8, color=INK2,
             ha="right")

    def draw(i):
        for alpha in (0.0, 1.0):
            a, pn = art[alpha], panels[alpha]
            c, rot, arr, thr = pn["centre"], pn["rot"][i], pn["arrow"][i], pn["thr"][i]
            a["trail"].set_data(c[:i + 1, 0], c[:i + 1, 1])
            xs = np.ravel([[c[i, 0], r[0], np.nan] for r in rot])
            ys = np.ravel([[c[i, 1], r[1], np.nan] for r in rot])
            a["arms"].set_data(xs, ys)
            a["discs"].set_verts(list(pn["discs"][i]))
            a["discs"].set_facecolor([
                (*matplotlib.colors.to_rgb(RED if v < 0 else BLUE),
                 0.10 + 0.75 * min(abs(v) / 0.6, 1.0)) for v in thr])
            a["quiver"].set_offsets(rot)
            a["quiver"].set_UVC(arr[:, 0], arr[:, 1])
            a["quiver"].set_color([RED if v < 0 else BLUE for v in thr])
            # hover needs a total of 1/TWR = 0.25 of the four ceilings combined
            if (thr < -0.02).any():
                a["note"].set_text("reverse thrust: pushing down")
                a["note"].set_color(RED)
            elif n_pre <= i < pn["t_peak"] and thr.sum() < 0.25:
                a["note"].set_text("thrust cut: only gravity slows it")
                a["note"].set_color(INK2)
            else:
                a["note"].set_text("")
            done = i >= pn["t_peak"]
            a["peakline"].set_ydata([pn["peak"], pn["peak"]])
            a["peakline"].set_visible(done)
            a["peaktext"].set_position((0.75, pn["peak"] + 0.015))
            a["peaktext"].set_text(f"peak +{pn['peak']:.2f} m" if done else "")
            a["zline"].set_data(t[:i + 1], pn["z"][:i + 1])
            a["zdot"].set_data([t[i]], [pn["z"][i]])
            a["ztext"].set_text(f"+{pn['peak']:.2f} m" if done else "")
        return ()

    frames = list(range(0, n_pre + n_post, stride))
    frames += [frames[-1]] * fps                      # hold the last frame a second
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    p0, p1 = peaks(eps[0.0][0]), peaks(eps[1.0][0])
    print(f"kick: reset {env_i} of {n_envs} (key {key}), direction {np.round(dv, 3)}, "
          f"at t = {t0 * dt:.2f} s; seed {seeds[s]} is the median pair")
    print(f"  peak height over the ten seeds: alpha=0 {p0.min():.2f}-{p0.max():.2f} m "
          f"(mean {p0.mean():.2f}), alpha=1 {p1.min():.2f}-{p1.max():.2f} m "
          f"(mean {p1.mean():.2f}); this pair {p0[s]:.2f} -> {p1[s]:.2f} m")
    return path


# ------------------------------------------------------------ the contrasts
#: (label, experiment key, cell, metric, +1 if higher is better else -1)
CONTRASTS = (
    ("Task outcomes, PPO  (E1–E5)", (
        ("hover · return", "e1", "hover__ppo__blade__free", "return_iqm", +1),
        ("track · return", "e1", "track__ppo__blade__free", "return_iqm", +1),
        ("intercept · capture rate", "e1", "intercept__ppo__blade__free", "success_frac", +1),
        ("track, 0.5 g demand · return", "e2", "track__ppo__blade__free__demand0.5g", "return_iqm", +1),
        ("track, 1.5 g demand · return", "e2", "track__ppo__blade__free__demand1.5g", "return_iqm", +1),
        ("track, 2 g demand · return", "e2", "track__ppo__blade__free__demand2g", "return_iqm", +1),
        ("track, 3 g demand · return", "e2", "track__ppo__blade__free__demand3g", "return_iqm", +1),
        ("start tilted up to 120° · recovered", "e3", "hover__ppo__blade__free__upset120", "recovered_frac", +1),
        ("start tilted up to 180° · recovered", "e3", "hover__ppo__blade__free__upset180", "recovered_frac", +1),
        ("2 m/s kick · recovered", "e4", "hover__ppo__blade__free__impulse2", "recovered_frac", +1),
        ("4 m/s kick · recovered", "e4", "hover__ppo__blade__free__impulse4", "recovered_frac", +1),
        ("6 m/s kick · recovered", "e4", "hover__ppo__blade__free__impulse6", "recovered_frac", +1),
        ("waypoints · captured per episode", "e5", "waypoints__ppo__blade__free", "waypoints_mean", +1),
    )),
    ("Other learners  (E6)", (
        ("SAC · hover return", "e6", "hover__sac__blade__free", "return_iqm", +1),
        ("SAC · track return", "e6", "track__sac__blade__free", "return_iqm", +1),
        ("SAC · intercept capture rate", "e6", "intercept__sac__blade__free", "success_frac", +1),
        ("TD3 · hover return", "e6", "hover__td3__blade__free", "return_iqm", +1),
        ("TD3 · track return", "e6", "track__td3__blade__free", "return_iqm", +1),
        ("TD3 · intercept capture rate", "e6", "intercept__td3__blade__free", "success_frac", +1),
    )),
    ("Total thrust held constant  (E7)", (
        ("hover · return", "e7", "hover__ppo__blade__matched", "return_iqm", +1),
        ("track · return", "e7", "track__ppo__blade__matched", "return_iqm", +1),
        ("intercept · capture rate", "e7", "intercept__ppo__blade__matched", "success_frac", +1),
        ("intercept · time to capture", "e7", "intercept__ppo__blade__matched", "ep_len_mean", -1),
    )),
    ("Where the physics says to look  (not task outcomes)", (
        ("upward 2 m/s kick · overshoot", "e4", "hover__ppo__blade__free__impulse2", "imp_excursion_up", -1),
        ("upward 4 m/s kick · overshoot", "e4", "hover__ppo__blade__free__impulse4", "imp_excursion_up", -1),
        ("upward 6 m/s kick · overshoot", "e4", "hover__ppo__blade__free__impulse6", "imp_excursion_up", -1),
        ("downward waypoint segments · time", "e5", "waypoints__ppo__blade__free", "seg_time_down", -1),
        ("1.5 g demand · error while beyond 1 g", "e2", "track__ppo__blade__free__demand1.5g", "err_rms_infeasible", -1),
        ("2 g demand · error while beyond 1 g", "e2", "track__ppo__blade__free__demand2g", "err_rms_infeasible", -1),
        ("3 g demand · error while beyond 1 g", "e2", "track__ppo__blade__free__demand3g", "err_rms_infeasible", -1),
    )),
)


def contrast_rows(out_root):
    """One row per entry of ``CONTRASTS``: the benefit of alpha = 1 over
    alpha = 0 as a percentage of the alpha = 0 seed mean, with its CI."""
    from bdquad.analysis.figures import paired_ci
    from bdquad.experiments import SWEEPS, run_name

    rows = []
    for group, entries in CONTRASTS:
        for label, exp, cell, metric, sign in entries:
            d = np.load(pathlib.Path(out_root) / run_name(SWEEPS[exp], BUDGET) / f"{cell}.npz")
            al = [float(a) for a in d["alphas"]]
            v = d[f"eval_{metric}"]
            base, top = v[al.index(0.0)], v[al.index(1.0)]
            ok = np.isfinite(base) & np.isfinite(top)
            scale = 100.0 * sign / abs(float(base[ok].mean()))
            m, lo, hi = (scale * q for q in paired_ci((top - base)[ok]))
            rows.append(dict(group=group, label=label, mean=m, lo=min(lo, hi),
                             hi=max(lo, hi), n=int(ok.sum())))
    return rows


def contrasts_figure(out_root, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    from bdquad.analysis.plots import STYLE

    rows = contrast_rows(out_root)
    plt.rcParams.update(STYLE)
    groups = [g for g, _ in CONTRASTS]
    n_lines = len(rows) + len(groups)
    fig, ax = plt.subplots(figsize=(9.6, 0.235 * n_lines + 1.75))
    span = max(max(abs(r["lo"]), abs(r["hi"])) for r in rows)
    xlim = 1.08 * span
    margin = blended_transform_factory(fig.transFigure, ax.transData)
    y, ticks, labels = 0.0, [], []
    for g in groups:
        ax.text(0.012, y, g, fontsize=9.5, fontweight="bold", color=INK, va="center",
                ha="left", transform=margin)
        y += 1.0
        for r in (r for r in rows if r["group"] == g):
            clear = r["lo"] > 0 or r["hi"] < 0
            colour = (BLUE if r["mean"] > 0 else ORANGE) if clear else INK2
            ax.plot([r["lo"], r["hi"]], [y, y], color=colour, lw=2.0 if clear else 1.4,
                    solid_capstyle="butt", zorder=3)
            ax.plot([r["mean"]], [y], "o", color=colour, ms=5.5 if clear else 4.5,
                    mfc=colour if clear else "white", mew=1.2, zorder=4)
            ax.text(1.02, y, f"{r['mean']:+.1f}  [{r['lo']:+.1f}, {r['hi']:+.1f}]",
                    transform=ax.get_yaxis_transform(), fontsize=8, va="center",
                    color=colour if clear else INK2,
                    fontweight="bold" if clear else "normal", family="monospace")
            ticks.append(y)
            labels.append(r["label"])
            y += 1.0
        y += 0.45
    ax.axvline(0.0, color=INK, lw=0.9, zorder=2)
    ax.set(xlim=(-xlim, xlim), ylim=(y - 0.8, -0.9))
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("change from no reverse thrust (α = 0) to full reverse thrust (α = 1), "
                  "% of the α = 0 value", fontsize=9, labelpad=6)
    ax.text(-xlim, -1.35, "←  reverse thrust hurts", fontsize=9, color=ORANGE,
            ha="left", va="center", fontweight="bold")
    ax.text(xlim, -1.35, "reverse thrust helps  →", fontsize=9, color=BLUE,
            ha="right", va="center", fontweight="bold")
    fig.suptitle("What full reverse thrust changes, across the study",
                 fontsize=13, fontweight="bold", color=INK, x=0.012, ha="left", y=0.992)
    fig.text(0.012, 0.010,
             "Each row: the same ten training seeds without and with reverse thrust, "
             "paired; mean and 95% bootstrap CI; 100 M steps per run.\n"
             "Signs are oriented so that right is better: a smaller overshoot, error or "
             "time counts as positive. Hollow grey: the CI covers zero.\n"
             f"Of {len(rows)} uncorrected intervals, one or two would exclude zero by chance.",
             fontsize=7.8, color=INK2, ha="left", va="bottom", linespacing=1.45)
    fig.tight_layout(rect=(0.0, 0.058, 0.865, 0.975))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    for r in rows:
        print(f"  {r['group'][:24]:24s} {r['label']:40s} {r['mean']:+7.2f} "
              f"[{r['lo']:+7.2f}, {r['hi']:+7.2f}]  n={r['n']}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", choices=("kick", "contrasts"), default=None)
    args = ap.parse_args()
    if args.only in (None, "contrasts"):
        print(f"wrote {contrasts_figure(args.out, FIG / 'contrasts.png')}")
    if args.only in (None, "kick"):
        print(f"wrote {kick_gif(args.out, FIG / 'upward_kick.gif')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
