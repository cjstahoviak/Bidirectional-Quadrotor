"""Diagnostic figure family for a finished sweep.

``plots.alpha_curves`` draws the one headline metric per task from the json
summary. The functions here read the cell ``.npz`` files directly and show
what that figure hides: the training curves behind each point (C4), the
per-seed spread, every stored evaluation metric, *paired* contrasts against
alpha = 0 (the fairness protocol makes seeds paired across alpha, so the
paired difference cancels the seed variance that dominates marginal CIs),
whether the alpha envelope is actually engaged (reverse usage, floor and
ceiling saturation, rotor-rate histograms), and the learned rows against the
classical baseline.

Every function takes ``cells`` from :func:`load_cells` and writes one PNG.
No JAX here: the classical-baseline rows are computed by the caller.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np

from .plots import BLUE, INK, INK2, ORANGE, STYLE, HEADLINE, TASK_ORDER
from .stats import bootstrap_iqm_ci, iqm

__all__ = [
    "load_cells", "training_curves", "time_to_threshold", "seed_strips",
    "metric_grid", "paired_contrasts", "envelope_usage", "rotor_histograms",
    "baseline_comparison", "demand_sweep", "classical_demand",
    "waypoints_figure", "variant_series", "UPSET_METRICS", "IMPULSE_METRICS",
    "all_figures",
]

#: metric key -> axis label (fractions are anchored at zero when drawn)
LABELS = {
    "return_iqm": "IQM return",
    "return_mean": "mean return",
    "ep_len_mean": "episode length [steps]",
    "crash_frac": "crash rate",
    "success_frac": "capture rate",
    "capture_speed_mean": "capture speed [m/s]",
    "settled_pos_rmse": "settled position RMSE [m]",
    "settle_time_mean": "settling time [s]",
    "power_mean": r"rotor power $\Sigma|\omega|^3/4\omega_{max}^3$ per step",
    "energy_total_mean": "episode energy (power sum)",
    "smooth_mean": r"action rate $|\Delta a|^2$ per step",
    "rev_frac": "rotor-steps reversed",
    "sat_lo_frac": "rotor-steps at envelope floor",
    "sat_hi_frac": "rotor-steps at envelope ceiling",
    "omega_min_mean": r"episode min $\omega/\omega_{max}$",
    "alt_lost_mean": "altitude lost below start, mean [m]",
    "alt_lost_p90": "altitude lost below start, p90 [m]",
    "alt_lost_max": "altitude lost below start, max [m]",
    "crash_at_1m": "would hit a ground 1 m below start",
    "crash_at_3m": "would hit a ground 3 m below start",
    "excursion_max_mean": "max position error, mean [m]",
    "recovered_frac": "ends inside settle band",
    "tilt_mean": "tilt, per-step mean [deg]",
    "tilt_max_mean": "tilt, episode max [deg]",
    "inverted_frac": "steps past 90° tilt",
    "ref_acc_down_max": "realised peak downward ref. accel [m/s²]",
    "infeasible_frac": "steps with downward demand > g",
    "err_rms_infeasible": "RMS error while demand > g [m]",
    "err_rms_feasible": "RMS error while demand ≤ g [m]",
    "waypoints_mean": "waypoints per episode",
    "seg_time_mean": "time per segment [s]",
    "seg_time_down": "time per downward segment [s]",
    "seg_time_level": "time per level segment [s]",
    "seg_time_up": "time per upward segment [s]",
    "imp_settle_down": "settle after impulse, downward [s]",
    "imp_settle_level": "settle after impulse, level [s]",
    "imp_settle_up": "settle after impulse, upward [s]",
    "imp_excursion_down": "max error after impulse, downward [m]",
    "imp_excursion_level": "max error after impulse, level [m]",
    "imp_excursion_up": "max error after impulse, upward [m]",
    "imp_crash_down": "crash rate, downward impulse",
    "imp_crash_level": "crash rate, level impulse",
    "imp_crash_up": "crash rate, upward impulse",
}
FRACTIONS = {"crash_frac", "success_frac", "rev_frac", "sat_lo_frac",
             "sat_hi_frac", "crash_at_1m", "crash_at_3m", "recovered_frac",
             "inverted_frac", "infeasible_frac", "imp_crash_down",
             "imp_crash_level", "imp_crash_up"}

#: E3 (upset recovery) and E4 (impulse) series panels, in reading order
UPSET_METRICS = ("recovered_frac", "settle_time_mean", "alt_lost_mean",
              "alt_lost_p90", "crash_frac", "crash_at_3m", "return_iqm",
              "tilt_max_mean", "inverted_frac", "rev_frac", "sat_lo_frac",
              "power_mean")
IMPULSE_METRICS = ("return_iqm", "crash_frac", "recovered_frac", "settle_time_mean",
              "imp_settle_down", "imp_settle_level", "imp_settle_up",
              "imp_excursion_down", "imp_excursion_level", "imp_excursion_up",
              "imp_crash_down", "imp_crash_level", "imp_crash_up",
              "alt_lost_mean", "rev_frac", "sat_lo_frac", "power_mean",
              "smooth_mean")


# ----------------------------------------------------------------- helpers
#: Longest training curve the figures work with. PPO logs one point per
#: update (a few thousand per run); SAC and TD3 log one per batch of env
#: steps -- 780 000 per run at 100 M -- and bootstrapping bands over that is
#: tens of gigabytes. Longer curves are block-averaged on load.
MAX_CURVE_POINTS = 4000


def compact_curves(d: dict, max_points: int = MAX_CURVE_POINTS) -> dict:
    """Block-average a cell's ``train_*`` curves down to ``max_points``.

    A logged value is the mean over the episodes that ended in that update,
    so a block's value is the mean over the episodes that ended in the
    block: weighted by ``train_n_episodes``, which is itself summed. Blocks
    in which no episode ended read 0, as single updates do. A ragged tail
    shorter than one block is dropped."""
    T = d["train_ep_return"].shape[-1]
    if T <= max_points:
        return d
    k = -(-T // max_points)  # block length
    nb = T // k
    lead = d["train_ep_return"].shape[:-1]
    n = d["train_n_episodes"][..., :nb * k].reshape(*lead, nb, k).astype(np.float64)
    w = n.sum(-1)
    out = dict(d)
    for key, v in d.items():
        if not key.startswith("train_") or v.shape[-1] != T:
            continue
        if key == "train_n_episodes":
            out[key] = w.astype(v.dtype)
            continue
        blocks = v[..., :nb * k].reshape(*lead, nb, k)
        out[key] = ((blocks * n).sum(-1) / np.maximum(w, 1.0)).astype(v.dtype)
    return out


def load_cells(sweep_dir, algo="ppo", mechanism="blade", authority="free"):
    """label -> npz contents for the cells matching (algo, mechanism,
    authority), in canonical task order. The label is the task name, or
    ``task:variant`` for variant cells (E2's ``track:demand2g``). Training
    curves longer than ``MAX_CURVE_POINTS`` are block-averaged."""
    from ..experiments.sweep import parse_cell_key

    out = {}
    for f in sorted(pathlib.Path(sweep_dir).glob("*.npz")):
        k = parse_cell_key(f.stem)
        if (k["algo"], k["mechanism"], k["authority"]) == (algo, mechanism, authority):
            label = f"{k['task']}:{k['variant']}" if k["variant"] else k["task"]
            out[label] = compact_curves(dict(np.load(f)))

    def order(label):
        base = label.split(":")[0]
        return (TASK_ORDER.index(base) if base in TASK_ORDER else 99, label)

    return dict(sorted(out.items(), key=lambda kv: order(kv[0])))


def _base_task(label):
    return label.split(":")[0]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    return plt


def alpha_colors(alphas):
    plt = _plt()
    return plt.cm.viridis(np.linspace(0.08, 0.92, len(alphas)))


def _smooth(x, win):
    """Moving average along the last axis, edge-padded, same length."""
    if win <= 1:
        return x
    k = np.ones(win) / win
    pad = [(0, 0)] * (x.ndim - 1) + [(win // 2, win - 1 - win // 2)]
    xp = np.pad(x, pad, mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), -1, xp)


def iqm_band(scores, n_boot=1000, ci=0.95, seed=0):
    """``scores`` [S, T] -> (iqm, lo, hi) each [T]; bootstrap over S."""
    rng = np.random.default_rng(seed)
    S = scores.shape[0]
    idx = rng.integers(0, S, size=(n_boot, S))
    boots = iqm(scores[idx], axis=1)  # [B, T]
    a = (1 - ci) / 2
    return iqm(scores, axis=0), np.quantile(boots, a, 0), np.quantile(boots, 1 - a, 0)


def paired_ci(diff, n_boot=4000, ci=0.95, seed=0):
    """Mean of paired differences with a bootstrap CI over seeds."""
    rng = np.random.default_rng(seed)
    d = diff[np.isfinite(diff)]
    if len(d) < 2:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    b = d[idx].mean(-1)
    a = (1 - ci) / 2
    return d.mean(), np.quantile(b, a), np.quantile(b, 1 - a)


def _ci_rows(vals):
    """vals [A, S] -> (iqm, lo, hi) each [A], nan-robust."""
    out = []
    for row in vals:
        r = row[np.isfinite(row)]
        out.append(bootstrap_iqm_ci(r) if len(r) >= 2 else (np.nan,) * 3)
    return np.array(out).T


def _x_steps(d):
    T = d["train_ep_return"].shape[-1]
    return (np.arange(T) + 1) * float(d["timesteps"]) / T


def _save(fig, out_path):
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # headroom for the suptitle, as a fraction that shrinks on tall figures
    top = 1.0 - min(0.07, 0.45 / fig.get_size_inches()[1])
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out_path, dpi=140)
    _plt().close(fig)
    return out_path


# ----------------------------------------------------------------- figures
def training_curves(cells, out_path, window=15, metric="train_ep_return"):
    """One panel per task; one line per alpha: IQM over seeds of the smoothed
    training return with a bootstrap band. Claim C4's raw material."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(cells), figsize=(5.2 * len(cells), 4.0),
                             squeeze=False)
    for ax, (task, d) in zip(axes[0], cells.items()):
        cols = alpha_colors(d["alphas"])
        x = _x_steps(d) / 1e6
        for ai, a in enumerate(d["alphas"]):
            c = _smooth(d[metric][ai].astype(float), window)  # [S, T]
            m, lo, hi = iqm_band(c)
            ax.plot(x, m, color=cols[ai], lw=1.6, label=rf"$\alpha$={a:g}")
            ax.fill_between(x, lo, hi, color=cols[ai], alpha=0.12, lw=0)
        ax.set(xlabel="env steps [M]", ylabel="IQM training return", title=task)
        ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle(f"training curves, IQM over seeds, {window}-update moving "
                 f"average, 95% bootstrap band", fontsize=11, color=INK2)
    return _save(fig, out_path)


def time_to_threshold(cells, out_path, frac=0.9, window=15):
    """Env steps until the smoothed training return first reaches ``frac`` of
    the best final level across alpha. Seeds that never reach it are censored
    at the budget and counted in the label."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(cells), figsize=(5.0 * len(cells), 4.0),
                             squeeze=False)
    for ax, (task, d) in zip(axes[0], cells.items()):
        c = _smooth(d["train_ep_return"].astype(float), window)  # [A, S, T]
        x = _x_steps(d)
        T = c.shape[-1]
        final = c[..., -max(1, T // 20):].mean(-1)  # [A, S]
        thr = frac * max(iqm(final[ai]) for ai in range(len(d["alphas"])))
        ttt, cens = [], []
        for ai in range(len(d["alphas"])):
            hit = c[ai] >= thr  # [S, T]
            first = np.where(hit.any(-1), hit.argmax(-1), T - 1)
            ttt.append(x[first])
            cens.append(int((~hit.any(-1)).sum()))
        ttt = np.array(ttt) / 1e6
        m, lo, hi = _ci_rows(ttt)
        ax.errorbar(d["alphas"], m, yerr=[m - lo, hi - m], fmt="-o", color=BLUE,
                    lw=1.8, ms=5, capsize=3)
        for a, n, y in zip(d["alphas"], cens, m):
            if n:
                ax.annotate(f"{n} censored", (a, y), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7, color=INK2)
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$",
               ylabel=f"env steps to {frac:.0%} of best final [M]", title=task)
        ax.set_ylim(bottom=0)
    fig.suptitle("time-to-threshold (IQM over seeds, 95% CI)", fontsize=11,
                 color=INK2)
    return _save(fig, out_path)


def seed_strips(cells, out_path, metric_by_task=None):
    """Every seed as a dot at each alpha, IQM and CI overlaid: the tail is
    visible, not averaged away."""
    plt = _plt()
    metric_by_task = metric_by_task or HEADLINE
    fig, axes = plt.subplots(1, len(cells), figsize=(5.0 * len(cells), 4.0),
                             squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (task, d) in zip(axes[0], cells.items()):
        metric, ylabel = metric_by_task[_base_task(task)]
        v = d[f"eval_{metric}"]  # [A, S]
        cols = alpha_colors(d["alphas"])
        m, lo, hi = _ci_rows(v)
        for ai, a in enumerate(d["alphas"]):
            jit = rng.uniform(-0.025, 0.025, size=v.shape[1])
            ax.scatter(a + jit, v[ai], s=18, color=cols[ai], alpha=0.75,
                       edgecolor="none", zorder=3)
        ax.plot(d["alphas"], m, "-", color=INK, lw=1.2, zorder=4)
        ax.errorbar(d["alphas"], m, yerr=[m - lo, hi - m], fmt="_", color=INK,
                    ms=14, capsize=0, lw=1.2, zorder=5)
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$", ylabel=ylabel,
               title=f"{task}: {v.shape[1]} seeds")
        if metric in FRACTIONS:
            ax.set_ylim(0, max(1.0, float(np.nanmax(v)) * 1.05)
                        if metric == "success_frac" else None)
    fig.suptitle("per-seed evaluation, IQM with 95% CI", fontsize=11,
                 color=INK2)
    return _save(fig, out_path)


def metric_grid(cells, out_path, metrics=None):
    """Every stored evaluation metric vs alpha, tasks as columns. Fractions
    are anchored at zero; everything else autoscales (diagnostic, not paper)."""
    plt = _plt()
    first = next(iter(cells.values()))
    if metrics is None:
        from .stats import EVAL_METRICS

        present = [k[5:] for k in first if k.startswith("eval_")
                   and first[k].ndim == 2 and k != "eval_return_mean"]
        order = {m: i for i, m in enumerate(EVAL_METRICS)}
        metrics = sorted(present, key=lambda m: order.get(m, len(order)))
    fig, axes = plt.subplots(len(metrics), len(cells),
                             figsize=(4.6 * len(cells), 2.6 * len(metrics)),
                             squeeze=False)
    for j, (task, d) in enumerate(cells.items()):
        for i, mname in enumerate(metrics):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(task)
            key = f"eval_{mname}"
            if key not in d or not np.isfinite(d[key]).any() \
                    or np.allclose(np.nan_to_num(d[key]), 0):
                ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                        transform=ax.transAxes, color=INK2)
                ax.set(xticks=[], yticks=[])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.grid(False)
                continue
            m, lo, hi = _ci_rows(d[key])
            ax.plot(d["alphas"], m, "-o", color=BLUE, lw=1.6, ms=4)
            ax.fill_between(d["alphas"], lo, hi, color=BLUE, alpha=0.15, lw=0)
            ax.set_ylabel(LABELS.get(mname, mname), fontsize=8)
            if mname in FRACTIONS:
                ax.set_ylim(bottom=0)
            if i == len(metrics) - 1:
                ax.set_xlabel(r"$\alpha$")
    fig.suptitle("all evaluation metrics, IQM over seeds with 95% CI",
                 fontsize=11, color=INK2)
    return _save(fig, out_path)


def paired_contrasts(cells, out_path, metrics=("return_iqm", "crash_frac",
                                               "success_frac", "waypoints_mean",
                                               "power_mean", "settled_pos_rmse",
                                               "rev_frac")):
    """Delta(alpha) = metric(alpha) - metric(0) *within each seed*, mean with
    a paired bootstrap CI. Zero line = no effect."""
    plt = _plt()
    fig, axes = plt.subplots(len(metrics), len(cells),
                             figsize=(4.6 * len(cells), 2.5 * len(metrics)),
                             squeeze=False)
    for j, (task, d) in enumerate(cells.items()):
        for i, mname in enumerate(metrics):
            ax = axes[i, j]
            key = f"eval_{mname}"
            v = d.get(key)
            if v is None or np.allclose(np.nan_to_num(v), 0):
                ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                        transform=ax.transAxes, color=INK2)
                ax.set_axis_off()
                continue
            rows = np.array([paired_ci(v[ai] - v[0])
                             for ai in range(len(d["alphas"]))])
            m, lo, hi = rows.T
            sig = (lo > 0) | (hi < 0)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.errorbar(d["alphas"], m, yerr=[m - lo, hi - m], fmt="o",
                        color=BLUE, ms=4, capsize=3, lw=1.2)
            if sig.any():
                ax.scatter(np.asarray(d["alphas"])[sig], m[sig], s=70,
                           facecolor="none", edgecolor=ORANGE, lw=1.5,
                           zorder=5)
            ax.set_ylabel(r"$\Delta$ " + LABELS.get(mname, mname), fontsize=8)
            if i == 0:
                ax.set_title(task)
            if i == len(metrics) - 1:
                ax.set_xlabel(r"$\alpha$")
    fig.suptitle(r"paired contrasts vs $\alpha=0$ (same seed = same PRNGKey); "
                 "orange ring = 95% CI excludes 0, uncorrected",
                 fontsize=11, color=INK2)
    return _save(fig, out_path)


def envelope_usage(cells, out_path):
    """Is the alpha constraint binding? Reverse usage, floor and ceiling
    saturation, and the deepest reversal, vs alpha."""
    plt = _plt()
    fig, axes = plt.subplots(2, len(cells), figsize=(5.0 * len(cells), 7.0),
                             squeeze=False)
    for j, (task, d) in enumerate(cells.items()):
        ax = axes[0, j]
        for key, c, lab in (("rev_frac", BLUE, "reversed (ω<0)"),
                            ("sat_lo_frac", ORANGE, "at envelope floor"),
                            ("sat_hi_frac", "#1baf7a", "at envelope ceiling")):
            m, lo, hi = _ci_rows(d[f"eval_{key}"] * 100)
            ax.plot(d["alphas"], m, "-o", color=c, lw=1.6, ms=4, label=lab)
            ax.fill_between(d["alphas"], lo, hi, color=c, alpha=0.15, lw=0)
        ax.set(ylabel="% of alive rotor-steps", title=task)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, frameon=False)

        ax = axes[1, j]
        m, lo, hi = _ci_rows(d["eval_omega_min_mean"])
        ax.plot(d["alphas"], m, "-o", color=BLUE, lw=1.6, ms=4)
        ax.fill_between(d["alphas"], lo, hi, color=BLUE, alpha=0.15, lw=0)
        ax.plot(d["alphas"], np.where(np.asarray(d["alphas"]) > 0, -1.0, 0.0),
                "--", color=INK2, lw=0.8, label="envelope floor (blade)")
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$",
               ylabel=r"episode min $\omega/\omega_{max}$")
        ax.set_ylim(-1.05, 0.35)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("envelope usage: is the constraint binding?  (IQM over "
                 "seeds, 95% CI)", fontsize=11, color=INK2)
    return _save(fig, out_path)


def rotor_histograms(cells, out_path):
    """Density of normalised rotor rate over alive rotor-steps, seed-averaged,
    one curve per alpha, log scale so the reverse tail is visible."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(cells), figsize=(5.2 * len(cells), 4.0),
                             squeeze=False)
    for ax, (task, d) in zip(axes[0], cells.items()):
        if "eval_omega_hist" not in d:
            ax.set_axis_off()
            continue
        h = d["eval_omega_hist"].mean(1)  # [A, B]
        nb = h.shape[-1]
        edges = np.linspace(-1, 1, nb + 1)
        cols = alpha_colors(d["alphas"])
        for ai, a in enumerate(d["alphas"]):
            ax.step(edges, np.r_[h[ai], h[ai][-1]], where="post",
                    color=cols[ai], lw=1.4, label=rf"$\alpha$={a:g}")
        ax.axvline(0, color=INK2, lw=0.8, ls="--")
        ax.set(xlabel=r"$\omega/\omega_{max}$", ylabel="density (log)",
               title=task, yscale="log", xlim=(-1, 1))
        ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle("rotor-rate occupancy over alive rotor-steps (seed mean)",
                 fontsize=11, color=INK2)
    return _save(fig, out_path)


def baseline_comparison(cells, out_path, baseline_rows, task="hover",
                        metrics=("crash_frac", "return_iqm", "settled_pos_rmse",
                                 "rev_frac", "power_mean", "smooth_mean")):
    """Learned rows (IQM over seeds, CI) against the classical baseline
    (one deterministic controller per alpha) on the same axes.
    ``baseline_rows``: list of (alpha, eval-dict) from ``evaluate_classical``."""
    plt = _plt()
    d = cells[task]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.9 * len(metrics), 3.8),
                             squeeze=False)
    ba = np.array([a for a, _ in baseline_rows])
    for ax, mname in zip(axes[0], metrics):
        m, lo, hi = _ci_rows(d[f"eval_{mname}"])
        ax.plot(d["alphas"], m, "-o", color=BLUE, lw=1.6, ms=4, label="PPO")
        ax.fill_between(d["alphas"], lo, hi, color=BLUE, alpha=0.15, lw=0)
        bv = np.array([e.get(mname, np.nan) for _, e in baseline_rows])
        ax.plot(ba, bv, "-s", color=ORANGE, lw=1.6, ms=4, label="classical")
        ax.set(xlabel=r"$\alpha$", ylabel=LABELS.get(mname, mname))
        if mname in FRACTIONS:
            ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{task}: learned policy vs classical baseline", fontsize=11,
                 color=INK2)
    return _save(fig, out_path)


def demand_sweep(cells, out_path, twr=4.0,
                 metrics=("settled_pos_rmse", "err_rms_infeasible",
                          "err_rms_feasible", "return_iqm", "tilt_max_mean",
                          "inverted_frac", "rev_frac", "sat_hi_frac",
                          "power_mean")):
    """E2's headline: one line per demand level, x = alpha, with the
    predicted knee alpha* = (a_req/g - 1)/TWR drawn as a dashed vertical in
    the level's colour. ``cells`` labels must be ``track:demand{X}g``."""
    from ..experiments.registry import demand_of

    plt = _plt()
    levels = sorted(
        ((demand_of(lbl.split(":")[1]), lbl) for lbl in cells if ":" in lbl),
        key=lambda x: x[0],
    )
    cols = plt.cm.plasma(np.linspace(0.1, 0.85, len(levels)))
    n = len(metrics)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 3.6 * nrow),
                             squeeze=False)
    for i, mname in enumerate(metrics):
        ax = axes[i // ncol, i % ncol]
        for (g, lbl), c in zip(levels, cols):
            d = cells[lbl]
            key = f"eval_{mname}"
            if key not in d or not np.isfinite(d[key]).any():
                continue
            m, lo, hi = _ci_rows(d[key])
            ax.plot(d["alphas"], m, "-o", color=c, lw=1.7, ms=4,
                    label=f"{g:g} g")
            ax.fill_between(d["alphas"], lo, hi, color=c, alpha=0.13, lw=0)
            knee = (g - 1.0) / twr
            if 0 < knee <= 1:
                ax.axvline(knee, color=c, ls="--", lw=1.0, alpha=0.8)
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$",
               ylabel=LABELS.get(mname, mname))
        if mname in FRACTIONS:
            ax.set_ylim(bottom=0)
        if i == 0:
            ax.legend(title="peak demand", fontsize=8, frameon=False)
    for j in range(n, nrow * ncol):
        axes[j // ncol, j % ncol].set_axis_off()
    fig.suptitle(r"E2 demand sweep: dashed = predicted knee "
                 r"$\alpha^* = (a_{req}/g - 1)/\mathrm{TWR}$; IQM over seeds, 95% CI",
                 fontsize=11, color=INK2)
    return _save(fig, out_path)


def classical_demand(rows, out_path, twr=4.0,
                     metrics=("settled_pos_rmse", "err_rms_infeasible",
                              "err_rms_feasible", "crash_frac", "rev_frac",
                              "sat_lo_frac", "sat_hi_frac", "tilt_max_mean",
                              "power_mean")):
    """Classical controller on the demand levels: one line per level, x =
    alpha, predicted knee dashed. ``rows``: list of (g, alpha, eval-dict)."""
    plt = _plt()
    levels = sorted({g for g, _, _ in rows})
    cols = plt.cm.plasma(np.linspace(0.1, 0.85, len(levels)))
    ncol = 3
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 3.6 * nrow),
                             squeeze=False)
    for i, m in enumerate(metrics):
        ax = axes[i // ncol, i % ncol]
        for g, c in zip(levels, cols):
            sel = sorted((a, e) for gg, a, e in rows if gg == g)
            x = [a for a, _ in sel]
            y = [e.get(m, np.nan) for _, e in sel]
            ax.plot(x, y, "-s", color=c, lw=1.7, ms=4, label=f"{g:g} g")
            knee = (g - 1.0) / twr
            if 0 < knee <= 1:
                ax.axvline(knee, color=c, ls="--", lw=1.0, alpha=0.8)
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$",
               ylabel=LABELS.get(m, m))
        if m in FRACTIONS:
            ax.set_ylim(bottom=0)
        if i == 0:
            ax.legend(title="peak demand", fontsize=8, frameon=False)
    for j in range(len(metrics), nrow * ncol):
        axes[j // ncol, j % ncol].set_axis_off()
    fig.suptitle("classical controller on the demand levels (no learning); "
                 r"dashed = predicted knee $\alpha^*=(a_{req}/g-1)/\mathrm{TWR}$",
                 fontsize=11, color=INK2)
    return _save(fig, out_path)


def waypoints_figure(cells, out_path, window=15):
    """E5's headline: waypoints per episode vs alpha with the seeds shown,
    the paired contrast against alpha = 0, segment time split by segment
    elevation (the downward bin is where reverse authority can act; the
    others are controls), capture speed, the captures-per-episode training
    curve, envelope usage, attitude, and crash / inversion rows."""
    plt = _plt()
    d = cells["waypoints"]
    alphas = np.asarray(d["alphas"], dtype=float)
    cols = alpha_colors(alphas)
    fig, axes = plt.subplots(2, 4, figsize=(19.5, 8.4))

    def band(ax, key, c, label=None):
        m, lo, hi = _ci_rows(d[f"eval_{key}"])
        ax.plot(alphas, m, "-o", color=c, lw=1.6, ms=4, label=label)
        ax.fill_between(alphas, lo, hi, color=c, alpha=0.13, lw=0)
        return m

    ax = axes[0, 0]
    v = d["eval_waypoints_mean"]
    rng = np.random.default_rng(0)
    for ai, a in enumerate(alphas):
        ax.scatter(a + rng.uniform(-0.02, 0.02, v.shape[1]), v[ai], s=14,
                   color=cols[ai], alpha=0.7, edgecolor="none", zorder=3)
    band(ax, "waypoints_mean", INK)
    ax.set(xlabel=r"$\alpha$", ylabel="waypoints per episode",
           title="score: IQM over seeds, 95% CI, seeds as dots")
    ax.set_ylim(bottom=0)

    ax = axes[0, 1]
    rows = np.array([paired_ci(v[ai] - v[0]) for ai in range(len(alphas))])
    m, lo, hi = rows.T
    ax.axhline(0, color=INK2, lw=0.8)
    ax.errorbar(alphas, m, yerr=[m - lo, hi - m], fmt="o", color=BLUE, ms=4,
                capsize=3, lw=1.2)
    sig = (lo > 0) | (hi < 0)
    if sig.any():
        ax.scatter(alphas[sig], m[sig], s=70, facecolor="none",
                   edgecolor=ORANGE, lw=1.5, zorder=5)
    ax.set(xlabel=r"$\alpha$", ylabel=r"$\Delta$ waypoints vs $\alpha=0$",
           title="paired contrast (same seed = same PRNGKey)")

    ax = axes[0, 2]
    for key, c, lab in (("seg_time_down", BLUE, "down (elev < -30°)"),
                        ("seg_time_level", INK2, "level"),
                        ("seg_time_up", ORANGE, "up (elev > 30°)")):
        band(ax, key, c, lab)
    ax.set(xlabel=r"$\alpha$", ylabel="time per segment [s]",
           title="segment time by segment elevation")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 3]
    band(ax, "capture_speed_mean", BLUE)
    ax.set(xlabel=r"$\alpha$", ylabel="speed at capture [m/s]",
           title="capture speed")
    ax.set_ylim(bottom=0)

    ax = axes[1, 0]
    if "train_captures_per_ep" in d:
        x = _x_steps(d) / 1e6
        for ai, a in enumerate(alphas):
            c = _smooth(d["train_captures_per_ep"][ai].astype(float), window)
            m, lo, hi = iqm_band(c)
            ax.plot(x, m, color=cols[ai], lw=1.5, label=rf"$\alpha$={a:g}")
            ax.fill_between(x, lo, hi, color=cols[ai], alpha=0.12, lw=0)
        ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.set(xlabel="env steps [M]", ylabel="captures per episode (training)",
           title=f"learning curve, {window}-update moving average")

    ax = axes[1, 1]
    for key, c, lab in (("rev_frac", BLUE, "reversed (ω<0)"),
                        ("sat_lo_frac", ORANGE, "at envelope floor"),
                        ("sat_hi_frac", "#1baf7a", "at envelope ceiling")):
        m, lo, hi = _ci_rows(d[f"eval_{key}"] * 100)
        ax.plot(alphas, m, "-o", color=c, lw=1.6, ms=4, label=lab)
        ax.fill_between(alphas, lo, hi, color=c, alpha=0.13, lw=0)
    ax.set(xlabel=r"$\alpha$", ylabel="% of alive rotor-steps",
           title="envelope usage")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    band(ax, "tilt_max_mean", BLUE, "episode max")
    band(ax, "tilt_mean", ORANGE, "per-step mean")
    ax.set(xlabel=r"$\alpha$", ylabel="tilt [deg]", title="attitude")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 3]
    band(ax, "crash_frac", BLUE, "arena / rate termination")
    band(ax, "inverted_frac", ORANGE, "steps past 90° tilt")
    ax.set(xlabel=r"$\alpha$", ylabel="fraction", title="crash and inversion")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)

    fig.suptitle("E5 waypoints: still target that teleports on capture; "
                 "IQM over seeds with 95% CI", fontsize=11, color=INK2)
    return _save(fig, out_path)


def _variant_level(label):
    """Numeric level in a ``task:variant`` label (-1 for the base cell)."""
    if ":" not in label:
        return -1.0
    m = re.search(r"(\d+(?:\.\d+)?)", label.split(":")[1])
    return float(m.group(1)) if m else 0.0


def variant_series(cells, out_path, metrics, title, ncol=3):
    """One line per cell (variant level) against alpha, one panel per
    metric: the E3/E4 view, with the base cell drawn as the reference."""
    plt = _plt()
    labels = sorted(cells, key=_variant_level)
    cols = plt.cm.plasma(np.linspace(0.1, 0.85, len(labels)))
    n = len(metrics)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 3.5 * nrow),
                             squeeze=False)
    for i, mname in enumerate(metrics):
        ax = axes[i // ncol, i % ncol]
        drawn = False
        for lbl, c in zip(labels, cols):
            d = cells[lbl]
            key = f"eval_{mname}"
            if key not in d or not np.isfinite(d[key]).any():
                continue
            m, lo, hi = _ci_rows(d[key])
            name = lbl.split(":")[1] if ":" in lbl else "reference"
            ax.plot(d["alphas"], m, "-o", color=c, lw=1.7, ms=4, label=name)
            ax.fill_between(d["alphas"], lo, hi, color=c, alpha=0.13, lw=0)
            drawn = True
        if not drawn:
            ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                    transform=ax.transAxes, color=INK2)
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$",
               ylabel=LABELS.get(mname, mname))
        if mname in FRACTIONS:
            ax.set_ylim(bottom=0)
        if i == 0:
            ax.legend(fontsize=8, frameon=False)
    for j in range(n, nrow * ncol):
        axes[j // ncol, j % ncol].set_axis_off()
    fig.suptitle(title + "; IQM over seeds, 95% CI", fontsize=11, color=INK2)
    return _save(fig, out_path)


def all_figures(sweep_dir, fig_dir, baseline_rows=None, **cell_filter):
    """Write the whole family into ``fig_dir``; returns the paths."""
    cells = load_cells(sweep_dir, **cell_filter)
    fig_dir = pathlib.Path(fig_dir)
    paths = []
    if any(":demand" in k for k in cells):
        paths.append(demand_sweep(cells, fig_dir / "demand_sweep.png"))
    if "waypoints" in cells:
        paths.append(waypoints_figure(cells, fig_dir / "waypoints.png"))
    if any(":upset" in k for k in cells):
        paths.append(variant_series(
            cells, fig_dir / "upset_series.png", UPSET_METRICS,
            "E3 upset recovery: hover from widened initial states"))
    if any(":impulse" in k for k in cells):
        paths.append(variant_series(
            cells, fig_dir / "impulse_series.png", IMPULSE_METRICS,
            "E4 impulse severity: one velocity + body-rate impulse per episode"))
    paths += [
        training_curves(cells, fig_dir / "training_curves.png"),
        time_to_threshold(cells, fig_dir / "time_to_threshold.png"),
        seed_strips(cells, fig_dir / "seed_strips.png"),
        metric_grid(cells, fig_dir / "metric_grid.png"),
        paired_contrasts(cells, fig_dir / "paired_contrasts.png"),
        envelope_usage(cells, fig_dir / "envelope_usage.png"),
        rotor_histograms(cells, fig_dir / "rotor_histograms.png"),
    ]
    if baseline_rows and "hover" in cells:
        paths.append(baseline_comparison(
            cells, fig_dir / "baseline_vs_ppo_hover.png", baseline_rows))
    return paths
