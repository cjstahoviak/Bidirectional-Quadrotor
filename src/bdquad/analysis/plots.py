"""Figures from sweep summaries: the performance-vs-alpha curve family.

Style follows the repo's other figures (dataviz reference palette, fixed slot
order: blue, orange, aqua; thin marks; recessive grid; one axis per panel).
"""

from __future__ import annotations

import pathlib

import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2 = "#0b0b0b", "#52514e"
SERIES = {"ppo": BLUE, "sac": ORANGE, "td3": AQUA}

__all__ = ["alpha_curves", "STYLE", "HEADLINE", "TASK_ORDER"]

STYLE = {
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": "#e5e4e0", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
}

#: headline eval metric per task (the summary carries all metrics; a figure
#: shows the one that defines the task)
HEADLINE = {
    "hover": ("return_iqm", "IQM return"),
    "track": ("return_iqm", "IQM return"),
    "intercept": ("success_frac", "capture rate"),
    "waypoints": ("waypoints_mean", "waypoints per episode"),
}
TASK_ORDER = ("hover", "track", "intercept", "waypoints")


def alpha_curves(
    rows: list[dict],
    out_path: str | pathlib.Path,
    metric_by_task: dict | None = None,
    title: str = "",
    authority: str = "free",
):
    """One panel per task; one line per algorithm; CI band per line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    metric_by_task = metric_by_task or HEADLINE

    tasks = sorted({r["task"] for r in rows}, key=TASK_ORDER.index)
    fig, axes = plt.subplots(
        1, len(tasks), figsize=(5.0 * len(tasks), 4.0), squeeze=False
    )
    for ax, task in zip(axes[0], tasks):
        metric, ylabel = metric_by_task[task]
        for algo in ("ppo", "sac", "td3"):
            sel = sorted(
                (
                    r
                    for r in rows
                    if r["task"] == task
                    and r["algo"] == algo
                    and r["metric"] == metric
                    and r["authority"] == authority
                ),
                key=lambda r: r["alpha"],
            )
            if not sel:
                continue
            a = np.array([r["alpha"] for r in sel])
            y = np.array([r["iqm"] for r in sel])
            lo = np.array([r["ci_lo"] for r in sel])
            hi = np.array([r["ci_hi"] for r in sel])
            c = SERIES[algo]
            ax.plot(a, y, "-o", color=c, lw=2, ms=5, label=algo.upper())
            ax.fill_between(a, lo, hi, color=c, alpha=0.15, lw=0)
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$", ylabel=ylabel,
               title=task)
        if len({r["algo"] for r in rows}) > 1:
            ax.legend()
    if title:
        fig.suptitle(title, fontsize=11, color=INK2)
    fig.tight_layout()
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
