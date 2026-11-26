"""Figures from sweep summaries: the performance-vs-alpha curve family.

Style follows the repo's other figures (dataviz reference palette, fixed slot
order: blue, orange, aqua; thin marks; recessive grid; one axis per panel).
"""

from __future__ import annotations

import pathlib

import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
VIOLET, SLATE = "#8a56c9", "#6b7480"
INK, INK2 = "#0b0b0b", "#52514e"
SERIES = {"ppo": BLUE, "sac": ORANGE, "td3": AQUA}
#: slot order when a panel's lines are not distinguished by algorithm alone
PALETTE = (BLUE, ORANGE, AQUA, VIOLET, SLATE)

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
    """One panel per task; one line per cell of that task, with a CI band.

    A cell is an (algorithm, mechanism, variant) on a task. Where a panel has
    several, each gets its own line and the legend names what distinguishes
    them: the algorithm (E6), the mechanism (E8), or the variant -- a demand,
    upset or impulse level (E2-E4), with the plain task as "reference".
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    metric_by_task = metric_by_task or HEADLINE

    tasks = sorted({r["task"] for r in rows}, key=TASK_ORDER.index)
    fig, axes = plt.subplots(
        1, len(tasks), figsize=(max(5.0 * len(tasks), 7.5), 4.0), squeeze=False
    )
    for ax, task in zip(axes[0], tasks):
        metric, ylabel = metric_by_task[task]
        sel = [r for r in rows if r["task"] == task and r["metric"] == metric
               and r["authority"] == authority]
        cells = sorted(
            {(r["algo"], r.get("mechanism", ""), r.get("variant", "")) for r in sel},
            key=lambda c: (("ppo", "sac", "td3").index(c[0]), c[1], c[2]),
        )
        varies = [len({c[i] for c in cells}) > 1 for i in range(3)]
        by_algo_only = not (varies[1] or varies[2])
        for n, cell in enumerate(cells):
            pts = sorted(
                (r for r in sel
                 if (r["algo"], r.get("mechanism", ""), r.get("variant", "")) == cell),
                key=lambda r: r["alpha"],
            )
            a = np.array([r["alpha"] for r in pts])
            y = np.array([r["iqm"] for r in pts])
            lo = np.array([r["ci_lo"] for r in pts])
            hi = np.array([r["ci_hi"] for r in pts])
            c = SERIES[cell[0]] if by_algo_only else PALETTE[n % len(PALETTE)]
            names = (cell[0].upper(), cell[1], cell[2] or "reference")
            label = " ".join(x for x, v in zip(names, varies) if v) or cell[0].upper()
            ax.plot(a, y, "-o", color=c, lw=2, ms=5, label=label)
            ax.fill_between(a, lo, hi, color=c, alpha=0.15, lw=0)
        ax.set(xlabel=r"reverse-thrust fraction $\alpha$", ylabel=ylabel,
               title=task)
        if len(cells) > 1:
            ax.legend(frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11, color=INK2)
    fig.tight_layout()
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
