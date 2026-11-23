"""Aggregate statistics for the sweep results.

Implements the reporting protocol of Agarwal et al. (2021), "Deep RL at the
Edge of the Statistical Precipice": interquartile mean (IQM) as the point
estimate and stratified bootstrap percentile intervals over seeds. Written
in-repo (numpy only) rather than importing ``rliable`` so the exact statistic
behind every figure is auditable next to the code that produced the data --
the same reasoning as the in-tree algorithms (D1).

Conventions: score arrays are indexed ``[..., n_seeds]`` and the bootstrap
resamples the *seed* axis (the stratum is the seed, matching the paired-seed
protocol of DESIGN.md section 9). NaNs propagate deliberately -- a NaN in a
summary table means a metric was undefined for that cell (e.g. settled error
when every episode ended early), never silently dropped data.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

__all__ = ["iqm", "bootstrap_iqm_ci", "summarize_cell", "summarize_sweep"]


def iqm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Interquartile mean along ``axis`` (mean of the middle 50%).

    With n < 4 samples the trim would discard everything, so it degrades to
    the plain mean -- flagged by the caller's n, not hidden here.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[axis]
    if n < 4:
        return x.mean(axis=axis)
    lo, hi = n // 4, n - n // 4
    return np.take(np.sort(x, axis=axis), np.arange(lo, hi), axis=axis).mean(
        axis=axis
    )


def bootstrap_iqm_ci(
    scores: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(IQM, lo, hi): percentile bootstrap over the seed axis of ``scores``.

    ``scores``: shape ``(n_seeds,)`` -- one score per training seed.
    """
    scores = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = scores.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = iqm(scores[idx], axis=-1)
    alpha = (1.0 - ci) / 2.0
    return (
        float(iqm(scores)),
        float(np.quantile(boots, alpha)),
        float(np.quantile(boots, 1.0 - alpha)),
    )


#: metric -> the eval_ key it summarises. Selection per task happens in the
#: plotting/reporting layer; the summary carries all of them.
EVAL_METRICS = (
    "return_iqm",
    "return_mean",
    "ep_len_mean",
    "crash_frac",
    "success_frac",
    "capture_speed_mean",
    "settled_pos_rmse",
    "settle_time_mean",
    "power_mean",
    "energy_total_mean",
    "smooth_mean",
    "rev_frac",
    "sat_lo_frac",
    "sat_hi_frac",
    "omega_min_mean",
    "alt_lost_mean",
    "alt_lost_p90",
    "alt_lost_max",
    "crash_at_1m",
    "crash_at_3m",
    "excursion_max_mean",
    "recovered_frac",
    "tilt_mean",
    "tilt_max_mean",
    "inverted_frac",
    "ref_acc_down_max",
    "infeasible_frac",
    "err_rms_infeasible",
    "err_rms_feasible",
    "waypoints_mean",
    "seg_time_mean",
    "seg_time_down",
    "seg_time_level",
    "seg_time_up",
    "imp_settle_down",
    "imp_settle_level",
    "imp_settle_up",
    "imp_excursion_down",
    "imp_excursion_level",
    "imp_excursion_up",
    "imp_crash_down",
    "imp_crash_level",
    "imp_crash_up",
)


def summarize_cell(npz_path: pathlib.Path) -> list[dict]:
    """One summary row per (alpha, metric) of a cell's results file."""
    from ..experiments.sweep import parse_cell_key

    d = np.load(npz_path)
    meta = parse_cell_key(npz_path.stem)
    task, algo, mech, tag, variant = (meta[k] for k in
                                      ("task", "algo", "mechanism", "authority", "variant"))
    rows = []
    for i, a in enumerate(d["alphas"]):
        for m in EVAL_METRICS:
            key = f"eval_{m}"
            if key not in d:
                continue
            point, lo, hi = bootstrap_iqm_ci(d[key][i])
            rows.append(
                dict(
                    task=task, algo=algo, mechanism=mech,
                    authority=tag, variant=variant, alpha=float(a), metric=m,
                    iqm=point, ci_lo=lo, ci_hi=hi,
                    n_seeds=int(d[key][i].shape[0]),
                )
            )
    return rows


def summarize_sweep(sweep_dir: str | pathlib.Path) -> list[dict]:
    """Summarise every cell file; writes ``summary.json`` next to them."""
    sweep_dir = pathlib.Path(sweep_dir)
    rows = []
    for f in sorted(sweep_dir.glob("*.npz")):
        rows.extend(summarize_cell(f))
    (sweep_dir / "summary.json").write_text(json.dumps(rows, indent=1))
    return rows
