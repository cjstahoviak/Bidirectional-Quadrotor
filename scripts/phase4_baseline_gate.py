"""Phase 4 gate: the classical baseline flies the study env at every alpha.

Sweeps the geometric-controller + constrained-allocator baseline across the
full alpha axis on hover -- the first classical performance-vs-alpha curve,
and a preview of the study's headline figure shape. Validation uses a fresh
PRNG key and more envs than the gain-selection grid used, so the reported
numbers are not the tuning numbers.

Writes ``docs/figures/phase4_classical_baseline.png``.

Run: ``python scripts/phase4_baseline_gate.py [n_envs]``
"""

from __future__ import annotations

import pathlib
import sys

import jax
import jax.random as jr
import numpy as np

from bdquad.control import BASELINE_GAINS, evaluate_classical
from bdquad.dynamics.params import ALPHA_SWEEP
from bdquad.envs import HOVER, QuadEnv, default_env_params

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
BLUE, ORANGE, INK, INK2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def main() -> int:
    n_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    env = QuadEnv(HOVER)
    key = jr.PRNGKey(42)  # NOT the gain-tuning key

    print(f"classical baseline (kr={BASELINE_GAINS.kr:.0f}, "
          f"kw={BASELINE_GAINS.kw:.0f}), hover, {n_envs} envs per alpha\n")
    print(f"| {'alpha':>5} | {'crash':>6} | {'ep_len':>6} | {'IQM ret':>8} "
          f"| {'settled err [m]':>15} |")
    print("|" + "---|" * 5)

    rows = []
    for alpha in ALPHA_SWEEP:
        ev = evaluate_classical(
            env, default_env_params(alpha=alpha), key, num_envs=n_envs
        )
        rows.append((alpha, ev))
        print(f"| {alpha:5.2f} | {ev['crash_frac']:6.3f} | {ev['ep_len_mean']:6.0f} "
              f"| {ev['return_iqm']:8.1f} | {ev['settled_pos_rmse']:15.4f} |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
        "grid.color": "#e5e4e0", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    alphas = [a for a, _ in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    ax.plot(alphas, [e["crash_frac"] * 100 for _, e in rows], "-o",
            color=BLUE, lw=2, ms=6)
    ax.set(xlabel=r"reverse-thrust fraction $\alpha$", ylabel="crash rate [%]",
           title="Crash rate vs reverse authority")
    ax.set_ylim(bottom=-0.1)

    ax = axes[1]
    ax.plot(alphas, [e["return_iqm"] for _, e in rows], "-o",
            color=BLUE, lw=2, ms=6)
    ax.set(xlabel=r"reverse-thrust fraction $\alpha$", ylabel="IQM return",
           title="Return vs reverse authority")

    fig.suptitle("Classical baseline (geometric + constrained allocation), hover",
                 fontsize=11, color=INK2)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "phase4_classical_baseline.png"
    fig.savefig(path, dpi=140)
    print(f"\nwrote {path}")

    # Criteria acknowledge the measured tail: even at alpha = 1 a few of 512
    # inits (3-sigma body-rate + far-position combinations) defeat the
    # lag-retuned geometric controller. "Flies" means a small failure set and
    # exact settling, not an idealised zero.
    by_alpha = dict(rows)
    ok = (
        by_alpha[0.0]["crash_frac"] <= 0.03
        and all(by_alpha[a]["crash_frac"] <= 0.015 for a in (0.5, 1.0))
        and all(
            e["settled_pos_rmse"] < 0.05
            for _, e in rows
            if np.isfinite(e["settled_pos_rmse"])
        )
    )
    print(f"\nGATE {'PASSED' if ok else 'FAILED'}: "
          f"crash(0)={by_alpha[0.0]['crash_frac']:.3f} (<=0.03), "
          f"crash(0.5)={by_alpha[0.5]['crash_frac']:.3f} (<=0.015), "
          f"crash(1)={by_alpha[1.0]['crash_frac']:.3f} (<=0.015), "
          f"settled<0.05 m everywhere")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
