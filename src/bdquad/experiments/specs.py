"""The paper's experiment definitions (DESIGN.md section 9), as data.

``reduced()`` shrinks any spec for pipeline validation: fewer alphas, fewer
seeds, a fraction of the budget. The full specs are what the GPU machine
runs; nothing else in the code changes between validation and the real thing.
"""

from __future__ import annotations

import dataclasses

from ..dynamics.params import ALPHA_SWEEP
from .sweep import Cell, SweepSpec

__all__ = ["E1A", "E1B", "E2", "E3", "E5", "E6", "E7", "E8", "reduced"]

_TASKS = ("hover", "track", "intercept")

#: E1a -- the headline: alpha sweep x tasks x PPO x 10 seeds.
E1A = SweepSpec(
    name="e1a_alpha_sweep",
    cells=tuple(Cell(t, "ppo") for t in _TASKS),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E1b -- algorithm robustness: 3 alphas x tasks x {SAC, TD3} x 10 seeds
#: (PPO rows come from E1A; chunk small because replay buffers replicate
#: per vmapped pair).
E1B = SweepSpec(
    name="e1b_algos",
    cells=tuple(
        Cell(t, a) for t in _TASKS for a in ("sac", "td3")
    ),
    alphas=(0.0, 0.5, 1.0),
    n_seeds=10,
    chunk_size=4,
)

#: E2 -- matched authority: total envelope span held constant, so any
#: remaining alpha effect is sign flexibility, not raw force.
E2 = SweepSpec(
    name="e2_matched_authority",
    cells=tuple(Cell(t, "ppo", matched_authority=True) for t in _TASKS),
    alphas=(0.0, 0.5, 1.0),
    n_seeds=10,
)

#: E3 -- mechanism sensitivity: blade vs rate at matched static envelope.
E3 = SweepSpec(
    name="e3_mechanism",
    cells=(Cell("hover", "ppo", "blade"), Cell("hover", "ppo", "rate")),
    alphas=(0.15, 0.5, 1.0),
    n_seeds=10,
)

#: E5 -- the demand sweep (DESIGN section 9, C1'): track with the reference
#: rescaled to an exact peak acceleration on every axis, 4 demand levels x
#: alpha x 10 seeds. Predicted knee alpha* = (a_req/g - 1)/TWR. Not shared
#: with E1a: the demand variant also raises the frequency range, so the
#: 0.5 g level is the series' own reference point.
E5 = SweepSpec(
    name="e5_track_demand",
    cells=tuple(
        Cell("track", "ppo", variant=f"demand{g:g}g") for g in (0.5, 1.5, 2.0, 3.0)
    ),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E6 -- upset recovery (D37): hover from widened initial states, severity
#: as a variant; the plain hover cell is the series' reference (E1a's level)
#: and runs again here so every level shares seeds and code revision.
E6 = SweepSpec(
    name="e6_upset",
    cells=(Cell("hover", "ppo"),
           Cell("hover", "ppo", variant="upset120"),
           Cell("hover", "ppo", variant="upset180")),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E7 -- impulse severity (D37): one isotropic velocity + body-rate impulse
#: per episode on hover, in training and evaluation; three magnitudes plus
#: the plain hover reference (identical seeds to E6's: a determinism check).
E7 = SweepSpec(
    name="e7_impulse",
    cells=(Cell("hover", "ppo"),) + tuple(
        Cell("hover", "ppo", variant=f"impulse{v:g}") for v in (2.0, 4.0, 6.0)
    ),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E8 -- waypoints (D36): a still target that teleports on capture; the
#: score is the number captured in the 10 s horizon, and segment time is
#: stratified by segment elevation. 6 alpha x 10 seeds, one cell.
E8 = SweepSpec(
    name="e8_waypoints",
    cells=(Cell("waypoints", "ppo"),),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)


def reduced(
    spec: SweepSpec,
    alphas: tuple[float, ...] = (0.0, 0.5, 1.0),
    n_seeds: int = 3,
    scale: float = 0.2,
    **overrides,
) -> SweepSpec:
    """Pipeline-validation shrink of a full spec (same code path)."""
    return dataclasses.replace(
        spec,
        name=f"{spec.name}_reduced",
        alphas=tuple(a for a in alphas if a in spec.alphas) or spec.alphas[:2],
        n_seeds=n_seeds,
        scale=scale,
        **overrides,
    )
