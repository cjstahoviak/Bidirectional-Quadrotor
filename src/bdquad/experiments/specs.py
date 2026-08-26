"""The paper's experiment definitions (DESIGN.md section 9), as data.

``reduced()`` shrinks any spec for pipeline validation: fewer alphas, fewer
seeds, a fraction of the budget. The full specs are what the GPU machine
runs; nothing else in the code changes between validation and the real thing.
"""

from __future__ import annotations

import dataclasses

from ..dynamics.params import ALPHA_SWEEP
from .sweep import Cell, SweepSpec

__all__ = ["E1A", "E1B", "E2", "E3", "reduced"]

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
