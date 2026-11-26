"""The paper's experiment definitions (DESIGN.md section 9), as data.

Every experiment sweeps the same six alpha levels with ten seeds per cell
and changes exactly one other thing. They are numbered by *kind*:

* **E1-E5 change the task** -- does reverse thrust help *here*?
* **E6-E8 keep the task and change how the comparison is made** -- is the
  answer an artifact of the setup?
* **E9** is eval-only robustness on saved policies and has no spec; see
  ``robustness.py`` and :data:`E9_SOURCES`.

A spec is an *experiment*. A *run* is an experiment at one training budget:
:func:`at_budget` gives the spec of a run, whose name -- and results
directory -- is ``<experiment>_<N>m``. Every experiment is run at each of
:data:`BUDGETS` (D39).

``reduced()`` shrinks any spec for pipeline validation: fewer alphas, fewer
seeds, a fraction of the registry budget. Nothing else in the code changes
between validation and the real thing.
"""

from __future__ import annotations

import dataclasses

from ..dynamics.params import ALPHA_SWEEP
from .sweep import Cell, SweepSpec

__all__ = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "SWEEPS", "BUDGETS",
           "E9_SOURCES", "at_budget", "run_name", "reduced"]

_TASKS = ("hover", "track", "intercept")

#: Uniform training budgets [env steps per run]. Budget is an experimental
#: factor, not a version: every experiment is reported at both (D38, D39).
BUDGETS = (30_000_000, 100_000_000)


# ------------------------------------------------------- E1-E5: change the task

#: E1 -- the standard tasks: hover, track and intercept.
E1 = SweepSpec(
    name="e1_tasks",
    cells=tuple(Cell(t, "ppo") for t in _TASKS),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E2 -- downward acceleration demand (C1'): track with the reference
#: rescaled to an exact peak acceleration on every axis, four demand levels.
#: Predicted knee alpha* = (a_req/g - 1)/TWR. Not shared with E1: the demand
#: variant also raises the frequency range, so the 0.5 g level is the
#: series' own reference point.
E2 = SweepSpec(
    name="e2_demand",
    cells=tuple(
        Cell("track", "ppo", variant=f"demand{g:g}g") for g in (0.5, 1.5, 2.0, 3.0)
    ),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E3 -- upset recovery (D37): hover from widened initial states, severity
#: as a variant; the plain hover cell is the series' reference (E1's level)
#: and runs again here so every level shares seeds and code revision.
E3 = SweepSpec(
    name="e3_upset",
    cells=(Cell("hover", "ppo"),
           Cell("hover", "ppo", variant="upset120"),
           Cell("hover", "ppo", variant="upset180")),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E4 -- impulse rejection (D37): one isotropic velocity + body-rate impulse
#: per episode on hover, in training and evaluation; three magnitudes plus
#: the plain hover reference (identical seeds to E3's: a determinism check).
E4 = SweepSpec(
    name="e4_impulse",
    cells=(Cell("hover", "ppo"),) + tuple(
        Cell("hover", "ppo", variant=f"impulse{v:g}") for v in (2.0, 4.0, 6.0)
    ),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E5 -- waypoints (D36): a still target that teleports on capture; the
#: score is the number captured in the 10 s horizon, and segment time is
#: stratified by segment elevation. One cell.
E5 = SweepSpec(
    name="e5_waypoints",
    cells=(Cell("waypoints", "ppo"),),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)


# ---------------------------------------- E6-E8: change how the comparison is made

#: E6 -- learning algorithm: SAC and TD3 on E1's tasks (the PPO rows are
#: E1's). ``chunk_size`` is set by measurement (D39): aggregate throughput
#: on the RTX 4070 SUPER is 0.31 / 0.65 / 0.74-0.86 / 0.74-0.77 M env-steps/s
#: at 4 / 16 / 20 / 30 pairs per chunk, and 20 divides the 60 pairs of a cell
#: evenly. Replay buffers replicate per pair: about 0.14 GB each.
E6 = SweepSpec(
    name="e6_algorithms",
    cells=tuple(
        Cell(t, a) for t in _TASKS for a in ("sac", "td3")
    ),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
    chunk_size=20,
)

#: E7 -- matched authority: total envelope span held constant, so any
#: remaining alpha effect is sign flexibility, not raw force.
E7 = SweepSpec(
    name="e7_matched_authority",
    cells=tuple(Cell(t, "ppo", matched_authority=True) for t in _TASKS),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: E8 -- actuator mechanism: blade vs rate at matched static envelope, on
#: hover. The two coincide by construction at alpha = 0 and alpha = 1 (D6),
#: so those levels are the series' built-in agreement check.
E8 = SweepSpec(
    name="e8_mechanism",
    cells=(Cell("hover", "ppo", "blade"), Cell("hover", "ppo", "rate")),
    alphas=ALPHA_SWEEP,
    n_seeds=10,
)

#: Every trained experiment by its command-line key.
SWEEPS = {"e1": E1, "e2": E2, "e3": E3, "e4": E4, "e5": E5, "e6": E6,
          "e7": E7, "e8": E8}


def run_name(spec: SweepSpec, steps: int) -> str:
    """Name of the run of ``spec`` at ``steps`` env steps per training run:
    ``e1_tasks`` at 30 M is ``e1_tasks_30m``."""
    if steps % 1_000_000:
        raise ValueError(f"budgets are whole millions of steps, got {steps:,}")
    return f"{spec.name}_{steps // 1_000_000}m"


def at_budget(spec: SweepSpec, steps: int) -> SweepSpec:
    """The run of an experiment at a uniform budget of ``steps`` per cell."""
    return dataclasses.replace(spec, name=run_name(spec, steps), timesteps=steps)


#: E9 -- robustness -- is eval-only: nominal, wind, mass error and a rotor
#: out, on the saved policies of these runs (the standard tasks and the
#: upset series at the long budget).
E9_SOURCES = (run_name(E1, BUDGETS[1]), run_name(E3, BUDGETS[1]))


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
