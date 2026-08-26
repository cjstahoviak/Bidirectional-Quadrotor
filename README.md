# Bidirectional Quadrotor

How much *reverse thrust authority* does a quadrotor actually need before the
returns saturate?

Reverse authority is treated as a continuous design parameter `α ∈ [0, 1]` —
`α = 0` unidirectional, `α = 1` fully bidirectional, and in between a fraction
of forward thrust available in reverse — and swept across tasks, RL algorithms
and seeds in an end-to-end JAX simulator.

## Documents

| | |
|---|---|
| [`docs/DESIGN.md`](docs/DESIGN.md) | Study design: research question, architecture, phase plan, experiment matrix |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Why each modelling choice was made, and what the stack tests over |

## Status

| Phase | | |
|---|---|---|
| 0 | Quaternions, rigid body, aerodynamics, RK4, geometric controller | done |
| 1 | ω-space actuator model and the α axis | done |
| 2 | Environment core, hover task, autoreset | done |
| 3 | PPO vertical slice | done |
| 4 | Constrained allocator, classical baseline | done |
| 5 | Track and intercept tasks; SAC, TD3 | done |
| 6 | Sweep driver and analysis | planned |

## Setup

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest            # 184 tests
.venv/bin/python scripts/phase1_actuator_report.py
```

For GPU, install the matching JAX wheel (`jax[cuda12]`) instead of the CPU
default.

## Layout

```
src/bdquad/dynamics/   quaternion, rigidbody, actuators, aero, integrate, params
src/bdquad/control/    geometric controller, constrained allocator, baseline
src/bdquad/envs/       gymnax-style env core, obs, rewards, tasks/
src/bdquad/algos/      in-tree PPO, SAC, TD3 (truncation-aware, hover-biased init)
tests/reference/       vendored numpy env; the port oracle, deleted after Phase 1
scripts/               verification reports
```
