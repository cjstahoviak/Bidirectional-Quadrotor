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
| 6 | Sweep driver and analysis | done (validated on a reduced grid; full runs on GPU) |

## Running the experiments (GPU)

**Windows users: run this under WSL2, not native Windows.** JAX publishes no
CUDA wheels for `win_amd64` -- native Windows JAX is CPU-only. In PowerShell,
`wsl --install -d Ubuntu` once, keep the NVIDIA driver on the Windows host
(no driver inside WSL), then work inside the Ubuntu shell. VS Code's *WSL*
extension edits WSL files from the Windows UI. Clone into the WSL home
directory rather than `/mnt/c/...`, which is much slower for I/O.

```sh
pip install -e ".[dev]" && pip install -U "jax[cuda12]"
python -c "import jax; print(jax.devices())"   # expect [CudaDevice(id=0)]
python scripts/run_full_sweeps.py --sweeps e1a e1b e2 e3 --out results
python scripts/run_full_sweeps.py --analyze --e4 --out results
```

Budgets and chunk-size guidance are in the script's docstring; raw runs land
in `results/` (gitignored), figures in `docs/figures/`, and each sweep writes
a manifest with the git revision it ran from.

## Setup

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -m "not slow"   # 189 tests, ~2 min
.venv/bin/python -m pytest                 # all 200 (adds training tests)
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
src/bdquad/experiments/ sweep driver, specs E1a/E1b/E2/E3, E4 robustness
src/bdquad/analysis/   IQM + stratified bootstrap CIs, alpha-curve figures
tests/reference/       vendored numpy env; the port oracle, deleted after Phase 1
scripts/               verification reports
```
