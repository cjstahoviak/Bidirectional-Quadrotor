# Bidirectional Quadrotor

How much *reverse thrust authority* does a quadrotor actually need before the
returns saturate?

Reverse authority is treated as a continuous design parameter `α ∈ [0, 1]` —
`α = 0` unidirectional, `α = 1` fully bidirectional, and in between a fraction
of forward thrust available in reverse — and swept across tasks, RL algorithms
and seeds in an end-to-end JAX simulator.

## Result

At a thrust-to-weight ratio of 4, across hover, tracking, intercept, waypoint
navigation, upset recovery and impulse rejection, learned policies gain
nothing measurable in outcome from reverse-thrust authority.

- **They use it and pay for it.** Policies given reverse authority reverse
  rotors on 0.4–11% of rotor-steps depending on the task, for about 4% more
  rotor power on intercept and 9% more on waypoints.
- **Its physical signature is measurable, below the outcome.** After an
  upward kick the fully bidirectional vehicle overshoots 11–19% less,
  monotonically in α. Recovery rate, crash rate and return do not move.
- **It is not "more force".** With total thrust authority held constant, the
  all-forward vehicle hovers as well and captures faster (7.2 vs 4.3 m/s).
- **The null is robust.** It holds at two training budgets, under two
  actuator mechanisms, and for PPO, SAC and TD3 wherever the task is learned.

![α sweep on hover, track and intercept](docs/figures/e1a_alpha_sweep.png)

[`docs/CONCLUSIONS.md`](docs/CONCLUSIONS.md) has the reading per experiment,
what the data supports, and what remains open.

## Documents

| | |
|---|---|
| [`docs/CONCLUSIONS.md`](docs/CONCLUSIONS.md) | What the data supports, per experiment and overall |
| [`docs/RESULTS.md`](docs/RESULTS.md) | What each grid measured, separated from the reading |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Why each modelling choice was made, and what the stack tests over |
| [`docs/DESIGN.md`](docs/DESIGN.md) | Study design: research question, architecture, experiment matrix |

## Experiments

Six α levels, ten seeds per cell, the same PRNG key for seed *j* at every α,
so contrasts against `α = 0` are paired. Every PPO grid is reported at two
budgets: 30 M steps per run (intercept 75 M) and a uniform 100 M.

| | | |
|---|---|---|
| **E1a** | α sweep on hover, track and intercept, PPO | null on every outcome |
| **E1b** | SAC and TD3 at three α levels | null where the task is learned |
| **E2** | matched total authority | the all-forward vehicle is as good or better |
| **E3** | two actuator mechanisms | same null under both |
| **E4** | eval-only: wind, mass error, a rotor out | nothing separates by α |
| **E5** | downward acceleration demand on track, 0.5–3 g | no knee; the vehicle inverts instead |
| **E6** | upset recovery from up to full inversion | null; recovery uses positive thrust |
| **E7** | velocity impulses of 2–6 m/s | upward overshoot 11–19% smaller at α = 1 |
| **E8** | waypoint navigation, speed as the objective | null on waypoints captured |

## Setup

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -m "not slow"   # 209 tests, ~2 min
.venv/bin/python -m pytest                 # all 220 (adds 11 that train)
```

For GPU, install the matching JAX wheel as well: `pip install -U "jax[cuda12]"`,
then `python -c "import jax; print(jax.devices())"` should list a `CudaDevice`.

**Windows users: run this under WSL2, not native Windows.** JAX publishes no
CUDA wheels for `win_amd64` -- native Windows JAX is CPU-only. In PowerShell,
`wsl --install -d Ubuntu` once, keep the NVIDIA driver on the Windows host
(no driver inside WSL), then work inside the Ubuntu shell. Clone into the WSL
home directory rather than `/mnt/c/...`, which is much slower for I/O.

## Running the experiments (GPU)

```sh
# the grids at their registry budgets (30 M steps per run; intercept 75 M)
python scripts/run_full_sweeps.py --sweeps e1a e5 e6 e7 e8 --out results

# the 100 M pass: every PPO grid at 100 M, E4, and E1b (about 13 h on one GPU)
scripts/queue_100m.sh > results/queue_100m.log 2>&1

# reading a run
python scripts/readout_series.py --sweep e7 --name e7_impulse_100m   # tables, paired contrasts
python scripts/plot_sweep.py --sweep e1a --out results --baseline    # diagnostic figures
python scripts/render_sweep.py --sweep e1a --out results             # GIFs, best seed per cell
```

Sweeps resume: a cell already on disk is skipped, so a crashed run continues
where it stopped. Pass `--no-resume` to retrain. Raw runs land in `results/`
(gitignored apart from each run's summary and manifest), figures in
`docs/figures/`.

## Layout

```
src/bdquad/dynamics/     quaternion, rigid body, ω-space actuators, aero, RK4
src/bdquad/control/      geometric controller, constrained allocator, classical baseline
src/bdquad/envs/         gymnax-style env core, obs, rewards, tasks (hover, track, intercept, waypoints)
src/bdquad/algos/        in-tree PPO, SAC, TD3 (truncation-aware, hover-biased init)
src/bdquad/experiments/  registry, sweep driver, specs E1a–E8, E4 robustness
src/bdquad/analysis/     IQM + stratified bootstrap CIs, figures
tests/                   correctness suite; tests/reference/ is the vendored numpy port oracle
scripts/                 phase gates, sweep runner, readouts, figures, renders
```
