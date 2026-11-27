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

- **They use it, and pay where they use it heavily.** Policies given reverse
  authority reverse rotors on 0.2–11% of rotor-steps depending on the task.
  On waypoints, where they use it most, that costs 9% more rotor power for
  the same score.
- **Its physical signature is measurable, below the outcome.** After an
  upward kick the fully bidirectional vehicle overshoots 11–19% less,
  monotonically in α. Recovery rate, crash rate and return do not move.
- **Forward thrust is what the tasks use.** With total thrust authority held
  constant, the vehicle that keeps all of it forward intercepts 0.19 s sooner
  (0.75 against 0.97 s) at the same capture rate, and at the long budget
  hovers at least as well.
- **The null is robust.** It holds at two training budgets, under two
  actuator mechanisms, and for PPO, SAC and TD3 wherever the task is learned.
- **Reverse thrust changes how learners learn, not what they reach.** SAC and
  TD3 learn intercept sooner with it and tracking later. At the long budget
  the tracking gap is gone and the intercept gap in the final policies is no
  longer distinguishable from zero.

![α sweep on hover, track and intercept](docs/figures/e1_tasks_30m.png)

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

Every experiment sweeps the same six α levels with ten seeds per cell,
uses the same PRNG key for seed *j* at every α so contrasts against
`α = 0` are paired, and is run at two training budgets, 30 M and 100 M
steps per run. Each one changes exactly one other thing.

**E1–E5 change the task** — does reverse thrust help *here*?

| | What it changes | Answer |
|---|---|---|
| **E1** | the standard tasks: hover, track, intercept | null on every outcome |
| **E2** | track demanding 0.5–3 g of downward acceleration | no knee; the vehicle inverts instead |
| **E3** | hover starting tilted, up to fully inverted | null; recovery uses positive thrust |
| **E4** | hover with a sudden 2–6 m/s kick | outcome null; upward overshoot 11–19% smaller at α = 1 |
| **E5** | waypoint navigation, scored on speed | null on waypoints captured |

**E6–E8 keep the task and change how the comparison is made** — is the
answer an artifact of the setup?

| | What it changes | Answer |
|---|---|---|
| **E6** | the learning algorithm: SAC and TD3 instead of PPO | null where the task is learned; on intercept, which they never learn, they learn sooner with reverse thrust |
| **E7** | total thrust held constant | no outcome favours reverse thrust; all-forward captures 0.19 s sooner |
| **E8** | how a rotor reverses: two actuator mechanisms | same null under both |

**E9 trains nothing**: the policies of E1 and E3 are re-tested under wind,
extra mass and a dead rotor. Nothing separates by α.

## Setup

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -m "not slow"   # 214 tests, ~2 min
.venv/bin/python -m pytest                 # all 225 (adds 11 that train)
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
# everything: every experiment at both budgets, then the eval-only stages
scripts/run_all.sh > results/run_all.log 2>&1

# one experiment at one budget
python scripts/run_full_sweeps.py --sweeps e4 --budget 100 --out results

# reading a run
python scripts/readout_series.py --sweep e4 --budget 100   # tables, paired contrasts
python scripts/plot_sweep.py --sweep e1 --budget 30 --out results --baseline   # diagnostic figures
python scripts/render_sweep.py --sweep e1 --budget 30 --out results            # GIFs, best seed per cell
```

A run is an experiment at a budget and lives in
`results/<experiment>_<N>m/`. Runs resume: a cell already on disk is
skipped, so a crashed run continues where it stopped; delete the run's
directory, or pass `--no-resume`, to retrain. Raw cells are gitignored;
each run's summary and manifest, and the figures in `docs/figures/`, are
committed. The whole pipeline is about 15 hours of PPO and 18 hours of
SAC/TD3 on one RTX 4070 SUPER.

## Layout

```
src/bdquad/dynamics/     quaternion, rigid body, ω-space actuators, aero, RK4
src/bdquad/control/      geometric controller, constrained allocator, classical baseline
src/bdquad/envs/         gymnax-style env core, obs, rewards, tasks (hover, track, intercept, waypoints)
src/bdquad/algos/        in-tree PPO, SAC, TD3 (truncation-aware, hover-biased init)
src/bdquad/experiments/  registry, sweep driver, specs E1–E8, E9 robustness
src/bdquad/analysis/     IQM + stratified bootstrap CIs, figures
tests/                   correctness suite; tests/reference/ is the vendored numpy port oracle
scripts/                 phase gates, sweep runner, readouts, figures, renders
```
