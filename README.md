# Bidirectional Quadrotor

**Does a quadrotor need reverse thrust?** A simulation study, with an answer.

![The same upward kick without and with reverse thrust](docs/figures/report/upward_kick.gif)

*The same upward 4 m/s kick, the same training seed. Without reverse thrust
the vehicle can only stop its rotors and wait for gravity; with it, the
rotors reverse for a quarter of a second and the climb is about half as
high. This is the best case, a kick straight up, and both vehicles are back
on target a second later.*

A bidirectional quadrotor can spin its rotors backwards and push down as
well as up. This study treats that ability as a dial `α`, from `0`
(unidirectional) to `1` (reverse thrust as strong as forward thrust), and
trains 3,120 reinforcement-learning policies in an end-to-end JAX simulator
to see how much of it a quadrotor needs.

**For the tasks tested, the answer is none.** At a thrust-to-weight ratio of
4, on hover, tracking, intercept, waypoint navigation, upset recovery and
impulse rejection, no task outcome depends on reverse thrust. The effect in
the animation is real and sits exactly where the physics says it should, but
it never reaches a success rate, a crash rate or a score.

**Status:** complete and closed (December 2026). The write-up is
[`docs/REPORT.md`](docs/REPORT.md); no paper is planned.

## What it found

![Every headline contrast in the study](docs/figures/report/contrasts.png)

- **Outcomes are flat.** Hover return, capture rate, recovery from
  inversion, waypoints captured: no comparison between no reverse thrust and
  full reverse thrust is distinguishable from zero, at two training budgets
  and under two actuator models.
- **The physics shows up, below the outcome.** After an upward kick the
  bidirectional vehicle overshoots 5–19% less depending on the size of the
  kick, steadily more so as reverse authority grows. Recovery rate and crash
  rate do not move.
- **Policies use it, and pay where they use it most.** They reverse rotors on
  0.2–11% of rotor-steps depending on the task. On waypoints that costs 9%
  more rotor power for the same score.
- **Forward thrust is what these tasks use.** With total thrust held
  constant, the vehicle that keeps all of it forward intercepts in 0.75 s
  against 0.97 s at the same capture rate.
- **It changes how some learners learn, not what they reach.** SAC and TD3
  learn intercept sooner with reverse thrust and tracking later. Neither
  difference is distinguishable from zero in the final policies at the long
  budget.

This is narrower than "reverse thrust is useless". The tasks never reached
the regime where it should decide an outcome (a downward demand faster than
the 0.4 s it takes to flip over), the policies fly well inside the vehicle's
limits, and everything is one thrust-to-weight ratio in simulation. The
[report](docs/REPORT.md#what-this-does-not-show) covers the limits, and the
places where the setup briefly manufactured the effect the study was looking
for.

## The experiments

Every experiment sweeps the same six `α` levels with ten seeds, pairs each
seed across `α`, and is run at 30 M and 100 M training steps. Each one
changes exactly one other thing.

| | What it changes | What it found |
|---|---|---|
| **E1** | The standard tasks: hover, track, intercept | No outcome depends on `α` |
| **E2** | Tracking that demands 0.5–3 g of downward acceleration | No knee; a classical controller inverts instead of reversing |
| **E3** | Hover starting tilted, up to fully inverted | Null; recovery is flown on forward thrust |
| **E4** | Hover with a sudden 2–6 m/s kick | Outcome null; upward overshoot up to 19% smaller at `α = 1` |
| **E5** | Waypoint navigation, scored on speed | Null on waypoints captured |
| **E6** | The learner: SAC and TD3 instead of PPO | Null where the task is learned |
| **E7** | Total thrust held constant | Nothing favours reverse thrust; all-forward intercepts sooner |
| **E8** | How a rotor reverses: two actuator models | The same null under both |
| **E9** | Wind, extra mass, a dead rotor (no training) | Nothing separates by `α` |

E1–E5 change the task. E6–E8 keep the task and change how the comparison is
made, to check the answer is not an artifact of the setup. E9 re-tests
trained policies under conditions they never saw.

## Read more

| | |
|---|---|
| [`docs/REPORT.md`](docs/REPORT.md) | **The final report**: findings, limits, what went wrong, why it stops here |
| [`docs/CONCLUSIONS.md`](docs/CONCLUSIONS.md) | The full reading, experiment by experiment, with tables |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Everything that was measured, separated from its interpretation |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Why each modelling and protocol choice was made |
| [`docs/DESIGN.md`](docs/DESIGN.md) | The study design: vehicle model, tasks, experiment matrix |
| [`docs/figures/`](docs/figures/) | A headline figure and a diagnostic set for every run |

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
python scripts/report_figures.py                                               # the two figures above
```

A run is an experiment at a budget and lives in
`results/<experiment>_<N>m/`. Runs resume: a cell already on disk is
skipped, so a crashed run continues where it stopped; delete the run's
directory, or pass `--no-resume`, to retrain. Raw cells are gitignored;
each run's summary and manifest, and the figures in `docs/figures/`, are
committed. The trained policies (about 1.6 GB) are not in the repository.
The whole pipeline is about 15 hours of PPO and 18 hours of SAC/TD3 on one
RTX 4070 SUPER, and reproduces the results statistically rather than digit
for digit.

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

## License

[MIT](LICENSE). Use it for anything; keep the copyright notice.
