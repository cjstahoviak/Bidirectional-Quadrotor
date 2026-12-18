# Bidirectional Quadrotor — project guide

RL study, **complete and closed (December 2026; no paper is planned,
D41)**: **how much reverse-thrust authority (α ∈ [0,1]) does a quadrotor
need before returns saturate?** α=0 unidirectional, α=1 fully
bidirectional. End-to-end JAX: dynamics, env, and RL updates compile into
one program; seeds and α levels train under `vmap`.

## Read these first

- `docs/REPORT.md` — **the final report**, written for someone who has not
  followed the project: findings, limits, what went wrong, why it stops.
- `docs/CONCLUSIONS.md` — **where the science stands**: the reading of
  every experiment at both budgets, what the data supports, what remains
  open.
- `docs/RESULTS.md` — what the grids measured, separated from what we
  read into it.
- `docs/DECISIONS.md` — **the project's memory.** 41 numbered decisions with
  rationale and measurements, including three failure modes found by running
  (suicide reward D24, exploration collapse D25, published-gains limit cycle
  D27), one wrong prediction corrected by measurement (D5) and one
  termination clause that manufactured the study's first "effects" (D34).
  When changing behavior, check whether a decision covers it; record new
  decisions there.
- `docs/DESIGN.md` — the study design: research question, claims C1–C5 and
  C1′, architecture, phase plan (all 6 phases complete), experiment matrix
  E1–E9.

## Platform

Development happens on **Windows via WSL2** (Ubuntu). JAX ships no CUDA
wheels for native Windows -- `jax[cuda12]` is Linux-only, and native Windows
JAX is CPU-only, which is ~100x too slow for the sweeps. Inside WSL2
everything below is plain Linux. Install the NVIDIA driver on the *Windows
host* only; never install a driver inside WSL. Verify with
`python -c "import jax; print(jax.devices())"` -> should list a
`CudaDevice`. Keep the repo on the WSL filesystem (`~/...`), not `/mnt/c`,
where I/O is far slower. The project venv is `.venv/`; a fresh shell
does not have it on `PATH`, so run tools as `.venv/bin/python …` or
`source .venv/bin/activate` first (the queue script needs `python` on
`PATH`).

## Commands

```sh
pip install -e ".[dev]"                  # CPU; for GPU: pip install "jax[cuda12]"
python -m pytest -m "not slow"            # 214 correctness tests, ~2 min
python -m pytest                          # + 11 that train or run long rollouts
python -m pytest tests/test_actuators.py  # single file during iteration

# phase gates: single runs that rewrite docs/figures/phase*.png (~7 min in total on the GPU)
python scripts/phase1_actuator_report.py  # actuator step responses, reversal time
python scripts/phase2_env_gate.py         # 4096-env cleanliness
python scripts/phase3_train_hover.py      # PPO learns hover (30M steps)
python scripts/phase4_baseline_gate.py    # classical baseline across alpha
python scripts/phase5_train_tasks.py      # track + intercept
python scripts/phase5_offpolicy_gate.py   # SAC/TD3 hover
python scripts/phase6_reduced_grid.py --out /tmp/phase6   # sweep pipeline on a reduced grid

# the experiments (GPU machine)
scripts/run_all.sh > results/run_all.log 2>&1      # everything in results/: ~15 h of PPO, ~18 h of SAC/TD3
python scripts/run_full_sweeps.py --sweeps e4 --budget 100 --out results   # one experiment at one budget
python scripts/run_full_sweeps.py --sweeps e7 e8 --budget 30 100 --out results
python scripts/run_full_sweeps.py --e9 --out results   # eval-only robustness on the 100M E1 and E3 policies
python scripts/classical_rows.py --out results     # classical controller on every cell of E2-E5 (minutes)
python scripts/demand_diagnostics.py               # E2: classical bandwidth scan + time series (minutes)

# reading a run: --sweep picks the experiment, --budget the run (30 or 100)
python scripts/readout_series.py --sweep e3 --budget 100     # any experiment: tables and paired contrasts
python scripts/readout_waypoints.py --budget 100             # E5: waypoints, segment time by elevation
python scripts/readout_demand.py --budget 100                # E2: error split by demand phase, knee estimate
python scripts/plot_sweep.py --sweep e1 --budget 30 --out results --baseline   # diagnostic figure family
python scripts/render_sweep.py --sweep e1 --budget 30 --out results            # GIFs, best seed per cell
python scripts/compare_sweeps.py results/e1_tasks_30m results/e1_tasks_100m    # paired cell-by-cell diff
python scripts/reeval_sweep.py --sweep e1 --budget 30 --out results            # re-evaluate saved policies
python scripts/report_figures.py     # docs/figures/report/: the README's kick GIF and contrasts chart (~2 min, CPU is fine)
```

**An experiment is run at an explicit budget, and that pair is a run.**
`run_full_sweeps.py --sweeps e4 --budget 100` trains run `e4_impulse_100m`
into `results/e4_impulse_100m/`; the study uses 30 and 100 (millions of
env steps per training run) for every experiment (D39).

**Runs resume by default.** `run_sweep` skips every cell whose `.npz` and
policies already sit in the run's directory (`found on disk, skipped
(resume)`), and E9 skips a directory that has `e9_robustness.json`. That
is what makes a crashed queue recoverable, and it means a rerun after a
code or config change silently keeps the old numbers. Delete the run's
directory first or pass `--no-resume`.

**Run exactly one pipeline, as a managed unit.** Two pipelines on one
`results/` directory train the same cells twice at half speed and
overwrite each other's files; it has happened (D39). Check first, then
launch under the user's systemd so there is one named instance with a
status and a stop, passing the one environment variable the interactive
shell sets:

```sh
ps -eo pid,lstart,etime,args | grep -E "run_al[l]|run_full_sw[e]eps"   # must print nothing
systemd-run --user --unit=bdquad-pipeline --working-directory=$PWD \
  --setenv=XLA_PYTHON_CLIENT_PREALLOCATE=false \
  /bin/bash -c 'exec scripts/run_all.sh > results/run_all.log 2>&1'
systemctl --user is-active bdquad-pipeline; systemctl --user stop bdquad-pipeline
```

If cells take about twice as long as the times below, suspect a second
copy before anything else.

**Do not leave `src/` or `scripts/` modified while a run is training.**
Each cell records the revision it was trained at and whether tracked code
differed from it; an uncommitted edit marks every later cell `git_dirty`.
Documents and figures are not code and can be edited and committed freely.

Throughput on the RTX 4070 SUPER: PPO cells run at ~5.5M env-steps/s, flat
in `chunk_size` (D33; leave it at 16), so a cell of 6 α × 10 seeds takes
10 min at 30 M and 22–24 min at 100 M (E2's demand cells 33 min).
SAC/TD3 cells run at ~0.75M env-steps/s at 20 runs per compiled call
(D39): 41–47 min at 30 M and 2.0–2.4 h at 100 M. E9 takes 27–32 min per cell at 2048
envs. Long GPU queues hit sporadic native crashes (`ptxas` segfaults):
`run_all.sh` retries each stage three times; check its log for `GAVE UP`.
The full test suite fails the same way, rarely: in about a dozen full runs
(jax 0.11.1), two fatal interpreter errors and one `IndexError:
absl::container_internal::raw_hash_map<>::at` raised from inside a jitted
call in a slow test, never in the fast subset, and every rerun passed. One
such failure is noise — rerun; the same test failing twice is real.

## Layout

```
src/bdquad/dynamics/     quaternions (JPL!), rigid body, ω-space actuators, RK4
src/bdquad/envs/         gymnax-style env core + hover/track/intercept/waypoints tasks
src/bdquad/control/      geometric controller, constrained allocator, baseline
src/bdquad/algos/        in-tree PPO / SAC / TD3 + replay buffer
src/bdquad/experiments/  registry (tasks, variants), sweep driver, specs E1–E8 and budgets, E9 robustness
src/bdquad/analysis/     IQM + stratified bootstrap, alpha-curve and diagnostic figures
tests/reference/         vendored numpy env = port oracle (deletable post-validation)
docs/figures/            per run: <run>.png headline + <run>/ diagnostic family; classical/; report/; phase*.png
results/<run>/           per run: cell .npz, policies, renders (gitignored) + summary/manifest/E9 JSON (committed)
results/classical/       the classical controller's rows, one JSON per experiment (committed)
references/              background papers (gitignored)
```

Experiments are numbered by kind (D39): **E1–E5 change the task** (E1
standard tasks, E2 demand, E3 upset, E4 impulse, E5 waypoints), **E6–E8
keep E1's tasks and change how the comparison is made** (E6 algorithm, E7
matched authority, E8 mechanism), and **E9** is eval-only robustness.
E2, E3 and E4 are not tasks but registry *variants* of track and hover
(`demand{X}g`, `upset120`/`upset180`, `impulse{dv}`), so they share the
base task's reward, observation and evaluation. A run directory is
`<experiment>_<N>m`: `e1_tasks_30m`, `e6_algorithms_100m`.

## Conventions that are load-bearing (violating them invalidates results)

- **Quaternions are JPL, vector-first, global-to-local**; `qmult` uses
  `−cross` (order-preserving). Do not "fix" signs — `tests/test_quaternion.py`
  pins the convention against the vendored reference.
- **Truncation ≠ termination.** GAE and replay bootstrap `V(final_obs)` on
  truncation, never on termination. `info["final_obs"]` is the true successor.
- **No attitude termination, no ground (D34).** Termination is arena exit
  (20 m, a divergence guard), body rate, or non-finite state. Altitude lost
  is *measured*; a ground at height h is a post-hoc threshold on it
  (`crash_at_1m`, `crash_at_3m`). The observation's position scale
  (`obs.POS_SCALE`) is deliberately not the arena radius.
- **Fairness controls across α** (do not weaken to "help training"):
  α-independent action encoding, shared hover-bias init, static obs
  normalization, identical actuation costs in every task's reward, seed j =
  same PRNGKey at every α. `ControllerGains()` defaults are the *published*
  gains for the port gate; the baseline flies `BASELINE_GAINS`.
- **Reward changes are decisions.** The kernel structure exists because the
  quadratic version trained suicide policies (D24). Record changes in
  DECISIONS.md.
- **One protocol for every experiment (D39).** Six α levels, ten seeds,
  two uniform budgets (30 M and 100 M steps per run). An experiment differs
  from E1 in exactly one respect; do not add one at fewer α levels or a
  one-off budget.
- **The repo shows current results only; no versions.** A superseded run is
  deleted — its `results/` directory, its figures, and its sections in
  RESULTS/CONCLUSIONS — not renamed `_v1`/`_old`. What it showed, if it
  mattered, goes into the decision that replaced it (as D34 does for the
  tilt-termination grid). The two budgets are an experimental factor (D38),
  not versions.
- Tests run in float64 and **pin `JAX_PLATFORMS=cpu`** (`tests/conftest.py`):
  they are correctness checks, small enough that GPU compile overhead
  dominates, and float64 is heavily penalised on consumer NVIDIA cards.
  Override with `JAX_PLATFORMS=cuda python -m pytest` to exercise the GPU
  path. Training runs float32 and uses the GPU normally.
- Model identifiers never go into commits, code, or docs.

## State of the science

All six phases are built and gated. Nine experiments, numbered by kind
(D39), all to one protocol: six α levels, ten seeds, 30 M and 100 M steps
per run. All nine have been run and read at both budgets: 3 120 training
runs.
`docs/CONCLUSIONS.md` carries the reading.

**The headline is a null.** At TWR 4, on six task families, learned
policies gain nothing measurable in outcome from reverse-thrust authority;
they use it, pay for it where they use it heavily, and show its physical
signature below the outcome. Per experiment:

- **E1** (hover, track, intercept): α null on every performance and
  safety metric at both budgets. Intercept is not converged at 30 M
  (85–90% capture, still climbing) and is at 99.6–99.9% at 100 M, where
  the α = 1 policies capture *slower* (4.56 → 3.70 m/s). The α > 0
  policies reverse 4–7% of rotor-steps on intercept, for a rougher action
  and no measurable power cost.
- **E2** (track demand, 0.5–3 g): did not test C1′. Its 3–6 rad/s band
  sits above the closed loop's bandwidth, so at 30 M nothing tracks above
  1 g at any α, and the classical controller meets downward demand > 1 g
  by *inverting* at every α, reversing rotors only in transit — the α = 0
  vehicle flips whenever it has time (~0.4 s). At 100 M the 0.5 g level
  converges (null) and the 1.5–2 g levels turn out to be learning slowly,
  not stuck. The one outcome effect is negative (crash +4–5 points at
  α = 1 at 1.5–2 g) and is a PPO exploration result (C4). At 3 g, beyond
  every envelope, α = 1 has 26% lower error: the direction C1′ predicts,
  at an error level that is not tracking.
- **E3** (upset recovery): null at every severity and both budgets;
  reversal on 0.2–0.5% of rotor-steps. Recovery from inversion is flown
  with positive collective at every α.
- **E4** (impulses): recovery outcomes null. The upward-kick overshoot is
  11–19% smaller at α = 1 at 100 M, monotone and tight (8% on the 6 m/s
  level at 30 M) — the study's cleanest direction-specific effect, still
  not reaching any outcome.
- **E5** (waypoints): 30 M is not a result. At 100 M the policies capture
  8 ± 1 waypoints per 10 s episode at every α, every paired contrast
  covering zero, including the downward-segment time where the physics
  says the effect should sit. The α > 0 policies reverse 4–11% of
  rotor-steps and spend 9% more power for the same count. Policies brake
  to 2–3 m/s for the 0.2 m capture radius and sit 2–3× off the
  acceleration bound; the curves still rise at 100 M and the seed spread
  is the dominant variance.
- **E6** (SAC, TD3): null on hover and track at both budgets. Intercept
  is never learned (57–86% capture at 100 M against PPO's 99.6–99.9%;
  TD3 regresses from 50 M on). What reverse authority changes is learning
  speed, in both directions: SAC and TD3 learn intercept *sooner* with it
  (20–30 points of capture rate at 30–50 M, replicated in the first 30 M
  of the 100 M run) and SAC learns track *later*; by 100 M the track gap
  is gone and the evaluated intercept gap covers zero. C4, not a
  capability difference. At α = 0 half the
  action range is dead and the off-policy actors chatter in it.
- **E7** (matched authority): no outcome favours reverse authority. At
  100 M the all-forward vehicle captures 0.19 s sooner (0.75 vs 0.97 s,
  monotone across the six levels) at the same capture rate and twice the
  rotor power, and crashes less on hover (0.17% vs 0.46%); at 30 M it is
  behind on hover. C3 is not supported. Every cost and the rotor
  observation are in reference units here (D40).
- **E8** (mechanism): the same null under the blade and the rate
  mechanism, which are identical seed for seed at α = 0 and 1; C5 holds
  in the null sense.
- **E9** (robustness, eval-only): wind and mass error change nothing by
  α; a rotor out crashes 100% at every α.
- **Budget is not monotone.** Track *degrades* at 100 M at every α under
  the budget-relative learning-rate anneal (D38).
- **Why there is no attitude termination.** The E1 grid under a 120°
  tilt clause showed an intercept crash effect and a classical-baseline
  "knee ≈ 0.15"; both were the clause ending recoveries in progress (D34).
- **Small contrasts need a second replicate.** GPU training is not
  bit-reproducible across processes. E8 retrains E1's hover cell and the
  two disagree about a third-of-a-point crash contrast; the bootstrap CIs
  do not include that spread.

Phase-gate single runs at α=1 (`scripts/phase*.py`, each writes a figure
in `docs/figures/`). These are one seed each and move from run to run on
the GPU (open end 7 below); the grids are the numbers that matter:

| | |
|---|---|
| PPO hover | 94% of max return, 0/256 crashes, 3.1 cm settled RMSE (30M steps) |
| PPO track | 0 crashes, full horizon, 0.15 m settled RMSE (30M) |
| PPO intercept | 99.6% capture, mean capture speed 2.42 m/s (75M) |
| SAC / TD3 hover | stable hover after 2M steps (crash 3.1% / 0.4%), below PPO's converged score |
| Classical baseline | flies at every α; 0.0% crashes at every α |
| Phase 6 pipeline | validated on a reduced grid; α=0 learns every task |

## If this is picked up again

The study is closed (D41): there is nothing owed. These are the open ends,
for anyone who reopens it.

```sh
python -m pytest -m "not slow"                                  # ~2 min, expect 214 passed
python scripts/readout_series.py --sweep e4 --budget 100        # the cleanest effect in the study
```

1. **What the data supports** (`docs/CONCLUSIONS.md`): "no measurable gain
   at TWR 4 across six task families, at two budgets, under two mechanisms
   and for three algorithms wherever the task is learned, with the
   envelope used and paid for and its physical signature measured below
   the outcome", not C1. C3 is not supported (E7), C5 holds in the null
   sense (E8), C4 holds both ways and is about learners and tasks (E2,
   E6). A paper was decided against: the null is narrow, and the two ways
   of making more of it — a methods write-up of the artifacts (D34,
   D38–D40), or an experiment that puts a downward demand faster than the
   ~0.4 s inversion on a task's critical path — are new work, not a
   reframing of this one.
2. **Track's 100 M degradation** is a PPO-schedule finding (D38): the
   anneal is budget-relative. If a converged 100 M track row is wanted,
   anneal on a fixed step count or KL-adapt the rate — a protocol decision
   to record before rerunning that cell.
3. **E5 follow-ups are decisions, not runs:** (i) the capture radius
   (0.2 m makes aim-and-brake the critical path; 0.5 m, or scoring
   segment progress, would put the transit on it); (ii) budget (still
   rising at 100 M; 200 M settles the seed spread). A run directory is
   named by experiment and budget only, so a capture-radius rerun at
   100 M lands in the existing `e5_waypoints_100m/` and resume skips it
   whole: delete that directory first. A bidirectional-aware classical
   controller (thrust sign chosen to minimise rotation) is still wanted
   for an eval-only capability row.
4. **Off-policy intercept.** SAC and TD3 never learn it, so E6 cannot say
   whether a converged off-policy policy differs by α. More steps is not
   the route (TD3 regresses); a configuration under which they converge
   would be. Related and cheap to test: an action encoding without the
   dead half-range at α = 0 (D7), in which they chatter.
5. **Convergence.** At 100 M hover, PPO's intercept, E3, E4 and E2's low
   level are converged; E5 and E2's 1.5–2 g levels still rise; off-policy
   intercept is not converging. Track: see 2.
6. A rotor-failure-trained variant is needed before E9's rotor-out row
   can speak to α.
7. **Reproducibility is statistical, not bitwise.** GPU training is
   deterministic within a process and on CPU, but not across GPU
   processes (DECISIONS Part IV): per-seed outcomes move, the grids
   reproduce statistically, and evaluation of a saved policy reproduces
   exactly. After any rerun, refresh the numbers in RESULTS/CONCLUSIONS
   from the readouts. `XLA_FLAGS=--xla_gpu_deterministic_ops=true` makes
   a 2 M-step probe bit-reproducible; whether to adopt it for the sweeps
   (cost unmeasured) is a protocol decision to record first.
8. **Provenance.** E1–E5's cells were trained in September from a tree
   committed afterwards; their manifests say so per cell (`git_dirty`).
   E1's 30 M intercept cell, E6, E7 and E8 were trained from committed
   code. A full rerun (`scripts/run_all.sh` after deleting `results/`)
   would put every cell on one revision.
9. **Memory.** Read off-policy runs only through `load_cells` or the
   scripts built on it: their training curves are 234 000–780 000 points
   per run and the loader block-averages them. Bootstrapping them raw
   took 13 GB and was killed.

`tests/reference/` (the vendored numpy port oracle) is deletable whenever you
are satisfied with the dynamics port, along with `test_port_dynamics.py`.
