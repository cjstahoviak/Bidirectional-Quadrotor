# Bidirectional Quadrotor — project guide

RL study for an ICRA paper: **how much reverse-thrust authority (α ∈ [0,1])
does a quadrotor need before returns saturate?** α=0 unidirectional, α=1
fully bidirectional. End-to-end JAX: dynamics, env, and RL updates compile
into one program; seeds and α levels train under `vmap`.

## Read these first

- `docs/CONCLUSIONS.md` — **where the science stands**: the reading of
  every experiment at both budgets, what the data supports, what remains
  open.
- `docs/RESULTS.md` — what the grids measured, separated from what we
  read into it.
- `docs/DECISIONS.md` — **the project's memory.** 38 numbered decisions with
  rationale and measurements, including three failure modes found by running
  (suicide reward D24, exploration collapse D25, published-gains limit cycle
  D27), one wrong prediction corrected by measurement (D5) and one
  termination clause that manufactured the study's first "effects" (D34).
  When changing behavior, check whether a decision covers it; record new
  decisions there.
- `docs/DESIGN.md` — the study design: research question, claims C1–C5 and
  C1′, architecture, phase plan (all 6 phases complete), experiment matrix
  E1a–E8.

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
python -m pytest -m "not slow"            # 209 correctness tests, ~2 min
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

# the experiments (GPU machine); these two reproduce everything in results/
python scripts/run_full_sweeps.py --sweeps e1a e5 e6 e7 e8 --out results   # registry budgets: 30M, intercept 75M
scripts/queue_100m.sh > results/queue_100m.log 2>&1   # the 100M pass: every PPO grid, E4, E1b (13 h of compute)

# pieces of the above
python scripts/run_full_sweeps.py --steps 100000000 --sweeps e1a --out results   # one grid at another budget -> <name>_100m/
python scripts/run_full_sweeps.py --e4 --e4-dirs results/e1a_alpha_sweep_100m --e4-envs 2048  # eval-only robustness
python scripts/classical_demand.py --out results   # eval-only classical row on E5's demand levels
python scripts/e5_diagnostics.py                   # classical bandwidth scan + time series (minutes)

# reading a run (--name picks a budget directory, e.g. --name e7_impulse_100m)
python scripts/readout_series.py --sweep e6        # any sweep: tables and paired contrasts
python scripts/readout_waypoints.py --out results  # E8: waypoints, segment time by elevation
python scripts/readout_e5.py --out results         # E5: error split by demand phase, knee estimate
python scripts/plot_sweep.py --sweep e1a --out results --baseline   # diagnostic figure family
python scripts/render_sweep.py --sweep e1a --out results     # GIFs, best seed per cell
python scripts/compare_sweeps.py results/<run_a> results/<run_b>   # paired cell-by-cell diff, e.g. two budgets
python scripts/reeval_sweep.py --sweep e1a --out results     # re-evaluate saved policies, no retraining
```

**Sweeps resume by default.** `run_sweep` skips every cell whose `.npz`
and policies already sit in the target directory (`found on disk, skipped
(resume)`), and E4 skips a directory that has `e4_robustness.json`. That
is what makes a crashed queue recoverable, and it means a rerun after a
code or config change silently keeps the old numbers. Delete the run's
directory first or pass `--no-resume`.

`readout_e5.py`, `classical_demand.py` and `reeval_sweep.py` take no
`--name` and see only the base (registry-budget) directory.

Throughput on the RTX 4070 SUPER is ~5.5M env-steps/s for PPO cells, flat
in `chunk_size` (D33); leave it at 16. Wall-clock per cell of 6 α × 10
seeds: 10 min at 30 M, 22–24 min at 100 M (E5's demand cells 33 min); E4
27–32 min per cell at 2048 envs; SAC/TD3 intercept ~50 min at 27 M (3 α).
Long GPU queues hit sporadic `ptxas` segfaults: `queue_100m.sh` retries
each stage three times; check its log for `GAVE UP`.

## Layout

```
src/bdquad/dynamics/     quaternions (JPL!), rigid body, ω-space actuators, RK4
src/bdquad/envs/         gymnax-style env core + hover/track/intercept/waypoints tasks
src/bdquad/control/      geometric controller, constrained allocator, baseline
src/bdquad/algos/        in-tree PPO / SAC / TD3 + replay buffer
src/bdquad/experiments/  registry (tasks, variants, budgets), sweep driver, specs E1A–E8, E4 robustness
src/bdquad/analysis/     IQM + stratified bootstrap, alpha-curve and diagnostic figures
tests/reference/         vendored numpy env = port oracle (deletable post-validation)
docs/figures/            per run: <name>.png headline + <name>/ diagnostic family; phase*.png
results/<name>/          per run: cell .npz, policies, renders (gitignored) + summary/manifest/eval JSON (committed)
references/              background papers (gitignored)
```

E5, E6 and E7 are not tasks but registry *variants* of track and hover
(`demand{X}g`, `upset120`/`upset180`, `impulse{dv}`), so they share the
base task's reward, observation and evaluation. Run directories are
`<spec name>`, `<spec name>_<N>m` (`--steps`) or `<spec name>_x<scale>`
(`--scale`).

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

All six phases are built and gated, and every experiment has been run and
read; `docs/CONCLUSIONS.md` carries the reading. PPO grids are reported at
two budgets (D38): 30 M steps per run (intercept 75 M) and a uniform
100 M. E2 and E3 exist at 100 M only, E1b at 3.33× its registry budgets,
and E4 is eval-only on the 100 M E1a and E6 policies.

**The headline is a null.** At TWR 4, on six task families, learned
policies gain nothing measurable in outcome from reverse-thrust authority;
they use it, pay for it in energy, and show its physical signature below
the outcome. Per experiment:

- **E1a** (hover, track, intercept): α null on every performance and
  safety metric at both budgets. Policies with reverse authority use it
  (8% of rotor-steps on intercept) for ~4% more rotor power. At 100 M the
  α = 1 intercept policies capture *slower* (4.56 → 3.70 m/s).
- **E5** (track demand, 0.5–3 g): did not test C1′. Its 3–6 rad/s band
  sits above the closed loop's bandwidth, so at 30 M nothing tracks above
  1 g at any α, and the classical controller meets downward demand > 1 g
  by *inverting* at every α, reversing rotors only in transit — the α = 0
  vehicle flips whenever it has time (~0.4 s). At 100 M the 0.5 g level
  converges (null) and the 1.5–2 g levels turn out to be learning slowly,
  not stuck. The one outcome effect is negative (crash +4–5 points at
  α = 1 at 1.5–2 g) and is a PPO exploration result (C4). At 3 g, beyond
  every envelope, α = 1 has 26% lower error: the direction C1′ predicts,
  at an error level that is not tracking.
- **E8** (waypoints): 30 M is not a result. At 100 M the policies capture
  8 ± 1 waypoints per 10 s episode at every α, every paired contrast
  covering zero, including the downward-segment time where the physics
  says the effect should sit. The α > 0 policies reverse 4–11% of
  rotor-steps and spend 9% more power for the same count. Policies brake
  to 2–3 m/s for the 0.2 m capture radius and sit 2–3× off the
  acceleration bound; the curves still rise at 100 M and the seed spread
  is the dominant variance.
- **E6** (upset recovery): null at every severity and both budgets;
  reversal on 0.2–0.5% of rotor-steps. Recovery from inversion is flown
  with positive collective at every α.
- **E7** (impulses): recovery outcomes null. The upward-kick overshoot is
  11–19% smaller at α = 1 at 100 M, monotone and tight (8% on the 6 m/s
  level at 30 M) — the study's cleanest direction-specific effect, still
  not reaching any outcome.
- **E2** (matched authority): hover does not separate and the all-forward
  vehicle captures at 7.2 vs 4.3 m/s; C3 is not supported. Its
  return/power rows are a normalisation artifact (D38).
- **E3** (mechanism): the same null under the blade and the rate
  mechanism; C5 holds in the null sense.
- **E1b** (SAC, TD3): null on hover and track; on unconverged intercept
  (27 M) the off-policy learners gain from the larger envelope (TD3 +18.5
  points) — C4 in the opposite direction from E5.
- **E4** (robustness): wind and mass error change nothing by α; a rotor
  out crashes 100% at every α.
- **Budget is not monotone.** Track *degrades* at 100 M at every α under
  the budget-relative learning-rate anneal (D38).
- **Why there is no attitude termination.** The E1a grid under a 120°
  tilt clause showed an intercept crash effect and a classical-baseline
  "knee ≈ 0.15"; both were the clause ending recoveries in progress (D34).

Phase-gate single runs at α=1 (`scripts/phase*.py`, each writes a figure
in `docs/figures/`). These are one seed each and move from run to run on
the GPU (next action 8); the grids are the numbers that matter:

| | |
|---|---|
| PPO hover | 94% of max return, 0/256 crashes, 3.1 cm settled RMSE (30M steps) |
| PPO track | 0 crashes, full horizon, 0.15 m settled RMSE (30M) |
| PPO intercept | 99.6% capture, mean capture speed 2.42 m/s (75M) |
| SAC / TD3 hover | stable hover after 2M steps (crash 3.1% / 0.4%), below PPO's converged score |
| Classical baseline | flies at every α; 0.0% crashes at every α |
| Phase 6 pipeline | validated on a reduced grid; α=0 learns every task |

## Next actions (start here)

```sh
python -m pytest -m "not slow"                                  # ~2 min, expect 209 passed
python scripts/plot_sweep.py --sweep e1a --out results --baseline   # regenerate E1a diagnostics
```

1. **Decide what the paper claims** (`docs/CONCLUSIONS.md`): the data
   supports "no measurable gain at TWR 4 across six task families, at two
   budgets, under two mechanisms and three algorithms, with the envelope
   used and paid for and its physical signature measured below the
   outcome", not C1. C3 is not supported (E2), C5 holds in the null sense
   (E3), C4 holds both ways (E5 vs E1b intercept).
2. **Track's 100 M degradation** is a PPO-schedule finding (D38): the
   anneal is budget-relative. If a converged 100 M track row is wanted,
   anneal on a fixed step count or KL-adapt the rate — a protocol decision
   to record before rerunning that cell.
3. **E8 follow-ups are decisions, not runs:** (i) the capture radius
   (0.2 m makes aim-and-brake the critical path; 0.5 m, or scoring
   segment progress, would put the transit on it); (ii) budget (still
   rising at 100 M; 200 M settles the seed spread). Rerun with
   `run_full_sweeps.py --steps N --sweeps e8`; read with
   `readout_waypoints.py --name e8_waypoints_<N>m` and
   `plot_sweep.py --sweep e8 --name …`. A run directory is named by spec
   and budget only, so a capture-radius rerun at 100 M lands in the
   existing `e8_waypoints_100m/` and resume skips it whole: delete that
   directory first. A bidirectional-aware classical controller (thrust
   sign chosen to minimise rotation) is still wanted for an eval-only
   capability row.
4. **Convergence.** At 100 M hover, intercept, E6, E7 and E5's low level
   are converged; E8 and E5's 1.5–2 g levels still rise; E1b's intercept
   cells are far from converged at 27 M. Track: see 2.
5. A matched-authority rerun should first fix the per-configuration
   normalisation (D38); a rotor-failure-trained variant is needed before
   E4's rotor-out row can speak to α.
6. **The classical rows for E6, E7 and E8 have no script.**
   `results/e6_upset/classical_e6_e7.json` and
   `results/e8_waypoints/classical.json` were produced ad hoc (only E5's
   row has one, `classical_demand.py`). They are committed; write the
   script before deleting those directories for a rerun.
7. **Provenance.** Every manifest in `results/` records `git_rev`
   `001cde2`, the parent of the commit that first contained the code that
   produced it. A full rerun from a committed tree makes the manifests
   true; commit before sweeping.
8. **A rerun will not reproduce the numbers digit for digit.** GPU
   training is deterministic within a process and on CPU, but not across
   GPU processes (DECISIONS Part IV): per-seed outcomes move, the grids
   reproduce statistically. After a rerun, refresh the numbers in
   RESULTS/CONCLUSIONS from the readouts. Setting
   `XLA_FLAGS=--xla_gpu_deterministic_ops=true` makes a 2 M-step probe
   bit-reproducible; whether to adopt it for the sweeps (cost unmeasured)
   is a protocol decision to record first.

`tests/reference/` (the vendored numpy port oracle) is deletable whenever you
are satisfied with the dynamics port, along with `test_port_dynamics.py`.
