# Bidirectional Quadrotor — project guide

RL study for an ICRA paper: **how much reverse-thrust authority (α ∈ [0,1])
does a quadrotor need before returns saturate?** α=0 unidirectional, α=1
fully bidirectional. End-to-end JAX: dynamics, env, and RL updates compile
into one program; seeds and α levels train under `vmap`.

## Read these first

- `docs/DESIGN.md` — the study design: research question, claims C1–C5,
  architecture, phase plan (all 6 phases complete), experiment matrix E1a–E4.
- `docs/DECISIONS.md` — **the project's memory.** 30+ numbered decisions with
  rationale and measurements, including three failure modes found by running
  (suicide reward D24, exploration collapse D25, published-gains limit cycle
  D27) and one wrong prediction corrected by measurement (D5). When changing
  behavior, check whether a decision covers it; record new decisions there.

## Platform

Development happens on **Windows via WSL2** (Ubuntu). JAX ships no CUDA
wheels for native Windows -- `jax[cuda12]` is Linux-only, and native Windows
JAX is CPU-only, which is ~100x too slow for the sweeps. Inside WSL2
everything below is plain Linux. Install the NVIDIA driver on the *Windows
host* only; never install a driver inside WSL. Verify with
`python -c "import jax; print(jax.devices())"` -> should list a
`CudaDevice`. Keep the repo on the WSL filesystem (`~/...`), not `/mnt/c`,
where I/O is far slower.

## Commands

```sh
pip install -e ".[dev]"                  # CPU; for GPU: pip install "jax[cuda12]"
python -m pytest -m "not slow"            # 189 correctness tests, ~2 min
python -m pytest                          # + 11 that train or run long rollouts
python -m pytest tests/test_actuators.py  # single file during iteration

# phase gates (each reproduces a committed figure in docs/figures/)
python scripts/phase2_env_gate.py         # 4096-env cleanliness
python scripts/phase3_train_hover.py      # PPO learns hover (30M steps)
python scripts/phase4_baseline_gate.py    # classical baseline across alpha
python scripts/phase5_train_tasks.py      # track + intercept
python scripts/phase5_offpolicy_gate.py   # SAC/TD3 hover
python scripts/phase6_reduced_grid.py     # sweep pipeline on a reduced grid

# the real experiments (GPU machine)
python scripts/run_full_sweeps.py --sweeps e1a e1b e2 e3 --out results
```

## Layout

```
src/bdquad/dynamics/     quaternions (JPL!), rigid body, ω-space actuators, RK4
src/bdquad/envs/         gymnax-style env core + hover/track/intercept tasks
src/bdquad/control/      geometric controller, constrained allocator, baseline
src/bdquad/algos/        in-tree PPO / SAC / TD3 + replay buffer
src/bdquad/experiments/  registry, sweep driver, specs E1A/E1B/E2/E3, E4 robustness
src/bdquad/analysis/     IQM + stratified bootstrap, alpha-curve figures
tests/reference/         vendored numpy env = port oracle (deletable post-validation)
results/                 sweep outputs (gitignored; figures/summaries are committed)
```

## Conventions that are load-bearing (violating them invalidates results)

- **Quaternions are JPL, vector-first, global-to-local**; `qmult` uses
  `−cross` (order-preserving). Do not "fix" signs — `tests/test_quaternion.py`
  pins the convention against the vendored reference.
- **Truncation ≠ termination.** GAE and replay bootstrap `V(final_obs)` on
  truncation, never on termination. `info["final_obs"]` is the true successor.
- **Fairness controls across α** (do not weaken to "help training"):
  α-independent action encoding, shared hover-bias init, static obs
  normalization, identical actuation costs in every task's reward, seed j =
  same PRNGKey at every α. `ControllerGains()` defaults are the *published*
  gains for the port gate; the baseline flies `BASELINE_GAINS`.
- **Reward changes are decisions.** The kernel structure exists because the
  quadratic version trained suicide policies (D24). Record changes in
  DECISIONS.md.
- Tests run in float64 and **pin `JAX_PLATFORMS=cpu`** (`tests/conftest.py`):
  they are correctness checks, small enough that GPU compile overhead
  dominates, and float64 is heavily penalised on consumer NVIDIA cards.
  Override with `JAX_PLATFORMS=cuda python -m pytest` to exercise the GPU
  path. Training runs float32 and uses the GPU normally.
- Model identifiers never go into commits, code, or docs.

## State of the science

All six phases are built and gated; **no full grid has been run.** Everything
remaining is running experiments, not writing machinery.

Validated single runs at α=1 (each reproduces a figure in `docs/figures/`):

| | |
|---|---|
| PPO hover | 94% of max return, 0/256 crashes, 4.5 cm settled (30M steps) |
| PPO track | 0 crashes, full horizon, 11.6 cm vs a moving target (30M) |
| PPO intercept | 96.9% capture, mean capture speed 2.16 m/s (75M) |
| SAC / TD3 hover | learned in 2M steps — 15x fewer samples than PPO |
| Classical baseline | flies at every α; crashes fall 2.0%→0.4%, knee ≈ 0.15 |
| Phase 6 pipeline | validated on a reduced grid; α=0 learns every task |

## Next actions (start here)

```sh
python -m pytest -m "not slow"                                  # ~2 min, expect 189 passed
python scripts/run_full_sweeps.py --sweeps e1a --out results     # the headline grid
python scripts/run_full_sweeps.py --sweeps e1b e2 e3 --out results
python scripts/run_full_sweeps.py --analyze --e4 --out results   # figures + robustness
```

1. **E1a is the long pole** (~8.1B env steps). Watch the throughput the driver
   prints for its first cell before committing to the rest; at ≥1M steps/s
   this is hours, not days.
2. **Raise `SweepSpec.chunk_size`** if VRAM allows — 16 for PPO cells, 4 for
   off-policy (each vmapped pair replicates a 500k replay buffer). Cheapest
   available throughput win.
3. **Watch α=0 on hover.** The reduced grid put α=0 *ahead* of α=1 at equal
   budget (return 651 vs 612, 3 seeds, wide CIs). Noise at that sample size,
   but if it survives 10 seeds it speaks to claim C4 (training dynamics), and
   the natural explanation is a smaller effective exploration volume at α=0.
   Do not "fix" it — measure it.
4. The E2 matched-authority ablation is the one a reviewer is most likely to
   demand; E4's rotor-failure case may be the most practically compelling
   result. Both are already implemented.

`tests/reference/` (the vendored numpy port oracle) is deletable whenever you
are satisfied with the dynamics port, along with `test_port_dynamics.py`.
