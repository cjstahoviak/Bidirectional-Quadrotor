# Results

Measured outcomes of the experiment grids, one section per experiment.
Experiments are numbered by kind: **E1–E5 change the task** (does reverse
thrust help *here*?), **E6–E8 keep the task and change how the comparison
is made** (is the answer an artifact of the setup?), and **E9** is
eval-only robustness. Interpretation is kept separate from measurement.

**Protocol, the same everywhere.** Six α levels {0, 0.15, 0.3, 0.5, 0.75,
1}, ten seeds per cell, seed *j* the same PRNGKey at every α so contrasts
against α = 0 are paired; two uniform training budgets, **30 M and 100 M
env steps per run** (D38, D39); evaluation on 4096 held-out environments
per policy with a deterministic policy (D33), under the termination model
of D34. Cell values are the IQM over seeds with 95% bootstrap CIs; paired
contrasts are written Δ(1 − 0) with the CI in brackets.

**Where things are.** A run is an experiment at a budget:
`results/<experiment>_<N>m/` holds its raw cells (gitignored) and its
`summary.json` and `manifest.json` (committed); `docs/figures/<run>.png`
is its headline figure and `docs/figures/<run>/` its diagnostic family.
The classical controller has no budget: its rows are in
`results/classical/` and its figures in `docs/figures/classical/`.
Read a run with `scripts/readout_series.py --sweep e<N> --budget <30|100>`
and a budget pair with `scripts/compare_sweeps.py`.

**Provenance.** Each manifest records, per cell, the revision it was
trained at. E1–E5 were run in September 2026 from a working tree that was
committed afterwards; their cells carry that tree's parent revision and
`git_dirty: true`. E1's 30 M intercept cell, E6, E7 and E8 were run in
November 2026 from committed code. For part of that session two copies
of the pipeline shared the GPU, so the wall-clock times in the November
manifests for E1's intercept cell, E7 and E8 are about twice the
machine's true speed; every one of those cells was checked to be a single
complete run (its saved policies reproduce its saved evaluation exactly).

---

## E1 — standard tasks: hover, track, intercept

*Does reverse thrust help on the standard tasks?* 6 α × 3 tasks × PPO ×
10 seeds. Runs `e1_tasks_30m` and `e1_tasks_100m`; headline
`figures/e1_tasks_30m.png`, diagnostics `figures/e1_tasks_30m/`; renders
`results/e1_tasks_30m/renders/`.

### 30 M

**α is null on every performance and safety metric, on every task.**
IQM over seeds; paired α = 1 − α = 0 contrast in the last column:

| task | metric | α = 0 | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 | Δ(1−0) |
|---|---|---|---|---|---|---|---|---|
| hover | return | 1396 | 1412 | 1407 | 1412 | 1409 | 1408 | +8 [−5, +20] |
| hover | crash-at-1 m | 18.1% | 17.7% | 18.5% | 17.6% | 18.0% | 18.1% | +0.1 pp [−1.0, +1.3] |
| track | return | 1373 | 1372 | 1378 | 1371 | 1366 | 1340 | −38 [−104, +20] |
| intercept | capture rate | 86.4% | 85.1% | 85.9% | 88.5% | 85.3% | 89.5% | +8.0 pp [−2.2, +20.1] |
| intercept | capture speed [m/s] | 1.64 | 1.50 | 1.54 | 1.55 | 1.56 | 1.47 | −0.23 [−0.53, −0.01] |

Altitude lost below start (hover): mean 0.45–0.47 m, p90 1.36–1.39 m,
would-hit-a-ground-at-3 m 0.28–0.39%, flat in α. Excursion, settling time,
settled RMSE and episode length: all flat (`metric_grid.png`,
`paired_contrasts.png`).

**Intercept is not converged at 30 M.** The training capture rate is
still climbing at the end of the budget (43% → 71% → 81% at 50, 75 and
100% of it, mean over α and seeds), the evaluated policies capture 85–90%
and miss the rest, and single seeds range from 33% to 94%. Paired against
α = 0 the capture rate is +2.0, +1.7, +8.6, +0.7 and +8.0 points at
α = 0.15 … 1, every CI covering zero at widths of ±10–15 points. The
converged row is the 100 M one.

**What does depend on α:** reverse usage on intercept (4–6% of
rotor-steps at every α > 0, paired +6.9 points [+4.8, +10.5] at α = 1;
deepest reversal −0.27 ω_max) and, barely, the capture speed (−0.23 m/s
at α = 1). Rotor power and action rate on intercept do not separate
(power −0.027 [−0.099, +0.039]).

**Classical baseline on hover** (`baseline_vs_ppo_hover.png`, same env,
same 4096-env protocol): 0.0% crashes at every α.

**Seed tails are seed noise.** The two bad hover seeds are at α = 0.3
(seed 4: 98% arena exits, a diverged policy) and α = 0.5 (seed 6: hovers
0.5 m off target, never settles); neither end of the α axis has one.

### 100 M

Hover: return within 1 point across α, settled error 3.2–3.5 cm, crash
0.4–0.5 % (up from 0.05–0.18 % at 30 M, a few episodes in 4096); α null
on all of it. Intercept: 99.63–99.88 % capture at every α, crash
0.1–0.4 %; the α = 1 policies capture *slower* (4.56 → 3.70 m/s,
Δ(1−0) −0.80 [−1.43, −0.09]) while reversing 4–7 % of rotor-steps
(monotone in α; deepest reversal −0.36 ω_max). Their action is rougher
(action rate +0.013 [+0.006, +0.022], from 0.016) and their rotor power
is the same (+0.000 [−0.018, +0.018]). Track: degraded (see "Budget",
below); return 1099–1312, settled 0.24–0.55 m, crash 0.7–1.0 %, every α
contrast covering zero.

**How the reverse half is used on intercept.** Over every capture of
every α = 1 policy (256 episodes per policy): a rotor is reversed at some
point in the last 0.3 s before 45% of captures at 100 M (24% at 30 M),
and taken below −0.5 ω_max before 22% (6%); at α = 0.5 the figures are
31% and 6% (14% and 8%). Reverse thrust is a braking aid on some
approaches, not the way the capture is flown.

### Reading

- In the benign regime the answer is unambiguous: **nothing a learned
  policy achieves on hover, track or intercept depends on reverse-thrust
  authority.** Policies with reverse authority use it (4–7% of
  rotor-steps on intercept) and at 100 M fly a rougher action for it,
  with no measurable return and no measurable difference in rotor power.
  This is the clean below-1 g end of the demand curve for C1′.
- Intercept at 30 M is a learning curve, not a result: the capture
  contrast favours α > 0 by up to 8 points inside CIs that cover zero,
  and vanishes at 100 M, where every α captures 99.6–99.9%.
- Safety metrics inherit the termination model. The same grid under a
  120° tilt termination showed an intercept crash effect and a
  classical-baseline "knee" near α = 0.15; both were the clause ending
  recoveries in progress and neither exists here (D34 has the paired
  numbers). That is worth a sentence in the paper: a tilt-based crash
  definition penalises exactly the recoveries reverse authority makes
  possible.
- `alt_lost` is "below the starting altitude". On hover it is a recovery
  metric; on track and intercept it mostly measures the task's own
  vertical motion (crash-at-1 m reads 53% on track because the target
  itself goes there). E3 is where it carries meaning.

---

## E2 — downward acceleration demand on track

*Does reverse thrust help when the task demands more than 1 g downward?*
Track with the reference rescaled to an exact peak acceleration (D35):
`a_req ∈ {0.5, 1.5, 2, 3} g` × 6 α × 10 seeds. Runs `e2_demand_30m` and
`e2_demand_100m`; headline `figures/e2_demand_30m/demand_sweep.png`,
family alongside; renders for 1.5 g in `results/e2_demand_30m/renders/`;
readout via `scripts/readout_demand.py`.

### 30 M

**At 0.5 g the series' reference level tracks; above 1 g nothing does.**
Settled RMSE (IQM over seeds) against the reference's own RMS position:

| demand | ref RMS \|p\| | RMSE α = 0 | RMSE α = 1 | return α = 0 | return α = 1 |
|---|---|---|---|---|---|
| 0.5 g | 0.25 m | 0.38 m | 0.27 m | 1223 | 1289 |
| 1.5 g | 0.75 m | 2.80 m | 3.09 m | 519 | 445 |
| 2 g | 1.00 m | 4.34 m | 4.33 m | 410 | 381 |
| 3 g | 1.50 m | 6.58 m | 6.77 m | 356 | 314 |

Above 1 g the error exceeds what standing still would score, and 5–43%
of episodes leave the 20 m arena. The renders show chasing with 1–3 m lag
and periodic divergence, not loitering. Mean tilt is ~15°, episode-max tilt ~50°, and
`inverted_frac` ≈ 1%, so no configuration follows the downward demand by
flipping. The error split by reference phase (`err_rms_infeasible` vs
`err_rms_feasible`) is flat: the α = 0 vehicle is not failing *where the
physics says it must*, it is failing everywhere.

**The plateau is a learning outcome, not a budget one.** Training return at
1.5, 2 and 3 g rises to ~400–500 by 8–10 M steps and is flat for the
remaining 20 M at every α (`training_curves.png`); 0.5 g is still rising
at 30 M. The plateau value is the uprightness bonus plus a weak coarse-
kernel term — the reward available without tracking. *(Corrected at
100 M, below: at 100 M the 1.5 g cell's return has doubled and is
still rising, so the learning is slow rather than stuck; the reading of
what it learns stands.)*

**The one α effect present is negative and is about training.** Paired
against α = 0 at the same demand, return is lower at α ≥ 0.3 with CIs
excluding zero (1.5 g: −65 to −96; 2 g: −25 to −60; 3 g: −44 to −65),
crash rate is 2–4× higher at α = 1 (1.5 g: 8% → 18%, per-seed up to 43%),
and the α > 0 policies reverse rotors 25–34% of alive rotor-steps
*deterministically* at 40% more rotor power. Reverse authority does not
help a policy that has not learned to track; it gives it more ways to
destabilise itself, and PPO takes them.

### 100 M

| demand | return α = 0 → 1 | settled RMSE α = 0 → 1 | crash Δ(1−0) | reversed | notes |
|---|---|---|---|---|---|
| 0.5 g | 1401 → 1401 | 0.073 → 0.070 m | +0.4 [−0.2, +1.0] | 0.6–0.8 % | converged; null |
| 1.5 g | 1046 → 955 | 0.81 → 0.92 m | +3.9 [+0.1, +9.5] | 17–24 % | still rising; α = 0 best return |
| 2 g | 620 → 611 | 1.96 → 1.84 m | +4.7 [+2.0, +7.4] | 21–31 % | inverted 2.7 % (α = 0) → 1.4 % (α = 1), Δ −2.7 [−5.7, −0.3] |
| 3 g | 370 → 356 | **5.84 → 4.25 m** | +2.7 [−0.5, +5.5] | 27–33 % | settled −1.5 m [−2.5, −0.5]; infeasible-phase error 4.39 → 3.56 m, Δ −0.84 [−1.55, −0.08] |

Budget corrects the 30 M reading in one respect: the 1.5 and 2 g cells
were learning slowly, not stuck (1.5 g: return 454 → 632 → 857 → 960 at
10/30/60/100 M and still rising). The negative α effect on crash rate
persists at 1.5–2 g at a third of its 30 M size (+4–5 points against
+12–14). At 3 g, where 13 % of steps are beyond any α's envelope and no
policy tracks (error 4–6 m against a 1.5 m reference), the α = 1 policies
have 26 % lower settled error and 19 % lower error in the infeasible
phase, CIs excluding zero — the direction C1′ predicts, at an error level
that is not tracking. The α = 0 policies invert on 2.7–6 % of steps at
1.5–2 g against 1.0–3 % for α > 0: the unidirectional vehicle follows the
demand by flipping more often.

### Classical row and diagnostics (eval-only)

`scripts/classical_rows.py` flies the geometric controller with the
constrained allocator on the same four demand levels, following the same
references with full feedforward, 4096 paired envs per point
(`figures/classical/e2_demand.png`,
`results/classical/e2_demand.json`). `scripts/demand_diagnostics.py`
adds a frequency scan and single-episode time series.

| demand | settled RMSE α = 0 | α = 1 | paired change | tilt, episode max | crash |
|---|---|---|---|---|---|
| 0.5 g | 1.59 m | 1.30 m | −18% | 141° → 124° | 0 |
| 1.5 g | 3.30 m | 3.26 m | −1% | 170° at every α | 0 |
| 2 g | 3.90 m | 3.87 m | −1% | 170° | 0 |
| 3 g | 5.03 m | 4.99 m | −1% | 170° | 0 |

No knee at α* = {0.125, 0.25, 0.5}. Three things the row shows are more
useful than that absence.

**The 3–6 rad/s band is a bandwidth test, not an authority test**
(`figures/classical/e2_bandwidth.png`). Holding the demand fixed and sweeping only
the frequency band, paired references, 1024 envs, settled RMSE:

| band [rad/s] | 0.5 g, α = 0 | 0.5 g, α = 1 | 1.5 g, α = 0 | 1.5 g, α = 1 |
|---|---|---|---|---|
| [0.3, 2] (E1's) | 0.21 m | 0.21 m | 0.80 m | 0.68 m |
| [1, 2] | 0.22 | 0.22 | 0.73 | 0.69 |
| [2, 3] | 0.32 | 0.32 | 1.26 | 1.20 |
| [3, 4] | 0.67 | 0.62 | 2.92 | 2.82 |
| [4, 6] | 1.88 | 1.56 | 3.56 | 3.52 |

The controller that holds 0.21 m below 2 rad/s holds 1.9 m at 4–6 rad/s
at the *same* 0.5 g: with `kp = kv = 5` the position loop's bandwidth is
~2 rad/s, the attitude loop's ~10 rad/s, and a 30 ms rotor lag sits behind
both. D35's "attitude bandwidth is not binding" counted torque, not phase
lag. PPO saw the same wall: the E2 0.5 g cell (3–6 rad/s) settles at
0.19–0.37 m with 4–5% arena exits where E1's track cell (0.3–2 rad/s)
settles at 0.10–0.16 m with 0.1%. Above 1 g at 3–6 rad/s the classical
error is the reference's own amplitude at every α, as PPO's was.

**The classical controller meets downward demand beyond 1 g by inverting,
at every α** (`e2_timeseries_1.5g_3-6.png`, `e2_timeseries_1.5g_1-2.png`).
The geometric attitude law aligns body-z with the desired thrust vector;
when that vector points down the commanded attitude is inverted and the
allocator needs only positive thrust. Reverse thrust appears only in the
~0.1 s transit through zero thrust (rotors to −2000 rad/s at α = 1, to
the floor at α = 0). The row's α effect is therefore the allocator's
torque authority at low collective (floor saturation 0.7% → 0), which
grows with frequency and not with demand, and the row cannot test C1′ as
written: a controller that never *tries* to push down while upright never
needs the reverse half of the envelope.

**3 g is partly infeasible at any α.** Per-axis peaks add vectorially:
`|a + g ẑ| > 4 g` on 13% of steps at 3 g (0% at 1.5 and 2 g). The
classical row at 3 g and 1–2 rad/s reads it directly: 55% ceiling
saturation, 28% arena exits. Steps needing negative collective or
inversion: 15%, 23%, 32% at 1.5, 2, 3 g.

### Reading

- **C1′ was not tested, for two independent reasons.** (i) No tracking
  policy exists above 1 g at any α: PPO plateaus at the no-tracking
  reward by 10 M steps, and the classical controller's error at 3–6 rad/s
  is the reference's amplitude. The band was chosen to keep excursions
  small (D35) and put the reference above the closed loop's bandwidth
  instead — a controller property, the same at every α. (ii) Under D34 a
  unidirectional vehicle may invert, and the classical controller does so
  by construction. The prediction assumed an upright vehicle; without a
  tilt clause the quantity that decides whether reverse authority matters
  is the *time available*: inverting takes the attitude loop ~0.4 s
  (0 → 170° in the time series), reversing a rotor takes ~τ_m = 30 ms. A
  sinusoid at 1–2 rad/s leaves 1–2 s of negative collective per cycle, so
  flipping is free and α is null (classical: −5% at 1.5 g); at 3–6 rad/s
  the window is ~0.3 s, but nothing tracks there.
- **The negative α effect is a real C4 result** — the first α-dependent
  outcome in the study with CIs excluding zero after D34 — but it is a
  statement about PPO's exploration under a larger action envelope on a
  task it cannot solve, not about the vehicle. Report it as such; do not
  fold it into C1.
- **What the demand knob has to change.** It must separate *timescale*
  from *bandwidth*: a reference that is inside the bandwidth almost always
  (E1's band, which PPO learns and the classical controller tracks at
  0.1–0.2 m) and demands negative collective in brief, isolated windows
  whose duration τ is swept alongside `a_req`. Prediction: α matters when
  `a_req > g` **and** τ is shorter than the flip time; for long τ the
  α = 0 vehicle inverts and the effect vanishes. Isotropic pulses (random
  direction, analysis stratified by direction) keep D35's fairness
  argument. Demand stays ≤ 2 g, where the vector demand is inside the
  envelope. The waypoints task (D36, E5) is the reactive form of this,
  with segment length as the timescale.
- **Also needed: a bidirectional-aware classical controller** (thrust
  sign chosen to minimise rotation, subject to the α envelope). Without
  it the classical row is a unidirectional controller with extra torque
  authority at every α, and cannot show a knee whatever the task.

---

## E3 — upset recovery

*Does reverse thrust help recover from an upset?* Hover from widened
initial states (D37): the plain hover cell (57° tilt bound) as reference,
`upset120` and `upset180` × 6 α × 10 seeds, scored on the recovery window.
Runs `e3_upset_30m` and `e3_upset_100m`; headline
`figures/e3_upset_30m/upset_series.png`, family alongside; classical rows
in `results/classical/e3_upset.json`; renders for `upset180` in
`results/e3_upset_30m/renders/`.

### 30 M

Recovery outcomes by severity (IQM over seeds; ranges span α):

| level | recovered | settle [s] | altitude lost [m] | crash | reversed rotor-steps | α = 0 floor |
|---|---|---|---|---|---|---|
| reference (57°) | 99.8–99.9% | 1.4–1.6 | 0.45 | 0.1% | 0.2% | 0.09% |
| upset120 | 97.5–98.2% | 1.45–1.49 | 0.78–0.88 | 1.8–2.5% | 0.2% | 0.14% |
| upset180 | 93.4–94.6% | 1.79–1.85 | 1.65–1.79 | 5.5–6.6% | 0.2–0.3% | 0.17% |

Every paired contrast against α = 0 covers zero except a −0.05 s settle
time at three α on upset180 (3%) and sub-0.2-point crash and recovered
shifts on the reference, which 4096 envs resolve but which are 4–8
episodes. One α = 1 reference seed did not learn hover at all (0%
recovered; the same seed at α = 0 is at 99.9%) — the IQM ignores it, the
paired mean does not, hence its −10-point α = 1 contrast.

**The failure mode at 180° is full throttle while inverted**
(`results/e3_upset_30m/renders/`, the 173° draw of the render key). At α = 1
all four rotors go to +ω_max on the first step and stay there: the
vehicle accelerates downward at ~5 g, reaches 27 m/s and leaves the 20 m
arena at 1.3 s without rotating or reversing a rotor. It is the one
situation in the study where reverse collective is exactly the right
tool — upward force with no rotation needed — and the policy that has it
does not use it. Five of the six α levels fail this draw the same way;
the α = 0.3 policy also thrusts inverted for a second (9 m and 10 m/s
lost) but flips in time and settles by 4 s. Which seeds flip in time is
what the 6% crash rate is made of.

**Envelope usage.** Reversed rotor-steps are 0.1–0.3% at every severity
and the α = 0 floor binds on 0.09–0.17%. Recovery from inversion is flown
with positive collective at every α: the flip back is differential thrust
with the collective kept up.

**Classical row** (deterministic, paired). On upset180: 100% recovered at
every α; settle 3.02 → 2.87 s and altitude lost 1.25 → 1.16 m from α = 0
to 1, monotone. The same few-percent, monotone,
torque-at-low-collective improvement every classical row shows.

### 100 M

| level | recovered | settle [s] | altitude lost [m] | crash | reversed |
|---|---|---|---|---|---|
| reference | 99.5 % | 1.02–1.04 | 0.47–0.48 | 0.4–0.5 % | 0.25 % |
| upset120 | 97.5–98.1 % | 1.19–1.22 | 0.79–0.88 | 1.9–2.5 % | 0.3 % |
| upset180 | 96.5–97.1 % | 1.53–1.58 | 1.27–1.35 | 2.9–3.5 % | 0.4–0.5 % |

Every paired contrast against α = 0 covers zero (upset180 recovered
+0.0 [−0.8, +0.9], altitude lost −0.04 [−0.15, +0.07]). The failed α = 1
reference seed of the 30 M run learned at 100 M.

### Reading

- **α is null on recovery outcomes** at both severities of upset and both
  budgets, on a learned policy, with the reverse half of the envelope
  used on well under 1% of rotor-steps.
- **Recovery does not need reverse thrust.** Inverted starts are flown
  back by differential thrust with positive collective, at the price of
  1.7 m of altitude at 180° at 30 M and 1.3 m at 100 M; that price is the
  same at every α because no α = 0 policy is pinned to its floor for long
  enough for it to matter.
- **C4 material:** one α = 1 reference seed failed hover outright at
  30 M and learned at 100 M. Budget, not α.

---

## E4 — impulse rejection

*Does reverse thrust help reject a sudden disturbance?* Hover with one
isotropic velocity impulse of 2, 4 or 6 m/s plus a body-rate impulse at a
random time in every episode, in training and evaluation, identical
across α (D37); the plain hover cell as reference; 6 α × 10 seeds.
Recovery is stratified by the impulse's vertical direction: an upward
kick is the one a unidirectional vehicle can only oppose by free fall or
inversion. Runs `e4_impulse_30m` and `e4_impulse_100m`; headline
`figures/e4_impulse_30m/impulse_series.png`, family alongside; classical
rows in `results/classical/e4_impulse.json`; renders for `impulse6` in
`results/e4_impulse_30m/renders/`.

The hover reference cell is the same cell as E3's, with the same seeds.
Trained in one process the two reproduce to every printed digit of every
metric — a determinism check of the driver that came free.

### 30 M

Recovery after the impulse, by the impulse's vertical direction:

| level | recovered | settle down / level / up [s] | excursion down / up [m] | crash |
|---|---|---|---|---|
| impulse2 | 99.7% | 0.53–0.58 / 0.89–0.94 / 0.99–1.03 | 0.27–0.29 / 0.42–0.44 | 0.3% |
| impulse4 | 99.3–99.9% | 1.03–1.23 / 1.24–1.46 / 1.46–1.69 | 0.61–0.63 / 1.20–1.26 | 0.1–0.3% |
| impulse6 | 72–88% | 2.24–2.87 / 2.80–3.88 / 3.21–4.12 | 1.31–1.45 / 2.76–2.99 | 0.1–0.8% |

Training at impulse6 is still rising steeply at 30 M (return 714 → 1157
over the second half of the budget), impulse4 less so, the upset levels
mildly.

**The physical signature is present and does not move with α.** An
upward kick takes 0.44 / 0.46 / 0.91 s longer to recover from than a
downward one at the three levels, and overshoots 0.14 / 0.63 / 1.53 m
more — free fall against 3 g of thrust, as the envelope says. Paired
across α, the up-minus-down settle gap changes by at most ±0.13 s with
every CI covering zero. The excursion gap does shrink at the top: −0.10 m
at α = 0.75 and −0.24 m [−0.37, −0.13] at α = 1 (upward excursion 2.99 →
2.76 m), and −0.05 m [−0.09, −0.02] at impulse4, α = 1. That is the one
direction-specific effect of reverse authority measured in the study on
a learned policy: 8% of the upward overshoot at the hardest level, with
no change in the time to settle or the fraction that settles.

**Recovered fraction at impulse6 is seed noise.** +14.5 points [5.7,
24.4] at α = 0.15, +16 at 0.3, +5 at 0.5, +15 at 0.75, +1.5 at 1:
non-monotone, not direction-specific (the three bins move together), and
driven by one or two failed seeds per α (6–44% recovered) in a cell that
has not converged.

**Envelope usage.** Reversed rotor-steps are 0.1–0.6% in every cell and
the α = 0 floor binds on 0.09–0.46%. A 6 m/s kick is cancelled with
positive collective at every α: by thrust for a downward kick, by cutting
thrust and falling back for an upward one.

**Classical row** (deterministic, paired). On impulse6: recovered 85.5 →
87.0%; upward settle 3.36 → 3.17 s and upward excursion 2.74 → 2.40 m
(−12%), monotone in α; the downward numbers unchanged or slightly worse.

### 100 M — the direction-specific effect is monotone and tight

| level | recovered | settle down / up [s], α = 0 → 1 | excursion down / up [m], α = 0 → 1 |
|---|---|---|---|
| impulse2 | 99.1–99.5 % | 0.37 → 0.37 / 0.73 → 0.72 | 0.24 → 0.23 / 0.360 → 0.345 |
| impulse4 | 99.4–99.7 % | 0.71 → 0.72 / **1.16 → 1.02** | 0.56 → 0.56 / **1.06 → 0.86** |
| impulse6 | 99.0–99.8 % | 1.28 → 1.27 / **1.57 → 1.50** | 1.16 → 1.15 / **2.06 → 1.84** |

Paired against α = 0: at 4 m/s the upward settle is −0.14 s
[−0.16, −0.11] (12 %) and the upward excursion −0.20 m [−0.22, −0.19]
(19 %); at 6 m/s −0.06 s [−0.11, −0.01] (4 %) and −0.22 m [−0.27, −0.17]
(11 %); at 2 m/s the excursion −0.016 m [−0.019, −0.013] (4 %). Each is
monotone across all six α (4 m/s excursion: 1.064, 1.036, 0.987, 0.942,
0.899, 0.860 m). The downward bins do not move (within ±0.01). The
up-minus-down gap that is the physical signature of the downward-force
limit shrinks by a third at 4 m/s (settle gap 0.46 → 0.31 s, excursion
gap 0.50 → 0.30 m). Recovered fraction and crash do not follow: at 6 m/s
recovered is −0.5 points [−1.07, −0.01] and crash +0.5 points
[+0.03, +0.98] at α = 1. Reversal is 0.4–0.8 % of rotor-steps. The
classical controller's upward excursion on impulse6 goes 2.74 → 2.40 m
(−12 %) over the same α range; the learned policies' 2.06 → 1.84 (−11 %).

### Reading

- **α is null on recovery outcomes** at all three impulse magnitudes and
  both budgets, with the reverse half of the envelope used on under 1% of
  rotor-steps.
- **The upward-overshoot reduction is real, monotone and small.** It
  lands where the physics puts it, has a CI excluding zero at 30 M (8% on
  the 6 m/s level) and is tight and monotone across all six α at 100 M
  (11–19%); the classical controller shows the same size. It does not
  convert into recovery time or rate because the recovery is dominated by
  the return flight, not the overshoot.
- **C4 material:** impulse6 has 1–2 failed seeds per α at 30 M and none
  at 100 M. Budget, not α.

---

## E5 — waypoints

*Does reverse thrust help when speed is the objective?* A still target
that teleports on capture; the score is captures per 10 s episode (D36);
6 α × 10 seeds, one cell. Runs `e5_waypoints_30m` and
`e5_waypoints_100m`; headline `figures/e5_waypoints_100m/waypoints.png`,
family alongside, the 30 M family in `figures/e5_waypoints_30m/`; renders
in each run's `renders/`; readout via `scripts/readout_waypoints.py`;
classical row in `results/classical/e5_waypoints.json`.

### 30 M and 100 M

**30 M is not a result.** Learning starts near 10 M steps and the capture
curve is still steep at 30 M: 1.6–2.0 waypoints per episode, seeds from
0.3 to 4.7, 36–59% arena exits. The 100 M run is what is read.

| α | waypoints / episode, IQM [95% CI] | segment time down / level / up [s] | capture speed [m/s] | crash | reversed rotor-steps |
|---|---|---|---|---|---|
| 0 | 8.31 [6.85, 9.10] | 1.16 / 1.06 / 1.13 | 2.69 | 6.1% | 0 |
| 0.15 | 8.06 [6.25, 9.19] | 1.17 / 1.09 / 1.16 | 2.64 | 7.5% | 4.0% |
| 0.3 | 7.97 [6.97, 8.95] | 1.17 / 1.10 / 1.14 | 2.66 | 7.0% | 5.0% |
| 0.5 | 9.11 [8.19, 9.34] | 1.07 / 0.95 / 1.01 | 2.99 | 6.0% | 5.5% |
| 0.75 | 8.14 [6.56, 9.07] | 1.13 / 1.11 / 1.13 | 2.53 | 5.5% | 10.2% |
| 1 | 7.53 [6.35, 8.78] | 1.11 / 1.14 / 1.18 | 2.27 | 8.9% | 10.6% |

The curves are still rising at 100 M (+0.3 captures over the last 10% of
the budget) and the seed spread is still wide (3.5–10.1 per episode at
α = 0.15; 10 of 60 runs below 6).

**No α effect on the score.** Paired against α = 0, Δ waypoints is −0.2,
+0.0, +0.8, −0.1, −0.4 at α = 0.15 … 1, every CI covering zero at widths
of ±1–2. The α = 0.5 cell is the best and α = 1 the worst; neither is
distinguishable from α = 0. Return, crash rate and capture speed: the
same picture.

**The down bin is not where an effect hides.** At α = 0 downward segments
take 1.16 s against 1.06 level and 1.13 up — a tenth slower, and the same
tenth at every α. The paired Δ of the down-bin time is −0.01, −0.03,
−0.11, −0.05, −0.08 s; only the α = 0.5 one excludes zero (uncorrected),
and its level and up bins move by the same amount, so it is that cell's
overall pace, not a downward effect.

**The α > 0 policies use the envelope without gaining from it.** Reversed
rotor-steps rise monotonically to 10.6% at α = 1 (paired CIs exclude
zero at every α), the deepest reversal per episode reaches −0.87 ω_max,
ceiling saturation is +3.3 points and rotor power +9% at α = 1 (CIs
exclude zero), action smoothness is worse at α ≥ 0.75. Inversion falls
from 8.1% of steps at α = 0 to 3.7% at α = 1 and episode-max tilt from
131° to 115°, both CIs covering zero — a hint, not a result, that reverse
authority substitutes for flipping.

**Where the policies sit against the physics.** The mean segment is 4 m;
1.1 s per segment is 3.6 m/s on average, with 6–7 m/s mid-segment and
2.3–3.0 m/s at capture (the renders show a sawtooth: accelerate, brake to
hit the 0.2 m radius). The acceleration-limited fly-through of 4 m from
rest is 0.46 s at 3.9 g lateral, 0.90 s downward at α = 0 (free fall) and
0.40 s at α = 1; the policies are 2–3× off it, and the α = 0 floor binds
on 2.8% of rotor-steps. The classical PD controller that stops at each
waypoint (`results/classical/e5_waypoints.json`) scores 3.2–3.3 at every α; its down-bin time
goes 2.94 → 2.80 s from α = 0 to 1 (−5%, deterministic and paired) with
the level and up bins unchanged — the predicted direction, from a
controller three times slower again.

### Reading

- **α is null on a task with an explicit speed objective**, at a budget
  where PPO reaches ~8 of a physically possible ~20 captures. The policies
  brake at every waypoint for the 0.2 m radius, so a segment's critical
  path is aim-and-brake rather than the acceleration phase where the
  envelopes differ; and the 30–50% seed spread swamps any ±0.1 s per
  segment that reverse authority could add at these speeds.
- **What the envelope buys shows in the envelope metrics, not the score**
  — the C4 pattern again: α > 0 policies reverse 4–11% of rotor-steps,
  hit the ceiling more, spend 9% more power and invert less, for the same
  count. It should be reported as such.
- **Two knobs before concluding anything, neither turned here.**
  (i) The capture radius sets the precision demand; at 0.2 m the policies
  slow to 2–3 m/s to hit it. A larger radius (0.5 m), or scoring progress
  along the segment rather than captures, would put the transit itself on
  the critical path. (ii) Budget: the curves still rise at 100 M and the
  per-seed spread is the dominant variance; 200 M would settle both.
- A bidirectional-aware classical controller (thrust sign chosen to
  minimise rotation) is still wanted for an eval-only capability row.

---

## E6 — learning algorithm: SAC and TD3

*Is the answer specific to PPO?* SAC and TD3 on E1's three tasks; 2
algorithms × 3 tasks × 6 α × 10 seeds, at the same two budgets as PPO.
Runs `e6_algorithms_30m` and `e6_algorithms_100m`; headline
`figures/e6_algorithms_100m.png` (one line per algorithm), a figure
family per algorithm under each run's `sac/` and `td3/`.

Neither algorithm has a schedule that depends on the budget, so the first
30 M steps of the 100 M run are an independent replicate of the 30 M run.
That is used below.

### 30 M

IQM over seeds; PPO's row is E1's at the same budget:

| task | algo | metric | α = 0 | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 | Δ(1−0) |
|---|---|---|---|---|---|---|---|---|---|
| hover | SAC | return | 1379 | 1380 | 1360 | 1373 | 1384 | 1386 | −24 [−76, +17] |
| hover | TD3 | return | 1374 | 1373 | 1376 | 1388 | 1362 | 1378 | +5 [−10, +19] |
| hover | PPO | return | 1396 | 1412 | 1407 | 1412 | 1409 | 1408 | +8 [−5, +20] |
| track | SAC | settled error | 0.18 m | 0.26 | 0.27 | 0.41 | 0.32 | 0.30 | +0.15 [+0.07, +0.24] |
| track | TD3 | settled error | 0.24 m | 0.22 | 0.30 | 0.31 | 0.24 | 0.28 | +0.03 [−0.10, +0.13] |
| intercept | SAC | capture | 40.3% | 47.7% | 47.6% | 55.5% | 44.6% | 65.3% | +17.8 pp [−4.2, +35.7] |
| intercept | TD3 | capture | 76.5% | 79.6% | 86.5% | 92.0% | 91.1% | 93.6% | +17.6 pp [+9.0, +25.7] |
| intercept | PPO | capture | 86.4% | 85.1% | 85.9% | 88.5% | 85.3% | 89.5% | +8.0 pp [−2.2, +20.1] |

Hover is learned, less precisely than by PPO (settled error 13–26 cm
against 3–5 cm), and flat in α. Track is flat for TD3; SAC is worse at
every α > 0, each paired contrast excluding zero. Intercept is not
learned by either: SAC captures 40–65%, TD3 77–94% with every contrast
from α = 0.3 up excluding zero.

### 100 M

| task | algo | metric | α = 0 | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 | Δ(1−0) |
|---|---|---|---|---|---|---|---|---|---|
| hover | SAC | return | 1385 | 1366 | 1378 | 1360 | 1370 | 1375 | +13 [−21, +52] |
| hover | TD3 | return | 1367 | 1377 | 1377 | 1379 | 1365 | 1375 | +12 [−7, +34] |
| hover | PPO | return | 1424.8 | 1424.5 | 1425.3 | 1424.9 | 1425.2 | 1425.3 | +0.9 [−0.4, +2.3] |
| track | SAC | settled error | 0.22 m | 0.18 | 0.19 | 0.24 | 0.20 | 0.24 | +0.02 [−0.03, +0.07] |
| track | TD3 | settled error | 0.25 m | 0.25 | 0.22 | 0.21 | 0.18 | 0.24 | −0.01 [−0.07, +0.04] |
| intercept | SAC | capture | 64.9% | 56.9% | 72.6% | 72.4% | 79.1% | 79.6% | +11.5 pp [−3.2, +24.6] |
| intercept | TD3 | capture | 82.0% | 70.4% | 78.8% | 79.3% | 84.7% | 86.4% | +6.9 pp [−1.8, +16.8] |
| intercept | PPO | capture | 99.66% | 99.77% | 99.88% | 99.84% | 99.78% | 99.63% | −0.04 pp [−0.24, +0.13] |

**Hover and track: flat in α.** Hover is no more precise than at 30 M
(settled error 12–21 cm; crash 0.04–0.45%). SAC's tracking deficit at
α > 0 is gone. TD3's track *return* is 26 [3, 53] higher at α = 1 with
the same tracking error; about 7 of that is the action-rate penalty its
α = 0 policy pays for chattering (below).

**Intercept is never learned.** At 100 M SAC captures 57–80% and TD3
70–86%, against PPO's 99.6–99.9%, and TD3 is no better than it was at
30 M. The contrast against α = 0 covers zero for both, and α = 0.15 is
the worst level for both (TD3: −10.4 points [−16.4, −4.9] against α = 0).
Both reverse rotors on 25–33% of rotor-steps (PPO: 4–7%), to
−0.9 ω_max, for 12% (TD3) and 19% (SAC) more rotor power at α = 1.

### How intercept is learned, by α

Training capture rate, mean over seeds, through the 100 M run; the last
row of each block is the paired contrast α = 1 minus α = 0:

| | 10 M | 20 M | 30 M | 50 M | 75 M | 100 M |
|---|---|---|---|---|---|---|
| TD3, α = 0 | 47.7% | 67.2% | 68.8% | 84.2% | 82.7% | 75.6% |
| TD3, α = 1 | 47.4% | 85.1% | 92.1% | 90.7% | 86.4% | 84.7% |
| TD3, Δ | −0.2 [−25, +26] | +17.9 [−0.3, +38.1] | **+23.3 [+10.8, +39.6]** | +6.5 [+2.5, +10.5] | +3.7 [−1.3, +9.0] | +9.2 [+1.1, +18.5] |
| SAC, α = 0 | 19.8% | 28.0% | 33.9% | 47.7% | 66.3% | 65.1% |
| SAC, α = 1 | 28.8% | 44.3% | 60.4% | 79.6% | 84.0% | 78.5% |
| SAC, Δ | +9.0 [−2.0, +18.4] | +16.3 [+3.1, +29.2] | +26.4 [+16.1, +37.0] | **+31.9 [+21.0, +42.0]** | +17.7 [+8.4, +27.6] | +13.4 [+3.5, +23.4] |

**With reverse authority both algorithms learn intercept sooner.** TD3
at α ≥ 0.5 reaches its plateau by 20–30 M; at α = 0 and 0.15 it takes
until about 50 M (`e6_algorithms_100m/td3/training_curves.png`). SAC at
α = 1 leads α = 0 throughout, by 32 points at 50 M. The gap at 30 M
replicates in the two independent runs: +15.0 [+6.8, +23.2] and +23.3
for TD3, +17.2 [−3.3, +34.1] and +26.4 for SAC.

**Then the gap closes and TD3 regresses.** Every TD3 cell ends the
100 M run below its own best checkpoint, by 14–17 points at α ≤ 0.5 and
8–9 at α ≥ 0.75. By 100 M the training contrast is +9 (TD3) and +13
(SAC) and the evaluated, deterministic-policy contrast covers zero for
both. PPO's training curves show no α ordering at any point.

**SAC learns track later with reverse authority**, the mirror image.
Its training return at α > 0 trails α = 0 by 17 and 27 at 15 and 30 M in
the 30 M run and by 15 and 21 in the replicate, every CI excluding zero,
then by 12 at 50 M and 5 [−7, +17] at 100 M.

**One thing in the 30 M run did not replicate.** There the α = 0 runs
led for the first half (TD3 20.7% against 9.4% at 3 M) and then fell
back. In the first 30 M of the 100 M run they do not lead at any point.

**At α = 0 the off-policy actors chatter.** Half the action range is
dead there: every negative action commands a stopped rotor (D7). The
action rate `|Δa|²` at α = 0 is 2–9 times that at any α > 0 at both
budgets — at 100 M, TD3 0.40 against 0.07–0.13 on hover and 0.45 against
0.09–0.12 on track; SAC 0.077 against 0.030–0.036 on hover — and flat
across the α > 0 levels. PPO's is 0.001 at every α.

### Reading

- **Where SAC and TD3 learn the task, the null holds** at both budgets.
- **On intercept they show a learning-speed effect, C4, and no converged
  capability difference.** Reverse authority gets both to their plateau
  sooner, by 20–30 points of capture rate at 30–50 M, replicated. Neither
  ever learns the task to PPO's level, TD3 loses ground in the second
  half of the budget at every α, and at 100 M the evaluated contrast
  covers zero. PPO, which does learn it, shows no difference in speed or
  in outcome.
- **The same learners are slower with reverse authority on track.** C4
  holds in both directions within one algorithm, depending on the task.
- **The α = 0 action space is not neutral for every learner.** A dead
  half-range costs PPO nothing measurable and leaves the off-policy
  actors chattering in it. Whether that is part of why they learn
  intercept later at α = 0 is not established.

---

## E7 — matched authority

*Is any benefit sign flexibility, or just more force?* The per-rotor
ceiling is scaled so the total envelope span `T_max (1 + α)` is constant,
anchored at α = 1: the α = 0 vehicle has twice the default forward
ceiling (thrust-to-weight 8) and no reverse, the α = 1 vehicle the
default ceiling (thrust-to-weight 4) plus full reverse, and the levels
between trade one for the other. 6 α × 3 tasks × 10 seeds. Every cost in
the reward and the rotor block of the observation are in units of the
default ceiling, so the same physical state and command are priced and
seen the same at every α (D40). Runs `e7_matched_authority_30m` and
`e7_matched_authority_100m`; headline
`figures/e7_matched_authority_100m.png`, family alongside.

### 30 M

| task | metric | α = 0 | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 | Δ(1−0) |
|---|---|---|---|---|---|---|---|---|
| hover | return | 1389 | 1407 | 1406 | 1407 | 1411 | 1407 | +8 [−6, +27] |
| hover | crash | 0.50% | 0.07% | 0.09% | 0.09% | 0.09% | 0.05% | −1.5 pp [−3.3, −0.0] |
| hover | settled error | 6.4 cm | 4.5 | 4.1 | 4.3 | 4.1 | 3.5 | −2.8 cm [−7.1, +0.2] |
| track | settled error | 0.13 m | 0.13 | 0.21 | 0.11 | 0.11 | 0.09 | −0.07 [−0.15, +0.01] |
| intercept | capture | 93.1% | 92.6% | 86.2% | 81.7% | 87.0% | 85.8% | −2.4 pp [−8.8, +4.6] |
| intercept | capture speed | 1.65 m/s | 1.59 | 1.61 | 1.64 | 1.54 | 1.44 | −0.24 [−0.44, −0.05] |

Two hover seeds did not learn (α = 0 and α = 0.15); the hover contrasts
are over the eight seeds that learned at every α. At this budget the
all-forward vehicle is *behind* on hover — five times the crash rate of
any other level and the largest settled error — and intercept is not
converged at any α (single seeds capture 56–98%).

### 100 M

| task | metric | α = 0 | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 | Δ(1−0) |
|---|---|---|---|---|---|---|---|---|
| hover | return | 1424.9 | 1426.7 | 1425.8 | 1425.8 | 1425.4 | 1424.0 | −1.0 [−3.5, +1.2] |
| hover | crash | 0.17% | 0.25% | 0.19% | 0.37% | 0.46% | 0.46% | +0.24 pp [+0.07, +0.39] |
| hover | settled error | 2.3 cm | 2.3 | 2.5 | 2.7 | 3.2 | 3.2 | +0.7 cm [−0.2, +1.7] |
| hover | altitude lost | 0.43 m | 0.44 | 0.45 | 0.47 | 0.48 | 0.48 | +0.04 [+0.02, +0.06] |
| hover | rotor power | 0.133 | 0.134 | 0.134 | 0.134 | 0.134 | 0.133 | −0.001 [−0.003, −0.000] |
| track | settled error | 0.44 m | 0.65 | 0.40 | 0.52 | 0.73 | 0.55 | +0.03 [−0.27, +0.31] |
| intercept | capture | 99.77% | 99.60% | 99.72% | 99.78% | 99.65% | 99.78% | +0.02 pp [−0.05, +0.09] |
| intercept | time to capture | **0.75 s** | 0.80 | 0.82 | 0.88 | 0.94 | 0.97 | +0.19 s [+0.14, +0.25] |
| intercept | capture speed | 5.46 m/s | 5.78 | 5.24 | 4.58 | 4.19 | 4.26 | −1.35 [−2.39, −0.19] |
| intercept | rotor power | 0.87 | 0.77 | 0.68 | 0.59 | 0.49 | 0.43 | −0.42 [−0.47, −0.35] |
| intercept | return | 215.6 | 216.2 | 218.0 | 219.7 | 221.9 | 222.4 | +6.6 [+3.8, +9.1] |

One α = 1 hover seed did not learn at 100 M (0% recovered); the hover
contrasts are over the nine seeds that learned at every α.

**Hover separates slightly, toward forward thrust.** The crash rate rises
with α from 0.17% to 0.46%, with 5 cm more altitude lost, CIs excluding
zero; return, settled error and rotor power do not separate. The α = 1
vehicle here is E1's α = 1 vehicle, and its numbers match E1's.

**Intercept is flown at the forward ceiling.** Every level captures
99.6–99.8%. Time to capture rises monotonically with α, 0.75 s to 0.97 s,
as the forward ceiling falls: the all-forward vehicle arrives 0.19 s
sooner and 1.3 m/s faster, with twice the rotor power, and saturates its
ceiling on 2% of rotor-steps where the α = 1 vehicle saturates on 8%. It
is the cheaper flight that scores better: return is 6.6 higher at α = 1.
The α > 0 vehicles reverse rotors on 5–7% of rotor-steps.

**Track does not separate** at either budget, and degrades at 100 M at
every α as it does in E1.

### Reading

- **C3 is not supported.** With total authority held constant no outcome
  favours reverse authority. What these tasks use is forward thrust:
  trading it for reverse thrust costs 0.19 s of a 0.75 s capture and a
  quarter of a point of hover crash rate, and buys nothing measurable.
- **It is a question of budget which vehicle looks better on hover.** The
  all-forward vehicle is behind at 30 M and ahead at 100 M. Its policy
  commands a ceiling √2 higher with the same action noise, so it explores
  harder and settles later.
- **Return and time to capture disagree on intercept**, and both are
  real: the all-forward vehicle is faster and pays for it. Which is the
  outcome depends on whether the task prices energy.

---

## E8 — actuator mechanism

*Does the answer depend on how a rotor reverses?* Hover under the two
realisations of α, matched on static envelope and different in transient
(D5): **blade** (the reverse thrust coefficient is α times the forward
one, over the full rate range) and **rate** (the same coefficient, with
the reverse rate limited to √α ω_max). 2 mechanisms × 6 α × 10 seeds.
Runs `e8_mechanism_30m` and `e8_mechanism_100m`; headline
`figures/e8_mechanism_100m.png` (one line per mechanism), the blade
family alongside.

**Agreement check.** At α = 0 and α = 1 the two mechanisms are the same
vehicle by construction (D6). Those cells come out identical seed for
seed, on every metric, at both budgets.

### 30 M and 100 M

IQM over seeds; ranges span the six α levels:

| budget | mechanism | return | crash | settled error | reversed rotor-steps (α > 0) |
|---|---|---|---|---|---|
| 30 M | blade | 1403–1413 | 0.07–0.24% | 3.3–5.2 cm | 0.12–0.21% |
| 30 M | rate | 1403–1414 | 0.05–0.16% | 3.4–5.2 cm | 0.11–0.18% |
| 100 M | blade | 1423.7–1425.7 | 0.35–0.68% | 2.8–4.0 cm | 0.23–0.29% |
| 100 M | rate | 1424.3–1425.9 | 0.35–0.68% | 2.8–3.7 cm | 0.19–0.29% |

**Rate against blade, paired per (α, seed) at the four interior levels.**
At 100 M the return differs by +0.7, +2.9, −0.3 and +0.2 at α = 0.15,
0.3, 0.5, 0.75 — under 0.2% of a return of 1425, one CI of the four
excluding zero ([+0.8, +5.6] at α = 0.3, uncorrected). Settled error,
crash rate and rotor power: every CI covers zero at every interior level
at both budgets. Reverse usage differs by under 0.1 point, in either
direction depending on the level. At 30 M the return differences are
larger and noisier (+7, +17, −5, +107), the last being one blade seed at
α = 0.75 that did not learn.

**Against α, within either mechanism.** At 100 M the return contrast is
+0.9 [−0.0, +1.7] and the settled error −0.9 cm [−1.8, +0.1]. The crash
rate is 0.35% at α = 0 and 0.68% at α = 1, Δ +0.33 points [+0.11, +0.53],
with 4 cm more altitude lost and 1.5% more rotor power, CIs excluding
zero. The blade cell here is the same cell as E1's hover, trained in a
different process, and E1's replicate reads Δ crash +0.07 [−0.16, +0.37]
and no power difference: a third of a point is 13 episodes in 4096, and
the two replicates differ by as much as the effect.

**Seeds that did not learn.** At 30 M two of the 120 runs never learned
to hover (0% recovered): the blade seed at α = 0.75 above, and one seed
at α = 1, which is the same cell under both mechanisms. All 120 learn at
100 M.

### Reading

- **The null does not depend on how a rotor reverses.** The two
  mechanisms are indistinguishable at every interior α and identical at
  the ends; C5 holds in the null sense.
- **A sub-point crash contrast in one replicate of a cell is not a
  finding.** The same hover cell exists in E1 and here, and the bootstrap
  CI of one does not cover the other's point estimate at α = 1. The CIs
  in this document describe seed-to-seed spread within one training run;
  they do not include the run-to-run spread of GPU training (DECISIONS
  Part IV).

---

## E9 — robustness (eval-only)

*Does reverse thrust help under conditions the policy never trained on?*
No training: the saved 100 M policies of E1 and E3 are re-evaluated. Rows
in `results/e1_tasks_100m/e9_robustness.json` and
`results/e3_upset_100m/e9_robustness.json`.

Nominal, 2 m/s wind, +20 % mass and single-rotor-out, 2048 envs, on all
six policy sets (three E1 tasks, three E3 levels). Wind and mass move
nothing that separates by α: hover crash 0.4–0.8 %, upset180 recovered
96.5–97.3 % under wind, capture 99.6–99.9 % under mass error, contrasts
covering zero (one α = 0 upset180 seed collapses under +20 % mass, 70.6 %
recovered against 97 % elsewhere, inside a CI of [−22, +53]). A rotor out
crashes 100 % of hover, track and upset episodes and 99.6–99.9 % of
intercept ones at every α: the vehicles leave the arena guard after
~2.1 s having lost 13–17 m. The α > 0 policies reverse 3–5.5 % of
rotor-steps in the attempt (0.25 % nominally) and lose marginally less
altitude (intercept −1.6 m [−2.7, −0.5], upset180 −0.27 m [−0.54, −0.03]
at α = 1), which changes nothing. Nominal-trained policies cannot recover
a rotor loss at any α; the case DESIGN §9 flagged as a possible headline
needs a variant trained with failures before it can speak to α.

---

## Budget: what 100 M changed

| cell | 30 M | 100 M | reading |
|---|---|---|---|
| E1 hover return | 1396–1412 | 1424.5–1425.3 | converged; α null (Δ(1−0) +0.9 [−0.4, +2.3]) |
| E1 track settled error | 0.11–0.19 m | 0.24–0.55 m | **worse**: training return peaks at ~25% of budget and falls 12–18% at every α |
| E1 intercept capture | 85–90% | 99.6–99.9% | still being learned at 30 M; converged at 100 M; α null at both |
| E3 upset180 crash / altitude lost | 5.5–6.6% / 1.65–1.79 m | 2.9–3.5% / 1.27–1.35 m | improved at every α; α null |
| E4 impulse6 recovered / upward settle | 72–88% / 3.2–4.1 s | 99.0–99.8% / 1.5–1.6 s | the 30 M cell was undertrained; now converged |
| E2 0.5 g return / settled | 1223–1321 / 0.21–0.38 m | 1400 ± 1 / 0.067–0.074 m | converged; α null |
| E2 1.5 g return | 439–519 | 790–1046 | doubled and still rising (632 → 857 → 960 at 30/60/100 M): slow, not stuck |
| E5 waypoints | 1.6–2.0 | 7.5–9.1 | still rising at 100 M |

Track is the one cell that degrades with budget, and it does so at every
α alike: the seed-mean training return peaks near 25 % of the budget
(≈ 25–30 M steps) and settles 12–18 % lower; per
seed at α = 0 the peak-to-end drop is 7–507. Hover and intercept are
flat or rising to the end. The likely cause is the schedule: the anneal
is relative to the total budget, so at 30 M steps into a 100 M run the
learning rate is still at 80 % of its initial value where the 30 M run
had reached its floor, and the moving-target task does not tolerate
large updates once converged. It is a PPO-configuration finding, not an
α one, and it means the paper presents 30 M and 100 M as two budgets
rather than 30 M as undertrained.

---

## Synthesis

1. **Outcomes are flat in α at both budgets** on hover, intercept,
   waypoints, upset recovery, impulse rejection and the tracked E2 level;
   where an outcome moves it moves against reverse authority by a little
   (E2 crash at 1.5–2 g, E4 recovered at 6 m/s, intercept capture speed).
2. **The envelope is engaged but not needed.** Reversal on 0.2–11 % of
   rotor-steps by task, the α = 0 floor binding on 0.1–3 %. On intercept
   a rotor is reversed before 45 % of captures at α = 1, deeply before
   22 %.
3. **Where the physics puts an effect it is measured cleanly and it stays
   below the outcome.** After an upward kick the α = 1 vehicle overshoots
   11–19 % less and settles 4–12 % sooner, monotone in α, CIs tight; the
   classical controller shows the same size. At the one E2 level beyond
   every envelope the α = 1 error is 26 % lower. None of it reaches
   recovered fraction, crash rate or return.
4. **Reverse authority costs where it is used heavily**: 9 % more rotor
   power on waypoints, 16–61 % more on the E2 levels PPO cannot track,
   and a rougher action on intercept. On hover, track and intercept the
   rotor power is the same at every α.
5. **Forward thrust is what these tasks use.** With the total span held
   constant (E7) the all-forward vehicle captures 0.19 s sooner in a
   0.75 s capture and crashes less on hover at 100 M; nothing favours the
   vehicle that traded forward thrust for reverse.
6. **Training dynamics cut both ways.** PPO on the E2 levels it cannot
   solve trains less stably with the larger envelope, and SAC learns
   track later with it. SAC and TD3 learn intercept *sooner* with it, by
   20–30 points of capture rate at 30–50 M, replicated — on a task they
   never finish learning, and by 100 M the gap in the evaluated policies
   covers zero. The
   all-forward matched vehicle learns hover later than the others. A
   handful of hover runs never learn at 30 M and almost all do at 100 M.
7. **Budget is not monotone.** Hover, E3, E4 and E2's low level converge
   or improve at 100 M; intercept is not converged at 30 M; track
   degrades at 100 M at every α under the budget-relative learning-rate
   anneal.
8. **What running found that planning did not.** A tilt-termination
   clause that manufactured two effects (D34). Reward terms scaled by the
   very ceiling matched authority varies, which manufactured a third
   (D38, D40). A rotor-power cost on intercept and a picture of how
   captures are flown that each rested on one run (D39). And a crash
   contrast in one replicate of a cell that its twin does not show (E8).

The claim the data supports is not C1 as written. At TWR 4, on six task
families, at two budgets, under two actuator mechanisms and for three
algorithms wherever the task is learned, learned policies gain nothing
measurable in outcome from reverse-thrust authority; they use it, pay for it where they use it heavily, and show
its physical signature at a few tens of percent of a sub-outcome quantity
(the upward overshoot) where the physics puts it. C3 is not supported;
C5 holds in the null sense; C4 holds in both directions depending on the
learner;
C1′ survives as a direction, seen in E4's upward kicks and E2's 3 g
level, not as a knee.
