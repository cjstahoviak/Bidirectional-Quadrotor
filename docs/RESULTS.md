# Results

Measured outcomes of the experiment grids. The sections for E1a, E5, E6
and E7 report the original budget (30 M steps per run; intercept 75 M);
E8 reports both budgets in one section; "The 100 M budget pass" reports
the same grids at a uniform 100 M steps per run together with E2, E3, E1b
and E4, which exist only at that pass. Interpretation is kept separate
from measurement. See `DECISIONS.md` D33 for the evaluation protocol and
D34 for the termination model every run here uses.

Raw runs live in `results/<run>/` and are gitignored, apart from each
run's `summary.json`, `manifest.json` and eval-only JSON, which are
committed with the figures under `docs/figures/`. Every run on disk was
made from a working tree that was committed afterwards, so the manifests'
`git_rev` is that tree's parent revision.

## E1a — α sweep × 3 tasks × PPO × 10 seeds (30 M; intercept 75 M)

Run 2026-09-07. 8.1 B env steps in 38 min, evaluation at 4096 envs with
the full metric set. Headline `figures/e1a_alpha_sweep.png`; diagnostics
`figures/e1a_alpha_sweep/`; renders `results/e1a_alpha_sweep/renders/`.

### Measurement

**α is null on every performance and safety metric, on every task.**
IQM over seeds; paired α = 1 − α = 0 contrast in the last column:

| task | metric | α = 0 | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 | Δ(1−0) |
|---|---|---|---|---|---|---|---|---|
| hover | return | 1396 | 1412 | 1407 | 1412 | 1409 | 1408 | +8 [−5, +20] |
| hover | crash-at-1 m | 18.1% | 17.7% | 18.5% | 17.6% | 18.0% | 18.1% | +0.1 pp [−1.0, +1.3] |
| track | return | 1373 | 1372 | 1378 | 1371 | 1366 | 1340 | −38 [−104, +20] |
| intercept | capture rate | 99.6% | 99.5% | 99.5% | 99.5% | 99.5% | 99.5% | −0.2 pp [−0.4, +0.1] |
| intercept | crash rate | 0.36% | 0.52% | 0.54% | 0.55% | 0.47% | 0.51% | +0.2 pp [−0.1, +0.4] |

Altitude lost below start (hover): mean 0.45–0.47 m, p90 1.36–1.39 m,
would-hit-a-ground-at-3 m 0.28–0.39%, flat in α. Excursion, settling time,
settled RMSE, capture speed, episode length: all flat (`metric_grid.png`,
`paired_contrasts.png`).

**What does depend on α:** reverse usage (intercept 4.6% → 8.0% of
rotor-steps, monotone; deepest reversal −0.48 ω_max at α = 1), rotor power
on intercept (+0.015 [+0.004, +0.025], about +4%), and action rate on
intercept (+0.013 [+0.008, +0.019]). The α = 1 intercept policies reverse
rotors to brake into the capture (visible in the renders: three rotors go
to −0.5…−1.0 ω_max in the last 0.3 s) and arrive at the same capture rate
as α = 0.

**Classical baseline on hover** (`baseline_vs_ppo_hover.png`, same env,
same 4096-env protocol): 0.0% crashes at every α.

**Seed tails are seed noise.** The two bad hover seeds are at α = 0.3
(seed 4: 98% arena exits, a diverged policy) and α = 0.5 (seed 6: hovers
0.5 m off target, never settles); neither end of the α axis has one.

### Reading

- In the benign regime the answer is unambiguous: **nothing a learned
  policy achieves on hover, track or intercept depends on reverse-thrust
  authority.** Policies with reverse authority use it (up to 8% of
  rotor-steps on intercept) and pay a small energy and smoothness cost for
  doing so, with no measurable return. This is the clean below-1 g end of
  the demand curve for C1′.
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
  itself goes there). E6 is where it carries meaning.

## E5 — track-demand sweep (30 M): the band tested bandwidth, and the controller inverts

Run 2026-09-07 under D34/D35: `a_req ∈ {0.5, 1.5, 2, 3} g` × 6 α × 10
seeds, 7.2 B env steps in 51 min, 4096-env evaluation. Headline
`figures/e5_track_demand/demand_sweep.png`; family in the same directory;
renders for 1.5 g in `results/e5_track_demand/renders/`; readout via
`scripts/readout_e5.py`.

### Measurement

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
kernel term — the reward available without tracking. *(Corrected by the
100 M pass below: at 100 M the 1.5 g cell's return has doubled and is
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

### Classical row and diagnostics (eval-only)

`scripts/classical_demand.py` flies the geometric controller with the
constrained allocator on the same four demand levels, following the same
references with full feedforward, 4096 paired envs per point
(`figures/e5_track_demand/classical_demand.png`,
`results/e5_track_demand/classical.json`). `scripts/e5_diagnostics.py`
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
(`classical_bandwidth.png`). Holding the demand fixed and sweeping only
the frequency band, paired references, 1024 envs, settled RMSE:

| band [rad/s] | 0.5 g, α = 0 | 0.5 g, α = 1 | 1.5 g, α = 0 | 1.5 g, α = 1 |
|---|---|---|---|---|
| [0.3, 2] (E1a's) | 0.21 m | 0.21 m | 0.80 m | 0.68 m |
| [1, 2] | 0.22 | 0.22 | 0.73 | 0.69 |
| [2, 3] | 0.32 | 0.32 | 1.26 | 1.20 |
| [3, 4] | 0.67 | 0.62 | 2.92 | 2.82 |
| [4, 6] | 1.88 | 1.56 | 3.56 | 3.52 |

The controller that holds 0.21 m below 2 rad/s holds 1.9 m at 4–6 rad/s
at the *same* 0.5 g: with `kp = kv = 5` the position loop's bandwidth is
~2 rad/s, the attitude loop's ~10 rad/s, and a 30 ms rotor lag sits behind
both. D35's "attitude bandwidth is not binding" counted torque, not phase
lag. PPO saw the same wall: the E5 0.5 g cell (3–6 rad/s) settles at
0.19–0.37 m with 4–5% arena exits where E1a's track cell (0.3–2 rad/s)
settles at 0.10–0.16 m with 0.1%. Above 1 g at 3–6 rad/s the classical
error is the reference's own amplitude at every α, as PPO's was.

**The classical controller meets downward demand beyond 1 g by inverting,
at every α** (`classical_ts_1.5g_3-6.png`, `classical_ts_1.5g_1-2.png`).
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
  (E1a's band, which PPO learns and the classical controller tracks at
  0.1–0.2 m) and demands negative collective in brief, isolated windows
  whose duration τ is swept alongside `a_req`. Prediction: α matters when
  `a_req > g` **and** τ is shorter than the flip time; for long τ the
  α = 0 vehicle inverts and the effect vanishes. Isotropic pulses (random
  direction, analysis stratified by direction) keep D35's fairness
  argument. Demand stays ≤ 2 g, where the vector demand is inside the
  envelope. The waypoints task (D36, E8) is the reactive form of this,
  with segment length as the timescale.
- **Also needed: a bidirectional-aware classical controller** (thrust
  sign chosen to minimise rotation, subject to the α envelope). Without
  it the classical row is a unidirectional controller with extra torque
  authority at every α, and cannot show a knee whatever the task.

---

## E8 — waypoints (30 M and 100 M): α null on the score; policies 2–3× off the acceleration bound

Run 2026-09-07 under D34/D36: 6 α × 10 seeds, one cell, at 30 M steps
(`results/e8_waypoints/`, 5.5 min) and 100 M steps
(`results/e8_waypoints_100m/`, 23 min), 4096-env evaluation. Headline
`figures/e8_waypoints_100m/waypoints.png`, family alongside; the 30 M
family in `figures/e8_waypoints/`. Renders in `results/e8_waypoints*/renders/`.
Readout via `scripts/readout_waypoints.py [--name e8_waypoints_100m]`;
30 M vs 100 M via `scripts/compare_sweeps.py`. Classical row in
`results/e8_waypoints/classical.json`.

### Measurement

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
waypoint (`classical.json`) scores 3.2–3.3 at every α; its down-bin time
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

## E6 and E7 — upset recovery and impulses (30 M): recovery is done with positive collective at every α

Run 2026-09-07/08 under D34/D37, 30 M steps, 6 α × 10 seeds per cell,
4096-env evaluation. E6: the hover reference plus `upset120` and
`upset180` (`results/e6_upset/`). E7: the hover reference plus
`impulse2`, `impulse4`, `impulse6` (`results/e7_impulse/`). Headlines
`figures/e6_upset/upset_series.png` and
`figures/e7_impulse/impulse_series.png`, families alongside; readout via
`scripts/readout_series.py --sweep e6|e7`; classical rows in
`results/e6_upset/classical_e6_e7.json`; renders for `upset180` and
`impulse6` under each sweep's `renders/`.

The hover reference cell ran in both sweeps with the same seeds and
reproduced to every printed digit of every metric — a determinism check
of the driver that came free.

### Measurement

**E6.** Recovery outcomes by severity (IQM over seeds; ranges span α):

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
(`results/e6_upset/renders/`, the 173° draw of the render key). At α = 1
all four rotors go to +ω_max on the first step and stay there: the
vehicle accelerates downward at ~5 g, reaches 27 m/s and leaves the 20 m
arena at 1.3 s without rotating or reversing a rotor. It is the one
situation in the study where reverse collective is exactly the right
tool — upward force with no rotation needed — and the policy that has it
does not use it. Five of the six α levels fail this draw the same way;
the α = 0.3 policy also thrusts inverted for a second (9 m and 10 m/s
lost) but flips in time and settles by 4 s. Which seeds flip in time is
what the 6% crash rate is made of.

**E7.** Recovery after the impulse, by the impulse's vertical direction:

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

**Envelope usage.** Reversed rotor-steps are 0.2–0.6% in every cell and
the α = 0 floor binds on 0.09–0.52%. Recovery from inversion and from a
6 m/s kick is flown with positive collective at every α: the flip back
is differential thrust with the collective kept up, and the kick is
cancelled by thrust (downward kick) or by cutting thrust and falling back
(upward kick).

**Classical rows** (`classical_e6_e7.json`, deterministic, paired). On
upset180: 100% recovered at every α; settle 3.02 → 2.87 s and altitude
lost 1.25 → 1.16 m from α = 0 to 1, monotone. On impulse6: recovered
85.5 → 87.0%; upward settle 3.36 → 3.17 s and upward excursion 2.74 →
2.40 m (−12%), monotone; the downward numbers unchanged or slightly
worse. The same few-percent, monotone, torque-at-low-collective
improvement every classical row has shown.

### Reading

- **α is null on recovery outcomes** at both severities of upset and all
  three impulse magnitudes, on a learned policy, with the reverse half of
  the envelope used on well under 1% of rotor-steps.
- **The upward-overshoot reduction is real and small.** It is the first
  learned effect in the study that lands where the physics puts it and
  has a CI excluding zero; the classical controller shows the same at
  50% more size. It does not convert into recovery time or rate because
  the recovery is dominated by the return flight, not the overshoot.
- **Recovery does not need reverse thrust.** Inverted starts are flown
  back by differential thrust with positive collective, at the price of
  1.7 m of altitude at 180°; that price is the same at every α because no
  α = 0 policy is pinned to its floor for long enough for it to matter.
- **C4 material:** one α = 1 reference seed failed hover outright, and
  impulse6 has 1–2 failed seeds per α at 30 M. Budget, not α.

---

## The 100 M budget pass — every experiment at a uniform 100 M steps, plus E2, E3, E1b, E4

Run 2026-09-08/09 by `scripts/queue_100m.sh`: E1a, E6, E7, E2, E3 and E5
at 100 M steps per run into `<name>_100m/` (the 30 M results stay as the
paired budget), E4 on the new E1a and E6 policies, and E1b at 3.33× its
registry budgets (`e1b_algos_x3.3333/`). 4096-env evaluation throughout
(E4 at 2048). Same seeds, same code revision, same schedules — including
the learning-rate anneal, which is relative to the total budget. Headline
figures `docs/figures/<name>_100m.png`, families under
`docs/figures/<name>_100m/`; readouts via `readout_series.py --sweep <e>
--name <name>_100m`, budget pairs via `compare_sweeps.py`.

### Budget: what 100 M changed

| cell | 30 M | 100 M | reading |
|---|---|---|---|
| E1a hover return | 1396–1412 | 1424.5–1425.3 | converged; α null (Δ(1−0) +0.9 [−0.4, +2.3]) |
| E1a track settled error | 0.11–0.19 m | 0.24–0.55 m | **worse**: training return peaks at ~25% of budget and falls 12–18% at every α |
| E1a intercept capture | 99.5–99.6% | 99.6–99.9% | converged; α null |
| E6 upset180 crash / altitude lost | 5.5–6.6% / 1.65–1.79 m | 2.9–3.5% / 1.27–1.35 m | improved at every α; α null |
| E7 impulse6 recovered / upward settle | 72–88% / 3.2–4.1 s | 99.0–99.8% / 1.5–1.6 s | the 30 M cell was undertrained; now converged |
| E5 0.5 g return / settled | 1223–1321 / 0.21–0.38 m | 1400 ± 1 / 0.067–0.074 m | converged; α null |
| E5 1.5 g return | 439–519 | 790–1046 | doubled and still rising (632 → 857 → 960 at 30/60/100 M): slow, not stuck |
| E8 waypoints (already read) | 1.6–2.0 | 7.5–9.1 | still rising at 100 M |

Track is the one cell that degrades with budget, and it does so at every
α alike: the seed-mean training return peaks near 25 % of the budget
(≈ 25–30 M steps, the original budget) and settles 12–18 % lower; per
seed at α = 0 the peak-to-end drop is 7–507. Hover and intercept are
flat or rising to the end. The likely cause is the schedule: the anneal
is relative to the total budget, so at 30 M steps into a 100 M run the
learning rate is still at 80 % of its initial value where the 30 M run
had reached its floor, and the moving-target task does not tolerate
large updates once converged. It is a PPO-configuration finding, not an
α one, and it means the paper presents 30 M and 100 M as two budgets
rather than 30 M as undertrained.

### E1a at 100 M

Hover: return within 1 point across α, settled error 3.2–3.5 cm, crash
0.4–0.5 % (up from 0.05–0.18 % at 30 M, a few episodes in 4096); α null
on all of it. Intercept: 99.63–99.88 % capture at every α, crash
0.1–0.4 %; the α = 1 policies capture *slower* (4.56 → 3.70 m/s,
Δ(1−0) −0.80 [−1.43, −0.09]) while reversing 4–7 % of rotor-steps. Track:
degraded as above; return 1099–1312, settled 0.24–0.55 m, crash 0.7–1.0 %,
every α contrast covering zero.

### E6 at 100 M

| level | recovered | settle [s] | altitude lost [m] | crash | reversed |
|---|---|---|---|---|---|
| reference | 99.5 % | 1.02–1.04 | 0.47–0.48 | 0.4–0.5 % | 0.25 % |
| upset120 | 97.5–98.1 % | 1.19–1.22 | 0.79–0.88 | 1.9–2.5 % | 0.3 % |
| upset180 | 96.5–97.1 % | 1.53–1.58 | 1.27–1.35 | 2.9–3.5 % | 0.4–0.5 % |

Every paired contrast against α = 0 covers zero (upset180 recovered
+0.0 [−0.8, +0.9], altitude lost −0.04 [−0.15, +0.07]). The failed α = 1
reference seed of the 30 M run learned at 100 M.

### E7 at 100 M — the direction-specific effect is monotone and tight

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

### E5 at 100 M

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

### E2 — matched authority at 100 M (C3)

`T_max` scaled so the total envelope span `T_max (1 + α)` is constant,
anchored at α = 1: the α = 0 vehicle has twice the default forward
ceiling (TWR 8), the α = 1 vehicle the default (TWR 4) plus full reverse.
3 α × 3 tasks × 10 seeds. Headline `docs/figures/e2_matched_authority_100m.png`.

| task | metric | α = 0 | α = 0.5 | α = 1 | Δ(1−0) |
|---|---|---|---|---|---|
| hover | settled error | 3.0 cm | 3.0 cm | 2.7 cm | +0.1 [−0.7, +1.0] cm |
| hover | settle time | 1.048 s | 1.033 s | 1.019 s | −0.06 [−0.16, −0.00] |
| hover | crash | 0.20 % | 0.34 % | 0.36 % | +0.09 [−0.15, +0.32] |
| hover | return | 1435 | 1430 | 1425 | −8.9 [−10.9, −5.8] — see caveat |
| track | settled error | 0.29 m | 0.39 m | 0.36 m | +0.30 [−0.05, +0.86] |
| track | crash | 0.29 % | 0.61 % | 0.82 % | +0.41 [−0.08, +0.89] |
| intercept | capture | 99.84 % | 99.74 % | 99.70 % | −0.23 [−0.56, +0.01] |
| intercept | capture speed | **7.17 m/s** | 4.84 | 4.31 | −2.64 [−3.54, −1.38] |
| intercept | time to capture | 0.71 s | 0.89 s | 0.99 s | +0.29 [+0.26, +0.31] |

**Caveat, and a protocol flaw found by the run.** The reward's rotor-power
proxy `Σ|ω|³ / (4 ω_max³)` and the observation's rotor block `ω / ω_max`
are both normalised by the per-rotor ceiling, which E2 changes with α.
The hover power proxy reads 0.047 at α = 0 against 0.133 at α = 1 — a
ratio of 2.83 = (√2)³, exactly the normalisation — so the −8.9 return
contrast is the cost term's scale, not flight quality; settled error,
settle time and crash do not separate. The observation scaling differs
between α levels in the same way. Neither invalidates the outcome
metrics; both mean E2's return and power rows cannot be read across α,
and a matched-authority rerun should normalise by the default ceiling
(recorded in D38).

**Reading.** With total authority held constant, hover does not
separate, track leans toward the all-forward vehicle inside wide CIs,
and on intercept the vehicle that puts all of its span forward captures
at 7.2 m/s in 0.71 s against 4.3 m/s in 0.99 s. C3 is not supported: the
part of the envelope these tasks use is forward thrust, and trading it
for reverse thrust costs where speed counts.

### E3 — mechanism sensitivity at 100 M (C5)

Hover, blade vs rate mechanism, α ∈ {0.15, 0.5, 1}: return 1424.5–1425.2
(blade) and 1424.6–1425.9 (rate), crash 0.3–0.5 %, settled error
2.7–3.4 cm, indistinguishable between mechanisms and flat in α; the rate
mechanism reverses slightly more (0.18 → 0.25 % of rotor-steps). The null
does not depend on how a rotor reverses.

### E1b — SAC and TD3 at 3.33× their budgets (6.7 / 13 / 27 M steps)

| task | algo | metric | α = 0 | α = 0.5 | α = 1 | Δ(1−0) | PPO 100 M, α = 0 / 1 |
|---|---|---|---|---|---|---|---|
| hover | SAC | return | 1365 | 1347 | 1326 | −3 [−65, +87] | 1425 / 1425 |
| hover | TD3 | return | 1373 | 1348 | 1355 | −9 [−38, +21] | |
| hover | SAC / TD3 | settled error | 0.16 / 0.13 m | 0.23 / 0.20 | 0.27 / 0.20 | +0.05 / +0.05, CIs cover 0 | 0.035 m |
| track | SAC | return | 1331 | 1291 | 1302 | −23 [−59, +17] | 1152 / 1099 |
| track | TD3 | settled error | 0.29 m | 0.31 | 0.40 | +0.16 [+0.09, +0.26] | 0.41 / 0.52 |
| intercept | SAC | capture | 35 % | 62 % | 56 % | +17 [−9, +38] | 99.7 / 99.6 % |
| intercept | TD3 | capture | 76 % | 91 % | 93 % | **+18.5 [+3.9, +33.5]** | |
| intercept | SAC / TD3 | reversed rotor-steps | 0 | 32 / 24 % | 36 / 27 % | | 5.5 / 6.8 % |

Hover and track are learned below PPO's level (settled 0.13–0.40 m
against 3.5 cm; on track the off-policy policies beat PPO's degraded
100 M cells), with α null except TD3's track error, worse at α = 1.
Intercept is far from converged at 27 M (35–93 % capture, curves still
climbing and erratic), and there α > 0 helps: TD3 +18.5 points at α = 1
with four α = 0 seeds below 52 % capture and none at α = 1 below 87 %;
SAC +17 points inside a wide CI; both reverse rotors on a quarter to a
third of rotor-steps and capture 0.9–1.2 m/s faster. PPO at 100 M is at
99.6–99.9 % at every α.

**Reading.** The null is not PPO-specific on hover and track. On
intercept the off-policy learners show the C4 effect in the opposite
direction from E5: with their exploration noise, the larger action
envelope helped the search, at a budget where none of them has
converged. It is a training-dynamics result at an unconverged budget,
not a converged capability difference — the converged PPO curve is flat.

### E4 — robustness, eval-only on the E1a and E6 100 M policies

Nominal, 2 m/s wind, +20 % mass and single-rotor-out, 2048 envs, on all
six policy sets (three E1a tasks, three E6 levels). Wind and mass move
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

## Synthesis

1. **Outcomes are flat in α at both budgets** on hover, intercept,
   waypoints, upset recovery, impulse rejection and the tracked E5 level;
   where an outcome moves it moves against reverse authority by a few
   points (E5 crash at 1.5–2 g, E7 recovered at 6 m/s, intercept capture
   speed, E2 capture speed).
2. **The envelope is engaged but not needed.** Reversal 0.4–11 % of
   rotor-steps by task, the α = 0 floor binding on 0.1–3 %.
3. **Where the physics puts an effect it is now measured cleanly and it
   stays below the outcome.** After an upward kick the α = 1 vehicle
   overshoots 11–19 % less and settles 4–12 % sooner, monotone in α, CIs
   tight; the classical controller shows the same size. At the one E5
   level beyond every envelope the α = 1 error is 26 % lower. None of it
   reaches recovered fraction, crash rate or return.
4. **Reverse authority costs**: 4–9 % rotor power, smoothness, and on
   tasks the learner has not solved, PPO's stability (E5). With the total
   span held constant the all-forward vehicle captures at 7.2 against
   4.3 m/s.
5. **Training dynamics cut both ways.** PPO on E5: worse with the bigger
   envelope. TD3 and SAC on intercept at an unconverged budget: better
   with it (+18.5 points for TD3).
6. **Budget is not monotone.** Hover, intercept, E6, E7 and E5's low
   level converge or improve at 100 M; track degrades at every α under
   the budget-relative learning-rate anneal.
7. **Three artifacts found by running**: a tilt-termination clause, twice
   (D34), and E2's per-configuration normalisation of the power proxy and
   rotor observation (D38).

The claim the data supports is not C1 as written. It holds at two
budgets, under two actuator mechanisms and three algorithms: at TWR 4, on six task families, learned policies gain
nothing measurable in outcome from reverse-thrust authority; they use
it, pay for it, and show its physical signature at a few tens of percent
of a sub-outcome quantity (the upward overshoot) where the physics puts
it. C3 is not supported; C5 holds in the null sense; C4 holds in both
directions depending on the learner; C1′ survives as a direction, seen
in E7's upward kicks and E5's 3 g level, not as a knee.
