# Conclusions

What the project now believes because of the data. `DESIGN.md` is the
plan, `DECISIONS.md` the reasoning along the way and `RESULTS.md` the
measurements; this document is the reading that survives all three,
written for someone who knows quadrotors and RL but has not followed the
project. Every number below is taken from `RESULTS.md`. `REPORT.md` is
the short version, with the figures.

Nine experiments, numbered by kind. **E1–E5 change the task** and ask
whether reverse thrust helps *there*: the standard tasks, a downward
acceleration demand, upset recovery, impulse rejection, waypoints.
**E6–E8 keep the task and change how the comparison is made**, asking
whether the answer is an artifact of the setup: the learning algorithm,
total thrust held constant, the actuator mechanism. **E9** re-evaluates
trained policies under conditions they never saw.

**Protocol, the same in every experiment.** Six α levels {0, 0.15, 0.3,
0.5, 0.75, 1}, ten seeds per cell, two uniform training budgets (30 M and
100 M steps per run), PPO except in E6, thrust-to-weight ratio 4 except in
E7. Seed *j* uses the same PRNGKey at every α, so contrasts against α = 0
are paired per seed. Evaluation is 4096 held-out environments per policy,
deterministic policy; cell values are the IQM over seeds with 95%
bootstrap CIs; paired contrasts are written Δ(1 − 0) with the CI in
brackets. Where a conclusion depends on budget, it says so.

## The question and the original claims

The research question (DESIGN §1): **how much reverse-thrust authority
does a quadrotor need before the returns saturate?** The reverse-thrust
fraction α ∈ [0, 1] sets the per-rotor thrust envelope to
[−α·T_max, +T_max]: α = 0 is a conventional unidirectional vehicle, α = 1
a fully bidirectional one. The naive question ("is bidirectional
better?") was judged close to tautological, since a bidirectional rotor
set strictly dominates in control authority; the study instead treats α
as a continuous design parameter and set out to characterise the curve.

The claims as stated before any grid ran:

- **C1** Task performance is monotone but saturating in α; identify the
  knee.
- **C2** The benefit is task-dependent — larger for aggressive tasks
  (intercept) than for regulation (hover).
- **C3** The benefit survives controlling for total control authority
  (matched-authority ablation, E7); it comes from sign flexibility and
  reduced actuator latency in the recovery direction, not "more force".
- **C4** Reverse authority changes training dynamics (seed variance,
  time-to-threshold), not only final return.
- **C5** Results are robust to how α is physically realised (two
  actuator mechanisms, E8).

After the first E1 grid came back flat, C1 and C2 were merged into one
claim with a prediction attached:

- **C1′** The knee is set by the task's demand: for a peak downward
  acceleration demand `a_req`, `α* ≈ (a_req/g − 1)/TWR`, and `α* = 0`
  below 1 g. E1's tasks are the below-1 g end of that curve, not a null;
  E2's four demand levels predicted knees at α* = {0, 0.125, 0.25, 0.5}.
  The physics names two capabilities outside the unidirectional feasible
  set — downward acceleration beyond 1 g (negative collective) and torque
  without collective (negative differential, what an inverted recovery
  needs). E2 and E5 demand the first, E3 the second, E4 both. The
  prediction assumed an upright vehicle; the data say why that mattered.

## What each experiment showed

### E1 — standard tasks: hover, track and intercept

*Does reverse thrust help on the standard tasks?*

**Design.** 6 α × 3 tasks × PPO × 10 seeds at each budget, under the
termination model of D34: no attitude clause, no ground, a 20 m arena as
a divergence guard. Headline `docs/figures/e1_tasks_30m.png`, diagnostics
`docs/figures/e1_tasks_30m/` and `docs/figures/e1_tasks_100m/`.

| budget | task | metric | α = 0 | α = 1 | Δ(1 − 0) |
|---|---|---|---|---|---|
| 30 M | hover | return | 1396 | 1408 | +8 [−5, +20] |
| 30 M | hover | crash-at-1 m | 18.1% | 18.1% | +0.1 pp [−1.0, +1.3] |
| 30 M | track | return | 1373 | 1340 | −38 [−104, +20] |
| 30 M | intercept | capture rate | 86.4% | 89.5% | +8.0 pp [−2.2, +20.1] |
| 100 M | hover | return | 1424.8 | 1425.3 | +0.9 [−0.4, +2.3] |
| 100 M | track | return | 1152 | 1099 | −40 [−176, +114] |
| 100 M | intercept | capture rate | 99.66% | 99.63% | −0.04 pp [−0.24, +0.13] |
| 100 M | intercept | capture speed | 4.56 m/s | 3.70 m/s | −0.80 [−1.43, −0.09] |

**At 30 M** hover and track are learned and flat in α: altitude lost,
excursion, settling time, settled RMSE and episode length do not move,
and the α = 0 policy sits at its ω = 0 floor about as often as the α = 1
policy chooses to reverse. Intercept is still being learned — the
training capture rate is climbing at the end of the budget, the policies
capture 85–90% and single seeds range from 33% to 94% — and its capture
contrast, +8 points at α = 1, sits inside a CI twenty points wide.

**At 100 M.** Hover converges to a return within one point across α with
3.2–3.5 cm settled error. Intercept captures 99.6–99.9 % at every α, and
the α = 1 policies capture *slower*. Track degrades at every α alike: its
training return peaks near 25 % of the budget and falls 12–18 %, so at
100 M it settles at 0.24–0.55 m against 0.11–0.19 m at 30 M. That is a
PPO-schedule effect — the learning-rate anneal is relative to the total
budget, so a longer run holds a high rate long after convergence — and it
is why the two budgets are reported as two budgets rather than one as
undertrained. The α reading is the same at both.

**How the reverse half is used.** On hover and track it is touched on
0.2–0.6% of rotor-steps. On intercept the α > 0 policies reverse rotors
on 4–7% of rotor-steps, monotonically more with α at 100 M (deepest
reversal −0.36 ω_max). Over every capture of every α = 1 policy, a rotor
is reversed in the last 0.3 s before 45% of captures at 100 M (24% at
30 M) and taken below −0.5 ω_max before 22% (6%): a braking aid on some
approaches, not the way the capture is flown. It costs action smoothness
at 100 M (action rate +0.013 [+0.006, +0.022], from 0.016) and no
measurable rotor power at either budget.

**The termination model decides whether there is an effect.** The same
grid under a 120° tilt termination showed an intercept crash contrast of
−0.016 [−0.033, −0.002] at α = 1 and a classical-baseline hover crash
rate of 2.1% at α = 0 falling to 0.27% by α = 0.5 — a "knee" near
α = 0.15. Without the clause the classical baseline crashes 0.0% at every
α and the intercept contrast covers zero at both budgets. Paired per
seed, removing the clause cut the intercept crash rate by 4.3 pp
[2.6, 6.3] at α = 0 and 2.6 pp [2.1, 3.2] at α = 1: it was ending
recoveries in progress, and more of them for the vehicle without reverse
authority (D34).

**Reading.** In the benign regime nothing a learned policy achieves on
these tasks depends on reverse-thrust authority. Policies given it use
it, on intercept, and arrive at the same capture rate with a rougher
action; the learned α = 0 policy matches the classical controller at
α = 1. Safety metrics inherit the termination model: a tilt-based crash
definition penalises exactly the recoveries reverse authority makes
possible, which is what produced both of the study's early "effects".

### E2 — downward acceleration demand

**Design.** A track variant whose per-episode reference is rescaled so
its peak acceleration equals `a_req` exactly on every axis, vertical
extreme oriented downward, frequencies 3–6 rad/s (D35);
`a_req ∈ {0.5, 1.5, 2, 3} g` × 6 α × 10 seeds, plus an eval-only
classical row on the same references. Headline
`docs/figures/e2_demand_30m/demand_sweep.png`; classical row
`docs/figures/classical/e2_demand.png`.

| demand | ref RMS \|p\| | RMSE α = 0 | RMSE α = 1 | return α = 0 | return α = 1 |
|---|---|---|---|---|---|
| 0.5 g | 0.25 m | 0.38 m | 0.27 m | 1223 | 1289 |
| 1.5 g | 0.75 m | 2.80 m | 3.09 m | 519 | 445 |
| 2 g | 1.00 m | 4.34 m | 4.33 m | 410 | 381 |
| 3 g | 1.50 m | 6.58 m | 6.77 m | 356 | 314 |

Above 1 g the settled error exceeds what standing still would score,
5–43% of episodes leave the 20 m arena, and training return sits at
~400–500 from 8–10 M steps to the end of the 30 M budget at every α — the
reward available without tracking. The error split by reference phase is flat: the α = 0 vehicle
fails everywhere, not where the physics says it must. The one
α-dependent outcome is negative: at α ≥ 0.3 return is lower with CIs
excluding zero (1.5 g: −65 to −96; 2 g: −25 to −60; 3 g: −44 to −65),
the α = 1 crash rate is 2–4× higher (1.5 g: 8% → 18%), and the α > 0
policies reverse rotors on 25–34% of alive rotor-steps deterministically
at 40% more rotor power.

**The band was a bandwidth test, not an authority test.** At a fixed
0.5 g, sweeping only the frequency band, the classical controller's
settled RMSE at α = 0 goes 0.21 m in E1's [0.3, 2] rad/s band to 1.88 m
at [4, 6] (`docs/figures/classical/e2_bandwidth.png`): the
position loop's bandwidth is ~2 rad/s, the attitude loop's ~10 rad/s,
behind a 30 ms rotor lag. PPO hit the same wall — its 0.5 g cell settles
at 0.19–0.37 m with 4–5% arena exits where E1's track cell settles at
0.10–0.16 m with 0.1%. Above 1 g at 3–6 rad/s the classical error is the
reference's own amplitude at every α, as PPO's was.

**The classical controller meets downward demand by inverting.** The
geometric attitude law aligns body-z with the desired thrust; when that
vector points down the commanded attitude is inverted and the allocator
needs only positive thrust. Episode-max tilt is 170° at every α above
1 g, and reverse thrust appears only in the ~0.1 s transit through zero
thrust. The row's α effect is torque authority at low collective (floor
saturation 0.7% → 0): settled RMSE −18% at 0.5 g, −1% above, no knee at
α* = {0.125, 0.25, 0.5}. Inverting takes ~0.4 s; reversing a rotor takes
~τ_m = 30 ms. A sinusoid at 1–2 rad/s leaves 1–2 s of negative collective
per cycle, so flipping is free; at 3–6 rad/s the window is ~0.3 s, but
nothing tracks there.

**Reading.** C1′ was not tested, for two independent reasons: no tracking
policy exists above 1 g at any α, and under D34 a unidirectional vehicle
may invert, which the classical controller does by construction. What
decides whether reverse authority matters is the time available to meet
the demand, not its magnitude. The negative α effect is a real C4
result — PPO's exploration under a larger action envelope on a task it
cannot solve — and is reported as such, not folded into C1.

**At 100 M.** The levels were learning slowly, not stuck: the 1.5 g
cell's return doubles (454 → 632 → 857 → 960 at 10/30/60/100 M) and is
still rising, the 0.5 g cell converges (return 1400 ± 1, settled 7 cm,
null in α). The negative α effect on crash rate persists at 1.5–2 g at a
third of its 30 M size (+4–5 points at α = 1, CIs excluding zero). At
3 g, where 13 % of steps are beyond any envelope and no policy tracks
(error 4–6 m against a 1.5 m reference), the α = 1 policies have 26 %
lower settled error (5.84 → 4.25 m, [−2.5, −0.5]) and 19 % lower error in
the infeasible phase — the direction C1′ predicts, at an error level that
is not tracking. The α = 0 policies invert on 2.7–6 % of steps at
1.5–2 g against 1–3 % for α > 0: the unidirectional vehicle follows the
demand by flipping more often.

### E3 — upset recovery

**Design.** Hover from widened initial states — the plain hover cell (57°
tilt bound) as reference, `upset120` and `upset180` (tilt to 120° and to
full inversion, with body-rate and velocity scatter) — 6 α × 10 seeds at
30 M steps, scored on the recovery window (D37). Headline
`docs/figures/e3_upset_30m/upset_series.png`; classical rows
`results/classical/e3_upset.json`; renders `results/e3_upset_30m/renders/`.

| level | recovered | settle [s] | altitude lost [m] | crash | reversed rotor-steps | α = 0 floor |
|---|---|---|---|---|---|---|
| reference (57°) | 99.8–99.9% | 1.4–1.6 | 0.45 | 0.1% | 0.2% | 0.09% |
| upset120 | 97.5–98.2% | 1.45–1.49 | 0.78–0.88 | 1.8–2.5% | 0.2% | 0.14% |
| upset180 | 93.4–94.6% | 1.79–1.85 | 1.65–1.79 | 5.5–6.6% | 0.2–0.3% | 0.17% |

Ranges span α. Every paired contrast against α = 0 covers zero except a
−0.05 s settle time at three α on upset180 (3%) and sub-0.2-point shifts
on the reference that amount to 4–8 episodes. One α = 1 reference seed
did not learn hover at all (0% recovered; the same seed at α = 0 recovers
99.9%). The classical controller recovers 100% from upset180 at every α,
settle time 3.02 → 2.87 s and altitude lost 1.25 → 1.16 m from α = 0 to
1, monotone.

**The failure mode at 180° is full throttle while inverted.** In the
render's 173° draw the α = 1 policy sends all four rotors to +ω_max on the
first step and holds them: the vehicle accelerates downward at ~5 g,
reaches 27 m/s and leaves the 20 m arena at 1.3 s without rotating or
reversing a rotor. It is the one situation in the study where reverse
collective is exactly the right tool — upward force with no rotation
needed — and the policy that has it does not use it. Five of the six α
levels fail this draw the same way; the α = 0.3 policy also thrusts
inverted for a second (9 m and 10 m/s lost) but flips in time and settles
by 4 s. Which seeds flip in time is what the 6% crash rate is made of.

**Reading.** Recovery from inversion is flown with positive collective at
every α: the flip back is differential thrust with the collective kept
up, at a price of about 1.7 m of altitude from 180°, the same at every α
because no α = 0 policy is pinned to its floor long enough for it to
matter. The reverse half of the envelope is used on 0.2–0.3% of
rotor-steps.

**At 100 M.** Every level improves and stays flat in α: the reference
recovers 99.5 % in 1.03 s, upset120 97.5–98.1 %, upset180 96.5–97.1 % with
2.9–3.5 % crashes and 1.27–1.35 m of altitude lost (from 5.5–6.6 % and
1.65–1.79 m at 30 M); Δ(1 − 0) on upset180 recovered is +0.0 [−0.8, +0.9].
The failed α = 1 reference seed learned at 100 M. Reversal stays at
0.25–0.5 % of rotor-steps.

### E4 — impulse rejection

**Design.** Hover with one isotropic velocity impulse of 2, 4 or 6 m/s
plus a body-rate impulse at a random time in every episode, in training
and evaluation, identical across α; 6 α × 10 seeds at 30 M steps;
recovery stratified by the impulse's vertical direction, since an upward
kick is the one a unidirectional vehicle can only oppose by free fall or
inversion (D37). Headline `docs/figures/e4_impulse_30m/impulse_series.png`;
renders `results/e4_impulse_30m/renders/`. The hover reference cell ran in
both E3 and E4 and reproduced to every printed digit of every metric.

| level | recovered | settle down / level / up [s] | excursion down / up [m] | crash |
|---|---|---|---|---|
| impulse2 | 99.7% | 0.53–0.58 / 0.89–0.94 / 0.99–1.03 | 0.27–0.29 / 0.42–0.44 | 0.3% |
| impulse4 | 99.3–99.9% | 1.03–1.23 / 1.24–1.46 / 1.46–1.69 | 0.61–0.63 / 1.20–1.26 | 0.1–0.3% |
| impulse6 | 72–88% | 2.24–2.87 / 2.80–3.88 / 3.21–4.12 | 1.31–1.45 / 2.76–2.99 | 0.1–0.8% |

Ranges span α. The physical signature is present and does not move with
α: an upward kick takes 0.44 / 0.46 / 0.91 s longer to recover from than
a downward one at the three levels and overshoots 0.14 / 0.63 / 1.53 m
more — free fall against 3 g of thrust. Paired across α the up-minus-down
settle gap changes by at most ±0.13 s with every CI covering zero. The
excursion gap does shrink at the top: −0.24 m [−0.37, −0.13] at α = 1 on
impulse6 (upward excursion 2.99 → 2.76 m, about 8%) and −0.05 m
[−0.09, −0.02] on impulse4. The recovered fraction at impulse6 is seed
noise: non-monotone in α (+1.5 to +16 points), not direction-specific,
one or two failed seeds per α, in a cell still rising steeply at 30 M
(return 714 → 1157 over the second half of budget). Reversed rotor-steps
are 0.2–0.6% in every cell; the α = 0 floor binds on 0.09–0.52%. The
classical controller on impulse6: recovered 85.5 → 87.0%, upward settle
3.36 → 3.17 s, upward excursion 2.74 → 2.40 m (−12%), monotone in α, the
downward numbers unchanged or slightly worse.

**At 100 M the direction-specific effect is monotone and tight.** All
three levels recover 99.0–99.8 %; the 6 m/s cell was simply undertrained
at 30 M. Paired against α = 0, the upward-kick settle time is −0.14 s
[−0.16, −0.11] (12 %) at 4 m/s and −0.06 s [−0.11, −0.01] (4 %) at 6 m/s;
the upward overshoot is −0.20 m [−0.22, −0.19] (19 %) at 4 m/s and
−0.22 m [−0.27, −0.17] (11 %) at 6 m/s, each monotone across all six α
(4 m/s: 1.064, 1.036, 0.987, 0.942, 0.899, 0.860 m). The downward bins do
not move, so the up-minus-down gap that is the signature of the
downward-force limit shrinks by a third at 4 m/s. Recovered fraction and
crash do not follow: at 6 m/s recovered is −0.5 points [−1.1, −0.0] and
crash +0.5 points [+0.0, +1.0] at α = 1. The classical controller's
upward overshoot at 6 m/s goes 2.74 → 2.40 m (−12 %) over the same range;
the learned policies' 2.06 → 1.84 m (−11 %).

**Reading.** α is null on recovery outcomes at every impulse magnitude
and both budgets. The upward-overshoot and upward-settle reductions are
the study's cleanest positive result: they land where the physics puts
them, scale monotonically with α, match the classical controller in
size, and stop short of every outcome metric because the recovery is
dominated by the return flight, not the overshoot. A downward kick is
cancelled by thrust and an upward one by cutting thrust and falling
back — positive collective at every α, reversal on under 1 % of
rotor-steps.

### E5 — waypoints

**Design.** A still target that teleports on capture (0.2 m radius) to an
isotropic offset, mean segment 4 m; capture is non-terminal and the score
is captures per 10 s episode, making speed the explicit objective no E1
task had (D36); 6 α × 10 seeds at 30 M and at 100 M steps. The prediction
put the effect in the downward segments: an acceleration-limited 4 m
fly-through from rest takes 0.46 s laterally at 3.9 g, 0.90 s downward at
α = 0 (free fall) and 0.40 s at α = 1. Headline
`docs/figures/e5_waypoints_100m/waypoints.png`; the 30 M family in
`docs/figures/e5_waypoints_30m/`; renders in each run's `renders/`.

30 M is not a result (learning starts near 10 M; the 30 M cells score
1.6–2.0 with 36–59% arena exits). At 100 M:

| α | waypoints / episode [95% CI] | segment time down / level / up [s] | capture speed | crash | reversed rotor-steps |
|---|---|---|---|---|---|
| 0 | 8.31 [6.85, 9.10] | 1.16 / 1.06 / 1.13 | 2.69 m/s | 6.1% | 0 |
| 0.15 | 8.06 [6.25, 9.19] | 1.17 / 1.09 / 1.16 | 2.64 m/s | 7.5% | 4.0% |
| 0.3 | 7.97 [6.97, 8.95] | 1.17 / 1.10 / 1.14 | 2.66 m/s | 7.0% | 5.0% |
| 0.5 | 9.11 [8.19, 9.34] | 1.07 / 0.95 / 1.01 | 2.99 m/s | 6.0% | 5.5% |
| 0.75 | 8.14 [6.56, 9.07] | 1.13 / 1.11 / 1.13 | 2.53 m/s | 5.5% | 10.2% |
| 1 | 7.53 [6.35, 8.78] | 1.11 / 1.14 / 1.18 | 2.27 m/s | 8.9% | 10.6% |

Paired against α = 0, Δ waypoints is −0.2, +0.0, +0.8, −0.1, −0.4 at
α = 0.15 … 1, every CI covering zero. Downward segments are a tenth
slower than level ones at α = 0 (1.16 against 1.06 s) and the same tenth
slower at every α. Reversed rotor-steps rise monotonically to 10.6% at
α = 1 (deepest −0.87 ω_max), ceiling saturation is +3.3 points and rotor
power +9% (CIs exclude zero); inversion falls from 8.1% of steps to 3.7%
(CI covers zero); the α = 0 floor binds on 2.8% of rotor-steps. A
classical PD row that stops at each waypoint scores 3.2–3.3 at every α,
its down-bin time going 2.94 → 2.80 s from α = 0 to 1 (−5%) with the other
bins unchanged. Curves still rise at 100 M (+0.3 captures over the last
10% of budget) and the seed spread is wide (3.5–10.1 per episode at
α = 0.15; 10 of 60 runs below 6).

**Reading.** α is null on a task with an explicit speed objective, at a
budget where PPO reaches ~8 of a physically possible ~20 captures. The
renders show a sawtooth — accelerate to 6–7 m/s mid-segment, then brake to
2.3–3.0 m/s to hit the 0.2 m radius — so each segment's critical path is
aim-and-brake rather than the acceleration phase where the envelopes
differ, and the policies sit 2–3× off the acceleration bound; the 30–50%
seed spread swamps any ±0.1 s per segment reverse authority could add.
The envelope metrics carry what the score does not: more reversal, more
ceiling, more power and less inversion for the same count.

### E6 — learning algorithm: SAC and TD3

*Is the answer specific to PPO?*

**Design.** SAC and TD3 on E1's three tasks; 2 algorithms × 3 tasks ×
6 α × 10 seeds at each budget, the same two budgets as PPO. Neither has a
budget-dependent schedule, so the first 30 M of the 100 M run replicates
the 30 M run. Headline `docs/figures/e6_algorithms_100m.png`.

| budget | task | algo | metric | α = 0 | α = 1 | Δ(1 − 0) |
|---|---|---|---|---|---|---|
| 30 M | hover | SAC / TD3 | return | 1379 / 1374 | 1386 / 1378 | −24 [−76, +17] / +5 [−10, +19] |
| 30 M | track | SAC | settled error | 0.18 m | 0.30 m | +0.15 [+0.07, +0.24] |
| 30 M | intercept | SAC | capture | 40.3% | 65.3% | +17.8 pp [−4.2, +35.7] |
| 30 M | intercept | TD3 | capture | 76.5% | 93.6% | +17.6 pp [+9.0, +25.7] |
| 100 M | hover | SAC / TD3 | return | 1385 / 1367 | 1375 / 1375 | +13 [−21, +52] / +12 [−7, +34] |
| 100 M | track | SAC | settled error | 0.22 m | 0.24 m | +0.02 [−0.03, +0.07] |
| 100 M | track | TD3 | settled error | 0.25 m | 0.24 m | −0.01 [−0.07, +0.04] |
| 100 M | intercept | SAC | capture | 64.9% | 79.6% | +11.5 pp [−3.2, +24.6] |
| 100 M | intercept | TD3 | capture | 82.0% | 86.4% | +6.9 pp [−1.8, +16.8] |

Hover and track are learned — less precisely than by PPO, 12–26 cm of
settled hover error against 3–5 cm — and are flat in α at both budgets.
Intercept is never learned: 57–86% capture at 100 M against PPO's
99.6–99.9%, and TD3 no better at 100 M than at 30 M.

**What moves is how fast intercept is learned.** With reverse authority
both algorithms reach their plateau sooner: at 30 M the training capture
rate is 23 points higher at α = 1 than at α = 0 for TD3 and 26 for SAC,
and at 50 M SAC's gap is 32 points [21, 42]. The 30 M gap is there in
both independent runs. Then it closes: every TD3 cell ends below its own
best checkpoint, and by 100 M the evaluated contrast covers zero for
both, with α = 0.15 the worst level for both. On track the same SAC
learns *later* with reverse authority, by 15–27 return at 15–30 M in both
runs and by nothing at 100 M.

At α = 0 half the action range is dead (every negative action commands a
stopped rotor), and the off-policy actors' action rate there is 2–9 times
what it is at any α > 0, at both budgets. PPO's is unaffected.

**Reading.** Where SAC and TD3 learn the task, the null holds. On
intercept they show C4 in the direction opposite to PPO on E2 — reverse
authority speeds their learning — and no converged difference: they never
converge, and the learner that does, PPO, differs neither in speed nor in
outcome. Within one algorithm the sign of the training effect depends on
the task.

### E7 — matched authority (C3)

*Is any benefit sign flexibility, or just more force?*

**Design.** The per-rotor ceiling is scaled so the total envelope span
`T_max (1 + α)` is constant, anchored at α = 1: the α = 0 vehicle has
twice the default forward ceiling (thrust-to-weight 8) and no reverse,
the α = 1 vehicle the default plus full reverse; 6 α × 3 tasks × 10 seeds
at each budget. Costs and the rotor observation are in units of the
default ceiling, so the same physical command is priced the same at every
α (D40). Headline `docs/figures/e7_matched_authority_100m.png`.

| budget | task | metric | α = 0 | α = 1 | Δ(1 − 0) |
|---|---|---|---|---|---|
| 30 M | hover | crash | 0.50% | 0.05% | −1.5 pp [−3.3, −0.0] |
| 30 M | intercept | capture | 93.1% | 85.8% | −2.4 pp [−8.8, +4.6] |
| 100 M | hover | return | 1424.9 | 1424.0 | −1.0 [−3.5, +1.2] |
| 100 M | hover | crash | 0.17% | 0.46% | +0.24 pp [+0.07, +0.39] |
| 100 M | hover | settled error | 2.3 cm | 3.2 cm | +0.7 [−0.2, +1.7] cm |
| 100 M | track | settled error | 0.44 m | 0.55 m | +0.03 [−0.27, +0.31] |
| 100 M | intercept | capture | 99.77% | 99.78% | +0.02 pp [−0.05, +0.09] |
| 100 M | intercept | time to capture | 0.75 s | 0.97 s | +0.19 [+0.14, +0.25] |
| 100 M | intercept | capture speed | 5.46 m/s | 4.26 m/s | −1.35 [−2.39, −0.19] |
| 100 M | intercept | rotor power | 0.87 | 0.43 | −0.42 [−0.47, −0.35] |

Hover contrasts are over the seeds that learned at every α (eight of ten
at 30 M, nine at 100 M). At 100 M time to capture rises monotonically
across all six levels, 0.75, 0.80, 0.82, 0.88, 0.94, 0.97 s, as the
forward ceiling falls.

**Reading.** With total authority held constant, no outcome favours
reverse authority. Intercept is flown at the forward ceiling: the
all-forward vehicle captures 0.19 s sooner and 1.3 m/s faster at the same
capture rate, using twice the rotor power — and scores a lower return for
it, so which vehicle "wins" depends on whether energy is priced. On hover
the all-forward vehicle crashes less at 100 M (0.17% against 0.46%) and
more at 30 M: it explores a ceiling √2 higher with the same action noise
and settles later. C3 is not supported: what these tasks use is forward
thrust, and trading it for reverse thrust costs where speed counts.

### E8 — actuator mechanism (C5)

*Does the answer depend on how a rotor reverses?*

**Design.** Hover under the two realisations of α, matched on static
envelope and different in transient: **blade** (the reverse thrust
coefficient is α times the forward one) and **rate** (the reverse rate is
limited to √α ω_max). 2 mechanisms × 6 α × 10 seeds at each budget. At
α = 0 and α = 1 the two are the same vehicle by construction. Headline
`docs/figures/e8_mechanism_100m.png`.

| budget | mechanism | return | crash | settled error |
|---|---|---|---|---|
| 30 M | blade | 1403–1413 | 0.07–0.24% | 3.3–5.2 cm |
| 30 M | rate | 1403–1414 | 0.05–0.16% | 3.4–5.2 cm |
| 100 M | blade | 1423.7–1425.7 | 0.35–0.68% | 2.8–4.0 cm |
| 100 M | rate | 1424.3–1425.9 | 0.35–0.68% | 2.8–3.7 cm |

Ranges span the six α levels. At α = 0 and α = 1 the two mechanisms come
out identical seed for seed, as they must. At the four levels in between,
paired per seed, the return differs by under 3 points in 1425 at 100 M,
and settled error, crash rate and rotor power cover zero at both budgets.
Two of the 120 runs did not learn to hover at 30 M; all learn at 100 M.

**Reading.** The null does not depend on how a rotor reverses. This run
also retrains E1's hover cell in a separate process, and the two
replicates disagree about a sub-point crash contrast at α = 1 (+0.33 pp
[+0.11, +0.53] here, +0.07 [−0.16, +0.37] in E1): effects of that size
are inside the run-to-run spread of GPU training, which the bootstrap
CIs do not see.

### E9 — robustness, including a rotor out

Eval-only on the E1 and E3 100 M policies (six policy sets): nominal,
2 m/s wind, +20 % mass, single rotor out; 2048 environments. Wind and
mass error move nothing that separates by α (hover crash 0.4–0.8 %,
capture 99.6–99.9 %, upset180 recovered 96.5–97.3 %, contrasts covering
zero). A rotor out crashes 100 % of hover, track and upset episodes and
99.6–99.9 % of intercept ones at every α: the vehicles leave the arena
guard after about 2.1 s having lost 13–17 m. The α > 0 policies reverse
3–5.5 % of rotor-steps in the attempt and lose marginally less altitude
(intercept −1.6 m [−2.7, −0.5] at α = 1), which changes nothing.

**Reading.** Nominal-trained policies cannot recover a rotor loss at any
α. The case DESIGN §9 flagged as a possible headline needs a variant
trained with failures before it can speak to α; as run, it is
uninformative about reverse authority.

## Cross-cutting findings

Nine experiments, four tasks, two demand series, two budgets, two
actuator mechanisms, three algorithms: 3 120 training runs. The same
pattern appears in every one.

1. **Outcomes are flat in α at both budgets.** Return, crash rate,
   settled error, capture rate, waypoints per episode, recovered fraction,
   settle time: every paired contrast against α = 0 covers zero on hover,
   intercept, waypoints, upset recovery, impulse rejection and the
   tracked E2 level, at 30 M and at 100 M. Where an outcome does move it
   moves against reverse authority by a little: E2 crash rate at 1.5–2 g
   (+4–5 points at α = 1), E4 recovered at 6 m/s (−0.5 points), intercept
   capture speed (−0.8 m/s).

2. **The envelope is engaged but not needed.** Policies given reverse
   authority use it — 0.2–11 % of rotor-steps by task — and the α = 0
   floor binds on 0.1–3 % of rotor-steps in every cell. Nothing the
   unidirectional vehicle was asked to do required more than 1 g downward
   for longer than it could manage by cutting thrust or inverting.

3. **Where the physics puts an effect, it is measured cleanly, and it
   stays below the outcome.** After an upward kick the α = 1 vehicle
   overshoots 11–19 % less and settles 4–12 % sooner, monotone in all six
   α levels with tight CIs, and the classical controller shows the same
   size; at the one E2 level beyond every envelope the α = 1 error is
   26 % lower. None of it reaches recovered fraction, crash rate, capture
   rate or return.

4. **Reverse authority costs where it is used heavily.** About 9 % more
   rotor power on waypoints, 16–61 % more on the E2 levels PPO cannot
   track, and a rougher action on intercept. On hover, track and
   intercept the rotor power is the same at every α.

5. **Forward thrust is what these tasks use.** With the total span held
   constant (E7) the vehicle that keeps all of it forward captures 0.19 s
   sooner in a 0.75 s capture and crashes less on hover at 100 M; no
   outcome favours the vehicle that traded forward thrust for reverse.

6. **Training dynamics cut both ways.** PPO on the E2 levels it cannot
   solve trains less stably with the larger envelope, and SAC learns
   track later with it. SAC and TD3 learn intercept *sooner* with it —
   20–30 points of capture rate at 30–50 M, in two independent runs — on
   a task neither finishes learning, and by 100 M the gap in the
   evaluated policies covers zero. The all-forward matched vehicle learns hover later than the
   others. A handful of hover runs never learn at 30 M and almost all do
   at 100 M. C4 holds, in both directions, as a statement about learners
   and tasks rather than vehicles.

7. **Budget is not monotone.** Hover, upset recovery, impulse rejection
   and E2's tracked level converge or improve at 100 M; intercept is not
   converged at 30 M; track degrades at 100 M at every α because the
   learning-rate anneal is relative to the budget. "Train longer" is not
   a free robustness check under this configuration, and the two budgets
   are reported as two budgets.

8. **What running found that planning did not.** A tilt-termination
   clause produced both of the study's early "effects" (D34). Reward
   terms scaled by the very ceiling that matched authority varies
   produced a third, a hover return contrast, in two instalments (D38,
   D40). A 4 % rotor-power cost on intercept and a picture of captures
   flown on three reversed rotors each rested on a single run (D39). And
   the same hover cell trained twice disagrees with itself about a
   third-of-a-point crash contrast (E8): the bootstrap CIs here describe
   seed spread within one training run, not the run-to-run spread of GPU
   training.

## What the data supports

The claim the data supports is not C1 as written. It is this: **at a
thrust-to-weight ratio of 4, for hover, tracking, intercept, waypoint
navigation, upset recovery and impulse rejection, learned policies gain
nothing measurable in outcome from reverse-thrust authority; they use it
when given it, pay for it in energy where they use it heavily, and show
its physical signature at a few tens of percent of a sub-outcome quantity
where the physics puts it.** This holds at two budgets, under two
actuator mechanisms, and for three algorithms wherever the task is
learned. The capability reverse authority adds — downward force
without rotation — is not on the critical path of any of these tasks,
because the unidirectional vehicle can cut thrust, invert in ~0.4 s, or
tilt, and every task leaves it the time to do so.

The original hypothesis, that a bidirectional quadrotor simply performs
better, is not supported by these runs. Of the claims: C1 and C2 are not
supported — no outcome depends on α, on any task. C3 is not supported —
with total authority held constant the all-forward vehicle captures
sooner and, at 100 M, hovers at least as well. C4 holds in both
directions, depending on the learner and the task. C5 holds in the null
sense — the null is the same under either mechanism. C1′ survives as a direction, not a knee: E4's upward kicks and
E2's 3 g level move the way it predicts, by 11–26 % of a quantity that is
not the task's outcome, and no experiment reached a regime where a
downward demand faster than an inversion sat on the critical path of a
learned policy.

## What remains open

- **The regime C1′ identifies has not been reached.** A downward demand
  shorter than the ~0.4 s inversion time, on the task's critical path,
  is where reverse authority should decide an outcome. E5's capture
  radius (0.2 m makes aim-and-brake the critical path; 0.5 m, or scoring
  segment progress, would put the transit on it) is the most direct
  route, and a design decision rather than a rerun.
- **A bidirectional-aware classical controller.** The geometric attitude
  law always aligns body-z with the desired thrust and never uses
  reverse collective on purpose; every classical row is a unidirectional
  controller with extra torque authority. A thrust-sign choice that
  minimises the required rotation is needed before any classical row can
  show a knee.
- **Track at long budgets.** The budget-relative anneal degrades the
  track policies past ~30 M at every α. A fixed-step anneal or a
  KL-adaptive rate is a training-protocol decision to take before a
  converged 100 M track row is claimed.
- **Rotor failure.** Nominal-trained policies crash 100 % with a rotor
  out at every α; a variant trained with failures is the only way that
  case can speak to reverse authority.
- **Off-policy intercept at convergence.** SAC and TD3 never learn
  intercept, so E6 cannot say whether a converged off-policy policy would
  differ by α. They would need to learn it first: more than 100 M steps
  does not look like the route (TD3 regresses from 50 M on), a different
  configuration might be.
- **The α = 0 action space.** Half of it is dead by construction, and
  the off-policy actors chatter in it. Whether that is why the
  unidirectional runs regress on intercept needs an encoding without the
  dead half-range to answer.
- **Run-to-run spread.** GPU training does not reproduce bit for bit
  across processes, and the one cell trained twice (E8) shows that a
  contrast of a third of a point can appear in one replicate and not the
  other. The bootstrap CIs do not include that spread; a second replicate
  of any small effect worth claiming would.
