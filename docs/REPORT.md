# Does a quadrotor need reverse thrust?

**Final report.** A simulation study, closed in December 2026. No paper is
planned; this document is the write-up.

![The same upward kick without and with reverse thrust](figures/report/upward_kick.gif)

*The same upward 4 m/s kick, the same training seed, with and without
reverse thrust. This is the study's one clean physical effect, shown at its
best case: a kick straight up. The unidirectional vehicle can only stop its
rotors and wait for gravity; the bidirectional one reverses them for a
quarter of a second and climbs about half as far (0.82 m against 0.45 m
here; 0.82–0.87 m against 0.43–0.50 m across the ten seed pairs). Both are
back on target about a second later, and both recover from such kicks more
than 99% of the time.*

## Summary

A bidirectional quadrotor can spin its rotors backwards and push down as
well as up. The study asked how much of that ability a quadrotor needs,
treating it as a dial `α` from 0 (unidirectional) to 1 (reverse thrust as
strong as forward thrust), and trained 3,120 reinforcement-learning
policies to find out.

**The answer, for the tasks tested, is none.** At a thrust-to-weight ratio
of 4, on hover, trajectory tracking, intercept, waypoint navigation, upset
recovery and impulse rejection, no task outcome depends on `α`. Policies
given reverse thrust use it, and its physical signature is measurable
exactly where the physics says it should be, but it never reaches a
success rate, a crash rate or a score.

This is a narrower result than "reverse thrust is useless", and the
[limits](#what-this-does-not-show) matter as much as the finding.

![Every headline contrast in the study](figures/report/contrasts.png)

*Every headline comparison in the study on one axis. Almost everything sits
on zero. The exceptions are the overshoot after an upward kick (helped, as
in the animation), the error at a demand no vehicle can meet (helped), and
the time to intercept when total thrust is held constant (hurt: the vehicle
that traded forward thrust for reverse thrust is slower).*

## The setup

**Vehicle.** A 1 kg quadrotor simulated as a 17-state rigid body: position,
velocity, attitude, body rates and four signed rotor rates. Thrust is not
commanded directly. The policy commands rotor rates, which follow with a
30 ms lag, so reversing a rotor means physically slowing it through zero.
That makes a reversal cost about nine control steps where a small trim
change costs one, and it is the modelling choice the study rests on.

**The dial.** Each rotor can produce thrust in `[−α·T_max, +T_max]`. Six
levels were tested: 0, 0.15, 0.3, 0.5, 0.75 and 1.

**Learning.** Policies are trained with PPO (and SAC and TD3 in one
experiment) in an end-to-end JAX simulator, ten seeds per configuration.
Seed *j* starts from the same random key at every `α`, so each comparison
against `α = 0` is paired. Every experiment was run at two training
budgets, 30 M and 100 M environment steps, and each policy was evaluated on
4,096 held-out episodes.

**Fairness.** The action encoding, network initialisation, observation
scaling and the price of actuation in the reward are identical at every
`α`, so the vehicle with more authority is not also handed an easier
learning problem.

**Nine experiments, two kinds.** Five change the task and ask whether
reverse thrust helps *there*. Three keep the task and change how the
comparison is made, to check the answer is not an artifact. One re-tests
trained policies under conditions they never saw.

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

## What the study found

### 1. Task outcomes do not depend on reverse thrust

On the standard tasks the curves are flat. At 100 M steps hover return is
1424.8 at `α = 0` and 1425.3 at `α = 1` (difference +0.9, 95% CI
[−0.4, +2.3]); intercept capture is 99.66% and 99.63%.

![E1: outcome against the reverse-thrust fraction](figures/e1_tasks_100m.png)

*Outcome against `α` on the three standard tasks. Read the axes: the whole
hover panel spans 0.4% of the return and the whole intercept panel 0.5
points of capture rate.*

The harder tasks say the same. Starting from as far as fully inverted,
96.5–97.1% of episodes recover at every `α`. Kicked at up to 6 m/s,
99.0–99.8% recover at every `α`. On waypoints, where speed is the explicit
objective, policies capture about 8 per ten-second episode at every `α`,
and the time on downward segments, where reverse thrust should matter
most, does not separate.

### 2. The physics shows up where it should, below the outcome

Reverse thrust adds one capability: downward force without rotating the
vehicle. An upward kick is the cleanest test of it, because a
unidirectional vehicle can oppose one only by cutting thrust and falling
back.

Averaged over every upward kick (not only vertical ones), the overshoot at
`α = 1` is 5% smaller at 2 m/s, 19% smaller at 4 m/s and 11% smaller at
6 m/s, with tight confidence intervals, and it shrinks steadily across all six `α` levels
(at 4 m/s: 1.06, 1.04, 0.99, 0.94, 0.90, 0.86 m). Downward and sideways
kicks show nothing. A classical controller flown on the same task shows an
effect of the same size (12% at 6 m/s).

It stops there. The fraction recovered and the crash rate do not move,
because recovery time is dominated by the flight back to the target, not
the overshoot.

### 3. Policies use reverse thrust, and pay for it where they use it most

Policies with reverse authority reverse rotors on 0.2–11% of rotor-steps
depending on the task. On waypoints, where they use it most, they spend 9%
more rotor power for the same score. On intercept, a rotor is reversed in
the last 0.3 s before 45% of captures at `α = 1`: a braking aid on some
approaches, not how the capture is flown.

In upset recovery, the one situation where reverse thrust is exactly the
right tool (an inverted vehicle that needs upward force immediately), the
policies reverse rotors on about 0.5% of rotor-steps and flip back on
forward thrust.

### 4. Forward thrust is what these tasks use

E7 holds total thrust authority constant and trades forward thrust for
reverse thrust along the dial: at one end a vehicle with twice the forward
ceiling and no reverse, at the other the standard ceiling plus full
reverse. If reverse thrust were worth having for its own sake, it should
win here.

It does not. Both capture 99.8% of intercepts, but the all-forward vehicle
does it in 0.75 s against 0.97 s, and the time rises steadily across the
six levels as forward thrust is given up. It also crashes less on hover at
the long budget (0.17% against 0.46%).

### 5. It changes how some learners learn

SAC and TD3 never learn intercept in this setup (57–86% capture at 100 M
against PPO's 99.6–99.9%), but they reach their plateau sooner with reverse
thrust: 15–30 points of capture rate ahead at 30–50 M steps, seen in two
independent runs. The same SAC learns tracking *later* with it. By 100 M
the tracking gap is gone and the intercept gap in the final policies is no
longer distinguishable from zero. PPO shows no such ordering at any point.

This is a statement about learners and tasks, not about vehicles.

### A likely explanation, not a demonstrated one

A unidirectional quadrotor's substitute for reverse thrust is to invert,
which takes about 0.4 s. Reverse thrust should therefore matter only when
a downward demand arrives and must be met faster than that. The classical
controller inverting at every `α` in E2, the kick overshoot, and recovery
flown on forward thrust are all consistent with this. No experiment here
put such a demand on the critical path of a task, so it remains a
hypothesis.

## What this does not show

- **It is not a claim about every task.** Nobody expects reverse thrust to
  improve hovering or tracking. The tasks that should have stressed it
  (E2, E5) did not reach the regime where it could decide an outcome.
- **The vehicle and the learner are not separated.** The policies fly well
  inside the vehicle's limits: two to three times off the acceleration
  bound on waypoints. A null could mean the vehicle gains nothing, or that
  the learner did not find how to exploit it. There is no optimal-control
  upper bound to tell these apart.
- **One thrust-to-weight ratio.** Everything is at 4 (except E7's matched
  vehicles). A vehicle with less forward thrust to spare may differ.
- **Simulation only.** Reverse thrust and torque coefficients and the
  rotor lag are modelled, not measured from hardware.
- **Small effects are not established.** GPU training does not reproduce
  bit for bit across runs. One hover cell was trained twice and disagreed
  with itself about a third-of-a-point crash difference whose confidence
  interval excluded zero. The intervals in this report cover seed-to-seed
  spread within one training run, not run-to-run spread.

## What went wrong along the way

Several times the study produced the effect it was looking for, and each
time the setup had manufactured it. They are recorded because they are easy
mistakes to make when comparing vehicle designs by training policies.

- **A termination rule.** Ending an episode when the vehicle tilted past
  120° produced a significant safety benefit for reverse thrust and an
  apparent "knee" in a classical controller's crash rate. The rule was
  ending recoveries in progress, and more of them for the vehicle that
  could not push down. Without it, both effects vanish (decision D34).
- **Reward terms scaled by the thing under test.** When the rotor ceiling
  differs between vehicles (E7), any cost normalised by that ceiling
  prices the same physical action differently. This produced a return gap
  of exactly the predicted size, in two instalments (D38, D40).
- **A budget that had not converged.** At 30 M steps TD3 showed a
  significant 17.6-point capture benefit from reverse thrust, rising with
  `α`. At 100 M the interval covers zero.
- **One episode.** A rendered intercept showed three rotors reversing hard
  to brake into the capture, and that became the description of how
  captures are flown. Across all captures, one rotor reverses that hard
  before 22% of them and three do before about 3%.
- **One replicate.** See the last point of the previous section.

## Why it stops here

The null is real but narrow, and the honest ways to turn it into a paper
would each need work this study did not do: either a task where reverse
thrust decides an outcome (testing the 0.4 s explanation above), or a
write-up of the methodological traps as the main subject. Both were
considered and neither is being pursued. Stretching the existing results
to fit either would be reaching.

For anyone who picks this up, the shortest route to the first is the
waypoints task with a larger capture radius, so that the transit rather
than the braking sits on the critical path, together with a classical
controller that chooses thrust sign deliberately. Details are in
[`CONCLUSIONS.md`](CONCLUSIONS.md) under "What remains open".

## Reproducing it

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]" "jax[cuda12]"
.venv/bin/python -m pytest -m "not slow"          # 214 tests, about 2 minutes
scripts/run_all.sh > results/run_all.log 2>&1     # every run: about 33 GPU-hours
.venv/bin/python scripts/report_figures.py        # the two figures at the top
```

The trained policies are about 1.6 GB and are not in the repository; each
run's summary statistics and manifest are, under `results/`. A rerun
reproduces the results statistically rather than digit for digit.

## Where to read more

| | |
|---|---|
| [`CONCLUSIONS.md`](CONCLUSIONS.md) | The full reading, experiment by experiment, with tables |
| [`RESULTS.md`](RESULTS.md) | Everything that was measured, separated from its interpretation |
| [`DECISIONS.md`](DECISIONS.md) | Why each modelling and protocol choice was made, including the ones that were wrong |
| [`DESIGN.md`](DESIGN.md) | The study design: vehicle model, tasks, experiment matrix |
| [`figures/`](figures/) | A headline figure and a diagnostic set for every run |
