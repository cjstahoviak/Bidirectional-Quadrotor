# Decisions, and What the Stack Tests Over

Companion to `DESIGN.md`. That document says *what* is being built; this one
says *why each choice was made*, *what it rules out*, and *what the software
as a whole is measuring across*.

Every decision below is written so a reviewer's likely objection is visible
next to the answer. Where a claim was measured rather than reasoned, the
measurement is cited.

**Status:** All six phases are implemented and tested, and experiments
E1–E9 have been run at two budgets (`RESULTS.md`, `CONCLUSIONS.md`). The
study is closed (D41); `REPORT.md` is the write-up.
Decisions are numbered in the order they were taken; where a later one
revises an earlier one, it says so.

---

## Part I — Decisions

### D1. The whole loop is JAX, compiled end to end

**Decision.** Dynamics, environment, and RL update live inside one `jit`
program; seeds are `vmap`ped rather than looped.

**Why.** The study's claims are *comparative*, so its statistical power is the
paper. Reporting mean ± std over 3 seeds would not support a claim about where
a curve saturates. At end-to-end JAX throughput, 10-30 seeds per cell is
affordable, which makes IQM with stratified bootstrap CIs the natural report.
The ~500-run factorial design in `DESIGN.md` §9 goes from roughly a fortnight
of continuous GPU to a few hours.

**Rejected.** Stable-Baselines3 and SBX assume numpy environments, so every
step crosses the host boundary. BRAX, MuJoCo MJX and Isaac Lab bring contact
solvers this problem does not have, and make the custom actuator model — the
actual contribution — harder to express.

**Cost accepted.** Functional style, fixed shapes, no data-dependent control
flow, longer compile times, and harder debugging than PyTorch.

---

### D2. No physics engine; the dynamics are written directly

**Decision.** A hand-written 17-state ODE.

**Why.** All three tasks are contact-free. Intercept is resolved as a geometric
proximity test that ends the episode and records the relative velocity and
implied impulse, so even the "collision" needs no contact solver.

**Consequence.** Full control over the rotor model, which is where the entire
morphology comparison lives. Adding contact later (perching, landing, ground
effect) would mean revisiting this in favour of MJX.

---

### D3. Reverse authority is a continuous axis, not three categories

**Decision.** `α ∈ [0, 1]` is the study's independent variable. `α = 0` is
unidirectional, `α = 1` fully bidirectional, and everything between is
partially bidirectional — a *fraction* of forward thrust available in reverse,
which is how real bidirectional quadrotors behave.

**Why.** "Is a bidirectional quadrotor better?" is close to tautological: a
bidirectional rotor set strictly dominates a unidirectional one in control
authority, so it wins by construction and a reviewer can say so in one line.
"How much reverse authority is needed before returns saturate?" is a design
guideline someone can act on, and it cannot be answered without the sweep.

**Consequence.** The headline figure is performance versus α with confidence
intervals, and the contribution is the location of the knee. Three-category
reporting (α ∈ {0, 0.5, 1}) is retained only as a summary view of that curve.

---

### D4. The actuator state is rotor rate, not thrust

**Decision.** Each rotor carries a signed rate `ω` in the environment state,
driven by a first-order lag, with `T = ct(ω)·ω|ω|`. Thrust is never commanded
directly.

**Why.** This is the most consequential modelling choice in the project. If
actions were thrusts, a rotor could flip from `+2.45 N` to `−2.45 N` in one
10 ms step, which is physically impossible. Because `ω` must traverse zero, a
reversal is expensive *relative to a trim change*: measured at the default
parameters, the hover-to-reverse-hover rate excursion is **40× larger** than a
5% trim adjustment, and crossing zero thrust alone takes ~12 ms against a
single control step.

**What it rules out.** A thrust-space model erases that asymmetry and would
substantially overstate the benefit of bidirectionality — inflating exactly the
effect the paper claims to measure.

**Cost accepted.** State grows 13 → 17, and the policy must observe `ω`.

---

### D5. Two mechanisms realise α, matched on envelope

**Decision.** `"blade"` (degraded reverse coefficients, full rate range) and
`"rate"` (unchanged coefficients, capped reverse rate), parameterised so peak
reverse thrust is `α·T_max` under both.

**Why.** Matching the static envelope makes them a *controlled* comparison:
anything that differs between them is transient, not authority. If the
conclusions hold under both, the result is not an artifact of one hardware
story.

**Measured, not assumed.** An earlier draft of `DESIGN.md` asserted that
`"rate"`, needing less travel to reach peak reverse thrust, would reverse
faster. **That was wrong.** Because `"rate"` also commands a closer target, its
first-order lag approaches more slowly, and `"blade"` wins on both transient
metrics (at α = 0.3: 12.1 ms vs 19.4 ms to zero thrust; 48.9 ms vs 56.2 ms to
−0.15·T_max). What `"blade"` pays instead is rotor power: at equal reverse
thrust it costs `α^(−3/2)` times as much `|ω|³`, a factor of 6 at α = 0.3.

The mechanisms therefore trade **transient speed against energetic cost**,
which is a more interesting axis than the one originally supposed.
`test_blade_reverses_faster_than_rate_despite_more_travel` pins the direction
so the error cannot return.

---

### D6. `α = 0` forbids reverse rotation, under either mechanism

**Decision.** At `α = 0`, `ω ≥ 0`.

**Why.** The blade mechanism would otherwise permit negative `ω` producing drag
torque but no thrust — a rotor that consumes power and yaws the airframe while
generating nothing. That is unphysical, and it would give the unidirectional
baseline a yaw-authority channel real hardware does not have.

---

### D7. The action encoding is α-independent on the forward half

**Decision.** Piecewise linear: `ω_cmd = a·ω_max` for `a ≥ 0`, and
`ω_cmd = −a·ω_min` for `a < 0`.

**Why.** This is a fairness control, and a subtle one. The obvious encoding —
an affine map onto `[ω_min, ω_max]` — makes the *neutral* action mean different
things at different α: at α = 0 it lands at `T_max/4`, which at the default
thrust-to-weight is exactly hover, while at α = 1 it lands at zero thrust.
An untrained zero-mean policy would therefore **begin at a hover in one
configuration and in free-fall in another**, injecting a confound into the
initial conditions of the very comparison the study is about.

Under the chosen map, `a = 0` means "rotor stopped" everywhere and `a = 0.6`
means the same physical rate everywhere. Morphology changes only *which
negative actions are reachable*, never what a given action means. The policy
class is identical across α, and one shared hover-bias initialisation serves
every configuration.

---

### D8. Yaw torque is computed from `ω`, not scaled off thrust

**Decision.** `Q = cq(ω)·ω|ω|`, evaluated independently of `T`.

**Why.** A reversed propeller is a poor thruster but still a reasonable brake,
so reverse yaw authority and reverse thrust authority should be free to degrade
at different rates. Deriving torque from thrust would silently force
`α_Q = α`. Keeping them separate makes `α_Q` an available sensitivity axis.

---

### D9. The reward is controller-free

**Decision.** The RL reward is built from tracking terms on position/velocity
error and uprightness plus actuation costs. It does not reference the
geometric controller. *(Amended by D24: the tracking terms are bounded
positive kernels, not the quadratic penalties this decision originally
specified; the controller-free property is unchanged.)*

**Why.** The reference environment's reward routes through `des()` and scores
attitude against the geometric controller's desired attitude `qd`. Two problems
follow. First, `qd` is computed from `kp`/`kv`, so the reward function is a
function of baseline controller gains. Second, and more seriously, `qd` comes
from an allocator (`inv(G1)`) that emits unbounded signed thrust — **the expert
is inherently fully bidirectional**. Scoring a low-α vehicle against a fully
bidirectional expert's intent would pre-load the headline result.

---

### D10. Actuation is penalised, including a rotor-power term

**Decision.** The reward carries `w_a‖a‖²`, `w_Δa‖a − a_prev‖²`, and
`w_P·Σ|ω|³`, weighted separately so each can be ablated.

**Why.** Without a cost on actuation there is no price for control authority,
and a comparison across authority levels is meaningless. The power term is the
physically meaningful cost rather than an abstract one, it makes reverse thrust
automatically expensive under the blade mechanism (more `|ω|` for the same
`|T|`), and it yields an energy-efficiency metric for free.

---

### D11. RK4 replaces forward Euler

**Decision.** RK4 at the same `dt = 0.01`.

**Why, measured.** With zero thrust the attitude dynamics are torque-free, so
rotational kinetic energy is conserved exactly. The default inertia is
axisymmetric, making the transverse rates precess — an oscillatory mode, on
which forward Euler is unconditionally energy-growing. Over 10 s of simulated
time Euler inflates that energy by a factor of **3 × 10⁹**, and reaches NaN by
20 s. RK4 holds it to within 8 × 10⁻⁶.

An RL policy exploring aggressive attitudes will find and exploit an artifact
that large. On GPU the four derivative evaluations are effectively free.
`test_euler_inflates_torque_free_rotation_and_rk4_does_not` pins this.

**Cost accepted.** Reproducing the reference environment bit-for-bit requires
matching its integrator, so `euler` is retained for the port gate only.

---

### D12. Attitude reaches the policy as a rotation matrix

**Decision.** Observations carry `R` (9 numbers), not the raw quaternion.

**Why.** `q` and `−q` are the same rotation. Feeding the quaternion asks the
policy to spend capacity learning that discontinuity. The state and the
dynamics stay in quaternion form; only the observation converts.

---

### D13. Termination and truncation are separate flags

**Decision.** True termination (bounds violated, non-finite) is distinct from
time-limit truncation, and GAE bootstraps on the latter only.

**Why.** Conflating them is silent and biases value estimates. Termination
also bounds the value target: the reward is unbounded below, so a diverging
episode returns on the order of `−10⁶` and destabilises the critic. Bounds are
placed on position, tilt and body rate.

---

### D14. Episode time is per-environment state

**Decision.** A step counter lives in `EnvState`.

**Why.** The reference environment holds a single global `self.time`. Under
autoreset that is wrong for every time-varying reference, which is both of the
non-hover tasks.

---

### D15. Gyroscopic terms are implemented and `Ip` is configurable

**Decision.** Both rotor-inertia effects are included: precession
`−ω_b × h_r` and spin-up reaction `−Ip·Σ s_i ω̇_i`.

**Why.** The reference builds a `G2` matrix for this and never applies it, with
`Ip = 0`; its form multiplies *thrusts* by `±Ip`, which is dimensionally
inconsistent and reads as a placeholder. Both real terms are **sign-sensitive**,
so they are specifically relevant here: reversing a rotor flips `s_i·ω_i` and
swings the net rotor angular momentum into the attitude dynamics. Running
`Ip = 0` against `Ip > 0` is a planned ablation rather than an assumption.

---

### D16. The geometric controller is ported, but is valid only at α = 1

**Decision.** Ported faithfully; the module docstring states plainly that it is
unrealisable at α < 1 and that its numbers must not be reported there until the
constrained allocator exists.

**Why.** It allocates through `inv(G1)` with no actuator envelope. It is needed
now to drive the port-validation trajectories, and it is the classical baseline
row of the paper — but a fair baseline at reduced α requires prioritised
clipping (attitude torque before total thrust), with a batched QP as the
reference implementation to validate against. That is Phase 4.

---

### D17. The reference numpy environment is vendored, temporarily

**Decision.** `tests/reference/` holds the original numpy environment and
quaternion library verbatim, except that the renderer import is stubbed.

**Why.** A quaternion convention error surviving into the training phase is
very hard to diagnose from learning curves. The vendored copy makes the port
gate reproducible rather than a one-off check. It is not imported by the
package and is deleted once Phase 1 is signed off.

---

### D18. Parameters are traceable pytrees

**Decision.** `BodyParams` and `ActuatorParams` are `flax.struct` dataclasses;
`alpha` is an array field, `mechanism` is static.

**Why.** It lets the α sweep compile into a single `vmap`ped program instead of
a Python loop over configurations. `alpha` is typed to accept a `(4,)` array,
so per-rotor asymmetry costs nothing to support even though the paper sweeps a
uniform scalar.

---

### D19. 100 Hz policy rate, no decimation; 1000-step (10 s) episodes

**Decision.** The policy acts at the full integration rate. Horizon is 1000
steps for every task.

**Why.** With `τ_m = 30 ms`, a full reversal spans ~9 policy steps at 100 Hz
but only ~4–5 at 50 Hz. Decimating would compress exactly the actuator
transient the study is about, changing how visible reversal cost is to the
policy. The rollout cost of the higher rate is accepted; it is what the JAX
throughput budget was built for.

---

### D20. Observation normalisation is static, not running statistics

**Decision.** Each observation block is divided by a fixed characteristic
scale (position bound, velocity scale, rate bound, `ω_max`), all of them
α-independent. No running mean/std anywhere.

**Why.** Running statistics adapt to the visited state distribution, which
differs across α — the normalisation itself would become a confound in the
comparison. Fixed scales are identical across α by construction, and
`test_observation_is_identical_across_alpha_at_the_same_state` pins it.

---

### D21. The initial-state distribution is bounded away from termination

**Decision.** Initial tilt is bounded by `max_tilt` (rotation about a random
axis by an angle drawn below it), yaw is fully randomised, position is
norm-clipped to 0.8× the termination radius, and rotor rates start near hover
clipped into the α envelope. `prev_action` initialises to the hover action.

**Why.** Uniform-on-SO(3) attitude init — which the reference env's
normalised-Gaussian quaternion gives — would start a large fraction of
episodes beyond the tilt termination bound, i.e. born dead. Each bound exists
so that no α configuration starts outside its own physics and no episode
terminates at step zero; the hover-action `prev_action` avoids a spurious
action-rate penalty on every first step. Yaw stays uniform because nothing in
the dynamics or reward distinguishes it.

---

### D22. Autoreset exposes the pre-reset observation

**Decision.** When an episode ends, `step` returns the freshly reset
observation and state, plus `info["final_obs"]` (the terminal observation),
`info["terminated"]`, `info["truncated"]` (mutually exclusive), and
`info["discount"] = 1 − terminated`.

**Why.** This is the mechanics that makes D13 usable: GAE bootstraps the value
of `final_obs` on truncation and must not on termination. Without `final_obs`
the learner would bootstrap the *next episode's first* observation — a silent
value bias precisely at episode boundaries. Callers must pass a fresh PRNG key
per step; the reset draw is derived from it.

---

### D23. PPO: truncation-aware GAE and hover-biased initialisation

**Decision.** The in-tree PPO follows the purejaxrl pattern (whole run in one
jitted program, seeds vmapped) with two deliberate departures:

1. **Truncation-aware GAE.** The TD target is
   `δ_t = r_t + γ·V(final_obs_t)·(1 − terminated_t) − V(obs_t)`, using the true
   successor observation the environment exposes (D22). A truncated episode
   bootstraps its terminal state's value; a terminated one does not; the
   advantage recursion resets at every episode end either way. Stock purejaxrl
   treats every `done` alike and therefore bootstraps the *next episode's
   first* observation at time limits — with a 1000-step horizon and an
   alive-bonus reward this is a systematic value bias at exactly the states
   where episodes are longest. Cost: one extra batched critic pass per rollout.

2. **Hover-biased actor init.** The actor's output layer is near-zero-weight
   (orthogonal, gain 0.01) with bias equal to the hover action. Because the
   action encoding makes the hover action identical at every α (D7), every
   configuration starts training from the same physical condition. The
   untrained policy is *not* a controller — hover thrust is an unstable
   equilibrium, and from randomised inits the untrained policy crashes within
   ~1.4 s (`test_evaluate_reports_the_untrained_policy_honestly` pins this
   honestly) — but it is the *same* non-controller everywhere on the α axis.

**Why hand-rolled.** The algorithm is in-tree and dependency-light (flax +
optax only, diagonal Gaussian written out) so the exact update rule used for
the paper's results is auditable and citable — no behavior inherited from a
fast-moving library.

Hyperparameter defaults are provisional; the two properties above are not.

---

### D24. Tracking reward terms are bounded positive kernels, not quadratic penalties

**Decision.** Position, velocity and uprightness enter the reward as bounded
positive kernels (two-scale Gaussian on position error, Gaussian on velocity
error, `(1 + cos tilt)/2`), peaking at the goal state. Actuation and body-rate
costs remain small subtractive penalties; crash keeps a fixed penalty.

**Why, measured.** The first formulation — quadratic penalties plus a 1.0
alive bonus (as drafted in DESIGN.md §5) — had a failure mode that the first
full training run demonstrated rather than merely risked: at typical initial
states (~1.7 m from target) the expected per-step reward was ≈ −1.5, so the
discounted value of surviving (≈ −100) was *worse* than the value of crashing
immediately (≈ −50). Early termination was the return-maximising policy. PPO
found it: after 10M steps the trained policy crashed in 43 steps — sooner than
the untrained policy's 139 — and all four vmapped seeds converged to the same
≈ −72 return. The optimizer worked; the objective was wrong.

Bounded positive kernels remove the incentive by construction: reward is
positive essentially everywhere survivable, so living strictly dominates
dying, while the maximum still sits at the goal. Two properties preserved
deliberately:

- the fine position kernel is locally quadratic at the target, so the
  LQR-like interpretation survives where it matters (D9's spirit);
- a coarse second kernel (σ = 4 m) keeps the positional gradient alive across
  the whole init ball — a single fine kernel is flat beyond ~2.5 m.

The actuation-cost terms (action, action-rate, power) are unchanged — they
remain the α-fairness controls of D10.

**Rejected.** Raising the alive bonus above the worst in-bounds penalty sum
(needs alive ≈ 30 → value scale ≈ 3000, and reward becomes mostly a
constant); raising the crash penalty until suicide loses (leaves reward
unbounded below and the incentive analysis state-dependent).

---

### D25. Exploration must outlive survival: entropy bonus and an LR floor

**Decision.** `ent_coef = 1e-3` and the learning rate anneals to a 10% floor,
never to zero.

**Why, measured.** With `ent_coef = 0` and anneal-to-zero, the second full run
plateaued at "park 1.3 m from the target and survive" — return flat from 6M
steps onward despite +0.7/step still on the table at the goal. Parking is not
the reward's optimum; it was an *optimization* equilibrium: once survival is
solved, the noise-hurts-reward gradient shrinks sigma monotonically, and with
exploration gone the policy cannot discover the transit to the target
(approx_kl was also measured collapsing to ~0 as the lr anneal died). With the
entropy bonus and floor, sigma anneals gradually (0.37 -> 0.10 over 30M steps)
and the same run converges: eval return 94% of theoretical max, zero crashes
in 256 episodes, 4.5 cm settled error.

These two hyperparameters are therefore part of the validated recipe
(`PPOConfig` defaults), not free knobs.


---

### D26. Allocation is a prioritised cascade with axis preservation

**Decision.** The constrained allocator realises a desired wrench inside the
per-rotor box `[−α·T_max, +T_max]` by a lexicographic cascade — roll/pitch
torque, then yaw torque, then collective — with each maximal scaling found by
bisection on a convex infeasibility gap (exact, jittable, 40 fixed
iterations). Collective is re-chosen freely at every level, so the allocator
*raises* thrust above the request when that buys torque headroom — the correct
behaviour for a low-α vehicle, where differential authority lives around a
higher operating point.

**Axis preservation.** Under saturation the whole `(τx, τy)` vector is scaled
by one factor, so the achieved torque stays parallel to the commanded one: the
vehicle rotates about the intended axis, just more slowly. A weighted
least-squares allocator instead redistributes error between the two axes to
minimise the residual norm, tilting the rotation axis. The comparison against
the exact QP reference (SciPy box-constrained least squares, test-side only)
is therefore asserted per regime: bit-level agreement where attitude is
feasible and the objectives coincide; axis preservation plus maximality of the
scaling where it is not. The thrust box itself is mechanism-independent — a
consequence of the matched-envelope construction (D5) — so the allocator never
needs to know which α mechanism is active.

---

### D27. Baseline gains are retuned for the actuator lag, shared across α

**Decision.** The classical baseline flies with `kr=100, kw=15→12`
(`BASELINE_GAINS`), selected by grid search for best worst-case across
α ∈ {0, 0.5, 1}. The published gains (`kr=200, kw=15`) remain the
`ControllerGains` defaults, used verbatim by the port-validation gate.

**Why, measured.** Through the 30 ms rotor lag the published gains sit near a
stability boundary. At α = 0 — where the attitude loop also rides the
thrust-box floor — they limit-cycle into a flip on ~11% of the init
distribution: tilt termination at 115–120° within 0.8 s, at moderate body
rates, from inits as mild as 17° of tilt. Crucially, *less-tilted inits
crashed no less often*, ruling out physical unrecoverability; and rotor states
at failure (one rotor pinned at zero, the others near max) show the loop
oscillating against the box. Retuned gains settle identically (~0 hover
error) and cut α = 0 crashes to ~2%.

One gain set is used at every α: per-α retuning would confound the very axis
the study measures. The residual failure set (2% at α = 0 falling to 0.4% at
α = 1, from 3σ body-rate and far-position inits) is reported as data — it is
already the first classical-row evidence that reverse authority buys recovery
robustness, with its knee near α ≈ 0.15 on hover.


---

### D28. Task suite: track is analytic, intercept is capture-or-miss

**Decision.** Track's reference is a per-episode randomised sum of two
sinusoids per axis with analytic velocity and acceleration; the default kernel
reward applies unchanged because errors are already target-relative, and the
only task-specific observation is the target's acceleration (the one extra
derivative a feedforward tracker needs — nothing about the future is
revealed). Intercept flies a constant-velocity target spawned 3–4.5 m out;
capture is a geometric proximity test that ends the episode as a *successful
termination* — a new, third episode outcome alongside failure and truncation —
with the relative speed at capture reported so the implied impulse `m·v_rel`
is a metric, per the no-contact-simulation decision (D2). A target escaping
the widened relative bound is an ordinary failure, so episodes resolve as
capture-or-miss well inside the horizon.

The `Task` interface grew three optional members to express this —
`success`, `reward`, `vehicle_center` — so the env core still never branches
on task identity. Success terminates without bootstrap (it is a true
terminal), never draws the crash penalty, and is reported separately.

**Intercept's reward is custom, and D24 applies in reverse.** The hover
kernels would score *shadowing* the target, and with positive per-step
shaping, shadowing forever outscores capturing; the capture bonus (200) must
dominate the discounted value of shadowing (~100). Pursuit shaping is closing
speed — positive while approaching, negative while fleeing — a gradient that
exists from the first step, long before the sparse bonus is ever seen. The
actuation costs are identical to the default reward's (pinned by test), so
the α-fairness controls of D10 extend to all tasks.

---

### D29. Replay stores the true successor; truncation bootstraps there too

**Decision.** Off-policy transitions store `final_obs` as `next_obs` and a
`terminated` flag that excludes truncation.

**Why.** The replay edition of D22: with the autoreset observation as
`next_obs`, the critic target for a crash step is the value of a *freshly
reset* state — systematically optimistic, learned across episode boundaries.
With truncation stored as terminal, every time-limit end zeroes a bootstrap
that should exist. Both are silent. The env test forces one truncation and
one crash through the real environment and asserts the stored flag for each.

---

### D30. SAC and TD3 carry the same fairness controls as PPO

**Decision.** Both off-policy actors are tanh-squashed with the pre-squash
bias initialised at `atanh(hover_action)`, so the untrained deterministic
action is the hover action at every α — the same shared physical starting
condition as the PPO init (D23). Both are in-tree (D1), share one replay
buffer implementation and one evaluation path with PPO (`evaluate` takes a
pluggable `act_fn`), and run end-to-end jitted with seeds vmappable.

Parallel-env off-policy: each iteration steps `num_envs=128` envs once and
performs 8 gradient updates, an update-to-data ratio of 1/16 per sample —
wall-clock-efficient on the GPU at some cost in sample efficiency, which is
acceptable because SAC/TD3 are the algorithm-robustness check (E6), not the
primary instrument. Note `vmap` over seeds replicates the replay buffer per
seed; size it accordingly.

---

### D31. The sweep compiles (α × seed) together; statistics are in-repo

**Decision.** The sweep driver flattens a cell's (α, seed) grid and trains
all pairs in one `vmap`ped, jitted program, chunked for memory — cashing in
D18 (α is a traced pytree leaf). Two exceptions are grouped statically:
`mechanism` selects code paths, and matched-authority cells (E7) bake a
per-α hover bias into the network init, so E7 compiles once per α level and
vmaps over seeds only. Seed j maps to the same PRNGKey at every α and cell
(paired initial-condition streams); evaluation uses held-out fixed keys and
the one shared `evaluate` path; trained policies persist via msgpack so
eval-only studies (E9) never retrain.

Aggregation is IQM with stratified bootstrap percentile CIs over seeds,
implemented in-repo in ~60 lines of numpy (citing Agarwal et al. 2021)
rather than importing `rliable` — the same auditability reasoning as the
in-tree algorithms (D1): the exact statistic behind every figure lives next
to the code that produced the data, and is itself tested against hand
computations.

Storage is deliberately boring: one npz per cell (curves + eval scalars,
indexed [α, seed]), a json manifest with budgets and the git revision, and a
json summary. No database, no experiment-tracker dependency; the files are
the interface between the GPU machine and the analysis.

---

### D32. α = 0 reachability was verified before the grid was spent

**Decision.** Because the reward kernels, init distribution, and PPO recipe
were all tuned at α = 1, the phase 6 gate verifies — before any full grid —
that a *unidirectional* vehicle can learn every task under the shared
setup: hover through the reduced sweep (3 seeds), track and intercept
through single-seed direction probes. The risk being excluded: a sweep that
measures "can α = 0 survive the initialization" rather than "how well does
it do the task", discovered only in the final figure.

The check is a *learning* check (return rises, crash rate bounded), not a
parity check — at reduced budget both α levels are mid-training and only
directions are meaningful. Full-budget α comparisons are exactly what the
grids are for.

---

### D33. Evaluation resolution, metric set and throughput were set by measurement

**Decision.** After the first full E1 grid, four things changed on the
strength of numbers rather than plans:

*Evaluation runs on 4096 envs, not 256.* The α effect that survives on E1
lives in crash rate, and 256 envs give a 0.4% floor: hover crash rates of
"0.3% at α = 0 vs 0.1% at α = 1" were one env and zero envs. At 4096 envs
they are 0.24% vs 0.22%. Evaluation is inference only (~4 s per policy
including compile), so the cost is nil. `scripts/reeval_sweep.py` re-runs
evaluation on a finished sweep's saved policies, keeps the original cell
file as `.npz.bak`, and never retrains — the DESIGN's "policies persist so
eval-only studies never retrain" clause paying off a second time.

*`evaluate` reports the DESIGN §9 metric set, and settled error is RMSE.*
The original evaluator stored return, length, crash, success, capture
speed and a *mean* settled error. Energy `Σ|ω|³/(4ω_max³)`, action rate
`|Δa|²`, settling time, and — the ones a flat α curve cannot be read
without — reverse usage, envelope-floor and -ceiling saturation, the
deepest reversal, and a rotor-rate histogram are now computed in the same
scan from the *pre-step* state, so autoreset never leaks in. Settled error
is RMS over the last tenth of the horizon (key `settled_pos_rmse`): the
DESIGN said RMSE, and RMSE is the version sensitive to the unsettled tail,
which is where an α effect would show. The classical baseline is evaluated
by the same function (`evaluate_classical` is a `state_act_fn` wrapper),
so the learned and classical rows can no longer drift in protocol. The
phase-gate scripts read the same key; phase 5's track threshold, 0.35 m
when it gated the mean, is 0.6 m on the RMSE, which every α = 1 seed of
E1's track cell meets (0.10–0.50 m) and a policy that does not track
cannot.

*`chunk_size` stays at 16.* CLAUDE.md predicted raising it was "the
cheapest available throughput win". Measured on the RTX 4070 SUPER at 100
vs 500 PPO updates (compile cancels): 5.66 / 5.12 / 5.51 M env-steps/s at
chunk 16 / 30 / 60, peak VRAM 0.88 / 1.58 / 3.10 GiB, with an XLA
out-of-memory retry at 60. The GPU is saturated at 16; larger chunks only
add memory pressure. A first probe over a 0.9 s window read 22 M steps/s
and was warm-up noise — throughput is measured over minutes, not seconds.
E1's 8.1 B env steps ran in 36 min (3.7 M steps/s including evaluation).

*Figures beyond the headline curve are part of the pipeline.*
`analysis/figures.py` draws training curves, time-to-threshold, per-seed
strips, the full metric grid, paired contrasts against α = 0 (seeds are
paired across α by construction, so the paired difference is the right
estimator and the marginal CI is not), envelope usage, rotor-rate
histograms and the classical comparison; `scripts/render_sweep.py` renders
the best seed per (task, α) flying one shared episode. What these showed on
E1 is recorded in `docs/RESULTS.md`.

---

### D34. No attitude termination, no ground; the arena is a divergence guard

**Decision.** The 120° tilt clause is removed from termination for every
task, no ground plane is added, and the arena radius about the target goes
from 5 m to 20 m. Termination is now: arena exit, body rate above
50 rad/s, non-finite state. The observation's position scale is decoupled
from the arena (`obs.POS_SCALE = 5 m`, the old radius), so the policy input
is unchanged by the enlargement. E1 was rerun under this model; the
first grid's data and figures were not kept, and what it measured is
recorded below.

**Why the tilt clause had to go.** Measured on the first E1 grid's
policies, trained with the clause (best
seed per α, 1024 held-out envs): hover and track never approach 120° — the
90th percentile of per-episode maximum tilt is 53–67° and occupancy above
90° is ~0 — so the clause did nothing there. On intercept it was the
*crash definition*: 47 of 49 terminations across α ∈ {0, 0.5, 1} were tilt
terminations, and 0.5% of alive steps sat in the 105–120° band. A vehicle
at 120° with reverse authority can still push up (`cos 120° = −0.5`); one
without it cannot. The clause therefore ended episodes precisely where α
should separate, and it did so *before* the difference could be measured.

**Why no ground.** A ground plane turns altitude lost — a continuous
quantity the reward already penalises through the position kernel — into
a binary at a height someone chose. Without one, `evaluate` measures the
deepest dip below the starting altitude per episode (`alt_lost_*`), and
"would have crashed for a ground at h" is a post-hoc threshold on that
distribution, reported for h = 1 m and 3 m and derivable for any other. E3
(upset recovery) gets a distribution instead of a rate.

**Why keep an arena at all, and why 20 m.** Not numerics — velocity is
bounded by drag, rotor rates by the lagged clipped command, the quaternion
is renormalised, and the rate clause plus the finiteness guard catch the
rest; position grows only linearly. The cost of *no* arena is training
efficiency: the coarse position kernel is 4 m wide, so beyond ~10 m the
reward is flat and a diverged episode would run its full 1000 steps in a
region with no gradient instead of resetting to informative states. Twenty
metres is two seconds of free fall; a flip recovery loses three to five.
Nothing that leaves it is a recovery in progress. DESIGN §4.4 already said
bounds should be generous rather than task-shaped; 5 m was task-shaped.

**What it changes downstream.** `crash_frac` now reads near zero on every
task (only the rate clause and arena exit fire), so the safety metrics are
`alt_lost_{mean,p90,max}`, `crash_at_{1m,3m}`, `excursion_max_mean` and
`recovered_frac`. The uprightness reward term is left alone: at a quarter
of the maximum step reward it is a soft version of the same bias, but the
first grid's intercept policies flew at 80–90° median maximum tilt through it, so it is
not the binding constraint. It is the next ablation if the rerun moves
nothing on intercept.

**Measured** (E1 rerun, paired per seed against the first grid).
Hover unchanged. Track better at every α (return +124 [+39, +209] / +98
[+26, +183] at α = 0 / 1, settled RMSE 0.36 → 0.11 m, crash 1.3% → 0.1%)
because the 5 m arena was killing 1–1.5% of late-training episodes of a
target that wanders ±2.4 m — the arena was task-shaped, as argued.
Intercept crash rate fell from 4.0% / 2.8% to 0.4% / 0.5% at α = 0 / 1
(paired −4.3 pp [−6.3, −2.6] / −2.6 pp [−3.2, −2.1]; capture +4.3 / +2.5
pp), and the first grid's α effect — a crash contrast of −0.016
[−0.033, −0.002] at α = 1 — vanished (+0.002 [−0.001, +0.004]). The
classical baseline's hover crash rate, 2.1% at α = 0 falling to 0.27% by
α = 0.5 (the phase-4 "knee ≈ 0.15"), became 0.0% at every α. Both of the
first grid's α effects were the tilt clause. The 20 m
arena did not slow learning: early episodes were 3× longer and both runs
reached the same return by 20–50% of budget. The uprightness-term ablation
is therefore *not* triggered by "nothing moved": the rerun moved intercept
a great deal, in the direction of no α effect at all.

---

### D35. E2's demand is exact, isotropic, and oriented downward

**Decision.** The track-demand variant (`TrackConfig.a_req`, registry
variant `demand{X}g`) keeps the drawn sum-of-sinusoids *shape* and then
(i) rescales each axis so its peak acceleration over the horizon equals
`a_req` exactly, (ii) flips the vertical axis' sign when its extreme is
upward, so the peak *downward* acceleration equals `a_req` in every
episode, and (iii) draws frequencies from 3–6 rad/s instead of 0.3–2.
E2 sweeps `a_req ∈ {0.5, 1.5, 2, 3} g` × 6 α × 10 seeds as its own series;
the 0.5 g level is the series' reference and E1's track cell is *not*
reused, because (iii) changes the reference's character.

**Why exact rather than bounded.** The prediction under test is a knee at
`α* = (a_req/g − 1)/TWR`. With demand defined as a bound (`Σ A_k ω_k²`), the
realised peak varies 60–100% of it with the phases, smearing the knee
across the α grid. Exactness costs a 1024-point evaluation of the analytic
reference at reset, inside the same jit.

**Why oriented, and why that is still isotropic.** Only the downward
direction is physically special (thrust ≥ 0 bounds downward acceleration
at 1 g for an upright vehicle). Flipping the sign of the z reference is a
measure-preserving transform on a sign-symmetric distribution — the *set*
of trajectories is unchanged, each is just played with its dip down — so
horizontal demand is identical to vertical demand in magnitude and the
α effect can be checked for landing where the physics says (the
`err_rms_infeasible` / `err_rms_feasible` split in `evaluate`, stratified
by whether the reference's instantaneous downward acceleration exceeds g).

**Why 3–6 rad/s.** Amplitude is `a/ω²` and speed `a/ω`: at 3 g and 2 rad/s
that is 7 m and 15 m/s per harmonic, where linear drag (0.26–0.42 N per
m/s) costs 0.4 g of thrust and confounds α with speed. At 3–6 rad/s the
per-episode excursion stays under ~3 m and speed under ~10 m/s. Attitude
bandwidth is not binding there (a 1 Hz ±70° tilt oscillation needs
~20 rad/s² against ~450 available).

**Two caveats the metrics are built to catch.** *Thrust-to-weight.* An
upward 3 g peak with horizontal demand needs `|a + g| > 4 g`, the TWR
ceiling, at any α: `sat_hi_frac` will read it and it is the same for
every α, a common offset rather than a confound; the 3 g level is kept
for the size of its downward signal, with this noted. *Flipping.* A
unidirectional vehicle *can* exceed 1 g downward by inverting and
thrusting down; the prediction assumes it stays upright, which the
uprightness reward encourages but does not force. `tilt_max_mean` and
`inverted_frac` in `evaluate` show whether any α = 0 policy took that
route; if it did, that is a finding about what reverse authority buys
(not having to flip), not a failed experiment.

**Also in this change.** `task_env_params` no longer widens intercept's
arena to 8 m — a pre-D34 leftover; the D34 E1 intercept cell therefore
ran with the 8 m relative bound (episodes end at capture in ~1 s, so it
did not bind) and every task now shares the 20 m guard.

**Measured (2026-09-07; RESULTS.md, E2).** Three of this decision's
premises failed. (i) "Attitude bandwidth is not binding at 3–6 rad/s"
counted torque, not phase lag: with the position loop at ~2 rad/s and the
attitude loop at ~10 rad/s behind a 30 ms rotor lag, the classical
controller's settled error at a fixed 0.5 g goes 0.21 m → 1.9 m from the
[1, 2] to the [4, 6] rad/s band, and PPO's 0.5 g cell settles 2–3× worse
than E1's track cell with 40× the arena exits. The band was a bandwidth
test at every α. (ii) The 3 g level is beyond the envelope at any α on
13% of steps — per-axis peaks add vectorially — not only at upward peaks.
(iii) The flipping caveat is not a caveat but the mechanism: under D34
the geometric controller inverts at every downward extreme by
construction, and reverses rotors only while passing through zero thrust.
A knee at `(a_req/g − 1)/TWR` needs a vehicle that *cannot rotate in
time*, which makes the demand's timescale, not its magnitude, the swept
variable. The exact-rescale machinery, the `demand{X}g` registry and the
direction-stratified metrics stand; the band and the sinusoidal form do
not. Superseded by the waypoints task (D36).

### D36. Waypoints: a still target that teleports on capture

**Decision.** A fourth task, `waypoints` (spec E5). A still target; when
the vehicle comes within intercept's capture radius (0.2 m) the target
teleports to the captured point plus an isotropic random vector of length
uniform in [2, 6] m. The first target is placed the same way from the
origin, where the vehicle spawns with intercept's 0.5 m scatter. Capture
is a *non-terminal* event: the episode runs its 10 s horizon and the score
is the number of captures. The reward is intercept's — proximity kernel,
closing-speed shaping, identical actuation costs, the 200 bonus now paid
per capture, the crash penalty on arena/rate termination — read from
`InterceptConfig` through a shared `pursuit_reward`, so the two pursuit
tasks cannot drift apart. The observation is intercept's (relative
position and velocity in the base block, distance and closing speed in the
task block); the policy sees only the current waypoint. No walls, no
lookahead, no stop requirement.

**Why this, after E2.** E2 showed the demand's *timescale*, not its
magnitude, is what reverse authority buys under D34, and that a sinusoid
cannot sweep it without leaving the closed loop's bandwidth. A teleport is
a step change in the demanded acceleration at a random time in a random
direction, with the timescale set by the segment length; it comes in a
standard benchmark form (waypoint navigation) rather than a constructed
reference, and speed is the explicit objective — count in a fixed horizon
— so the incentive to use the whole envelope exists, which no E1 task
had. Isotropic segments make up, down and level equally frequent by
construction; the analysis stratifies segment time by segment elevation
(unit z-component beyond ±0.5: 25% up, 50% level, 25% down) rather than
restricting the geometry, the D35 fairness argument again.

**Prediction.** Only downward acceleration differs with α: 1 g (thrust
cut) at α = 0 against (1 + TWR·α) g, or ~0.4 s to invert and then 4 g. For
a 4 m downward segment from rest: 0.90 s at α = 0, 0.71 s at 0.15, 0.52 s
at 0.5, 0.40 s at 1. Expect the effect in the down bin, shrinking with
segment length, and null if the α = 0 policy inverts — which under D34 is
a finding, not a failure. The E1 risk stands: intercept policies captured
at 2.2 m/s, far from the limits; if the learned policies are timid the
curve is flat again.

**Protocol changes.** `Task.step` now receives the vehicle's new state
(`step(task_state, x, params)`) because the teleport depends on it; the
other tasks ignore it. Teleports draw from a PRNG key carried in the task
state and split from the reset key, so an episode is reproducible from its
reset key alone. `Task.captured(task_state)` reports the non-terminal
capture; the env core folds it with `success` into `info["captured"]` and
the capture speed, PPO logs `captures_per_ep`, and `evaluate` reports
`waypoints_mean` and `seg_time_{mean,down,level,up}` for tasks whose state
carries a `count`. `capture_speed_mean` now averages over every capture.

**Budget.** 30 M steps per run to start — captures give a per-episode
signal far denser than intercept's one — revisited if the curves still
rise at the end.

**Measured (2026-09-07; RESULTS.md, E5).** 30 M is not enough:
learning starts near 10 M and the capture curve is still steep at 30 M
(1.6–2.0 per episode, seeds 0.3–4.7). At 100 M (`--budget 100`,
its own run) the score is 7.5–9.1 waypoints per episode with every
paired contrast against α = 0 covering zero, and the down-bin segment
time is a tenth slower than the level bin at *every* α. The α > 0
policies reverse 4–11% of rotor-steps, spend 9% more power and invert
less, for the same count. The task works as a task (the classical PD row
scores 3.2–3.3, the learned policies 2.5× that); what it has not done is
put the acceleration phase on the critical path — the policies brake to
2–3 m/s for the 0.2 m radius — and the seed spread (3.5–10 per episode)
is the dominant variance at this budget. Capture radius and budget are
the open knobs; the isotropic-segment design and the elevation-stratified
metrics stand.

### D37. Upset recovery and impulses as hover variants

**Decision.** E3 and E4 are variants of hover, selected by registry name
like E2's demand levels, so they share E1's reward, observation, budget
and evaluation, and the plain hover cell runs inside each series as its
reference with the same seeds.

*E3, `upset120` / `upset180`.* `InitBounds` widened: the attitude is a
rotation about a random axis by an angle uniform in [0, 120°] or
[0, 180°] (the InitBounds convention: the level bounds the body-z tilt
without being uniform in it — at 180° about 30% of starts are past 90°
and the median tilt is ~60°; at the 57° reference none are), body-rate
scatter 3 or 5 rad/s per axis, velocity scatter 2 or 3 m/s.
Nothing else changes: the uprightness kernel is the only attitude
preference, and under D34 an inverted start is not a dead start. The
recovery window is scored by `recovered_frac`, `settle_time_mean`,
`alt_lost_*`, `crash_at_3m` and `crash_frac`. The capability at stake is
torque at low collective — the classical rows' consistent small α effect
— rather than downward force.

*E4, `impulse{dv}`.* One impulse per episode: at a step drawn uniformly in
[1, 8] s the velocity jumps by `dv` ∈ {2, 4, 6} m/s along a random unit
vector and the body rate by `2·dv` rad/s along an independent one, in
training and evaluation. It lives in the env core (`ImpulseConfig`,
`EnvState.imp_*`), so it applies to any task; the default magnitude is
zero and a no-op. The draws come from the reset key through a folded
sub-key, which leaves every existing initial-state stream unchanged and
makes the impulses identical across α (the paired-seed protocol extends
to them). The policy cannot see an impulse before it lands. `evaluate`
stratifies settle time, post-impulse excursion and crash by the velocity
impulse's vertical bin: an upward impulse is the case a unidirectional
vehicle can only oppose by free fall or by inverting, a downward one
needs thrust every α has, a level one needs tilt every α has — the
stratification is the built-in control, as in E2 and E5.

**Why these two after E5.** Both demand the envelope *reactively* and
without a precision objective in the way: E3 puts torque at low
collective on the critical path from the first step, E4 puts a sudden
vertical velocity that must be cancelled. Neither adds walls, targets
placed below, or a reward term; both keep isotropy and stratify.

**Measured (2026-09-08; RESULTS.md, E3/E4).** Null on every recovery
outcome at both upset severities and all three impulse magnitudes;
reverse usage 0.2–0.6% of rotor-steps, the α = 0 floor binding on
0.1–0.5%. The physical signature — an upward kick recovers 0.4–0.9 s
slower and overshoots 0.1–1.5 m more than a downward one — is present
at every α, and the one learned direction-specific effect is an 8%
smaller upward overshoot at α = 1 on impulse6 (CI excludes zero), the
classical controller showing 12%. The reference hover cell reproduced
bit-for-bit across the two sweeps. The variants, the impulse model and
the direction-stratified metrics stand; 30 M is short for impulse6.

### D38. The 100 M pass: budget robustness, and two protocol findings

**Decision.** Every experiment is reported at two budgets — 30 M steps
per run and a uniform 100 M — with each budget's runs in their own
directories and the same seeds, so budget is a paired factor rather than a
replacement. `SweepSpec.timesteps` and `--budget` on the runner implement
it; the queue that ran it (now `scripts/run_all.sh`) retries each stage
and resumes at the cell, both of which were needed: three ptxas segfaults
and one machine reboot. (When this was decided the low budget was the
registry's, 75 M for intercept, and the controls existed at one budget
only; D39 makes both budgets uniform across every experiment.)

**Measured (2026-09-09; RESULTS.md, "The 100 M budget pass").** The α
null holds at both budgets everywhere it held at one; E4's
upward-overshoot effect becomes monotone with tight CIs (−19 % at
4 m/s); E2's levels were learning slowly rather than stuck; E3 and E4
improve; hover and intercept converge. **Track degrades at 100 M at every
α** — return peaks at ~25 % of the budget and falls 12–18 % — because the
learning-rate anneal is relative to the total budget, so a longer run
holds a high rate long after convergence. Longer training is therefore
not a free robustness check under this configuration; the two budgets
are presented as two budgets. A fix (anneal on a fixed step count, or a
KL-adaptive rate) is a training-protocol decision not taken here.

**Protocol finding: E7's normalisation (fixed in D40).** The reward's power proxy
`Σ|ω|³ / (4 ω_max³)` and the observation's rotor block `ω / ω_max` are
normalised by the per-rotor ceiling, which the matched-authority
protocol changes with α (`ω_max(α = 0) = √2 ω_max`). The E7 hover return
contrast of −8.9 at α = 1 is entirely the cost term's scale (proxy ratio
2.83 = (√2)³); settled error and crash do not separate. E7's outcome
rows (capture speed, time to capture, error, crash) are valid; its return
and power rows are not comparable across α, and a matched-authority
rerun should normalise both by the default ceiling. Recorded, not fixed,
so the run on disk stays what it is.

### D39. Experiments are numbered by kind and share one protocol

**Decision.** The experiments are renumbered so the number says what kind
of question it is, and every one of them is run to the same protocol.

| | experiment | question | was |
|---|---|---|---|
| **E1** | standard tasks: hover, track, intercept | does reverse thrust help here? | E1a |
| **E2** | downward acceleration demand on track | …when the task needs more than 1 g down? | E5 |
| **E3** | upset recovery | …to recover from a flip? | E6 |
| **E4** | impulse rejection | …to reject a disturbance? | E7 |
| **E5** | waypoints | …when speed is the objective? | E8 |
| **E6** | learning algorithm: SAC, TD3 | is the answer specific to PPO? | E1b |
| **E7** | matched authority | is it sign flexibility, or just more force? | E2 |
| **E8** | actuator mechanism | does it depend on how a rotor reverses? | E3 |
| **E9** | robustness, eval-only | does it help in conditions never trained on? | E4 |

E1–E5 change the task. E6–E8 keep E1's tasks and change how the comparison
is made. E9 trains nothing. Every reference in this log, the other
documents and the code uses these numbers; the last column is only for
reading commit history from before this decision.

The protocol is uniform: six α levels, ten seeds, and two budgets — 30 M
and 100 M env steps per training run — for every experiment that trains.
A *run* is an experiment at a budget, named `<experiment>_<N>m`; that is
its directory under `results/` and `docs/figures/`. The classical
controller has no budget, so its rows live in `results/classical/`.

**Why.** The old numbers recorded the order things were thought of. "E1"
was one grid that had been split into a PPO part and an off-policy part;
the controls were interleaved with the tasks; and each control had been
run at whatever α levels and budget were cheapest when it was added (three
α levels; matched authority and mechanism at 100 M only; SAC and TD3 at
7–27 M; intercept's low budget 75 M where everything else used 30 M). A
reader could not tell from the matrix which differences between
experiments were design and which were history. Under one protocol every
experiment answers one question and differs from E1 in one respect.

**What it changes.**

- *E6 runs at the PPO budgets.* 30 M and 100 M env steps for algorithms
  whose registry budgets are 2–8 M makes it the expensive row, and turns
  the off-policy check from "at a comparable wall-clock" into "at the same
  sample budget" — which is also the budget at which the open question
  about TD3 on intercept (does its gain from reverse authority survive
  convergence?) can be answered. Its `chunk_size` is 20 by measurement:
  aggregate throughput on the RTX 4070 SUPER is 0.31 / 0.65 / 0.74–0.86 /
  0.74–0.77 M env-steps/s at 4 / 16 / 20 / 30 (α, seed) pairs per compiled
  call, against PPO's flat curve (D33), because an off-policy pair is far
  from saturating the GPU.
- *Intercept's low budget is 30 M, not 75 M.* The 75 M figure dated from
  the tilt-termination environment, where capture was still climbing at
  30 M.
- *E8 at six α includes α = 0 and α = 1*, where the two mechanisms
  coincide by construction (D6). Those levels are an agreement check, not
  new information.
- *E9 is unchanged*: eval-only on the 100 M E1 and E3 policies.
- *Provenance is per cell.* A manifest records, for each cell, the
  revision it was trained at and whether the code was dirty, so a run that
  mixes older and newer cells says so; a renamed run records
  `renamed_from`. E1–E5's cells were trained before this decision and were
  renamed, not rerun.

**Measured (2026-11-26; RESULTS.md, E1 and E8).** *Intercept at 30 M is
not converged*: 85–90% capture against 99.6–99.9% at 100 M, the training
capture rate still climbing at the end of the budget, single seeds from
33% to 94%. Its α contrast is +8 points at α = 1 inside a CI twenty
points wide and vanishes at 100 M, so the uniform low budget costs the
30 M tier a converged intercept row and changes no reading. It also
retired two things that had rested on the 75 M run alone: a 4% rotor
power cost on intercept (the power contrast covers zero at both 30 M and
100 M) and a description of captures as flown with three reversed rotors
(over all captures at α = 1, a rotor goes below −0.5 ω_max before 22% of
them at 100 M). *E8's agreement check holds*: at α = 0 and α = 1 the
blade and rate cells are identical seed for seed at both budgets. *E6 at the PPO budgets is affordable*: at 20 runs per compiled call a
cell of 60 runs takes 41–47 minutes at 30 M on an otherwise idle GPU, so
the whole experiment is about 4.5 h at 30 M and 13 h at 100 M (measured:
41–47 min and 2.0–2.4 h per cell). *It answered a different question
than the one asked of it.* SAC and TD3 never learn intercept (57–86%
capture at 100 M, TD3 regressing from 50 M on), so "does TD3's gain
survive convergence" has no answer; what the two budgets show instead is
that reverse authority changes how fast off-policy learners learn —
sooner on intercept, later on track — and that the 30 M contrast
replicates in the first 30 M of the 100 M run. The uniform protocol is
what made that replicate available.

*An operational failure worth recording.* For the PPO stages of this run
two copies of the pipeline trained side by side on one `results/`
directory: the first launch was believed dead on the evidence of the
wrong process ID, and a second was started. Each cell of E1's intercept,
E7 and E8 was therefore trained twice at half speed and written twice.
The results are sound — every such cell is one complete run from
committed code, its saved policies reproducing its saved evaluation
exactly — but about four GPU-hours were wasted and the manifests' wall
times for those cells are doubled. The pipeline is now launched as one
named systemd unit after listing processes (`CLAUDE.md`).

### D40. Costs and observations are normalised by a reference ceiling

**Decision.** `ActuatorParams.omega_ref` names the rotor rate that every
actuation cost and the observation's rotor block are measured against:
the reward's power proxy, its action-magnitude and action-rate penalties
(in the default reward and in the pursuit reward), the observation's
rotor rates, and the evaluator's power and smoothness metrics. It is
unset by default, which means the configuration's own `omega_max`;
matched authority (E7) sets it to the default ceiling.

**Why.** This is the fix D38 recorded and left for the next
matched-authority run. With the total envelope span held constant the
α = 0 vehicle's ceiling is √2 times the α = 1 vehicle's, so normalising by
each configuration's own ceiling priced the same physical rotor power
2.83× lower at α = 0 and presented the same rotor rate to the policy on a
different scale — the factor under study leaking into the reward and the
observation. E7's rerun at six α and both budgets (D39) would otherwise
have reproduced a known artifact.

**What does not change.** *Free-authority runs*: the field is unset, the
code takes no new branch and no extra operation, and a test pins it, so
nothing already on disk is affected. *Envelope metrics* (reverse usage,
floor and ceiling saturation, deepest reversal, the rotor-rate histogram)
stay relative to the configuration's own ceiling, because they are
statements about that envelope. *The action encoding* still maps a = 1 to
the configuration's ceiling, the previous-action block of the observation
stays in the policy's own action units, and the exploration noise is in
those units too, so the all-forward vehicle explores a physical range √2
wider: that is matched authority itself, not a scale to remove.

**Measured (2026-11-26; RESULTS.md, E7), in two steps.** D38 named the
power proxy and the rotor observation, and the first rerun fixed those
two. Its hover power came out equal at every α (0.134) and its hover
return still fell 6.8 [5.7, 8.0] from α = 0 to α = 1. The rest was the
action-magnitude penalty: an action is a rotor-rate command in units of
the configuration's ceiling, so holding the same physical hover command
costs `w_a · 4 · a²` = 5.0 return per episode at α = 0 against 10.0 at
α = 1. (D38's reading of the original −8.9 as "entirely the cost term's
scale" was half of it: 4.0 from the power proxy and 5.0 from this.) With
every cost in reference units the hover return contrast is −1.0
[−3.5, +1.2]. The intercept finding survives the correction at reduced
size: the all-forward vehicle's lead in time to capture is 0.19 s
[0.14, 0.25], where the half-fixed run read 0.23 s and the original
three-α run, with neither fix, 0.29 s.

### D41. The study is closed without a paper

**Decision (2026-12-18).** The work stops here. `docs/REPORT.md` is the
final write-up, the README leads with the result, and no paper is
planned.

**Why.** What the data supports is a null with one small, clean physical
effect below the outcome (`CONCLUSIONS.md`). On its own that is narrow: the
tasks are ones nobody expects reverse thrust to help on, the vehicle cannot
be separated from the learner without an optimal-control bound, and the
regime where the physics says reverse thrust should decide an outcome — a
downward demand faster than the ~0.4 s it takes to invert — was never
reached. Two ways of making more of it were considered: writing up the
artifacts this log records (D34, D38–D40) as a methods contribution, with
the null as the case study, and running the one experiment that would test
the flip-time explanation. Either would be a new piece of work, and fitting
the existing results to either would be reaching for a result. Stopping is
the honest reading of where the evidence is.

**What is left for anyone who continues.** The open items in
`CONCLUSIONS.md` and DESIGN §11 stand as written. The shortest route to a
positive result is E5 with a larger capture radius and a classical
controller that chooses thrust sign on purpose. The tilt-termination grid
D34 describes was deleted with the cleanup; reproducing it needs the clause
put back as an option and one E1 run.

**Also in this change.** `scripts/report_figures.py` draws the two figures
the README and the report lead with: one kick episode, chosen by rule
(the most nearly vertical kick of 512 resets; the median of the ten seed
pairs), and every headline contrast of the study on one axis.

---

## Part II — What the stack tests over

### The factor space

| Factor | Levels | Role |
|---|---|---|
| **α** (reverse fraction) | 0, 0.15, 0.3, 0.5, 0.75, 1.0 | independent variable |
| **Mechanism** | blade, rate | robustness of the α result (C5) |
| **Task** | hover, track, intercept, waypoints | task-dependence of the benefit (C2) |
| **Demand variant** | track-demand `{0.5, 1.5, 2, 3} g`; upset `{120°, 180°}`; impulse `{2, 4, 6} m/s` | puts each capability outside the α = 0 feasible set on the critical path (C1′) |
| **Algorithm** | PPO, SAC, TD3 | that the effect is not algorithm-specific |
| **Seed** | 10 per cell | statistical power; training stability (C4) |
| **Budget** | 30 M, 100 M | that the reading is not a convergence artifact (D38, D39) |
| **Authority matching** | free, matched | separates sign flexibility from raw force (C3) |
| **`Ip`** | 0, > 0 | whether gyroscopic coupling changes the picture |
| **`α_Q`** | = α, decoupled | whether yaw authority drives the result |
| **Perturbation** (eval only) | wind, mass error, rotor failure | robustness transfer |

`Ip` and `α_Q` are implemented, tested and configurable but have not been
swept; every run uses `Ip = 0` and `α_Q = α`.

### What is deliberately held constant

These are the fairness controls. Varying any of them alongside α would confound
the comparison:

- policy and critic architecture, and all optimiser hyperparameters;
- the action encoding (D7) and the shared hover-bias initialisation;
- observation normalisation statistics, frozen across α;
- the seed set, so that cell *i* of every configuration shares an initial
  condition stream;
- the evaluation protocol: held-out seeds, deterministic policy, no mid-episode
  reset;
- forward thrust authority — only the reverse half of the envelope varies
  (E7 is the deliberate exception: it holds the total span constant).

### What is measured

Beyond episode return:

| Metric | Supports |
|---|---|
| steady-state position RMSE | C1, C2 |
| settling and recovery time | C2, C3 |
| control effort `∫Σ|ω|³ dt` | C3 — the energetic price of authority |
| action smoothness `∫‖Δa‖²` | flight quality |
| task success rate | C1, C2 |
| capture impulse (intercept) | task-specific outcome quality |
| seed variance, time-to-threshold, IQM | C4 — training dynamics |
| reverse usage, floor and ceiling saturation, deepest reversal, rotor-rate histogram | reading a flat α curve: is the envelope engaged? (D33) |
| altitude lost, crash-at-h, excursion, recovered fraction | safety without a tilt clause or a ground (D34) |
| error, settle time and segment time stratified by direction | whether an effect sits where the physics puts it (D35–D37) |

Reported as **IQM with stratified bootstrap confidence intervals** over 10
seeds, not mean ± std over 3, and as **paired contrasts against α = 0** (seed
*j* is the same PRNGKey at every α).

### The experiments

Numbered by kind (D39). **E1–E5 change the task.** `E1` sweeps α across
hover, track and intercept. `E2` sweeps the downward acceleration demand
on track, `E3` the severity of the initial upset on hover, `E4` the size
of a mid-episode impulse, and `E5` is waypoint navigation with speed as
the explicit objective. **E6–E8 keep E1's tasks and change how the
comparison is made.** `E6` swaps PPO for SAC and TD3. `E7` is the
matched-authority ablation — the one a reviewer is most likely to demand,
because without it "bidirectional wins" reduces to "more total force
wins". `E8` swaps the actuator mechanism. **`E9`** is eval-only robustness
on already-trained policies (wind, mass error, a rotor out). Every one
runs six α levels and ten seeds at 30 M and 100 M steps. Full design in
`DESIGN.md` §9; what they measured in `RESULTS.md`.

---

## Part III — What the test suite actually pins

225 tests, all passing: 214 fast correctness checks and 11 marked `slow`
that train a policy or run a long rollout. They are grouped by what would
break if the property failed, not by module.

**Port correctness** (`test_quaternion.py`, `test_port_dynamics.py`) — the JAX
dynamics reproduce the reference numpy environment. Three levels so a failure
localises: the state derivative at random states to `1e-12`; the geometric
controller to `1e-10`; and a 10 000-step closed-loop Euler rollout to `1e-9`.
The JPL/Shuster convention is pinned directly by asserting
`R(p⊗q) = R(p)·R(q)` — Hamilton's `+cross` would reverse that composition
silently. `R2q`'s branch selection is checked to be `jit`-safe and all four
Shepperd pivots are exercised.

**Actuator semantics** (`test_actuators.py`) — peak reverse thrust equals
`α·T_max` under both mechanisms at every sweep level; the forward envelope does
not vary with α; the mechanisms coincide at α ∈ {0, 1}; `α = 0` forbids reverse
rotation *and* reverse drag torque; `α_Q` degrades independently of `α`; the
action map is α-independent for `a ≥ 0`, round-trips, saturates rather than
wraps, and yields the same hover action at every α; the rotor lag is a
contraction that keeps state inside the envelope; a reversal traverses zero
thrust rather than jumping across it; the general ω-path reduces exactly to the
reference `G1` mixing at α = 1; rotor angular momentum flips sign on reversal;
and α is `vmap`-able so sweeps compile.

**Integration quality** (`test_integrate.py`) — RK4 is fourth-order and Euler
first-order by observed convergence rate; they agree in the small-step limit;
Euler's energy blow-up on torque-free rotation is measured directly; hover is a
fixed point of the full 17-state model at α ∈ {0, 0.5, 1}; and the rotor lag is
stable at the control rate.

**Environment semantics** (`test_env_hover.py`) — stable hover truncates at
exactly the horizon while an aggressive roll terminates early, with the flags
mutually exclusive; the post-done state equals `reset(key)` for the key passed
to `step`, and the per-env clock zeroes on every done in a 256-env random
rollout; `final_obs` is the pre-reset observation; a NaN state terminates with
exactly the crash penalty and a finite successor; resets respect the tilt
bound and the per-α rotor envelope and never terminate on their first step;
the hover-equilibrium reward matches its closed form; observations are
translation-invariant (vehicle and target shifted together) and identical
across α at the same physical state; and α = 0 never spins a rotor backwards
through a full random rollout. The full-size gate (4096 envs × 1000 steps,
float32 — the training dtype) lives in `scripts/phase2_env_gate.py`.

**PPO machinery** (`test_ppo.py`) — GAE matches an independently written
per-episode reference on random data; truncation and termination on otherwise
identical trajectories differ by exactly `γ·V(final_obs)` (and `γλ` of it one
step back); advantages never flow across episode boundaries; the untrained
actor outputs the hover action for any observation; training runs jitted,
deterministically, with finite metrics; two vmapped seeds produce different
learning curves with the right shapes; a ~100k-step run measurably improves
survival; and `evaluate` reports the untrained policy's crash honestly.

**Allocation and the classical baseline** (`test_allocation.py`) — the signed
thrust inverse round-trips on the whole box under both mechanisms and maps
unachievable reverse requests to a stopped rotor, never NaN; allocation is
exact whenever the unconstrained solution fits, always lands in the box under
absurd demands, matches the exact QP reference level-by-level in the
feasible-attitude regime, preserves the commanded torque axis with a maximal
scaling under saturation, and raises collective to buy torque headroom; it
vmaps over α; the baseline pipeline emits normalised finite actions, holds the
equilibrium hover at α ∈ {0, 0.5, 1}, and reproduces the unconstrained
reference controller bit-for-bit on mild states at α = 1.

**Task semantics** (`test_tasks.py`) — the track reference's analytic
velocity and acceleration match finite differences of its position and the
stepped reference never drifts from the closed form; target speed respects
the config bound; riding the reference scores like a perfect hover; capture
is a success termination with the bonus, no crash penalty, a zero discount
and the correct reported capture speed, while a miss fails ordinarily;
closing-speed shaping rewards approach over flight; the intercept vehicle
spawns near the origin with no episode born captured or born out of bounds;
the target flies an exact straight line; intercept's actuation costs equal
the default reward's (the D10 fairness controls extend to all tasks);
batched random rollouts stay clean at α ∈ {0, 1}; the track-demand
variant's peak acceleration is exact and downward, and at zero demand it is
the plain track reference; variant names round-trip through the cell key;
the first waypoint segment is isotropic from the origin, a waypoint capture
teleports the target without terminating, teleports are reproducible from
the reset key, and the waypoints reward is intercept's with a still target;
and `evaluate` reports the demand split, the waypoint count and the
segment-time split only for the tasks that have them.

**Upset and impulse variants** (`test_upset_impulse.py`) — the upset
variants widen only the initial state, the 180° level reaches inversion
with no episode born dead; a zero impulse is a no-op that leaves every
existing initial-state stream unchanged; an impulse lands exactly once with
the configured magnitude, and its draws are reproducible, isotropic and
identical across α; and `evaluate` stratifies recovery by the impulse's
vertical direction.

**Off-policy machinery** (`test_offpolicy.py`) — the replay buffer inserts
and wraps circularly and samples only valid rows; the stored terminated flag
excludes truncation, exercised through the real environment for both a
time-limit end (bootstraps) and a crash (does not); the tanh-squash
log-density matches the change-of-variables formula; SAC and TD3 actors
initialise at the hover action; and both trainers run jitted, with finite
metrics, deterministically, and vmapped over seeds with differing curves.

**Experiment pipeline** (`test_experiments.py`) — IQM matches hand
computation, ignores outliers where the mean does not, and degrades to the
mean below four samples; bootstrap CIs bracket the point, tighten with sample
size, and are deterministic given a seed; the registry covers the full factor
space; matched authority holds the total envelope span constant and anchors
at the α = 1 default, and prices and observes the same physical rotor state
identically at every α while free authority normalises exactly as before
(D40); all three algorithms satisfy the uniform trainer
contract; a real micro-sweep (including a matched-authority cell and a
non-divisible chunk size) runs end to end through training, evaluation,
storage, policy persistence and reload, summary, and figure; training seed
keys are shared across α (the paired-seed protocol); perturbations change
exactly what they claim; the rotor-out mask zeroes exactly one rotor;
perturbed evaluation is reproducible across processes; a run's uniform
budget overrides every registry default, off-policy included, and names its
directory; a resumed sweep skips finished cells without retraining them and
keeps the revision each was trained at; the headline figure draws one
line per cell rather than joining cells that share a task; long training
curves are block-averaged by episode, not by update; and the specs match
the design document: eight trained experiments, each at the same six α levels and ten
seeds.

**Measured behaviour** — the corrected transient direction (D5), the
`α^(−3/2)` power relation, and the two reward/optimization failure modes
recorded in D24/D25 are all pinned by tests or reproducible scripts, so the
design document and the code cannot drift apart again.

---

## Part IV — Known limitations

- **`ct_rev`, `cq_rev` and `τ_m` are not calibrated.** No propeller data was
  available, so they are swept rather than measured. Any absolute claim about a
  specific airframe is out of scope; the claims are about the *shape* of the
  α curve.
- **`α_Q = α` by default**, which is a guess. A reversed propeller plausibly
  retains more torque authority than thrust authority; D8 makes this testable
  but it has not been tested.
- **No contact.** Intercept ends at a proximity threshold. Landing, perching
  and ground effect are outside the current model.
- **The classical baseline is not bidirectional-aware.** The geometric
  attitude law always aligns body-z with the desired thrust and never uses
  reverse collective on purpose, so every classical row is a unidirectional
  controller with extra torque authority (D26, D27; `RESULTS.md`, E2).
- **One thrust-to-weight ratio.** Every run is at TWR 4, except E7's
  matched-authority vehicles; the conclusions are not claims about other
  ratios.
- **The learning-rate anneal is relative to the budget**, so a longer run
  is a different schedule, not only more of the same one; track degrades at
  100 M because of it (D38).
- **E7's return and power rows are not comparable across α**: the power
  proxy and rotor observation are normalised by a ceiling the
  matched-authority protocol changes (D38). Its outcome rows are.
- **GPU runs are not bit-reproducible across processes.** The same
  program and key reproduce bit for bit on CPU across processes, and on
  GPU within one process (the hover reference cell is identical in E1, E3
  and E4 at 100 M, which were trained together). Two GPU processes do not agree: a 2 M-step hover run
  already differs, and one 30 M track run from one key settled at 0.37 m
  and then at 0.15 m. A rerun therefore reproduces the grids
  statistically — which is what ten seeds and bootstrap CIs are for — not
  digit for digit. `XLA_FLAGS=--xla_gpu_deterministic_ops=true` restores
  bit-reproducibility on the 2 M-step probe; its throughput cost at sweep
  scale has not been measured and no run on disk used it.
- **Sim only.** No hardware validation is planned within this work.
