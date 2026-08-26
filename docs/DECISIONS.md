# Decisions, and What the Stack Tests Over

Companion to `DESIGN.md`. That document says *what* is being built; this one
says *why each choice was made*, *what it rules out*, and *what the software
as a whole is measuring across*.

Every decision below is written so a reviewer's likely objection is visible
next to the answer. Where a claim was measured rather than reasoned, the
measurement is cited.

**Status:** All six phases are implemented and tested. The full experiment grids run on the GPU machine via `scripts/run_full_sweeps.py`. Phases 3-6 are designed
but not yet built; decisions concerning them are recorded here so they are not
re-litigated later.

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
acceptable because SAC/TD3 are the algorithm-robustness check (E1b), not the
primary instrument. Note `vmap` over seeds replicates the replay buffer per
seed; size it accordingly.

---

### D31. The sweep compiles (α × seed) together; statistics are in-repo

**Decision.** The sweep driver flattens a cell's (α, seed) grid and trains
all pairs in one `vmap`ped, jitted program, chunked for memory — cashing in
D18 (α is a traced pytree leaf). Two exceptions are grouped statically:
`mechanism` selects code paths, and matched-authority cells (E2) bake a
per-α hover bias into the network init, so E2 compiles once per α level and
vmaps over seeds only. Seed j maps to the same PRNGKey at every α and cell
(paired initial-condition streams); evaluation uses held-out fixed keys and
the one shared `evaluate` path; trained policies persist via msgpack so
eval-only studies (E4) never retrain.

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

## Part II — What the stack tests over

### The factor space

| Factor | Levels | Role |
|---|---|---|
| **α** (reverse fraction) | 0, 0.15, 0.3, 0.5, 0.75, 1.0 | independent variable |
| **Mechanism** | blade, rate | robustness of the α result (C5) |
| **Task** | hover, track, intercept | task-dependence of the benefit (C2) |
| **Algorithm** | PPO, SAC, TD3 | that the effect is not algorithm-specific |
| **Seed** | ≥ 10 per cell | statistical power; training stability (C4) |
| **Authority matching** | free, matched | separates sign flexibility from raw force (C3) |
| **`Ip`** | 0, > 0 | whether gyroscopic coupling changes the picture |
| **`α_Q`** | = α, decoupled | whether yaw authority drives the result |
| **Perturbation** (eval only) | wind, mass error, rotor failure | robustness transfer |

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
- forward thrust authority — only the reverse half of the envelope varies.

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

Reported as **IQM with stratified bootstrap confidence intervals** over ≥ 10
seeds, not mean ± std over 3.

### The experiments

`E1a` sweeps α with PPO across all tasks. `E1b` adds the algorithm axis at
three α levels. `E2` is the matched-authority ablation — the one a reviewer is
most likely to demand, because without it "bidirectional wins" reduces to "more
total force wins". `E3` is the mechanism sensitivity study. `E4` is eval-only
robustness on already-trained policies, and its **single-rotor-failure case may
be the most practically compelling result in the paper**: reverse authority on
the surviving rotors should aid recovery, which is a concrete engineering
argument rather than a benchmark number. Full design in `DESIGN.md` §9.

---

## Part III — What the test suite actually pins

199 tests, all passing. They are grouped by what would break if the property
failed, not by module.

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
the default reward's (the D10 fairness controls extend to all tasks); and
batched random rollouts stay clean on both tasks at α ∈ {0, 1}.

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
at the α = 1 default; all three algorithms satisfy the uniform trainer
contract; a real micro-sweep (including a matched-authority cell and a
non-divisible chunk size) runs end to end through training, evaluation,
storage, policy persistence and reload, summary, and figure; training seed
keys are shared across α (the paired-seed protocol); perturbations change
exactly what they claim; the rotor-out mask zeroes exactly one rotor; and
the specs match the design document.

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
- **The classical baseline is incomplete** until the constrained allocator
  lands (D16). Until then there is no fair classical row at α < 1.
- **Sim only.** No hardware validation is planned within this work.
