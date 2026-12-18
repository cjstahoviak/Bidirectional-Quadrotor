# Bidirectional Quadrotor RL — Design

Status: **built, run and closed** — all six phases gated, experiments
E1–E9 run at two budgets (`RESULTS.md`, `CONCLUSIONS.md`). The study was
designed with an ICRA paper in mind; none is planned (D41), and
`REPORT.md` is the write-up.

---

## 1. Research question

How much *reverse thrust authority* does a quadrotor actually need before the
returns saturate?

The naive framing ("is a bidirectional quad better than a unidirectional one?")
is close to tautological: a bidirectional rotor set strictly dominates a
unidirectional one in control authority, so it wins by construction. We instead
treat reverse authority as a **continuous design parameter** and characterise the
whole curve.

Let `α ∈ [0, 1]` be the reverse-thrust fraction:

| α | Configuration | Per-rotor thrust envelope |
|---|---|---|
| `0` | Unidirectional | `[0, +T_max]` |
| `0 < α < 1` | Partially bidirectional | `[−α·T_max, +T_max]` |
| `1` | Fully bidirectional | `[−T_max, +T_max]` |

**Claims we intend to support:**

- **C1** Task performance is monotone but *saturating* in α; identify the knee.
- **C2** The benefit of α is task-dependent — larger for aggressive tasks
  (intercept) than for regulation (hover).
- **C3** The benefit survives controlling for total control authority
  (i.e. it is not merely "more force"), and is attributable to *sign
  flexibility* and reduced actuator latency in the recovery direction.
- **C4** Reverse authority changes *training* dynamics (seed variance,
  time-to-threshold), not just final return.
- **C5** Results are robust to *how* α is physically realised (two mechanisms,
  below).

**Restated after E1** (`RESULTS.md`). The full grid found α null on every
performance and safety metric on all three tasks: return, capture rate,
crash rate, altitude lost, settling. The α = 0 policy sits at its ω = 0
floor about as rarely as the α = 1 policy chooses to reverse on hover and
track; on intercept the α > 0 policies do reverse (4–7% of rotor-steps,
on some approaches to brake) and arrive at the same capture rate with a
rougher action. Reverse authority does not change what a learned policy can
*achieve* unless the task demands something outside the unidirectional
feasible set. Two capabilities are outside it: downward acceleration beyond
1 g (negative collective; at thrust-to-weight `TWR` the limit at fraction α
is `g(1 + TWR·α)`), and torque without collective (negative differential,
what inverted recovery needs). C1 and C2 therefore become one claim with a
prediction attached:

- **C1′** The knee is set by the task's demand. For a peak downward
  acceleration demand `a_req`, `α* ≈ (a_req/g − 1)/TWR`, and `α* = 0` for
  demands below 1 g. E1 is the below-1 g end of that curve, not a null.
  The prediction assumes the vehicle stays upright. Under D34 (no tilt
  clause) it holds only while the demand changes faster than the vehicle
  can invert (~0.4 s for the geometric controller), so the demand's
  *timescale* is part of the sweep, not just its magnitude (E2,
  `RESULTS.md`).

E2–E5 (§9) sweep the demand. E1's tasks stay unchanged as the
benign-regime reference, where the learned α = 0 policy matches the
classical controller at α = 1 and the classical controller crashes 0.0% at
every α.

**How the claims fared** is `CONCLUSIONS.md`: C1, C2 and C3 are not
supported, C4 holds in both directions as a fact about learners, C5 holds
in the null sense, and C1′ survives as a direction rather than a knee.

---

## 2. Framework decision

**End-to-end JAX.** Dynamics, environment, and RL update all live inside a
single `jit`-compiled program; seeds are `vmap`ped.

Rationale: the quadrotor is contact-free, so no physics engine is needed — the
dynamics are a 17-state ODE. Writing them directly in JAX removes the Python/
numpy boundary entirely and enables `vmap`-over-seeds, which turns the factorial
sweep from ~weeks into ~hours and lets us afford 10+ seeds per cell (needed to
support C4 credibly).

- **Rejected:** BRAX / MuJoCo MJX / Isaac Lab — contact solvers we do not need,
  and they make custom actuator modelling (our core contribution) harder.
- **Rejected:** SB3 / SBX — assume numpy envs; every step round-trips the GPU.
- **Algorithms:** vendored in-tree (purejaxrl-derived) rather than pip
  dependency, so the algorithm code is auditable and citable.

**Stack:** `jax`, `flax`, `optax`, `chex`, `numpy`; `pytest`, `matplotlib`
and `scipy` for tests and figures. The statistics (IQM, stratified
bootstrap, paired contrasts) are in-repo (D31). Each run is stored as one
`.npz` per cell with the trained policies, a JSON manifest and a JSON
summary.

---

## 3. Morphology model (core contribution)

### 3.1 Motor state in ω-space

Thrust is **not** a direct action. Each rotor carries a signed angular rate `ω_i`
as part of the environment state:

```
ω̇ = (ω_cmd − ω) / τ_m
T(ω) = ct(ω) · ω|ω|
Q(ω) = cq(ω) · ω|ω|
```

This is the decision that makes the study meaningful. Reversal requires ω to
physically traverse zero, so it is *expensive relative to trim*:

With the existing parameters (`m = 1 kg`, `ct = 1.51e-6`), hover sits at
`ω_hover ≈ 1274 rad/s`. Taking `τ_m ≈ 0.03 s`, a full `+ω_hover → −ω_hover`
reversal needs `Δω ≈ 2550 rad/s` and settles in `~3τ ≈ 90 ms` — **about 9 control
steps at dt = 0.01**, versus 1 step for a small same-sign trim change.

A thrust-space actuator model erases this order-of-magnitude asymmetry and would
substantially overstate the benefit of bidirectionality. This is the single most
important modelling choice in the project.

### 3.2 Two mechanisms for α (matched envelope, different transient)

α is swept under **two physically distinct realisations**, deliberately matched
so that their *static* thrust envelopes are identical and only the *dynamics*
differ. Agreement across both supports C5.

**Mechanism A — blade asymmetry** (cambered prop run backwards):
```
ω ∈ [−ω_max, +ω_max]
ct_rev = α · ct_fwd          cq_rev = α_Q · cq_fwd
peak reverse thrust = α · T_max      ← requires FULL ω travel to −ω_max
```

**Mechanism B — rate limit** (ESC/sensorless commutation ceiling):
```
ω ∈ [−√α · ω_max, +ω_max]
ct_rev = ct_fwd              cq_rev = cq_fwd
peak reverse thrust = α · T_max      ← requires only √α of the ω travel
```

Since `T ∝ ω²`, both yield peak reverse thrust `α·T_max`. Mechanism A is the
primary model (it matches the usual hardware story); B is the robustness check.

**Which one reverses faster was measured, not assumed** — and it is not the
obvious answer. An earlier draft of this document asserted that B, needing less
rate travel, would reverse faster. It does not. Because B also commands a
*closer* target (`−√α·ω_max` rather than `−ω_max`), its first-order lag
approaches more slowly, and A wins on both transient metrics:

| α = 0.3 | time to 0 N | time to −0.15·T_max |
|---|---|---|
| A (blade) | 12.1 ms | 48.9 ms |
| B (rate) | 19.4 ms | 56.2 ms |

What A pays for that speed is **rotor power**. Producing reverse thrust `T_r`
needs `|ω| = √(T_r/(α·ct))` under A but only `√(T_r/ct)` under B, so at equal
reverse thrust A costs `α^(−3/2)` times as much `|ω|³` — a factor of 6 at
α = 0.3. The mechanisms trade transient speed against energetic cost, which is
what makes running both a genuine robustness check rather than a duplicated
experiment. See `scripts/phase1_actuator_report.py`.

**Degenerate case:** at `α = 0`, Mechanism A would allow negative ω producing
drag torque but zero thrust, which is unphysical. **`α = 0` always means
`ω ≥ 0`** (Mechanism B semantics) regardless of the configured mechanism.

`α_Q` (reverse torque ratio) is a separate parameter: a reversed prop is a poor
thruster but still a reasonable brake, so yaw authority and thrust authority
degrade at different rates. Default `α_Q = α` pending prop data; worth a small
sensitivity sweep.

### 3.3 Config

```python
@dataclass(frozen=True)
class ActuatorParams:
    alpha:      float | jax.Array   # (,) or (4,) reverse-thrust fraction
    alpha_Q:    float               # reverse torque ratio
    mechanism:  Literal["blade", "rate"]
    omega_max:  float               # set from target thrust-to-weight
    ct_fwd:     float = 1.51e-6
    cq_fwd:     float = 2.37e-8
    tau_motor:  float = 0.03
    Ip:         float = 0.0         # rotor polar inertia — now actually used
```

`alpha` is typed to accept a `(4,)` array so per-rotor asymmetry is expressible
for free, even though the paper sweeps a uniform scalar.

### 3.4 Gyroscopic terms

The current numpy env builds `G2` but never applies it (`Ip = 0`), and its form
multiplies *thrusts* by `±Ip`, which is dimensionally inconsistent — it looks
like a placeholder. In ω-space both real terms are natural and should be
included, because **both are sign-sensitive and therefore specifically relevant
to bidirectionality**:

- Rotor inertia reaction: `τ_z = −Ip · Σ σ_i ω̇_i`
- Gyroscopic precession: `τ = −ω_b × (Ip · Σ σ_i ω_i) ẑ_b`

When a rotor reverses, `σ_i ω_i` changes sign, swinging the net rotor angular
momentum and coupling into attitude. Keep `Ip` configurable; run `Ip = 0` and
`Ip > 0` as an ablation.

---

## 4. Environment specification

### 4.1 State (17)

| Slice | Symbol | Description |
|---|---|---|
| `0:3` | `p` | position, inertial frame |
| `3:6` | `v` | velocity, inertial frame |
| `6:10` | `q` | attitude quaternion (JPL, vector-first, global→local) |
| `10:13` | `ω_b` | body angular velocity |
| `13:17` | `ω_r` | **signed rotor rates (new)** |

`EnvState` additionally carries: per-env step counter, task state (target
position/velocity/phase), and `prev_action`.

**Per-env clock.** The numpy env holds a single global `self.time`. Under
autoreset this is wrong for every time-varying task. Episode time must be
per-environment state.

### 4.2 Action (4)

Normalised rotor rate command `a ∈ [−1, 1]⁴`, mapped through `ActuatorParams` to
`ω_cmd`. The morphology constraint lives entirely in this mapping — there is one
env, never three code paths.

### 4.3 Observation

| Block | Dim | Note |
|---|---|---|
| position error to target | 3 | relative, not absolute — shared across tasks |
| velocity (or velocity error) | 3 | |
| rotation matrix `R` | 9 | **not** the raw quaternion |
| body rates `ω_b` | 3 | |
| normalised rotor rates `ω_r / ω_max` | 4 | now part of state, so must be observed |
| previous action | 4 | supports the action-rate penalty |
| task-specific | 3–6 | target velocity; relative intercept geometry |

**≈ 26 + task.** Feeding `R` rather than `q` avoids the double-cover
discontinuity (`q` and `−q` are the same rotation), which otherwise wastes policy
capacity. Observation normalisation statistics are frozen per morphology and
shared across α to avoid introducing a confound.

### 4.4 Termination vs truncation

These must be **separate flags**. GAE bootstraps on time-limit truncation but
not on true termination; conflating them silently biases value estimates.

**Terminate** on any of (D34):
- `‖p − p_target‖ > 20 m` — an arena sized as a divergence guard, not a
  task bound
- `‖ω_b‖ > rate_max`
- non-finite state (guard)

There is **no attitude clause and no ground plane**. Altitude lost is
measured and a ground at any height is a post-hoc threshold on it.

**Truncate** at the horizon, with bootstrapping.

**Why there is no tilt clause** (there was one, `θ_max = 120°`). Measured on
policies trained with it: hover and track never approach it (p90 of per-episode max tilt is
53–66°, occupancy above 90° is ~0), so it cannot be what suppresses reverse
use there. On intercept it is the *dominant* termination — 12/13, 10/11 and
25/25 of the best seeds' crashes at α = 0, 0.5, 1 are tilt terminations, and
~0.5% of alive steps sit in the 105–120° band. A quad at 120° with reverse
authority can still push *up* (`cos 120° = −0.5`); one without it cannot.
The clause therefore ended episodes in exactly the regime where α should
matter. Rationale for no ground and for the arena size in D34.

### 4.5 Integration

**RK4**, replacing forward Euler. Forward Euler is energy-growing on oscillatory
modes, and RL policies reliably discover and exploit integrator artifacts. On GPU
the 4× dynamics evaluations are effectively free. Quaternion renormalised once
per step.

This requires `dynamics()` to become a pure `f(x, u, params)` rather than reading
`self.x` — which the JAX port forces anyway.

---

## 5. Reward

Controller-free. The reference numpy env's reward routes through `des()` and scores attitude
against the *geometric controller's* desired attitude `qd` — which is (a) a
function of the controller gains `kp`/`kv`, and (b) generated by an allocator
(`G1inv`) that emits unbounded negative thrust, i.e. an **inherently fully
bidirectional expert**. Scoring a low-α quad against a bidirectional expert's
intent would pre-load the headline result.

```
r =  w_p  · [0.75·exp(−‖e_p‖²/σ_p²) + 0.25·exp(−‖e_p‖²/σ_pc²)]   # position, two scales
   + w_v  · exp(−‖e_v‖²/σ_v²)                                     # velocity
   + w_up · ½(1 + ẑ_b·ẑ)                                          # uprightness
   − w_ω  ‖ω_b‖²
   − w_a  ‖a‖²                      # smoothness
   − w_Δa ‖a − a_prev‖²             # actuation rate
   − w_P  Σ|ω_i|³ / (4 ω_max³)      # power proxy
   − w_crash · 1[terminated]
```

The tracking terms are **bounded positive kernels**, not quadratic penalties.
An earlier draft here used `w_alive − quadratic penalties`; the first full
training run demonstrated its failure mode — expected per-step reward was
negative over most of the init distribution, making early termination the
return-maximising policy, and PPO found it (the trained policy crashed sooner
than the untrained one). See `DECISIONS.md` D24. The fine position kernel is
locally quadratic at the target, so the LQR-like interpretation survives where
it matters; the coarse kernel keeps the gradient alive across the init ball.

Two notes:

- **The action penalty is not optional.** Without a cost on actuation there is
  no price for control authority, and the α comparison is meaningless.
- **The power term `Σ|ω|³` is a better fairness control than an abstract action
  penalty.** It is the physically meaningful cost, and under Mechanism A it
  automatically makes reverse thrust expensive (more |ω| needed for the same
  |T| when α < 1). It also yields an energy-efficiency metric for the paper at
  no extra cost. Weight it separately from `w_a` so both can be ablated.

Intercept uses a different terminal structure: closing-velocity shaping plus a
capture bonus (see §7).

---

## 6. Repository layout

```
src/bdquad/
  dynamics/
    quaternion.py     # JPL ops, pure JAX, jittable R2q
    rigidbody.py      # 13-state EOM as pure f(x, wrench, params)
    actuators.py      # ω-space motor model + α mechanisms  ← core
    aero.py           # anisotropic drag + quadratic vertical term
    integrate.py      # RK4
    params.py         # frozen dataclasses
  control/
    geometric.py      # ported geometric controller
    allocation.py     # constrained allocator (α-aware)
    baseline.py       # controller + allocator as the classical baseline
  envs/
    core.py           # gymnax-style Environment, autoreset, trunc/term, impulses
    types.py  obs.py  rewards.py
    tasks/  hover.py  track.py  intercept.py  waypoints.py
  algos/
    ppo.py  sac.py  td3.py
    common.py         # replay buffer, MLP, polyak
  experiments/
    registry.py       # tasks, variants, budgets
    specs.py          # E1 … E5 as data
    sweep.py          # vmap over (α × seed), resume, manifests
    robustness.py     # E9 perturbations
  analysis/
    stats.py          # IQM + stratified bootstrap CI, sweep summaries
    plots.py          # headline α curves
    figures.py        # diagnostic figure family, paired contrasts
scripts/              # phase gates, sweep runner, readouts, figures, renders
tests/
docs/
```

---

## 7. Tasks

| Task | Reference | Termination |
|---|---|---|
| **Hover** | fixed setpoint, randomised initial state | bounds (§4.4) |
| **Track** | moving target — a per-episode randomised sum of two sinusoids per axis, with analytic velocity and acceleration (D28) | bounds (§4.4) |
| **Intercept** | moving target; success when `‖p − p_tgt‖ < r_capture` | capture (success) or bounds (failure) |
| **Waypoints** | still target; on capture (intercept's proximity test) it teleports to the captured point plus an isotropic vector of 2–6 m; the episode runs the full horizon and the score is the count (D36) | bounds |

**Demand variants (E2–E4).** Each keeps the base task's reward, horizon
and observation and turns one knob with a physical unit:

| Variant | Base | Knob | Capability it demands |
|---|---|---|---|
| **track-demand** | track | per-episode reference rescaled so peak acceleration is *exactly* `a_req` on every axis, z oriented so its extreme is downward, frequencies 3–6 rad/s (D35). That band turned out to test bandwidth rather than authority at every α (`RESULTS.md`, E2); waypoints is the task that sweeps the demand's timescale | negative collective (downward > 1 g) |
| **upset-recovery** | hover | `upset120` / `upset180`: initial tilt uniform to 120° / 180° with body-rate scatter 3 / 5 rad/s and velocity scatter 2 / 3 m/s (D37); the plain hover cell (57°, 1 rad/s, 0.5 m/s) is the reference | negative differential (torque at zero collective) |
| **impulse** | any | `impulse{dv}`: one isotropic velocity impulse of `dv` ∈ {2, 4, 6} m/s plus a body-rate impulse of `2·dv` rad/s along an independent direction, at a time uniform in [1, 8] s, in training and evaluation (D37); recovery metrics stratified by the impulse's vertical direction | both, unplanned |

The target motion is kept isotropic on purpose: horizontal demand is met by
tilting at any α and acts as a built-in control, so the α effect should
concentrate in the downward-acceleration phases. The analysis stratifies
error by the reference's instantaneous acceleration direction (and, for
intercept, by target elevation) rather than restricting the geometry.

**Intercept without contact simulation.** As discussed: capture is a purely
geometric proximity test. At the capture instant we record relative velocity and
the implied impulse (`m · v_rel`) as *reported metrics* — no contact solver, no
collision response, episode ends. This gives the "force at collision" quantity
without any of the contact-simulation cost.

---

## 8. Phase plan

| Phase | Deliverable | Exit gate |
|---|---|---|
| **0** | `quaternion.py`, `rigidbody.py`, `aero.py`, RK4, `params.py` | JAX trajectory matches the numpy env to ~1e-10 over 10k steps with the geometric controller in the loop |
| **1** | `actuators.py`, α configs, both mechanisms | Step-response + reversal-time plots; verified peak reverse thrust `= α·T_max` under both mechanisms |
| **2** | `envs/core.py` + hover, autoreset, per-env clock, trunc≠term | 4096 envs under a random policy: no NaN, bounded reward, correct reset semantics |
| **3** | PPO vertical slice — hover, single α | ✅ Passed: 30M steps, eval return 94% of max, 0/256 crashes, 3.1 cm settled RMSE; seeds vmapped |
| **4** | `control/` — geometric controller + constrained allocator | ✅ Passed: 0.0% crashes at every α, ~0 settled error, one gain set across α |
| **5** | track + intercept; SAC, TD3 | ✅ Passed: track 0 crashes, 0.15 m settled RMSE at 30M; intercept 99.6% capture at 75M; SAC/TD3 hold a stable hover after 2M steps |
| **6** | `sweep.py` + `analysis/` | ✅ Passed on a reduced grid: pipeline end-to-end; α=0 learns every task. Full grids run on the GPU machine. |

Phase 0's gate is a **dynamics port check against the reference numpy env**
(vendored under `tests/reference/`). A quaternion sign error that survives
to Phase 5 is very hard to diagnose from learning curves. The gate numbers
above are single runs at α = 1 from `scripts/phase*.py`, which also write
`docs/figures/phase*.png`; the per-task numbers that matter are the grids'
(`RESULTS.md`).

### Constrained allocation (Phase 4)

`G1inv` produces unbounded signed thrusts, so the ported controller is only
valid at α = 1. The classical baseline row at α < 1 flies an allocator that
respects `[−α·T_max, +T_max]` per rotor: a prioritised cascade (attitude
torque before total thrust — the standard quadrotor priority) validated
against a small batched QP as the reference implementation (D26).

---

## 9. Experiment design

Every experiment sweeps the same six α levels with ten seeds per cell and
changes exactly one other thing. They are numbered by kind (D39).

**E1–E5 change the task** — does reverse thrust help *here*?

| ID | What it changes | Cells | Runs per budget |
|---|---|---|---|
| **E1** | **Standard tasks** — hover, track, intercept | 3 | 180 |
| **E2** | **Demand** — track with the reference rescaled to an exact peak downward acceleration, `a_req ∈ {0.5, 1.5, 2, 3} g`; prediction `α* = (a_req/g − 1)/TWR` = {0, 0.125, 0.25, 0.5} | 4 | 240 |
| **E3** | **Upset recovery** — hover from widened initial states, severity ∈ {57° (reference), 120°, 180°}; scored on the recovery window (recovered fraction, time to recover, altitude lost, crash) | 3 | 180 |
| **E4** | **Impulse rejection** — hover with one isotropic velocity + body-rate impulse per episode, `dv` ∈ {2, 4, 6} m/s plus the reference; settle time, excursion and crash after the impulse stratified by its vertical direction (an upward impulse is the one a unidirectional vehicle can only oppose by free fall or inversion) | 4 | 240 |
| **E5** | **Waypoints** — score = waypoints per 10 s episode, segment time stratified by segment elevation. Prediction: the α effect sits in the downward segments (1 g free fall at α = 0 against (1 + TWR·α) g, or ~0.4 s to invert then 4 g), shrinks with segment length, and is null if the α = 0 policy learns to invert | 1 | 60 |

**E6–E8 keep E1's tasks and change how the comparison is made** — is the
answer an artifact of the setup?

| ID | What it changes | Cells | Runs per budget |
|---|---|---|---|
| **E6** | **Learning algorithm** — SAC and TD3 on hover, track and intercept; the PPO rows are E1's | 6 | 360 |
| **E7** | **Matched authority** — `T_max` scaled so the total span `T_max(1+α)` is constant, on hover, track and intercept | 3 | 180 |
| **E8** | **Actuator mechanism** — blade vs rate at matched static envelope, on hover | 2 | 120 |

**E9 trains nothing.** **Robustness** — the saved 100 M policies of E1 and
E3 are re-evaluated under 2 m/s wind, +20% mass and a single-rotor
failure.

Every experiment that trains is run at two uniform budgets as a paired
factor (D38, D39): 30 M and 100 M env steps per training run. A run is an
experiment at a budget, in `results/<experiment>_<N>m/`. That is 1 560
training runs per budget and 3 120 in all, which is the entire reason for
the JAX decision: E1's 180 runs take 38 minutes at 30 M. What each
experiment measured is in `RESULTS.md`; the reading is in `CONCLUSIONS.md`.

**E2 is the direct test of C1′:** the same task at four demand levels,
with the knee predicted to move where the physics says it should. **E5 is
the reactive form of the same test**: each teleport is a step change in
the demanded acceleration at a time and in a direction the policy cannot
anticipate, with the timescale set by the segment length — in a standard
benchmark form (waypoint navigation) rather than a constructed reference,
and with speed as the explicit objective, which no E1 task has. E3 is the
practical story (recovery from a flip) and E4 the generalisation (the
effect as a function of disturbance severity). E1 stays as the below-1 g
reference on every plot.

**E7 is what tests C3** and is the ablation a reviewer is most likely to
demand: without it, "bidirectional wins" reduces to "more total force
wins." **E8 is what tests C5**; at α = 0 and α = 1 its two mechanisms
coincide by construction, so those levels are an agreement check.

**E9's rotor-failure case** asks whether reverse authority on the
remaining rotors aids recovery. It can only speak to α with policies
trained with failures: nominal-trained ones crash with a rotor out at
every α (`RESULTS.md`, E9).

### Metrics

Beyond return: steady-state position RMSE · settling / recovery time · control
effort `∫Σ|ω|³ dt` (energy proxy) · action smoothness `∫‖Δa‖²` · task success
rate · capture impulse (intercept) · **training** metrics for C4 (seed variance,
time-to-threshold, IQM).

Plus, because a flat α curve cannot be read without them (D33): reverse
usage, envelope-floor and -ceiling saturation, the deepest reversal, and a
rotor-rate histogram, all per policy. For E2–E4, these are also reported
*conditioned* on the reference's acceleration direction / tilt band, since
the binding window is ~1 s of a 10 s episode and per-episode means dilute
it tenfold.

Report **IQM with stratified bootstrap CIs** over ≥10 seeds, not mean ± std
over 3, and **paired contrasts against α = 0** (seed *j* is the same PRNGKey
at every α, so the paired difference cancels the seed variance that
dominates the marginal CIs). Evaluation uses fixed held-out seeds, 4096 envs
per policy, deterministic policy, and no mid-episode reset.

---

## 10. Port notes — carried over from `QuadGymQuat`

Issues in the existing numpy env that the port must resolve:

| Issue | Resolution |
|---|---|
| Reward references controller `qd`, depends on `kp`/`kv` | Controller-free reward (§5) |
| No action penalty; unbounded actions | ω-space actuator + action/power penalties |
| Global `self.time` | Per-env step counter in `EnvState` |
| No trunc/term distinction | Separate flags, bootstrap on truncation |
| Forward Euler | RK4 |
| `G2` built but unused, dimensionally odd | Proper gyroscopic terms (§3.4) |
| `dynamics()` reads `self.x` | Pure `f(x, u, params)` |
| `des()` `b2d` normalise — unguarded singularity when thrust ‖ yaw axis | `jnp.where` on a safe norm; NaN otherwise propagates through the whole batch |
| `R2q` — `argmax` + `if np.any(mask)` branches | Compute all 4 candidates, select via `where`; **clamp denominator before dividing** (double-`where`) or gradients return NaN |
| In-place masked writes (`selective_reset`, `zbd[...]`, `qd[flip]`) | `jnp.where` |
| `if count > 0`, global `np.random` | Explicit PRNG keys, unconditional batched reset |
| Obs = raw absolute 13-state | Relative obs + rotation matrix + rotor state (§4.3) |
| `(n, 13, 1)` trailing singleton | Drop to `(n, 17)`, use `einsum` |

**Quaternion conventions to preserve exactly** (verified against
`quaternions.py`):

- JPL, vector-first: `q = [qx, qy, qz, qw]`, scalar at index **3**.
- `qmult` uses **`−cross`** (Shuster), giving order-preserving
  `R(p⊗q) = R(p)R(q)`. Hamilton's `+cross` would silently reverse composition
  order — the highest-risk port bug.
- `q2R(q)` is **global→local**: `= (2q₄²−1)I − 2q₄[q×] + 2qqᵀ`.
- `W(q) = [q₄I + [q_v×] ; −q_vᵀ]` — note `+skew` here vs `−cross` in `qmult`.
  Both correct for JPL; annotate to prevent a "fix" later.

Optional follow-up: the geometric controller builds `Rd` from columns, converts
to a quaternion, and takes the error there. The rotation-matrix error
`e_R = ½ vee(Rdᵀ R − Rᵀ Rd)` avoids `R2q` in the hot path entirely. Port
faithfully first (to pass the Phase 0 gate), then consider refactoring.

---

## 11. Open items

- Target hardware and measured `ct_rev` / `cq_rev` / `τ_m`, if available —
  otherwise these are swept rather than calibrated.
- Thrust-to-weight ratio setting `ω_max` (default assumes TWR ≈ 4 →
  `ω_max ≈ 2549 rad/s`). Every run is at this one ratio.
- **The regime C1′ identifies has not been reached.** A downward demand
  shorter than the ~0.4 s inversion time, on the task's critical path, is
  where reverse authority should decide an outcome. E5's capture radius
  (0.2 m makes aim-and-brake the critical path; 0.5 m, or scoring segment
  progress, would put the transit on it) is the most direct route.
- **Bidirectional-aware classical controller.** The geometric attitude
  law always aligns body-z with the desired thrust and so never uses
  reverse collective on purpose; the classical row is a unidirectional
  controller with extra torque authority at every α. A thrust-sign choice
  that minimises the required rotation, subject to the α envelope, is
  needed before the classical row can show a knee.
- **Track at long budgets.** The learning-rate anneal is relative to the
  budget and degrades the track policies past ~30 M at every α (D38). A
  fixed-step anneal or a KL-adaptive rate is a protocol decision to take
  before a converged 100 M track row is claimed.
- **Rotor failure.** A variant trained with failures is the only way E9's
  rotor-out case can speak to α.
- **Off-policy intercept at convergence.** SAC and TD3 learn intercept
  sooner with reverse authority and never learn it fully (57–86% capture
  at 100 M), so whether a converged off-policy policy differs by α is
  untested. It needs a configuration under which they converge.
- **The α = 0 action encoding.** Negative actions command nothing at
  α = 0 (D7), and the off-policy actors chatter in that dead half-range.
  An encoding without it would say whether it handicaps them.
- **Uprightness reward term** (`w_up = 0.25` of a 1.5 max step reward): a
  soft version of the bias a tilt clause would impose. Policies fly at
  80–90° through it on intercept and invert on waypoints, so it is not
  binding; it has not been ablated.

**Resolved** (were open items here):

- Matched authority's normalisation: the power proxy and the rotor
  observation divide by **the default ceiling**, not the configuration's
  (D40), so E7's return and power rows are comparable across α.

- Termination model: **no attitude clause, no ground, 20 m arena as a
  divergence guard** (D34, §4.4).
- Control rate: **policy at the full 100 Hz, no decimation.** With
  `τ_m = 30 ms` a reversal spans ~9 policy steps at 100 Hz but only ~4–5 at
  50 Hz; decimation would compress exactly the transient the study measures.
- Episode horizon: **1000 steps = 10 s** at 100 Hz, all tasks.
- Curriculum on initial-state scale: **none.** Randomised initial states
  from the start train every task at every α (D21, D32).
