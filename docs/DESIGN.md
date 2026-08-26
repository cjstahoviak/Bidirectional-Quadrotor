# Bidirectional Quadrotor RL — Design Plan

Status: **draft for review** · Target: ICRA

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

**Stack:** `jax`, `flax`, `optax`, `distrax`, `chex`, `tyro` (typed configs),
`rliable` (analysis), `pytest`. Logs to local parquet as source of truth.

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

**Terminate** on any of:
- `‖p − p_target‖ > pos_bound`
- tilt beyond `θ_max` (body-z vs world-z)
- `‖ω_b‖ > rate_max`
- non-finite state (guard)

**Truncate** at the horizon, with bootstrapping.

Early termination bounds the value target, which matters here because the
current reward is unbounded below — a diverging episode returns ~`−1e6` and
destabilises the critic.

### 4.5 Integration

**RK4**, replacing forward Euler. Forward Euler is energy-growing on oscillatory
modes, and RL policies reliably discover and exploit integrator artifacts. On GPU
the 4× dynamics evaluations are effectively free. Quaternion renormalised once
per step.

This requires `dynamics()` to become a pure `f(x, u, params)` rather than reading
`self.x` — which the JAX port forces anyway.

---

## 5. Reward

Controller-free. The current reward routes through `des()` and scores attitude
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
    geometric.py      # ported baseline controller
    allocation.py     # constrained allocator (α-aware)
  envs/
    core.py           # gymnax-style Environment, autoreset, trunc/term
    obs.py  rewards.py  curriculum.py
    tasks/  hover.py  track.py  intercept.py
  algos/
    ppo.py  sac.py  td3.py
  experiments/
    configs/  sweep.py        # vmap over seeds
  analysis/
    stats.py  plots.py        # rliable IQM + stratified bootstrap CI
tests/
docs/
```

---

## 7. Tasks

| Task | Reference | Termination |
|---|---|---|
| **Hover** | fixed setpoint, randomised initial state | bounds (§4.4) |
| **Track** | moving/changing target — smooth random trajectory (filtered noise or sum-of-sinusoids), plus step changes | bounds, tracking error blow-up |
| **Intercept** | moving target; success when `‖p − p_tgt‖ < r_capture` | capture (success) or bounds (failure) |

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
| **3** | PPO vertical slice — hover, single α | ✅ Passed: 30M steps, eval return 94% of max, 0/256 crashes, 4.5 cm settled error; seeds vmapped |
| **4** | `control/` — geometric controller + constrained allocator | ✅ Passed: ≤2% crashes at α=0, ≤0.6% at α≥0.5, ~0 settled error, one gain set across α |
| **5** | track + intercept; SAC, TD3 | ✅ Passed: track 0 crashes/11.6 cm; intercept 96.9% capture at 75M; SAC/TD3 hover in 2M steps |
| **6** | `sweep.py` + `analysis/` | ✅ Passed on a reduced grid: pipeline end-to-end; α=0 learns every task (hover at α=0 slightly *ahead* of α=1 at equal reduced budget). Full grids run on the GPU machine. |

Phase 0's gate is a **dynamics port check against your own numpy** — distinct
from the SB3 algorithm oracle you (rightly) declined. A quaternion sign error
that survives to Phase 5 is very hard to diagnose from learning curves. Throw
the harness away after Phase 1.

Phases 0–1 are unblocked and independent; Phase 1 (`actuators.py`) touches no
quaternion code at all.

### Constrained allocation (Phase 4)

`G1inv` produces unbounded signed thrusts, so the ported controller is only
valid at α = 1. For a fair classical baseline row at α < 1 we need an allocator
that respects `[−α·T_max, +T_max]` per rotor. Plan: prioritised clipping
(attitude torque before total thrust — the standard quadrotor priority) with a
small batched QP as the reference implementation to validate it against.

---

## 9. Experiment design

| ID | Design | Runs |
|---|---|---|
| **E1a** | α ∈ {0, .15, .3, .5, .75, 1} × 3 tasks × PPO × 10 seeds | 180 |
| **E1b** | α ∈ {0, .5, 1} × 3 tasks × {PPO, SAC, TD3} × 10 seeds | 270 (90 shared with E1a) |
| **E2** | **Matched authority** — `T_max` scaled so `T_max(1+α)` is constant; 3 α × 3 tasks × PPO × 10 seeds | 90 |
| **E3** | **Mechanism sensitivity** — A vs B at matched envelope; 3 α × 1 task × PPO × 10 seeds × 2 | 60 |
| **E4** | **Robustness** — eval-only on E1a policies: wind, mass error, single-rotor failure | 0 (no training) |

≈ 500 training runs, which is the entire reason for the JAX decision.

**E2 is what defends C3** and is the ablation a reviewer is most likely to demand:
without it, "bidirectional wins" reduces to "more total force wins."

**E4's rotor-failure case is potentially a headline result** — reverse authority
on the remaining rotors should aid recovery, and this is a concrete, practical
argument for the design.

### Metrics

Beyond return: steady-state position RMSE · settling / recovery time · control
effort `∫Σ|ω|³ dt` (energy proxy) · action smoothness `∫‖Δa‖²` · task success
rate · capture impulse (intercept) · **training** metrics for C4 (seed variance,
time-to-threshold, IQM).

Report **IQM with stratified bootstrap CIs** over ≥10 seeds (`rliable`), not
mean ± std over 3. Evaluation uses fixed held-out seeds, deterministic policy,
and no mid-episode reset.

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
  `ω_max ≈ 2549 rad/s`).

**Resolved** (were open items here):

- Control rate: **policy at the full 100 Hz, no decimation.** With
  `τ_m = 30 ms` a reversal spans ~9 policy steps at 100 Hz but only ~4–5 at
  50 Hz; decimation would compress exactly the transient the study measures.
- Episode horizon: **1000 steps = 10 s** at 100 Hz, all tasks.
- Whether curriculum on initial-state scale is needed, or randomised init from
  the start is sufficient.
