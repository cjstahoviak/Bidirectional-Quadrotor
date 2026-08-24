"""Phase 1 verification: characterise the actuator model across the alpha axis.

Produces ``docs/figures/phase1_actuators.png`` and a markdown summary table.
The point is to show, before any RL exists, that:

* both mechanisms deliver the same *static* reverse envelope (alpha * T_max);
* they differ in *transient*, which is why running both is a real robustness
  check rather than a duplicate;
* a reversal costs far more rate travel than a trim change, which is the
  premise the whole study rests on.

Run: ``python scripts/phase1_actuator_report.py``
"""

from __future__ import annotations

import pathlib

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from bdquad.dynamics import actuators as A  # noqa: E402
from bdquad.dynamics.params import (  # noqa: E402
    ALPHA_SWEEP,
    BodyParams,
    alpha_config,
    hover_omega,
)

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
MECHANISMS = ("blade", "rate")
DT = 1e-4
T_END = 0.30

# A reverse thrust level reachable at every non-zero alpha in the sweep, so the
# transient comparison is apples-to-apples across configurations.
COMMON_REVERSE_FRACTION = min(a for a in ALPHA_SWEEP if a > 0)


def simulate_reversal(act, w0: float, action: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotor rate and thrust responses to a step action, from rate ``w0``."""
    n = int(T_END / DT)
    cmd = A.omega_cmd_from_action(jnp.full((4,), action), act)

    def step(w, _):
        w = w + A.omega_dot(w, cmd, act) * DT
        return w, w

    _, ws = jax.lax.scan(step, jnp.full((4,), w0), None, length=n)
    thrust = A.thrust_from_omega(ws, act)
    return np.asarray(ws[:, 0]), np.asarray(thrust[:, 0])


def time_to_reverse_thrust(act, w0: float, target_thrust: float) -> float | None:
    """Seconds from ``w0`` to first reaching ``target_thrust`` (negative)."""
    _, thrust = simulate_reversal(act, w0, action=-1.0)
    hit = np.nonzero(thrust <= target_thrust)[0]
    return float(hit[0] * DT) if hit.size else None


def main() -> None:
    body = BodyParams()
    ref_act = alpha_config(1.0)
    w_hover = float(hover_omega(body, ref_act))
    t_max = ref_act.thrust_max
    target = -COMMON_REVERSE_FRACTION * t_max

    rows = []
    for mech in MECHANISMS:
        for alpha in ALPHA_SWEEP:
            act = alpha_config(alpha, mech)
            lo, _ = A.omega_limits(act)
            peak_rev = float(A.thrust_from_omega(lo, act)[0])
            t_hit = time_to_reverse_thrust(act, w_hover, target)
            _, thrust = simulate_reversal(act, w_hover, action=-1.0)
            zero_cross = np.nonzero(thrust <= 0.0)[0]
            rows.append(
                dict(
                    mechanism=mech,
                    alpha=alpha,
                    omega_min=float(lo[0]),
                    travel=abs(float(lo[0]) - w_hover),
                    peak_reverse=peak_rev,
                    t_zero=float(zero_cross[0] * DT) if zero_cross.size else None,
                    t_target=t_hit,
                )
            )

    hdr = (
        f"| mech | alpha | w_min [rad/s] | rate travel | peak rev T [N] "
        f"| t to 0 N [ms] | t to {target:.2f} N [ms] |"
    )
    lines = [hdr, "|" + "---|" * 7]
    for r in rows:
        fmt = lambda v: "--" if v is None else f"{1e3 * v:.1f}"
        lines.append(
            f"| {r['mechanism']} | {r['alpha']:.2f} | {r['omega_min']:.0f} "
            f"| {r['travel']:.0f} | {r['peak_reverse']:.3f} "
            f"| {fmt(r['t_zero'])} | {fmt(r['t_target'])} |"
        )
    table = "\n".join(lines)
    print(table)

    # Premise check: a reversal is far costlier in rate travel than a trim change.
    trim_travel = 0.05 * w_hover
    full_travel = abs(-w_hover - w_hover)
    print(
        f"\nrate travel, hover->reverse-hover : {full_travel:.0f} rad/s\n"
        f"rate travel, 5% trim change       : {trim_travel:.0f} rad/s\n"
        f"ratio                             : {full_travel / trim_travel:.0f}x"
    )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[matplotlib not installed; skipping figures]")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # (1) Static envelope: both mechanisms must coincide.
    ax = axes[0]
    for mech, style in zip(MECHANISMS, ("-o", "--s")):
        peaks = [
            float(
                A.thrust_from_omega(
                    A.omega_limits(alpha_config(a, mech))[0], alpha_config(a, mech)
                )[0]
            )
            for a in ALPHA_SWEEP
        ]
        ax.plot(ALPHA_SWEEP, peaks, style, label=f"{mech}", alpha=0.8)
    ax.plot(ALPHA_SWEEP, [-a * t_max for a in ALPHA_SWEEP], ":", c="k",
            label=r"$-\alpha T_{max}$")
    ax.set(xlabel=r"$\alpha$", ylabel="peak reverse thrust [N]",
           title="Static envelope (matched)")
    ax.legend(); ax.grid(alpha=0.3)

    # (2) Reversal transient at a representative alpha.
    ax = axes[1]
    alpha_demo = 0.3
    for mech, ls in zip(MECHANISMS, ("-", "--")):
        act = alpha_config(alpha_demo, mech)
        _, thrust = simulate_reversal(act, w_hover, action=-1.0)
        ax.plot(np.arange(len(thrust)) * DT * 1e3, thrust, ls, label=f"{mech}")
    ax.axhline(0, c="k", lw=0.8)
    ax.axhline(target, c="r", ls=":", lw=1, label=f"{target:.2f} N")
    ax.set(xlabel="time [ms]", ylabel="rotor thrust [N]",
           title=rf"Reversal from hover ($\alpha$={alpha_demo})")
    ax.legend(); ax.grid(alpha=0.3)

    # (3) Time to a common reverse thrust: where the mechanisms diverge.
    ax = axes[2]
    for mech, style in zip(MECHANISMS, ("-o", "--s")):
        xs = [r["alpha"] for r in rows if r["mechanism"] == mech and r["t_target"]]
        ys = [1e3 * r["t_target"] for r in rows if r["mechanism"] == mech
              and r["t_target"]]
        ax.plot(xs, ys, style, label=mech, alpha=0.8)
    ax.set(xlabel=r"$\alpha$", ylabel="time [ms]",
           title=f"Hover to {target:.2f} N reverse")
    ax.legend(); ax.grid(alpha=0.3)

    fig.tight_layout()
    path = OUT / "phase1_actuators.png"
    fig.savefig(path, dpi=140)
    print(f"\nwrote {path.relative_to(OUT.parents[1])}")


if __name__ == "__main__":
    main()
