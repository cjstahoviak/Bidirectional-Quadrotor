"""The sweep driver: (task x algo x mechanism x alpha x seed) -> results.

The design payoff this module cashes in: because ``alpha`` (and ``omega_max``)
are traced pytree leaves (D18), all (alpha, seed) pairs of a cell compile into
ONE program and train simultaneously under ``vmap``. Grouping rules:

* A **cell** (task, algo, mechanism, matched_authority) fixes everything
  static: network shapes, budgets, the compiled program.
* Within a normal cell, (alpha, seed) pairs are flattened and vmapped in
  chunks of ``chunk_size`` (off-policy cells replicate their replay buffer
  per pair -- size chunks accordingly).
* A ``matched_authority`` cell (E7) also varies the actor's hover-bias with
  alpha, which is baked static into the network init, so those cells compile
  once per alpha and vmap over seeds only. Six alpha levels, six compiles --
  cheap, and it keeps the bias exactly at hover per configuration.

Fairness protocol (DESIGN.md section 9): training seed j maps to the same
PRNGKey at every alpha and cell, so cell j of every configuration shares an
initial-condition stream; evaluation uses held-out fixed keys, deterministic
policies, and the shared ``evaluate`` path.

Results land in ``<out_dir>/<run_name>/``: one ``.npz`` per cell (training
curves for ep_return/ep_len/success_frac plus every eval scalar, indexed
[alpha, seed]) and a ``manifest.json`` recording the spec, the budgets, and
per cell the git revision it was trained at and whether the tree was dirty. Nothing here depends on the analysis package; the npz files are the
interface.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
import time
from typing import Sequence

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from ..algos.ppo import evaluate
from ..dynamics.actuators import hover_action
from ..dynamics.params import hover_omega
from .registry import default_timesteps, make_algo, make_env, make_env_params

__all__ = ["Cell", "SweepSpec", "run_sweep", "cell_key", "parse_cell_key",
           "cell_timesteps", "load_policies"]


@dataclasses.dataclass(frozen=True)
class Cell:
    task: str
    algo: str
    mechanism: str = "blade"
    matched_authority: bool = False
    variant: str = ""  # registry task variant, e.g. "demand2g" (E2)


@dataclasses.dataclass(frozen=True)
class SweepSpec:
    name: str
    cells: tuple[Cell, ...]
    alphas: tuple[float, ...]
    n_seeds: int
    scale: float = 1.0  # multiplies the registry's default budgets
    timesteps: int | None = None  # uniform budget for every cell; overrides scale
    seed0: int = 0
    eval_envs: int = 4096  # crash rates need the resolution (1/256 is too coarse)
    chunk_size: int = 16  # (alpha, seed) pairs per compiled vmap call
    save_policies: bool = True  # needed for E9 (eval-only robustness) and renders
    hist_bins: int = 40  # rotor-rate histogram per policy; 0 disables
    algo_overrides: dict = dataclasses.field(default_factory=dict)


def cell_key(cell: Cell) -> str:
    tag = "matched" if cell.matched_authority else "free"
    key = f"{cell.task}__{cell.algo}__{cell.mechanism}__{tag}"
    return f"{key}__{cell.variant}" if cell.variant else key


def parse_cell_key(stem: str) -> dict:
    """Inverse of :func:`cell_key` for a results file stem."""
    parts = stem.split("__")
    task, algo, mech, tag = parts[:4]
    return dict(task=task, algo=algo, mechanism=mech, authority=tag,
                variant=parts[4] if len(parts) > 4 else "")


def cell_timesteps(spec: SweepSpec, cell: Cell) -> int:
    """Training budget of one cell: the spec's uniform ``timesteps`` if set,
    else the registry default for (task, algo) times ``spec.scale``."""
    if spec.timesteps is not None:
        return max(1, int(spec.timesteps))
    return max(1, int(default_timesteps(cell.task, cell.algo) * spec.scale))


#: Repository root when running from a source checkout (an editable install).
_REPO = pathlib.Path(__file__).resolve().parents[3]
#: What a run's results depend on. Documents and figures are not code.
_CODE_PATHS = ("src", "scripts", "pyproject.toml")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=_REPO
        )
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _git_rev() -> str:
    return _git("rev-parse", "HEAD") or "unknown"


def _git_dirty() -> bool | None:
    """Whether tracked code differs from ``HEAD``. A dirty tree means
    ``git_rev`` does not identify the code that ran."""
    out = _git("status", "--porcelain", "--untracked-files=no", "--", *_CODE_PATHS)
    return None if out is None else bool(out)


def _chunks(n: int, size: int):
    for lo in range(0, n, size):
        yield lo, min(lo + size, n)


def _run_group(
    spec: SweepSpec,
    cell: Cell,
    alphas: Sequence[float],
    alpha_is_static: bool,
    timesteps: int,
):
    """Train all (alpha in alphas) x (seeds) of one compiled group.

    Returns metrics [P, T] dict, eval dict [P], with P = len(alphas) * seeds.
    """
    env = make_env(cell.task)
    base = make_env_params(
        cell.task, alphas[0], cell.mechanism, cell.matched_authority,
        cell.variant,
    )
    # Python floats, converted OUTSIDE any trace: inside jit even a concrete
    # closure array yields tracers when iterated, and the network's static
    # bias needs real numbers. Identical across alpha by D7 (except under
    # matched authority, where this group holds a single alpha anyway).
    bias = tuple(
        float(b)
        for b in np.asarray(
            hover_action(hover_omega(base.body, base.act), base.act)
        )
    )
    bundle = make_algo(
        cell.algo, env, base, bias, timesteps,
        spec.algo_overrides.get(cell.algo),
    )

    def train_one(alpha, rng):
        # traced alpha: swap the leaves; everything static stays shared
        params_a = base.replace(
            act=base.act.replace(
                alpha=jnp.asarray(alpha), alpha_Q=jnp.asarray(alpha)
            )
        )
        bundle_a = make_algo(
            cell.algo, env, params_a, bias, timesteps,
            spec.algo_overrides.get(cell.algo),
        )
        return bundle_a.train(rng)

    seeds = np.arange(spec.n_seeds) + spec.seed0
    pairs = [(a, s) for a in alphas for s in seeds]
    alpha_vec = jnp.asarray([a for a, _ in pairs])
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for _, s in pairs])

    train_vmapped = jax.jit(jax.vmap(train_one))
    outs = []
    for lo, hi in _chunks(len(pairs), spec.chunk_size):
        out = train_vmapped(alpha_vec[lo:hi], keys[lo:hi])
        jax.block_until_ready(out)
        outs.append(out)
    metrics = {
        k: np.concatenate([np.asarray(o["metrics"][k]) for o in outs])
        for k in outs[0]["metrics"]
    }
    policy_params = jax.tree.map(
        lambda *xs: jnp.concatenate(xs), *[o["policy_params"] for o in outs]
    )

    policy_host = jax.device_get(policy_params)

    # ------------------------------------------------------------- evaluate
    eval_rows: list[dict] = []
    for i, (a, s) in enumerate(pairs):
        p_i = make_env_params(
            cell.task, float(a), cell.mechanism, cell.matched_authority,
            cell.variant,
        )
        params_i = jax.tree.map(lambda x: x[i], policy_params)
        ev = evaluate(
            env, p_i, None, params_i,
            jax.random.PRNGKey(100_000 + int(s)),  # held-out, shared across alpha
            num_envs=spec.eval_envs, act_fn=bundle.act,
            hist_bins=spec.hist_bins,
        )
        eval_rows.append(ev)
    evals = {k: np.asarray([r[k] for r in eval_rows]) for k in eval_rows[0]}
    return pairs, metrics, evals, policy_host


def run_sweep(
    spec: SweepSpec, out_dir: str | pathlib.Path, resume: bool = True
) -> pathlib.Path:
    """Train and evaluate every cell of ``spec`` into ``<out_dir>/<name>/``.

    With ``resume`` (the default) a cell whose ``.npz`` (and policies, when
    saved) already exist is skipped and its manifest entry carried over, so
    a crashed sweep is rerun from the first unfinished cell rather than
    from scratch.
    """
    out = pathlib.Path(out_dir) / spec.name
    out.mkdir(parents=True, exist_ok=True)

    old: dict = {}
    if resume and (out / "manifest.json").exists():
        try:
            old = json.loads((out / "manifest.json").read_text())
        except (OSError, ValueError):
            old = {}
    previous = old.get("cells", {})
    rev, dirty = _git_rev(), _git_dirty()
    # The top-level revision is this invocation's; each cell records the
    # revision it was trained at, so a resumed run stays honest about cells
    # that came from an earlier tree.
    manifest = {
        "spec": dataclasses.asdict(spec),
        "git_rev": rev,
        "git_dirty": dirty,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cells": {},
    }
    if "renamed_from" in old:
        manifest["renamed_from"] = old["renamed_from"]

    for cell in spec.cells:
        t0 = time.perf_counter()
        timesteps = cell_timesteps(spec, cell)
        key = cell_key(cell)
        n_a, n_s = len(spec.alphas), spec.n_seeds
        done = (out / f"{key}.npz").exists() and (
            not spec.save_policies or (out / f"{key}_policies.msgpack").exists()
        )
        if resume and done:
            entry = dict(
                previous.get(key, {"timesteps": timesteps,
                                   "env_steps_total": timesteps * n_a * n_s}),
                resumed=True,
            )
            entry.setdefault("git_rev", old.get("git_rev"))
            manifest["cells"][key] = entry
            print(f"[{spec.name}] {key}: found on disk, skipped (resume)")
            continue

        if cell.matched_authority:
            # one compile per alpha; the hover bias is static per config
            all_pairs, all_m, all_e, all_p = [], [], [], []
            for a in spec.alphas:
                pairs, m, e, pol = _run_group(spec, cell, [a], True, timesteps)
                all_pairs += pairs
                all_m.append(m)
                all_e.append(e)
                all_p.append(pol)
            pairs = all_pairs
            metrics = {
                k: np.concatenate([m[k] for m in all_m]) for k in all_m[0]
            }
            evals = {
                k: np.concatenate([e[k] for e in all_e]) for k in all_e[0]
            }
            policies = jax.tree.map(
                lambda *xs: np.concatenate(xs), *all_p
            )
        else:
            pairs, metrics, evals, policies = _run_group(
                spec, cell, list(spec.alphas), False, timesteps
            )

        wall = time.perf_counter() - t0
        np.savez_compressed(
            out / f"{key}.npz",
            alphas=np.asarray(spec.alphas),
            seeds=np.arange(spec.n_seeds) + spec.seed0,
            timesteps=timesteps,
            eval_envs=spec.eval_envs,
            **{
                f"train_{k}": v.reshape(n_a, n_s, -1) for k, v in metrics.items()
            },
            **{
                f"eval_{k}": v.reshape(n_a, n_s, *v.shape[1:])
                for k, v in evals.items()
            },
        )
        if spec.save_policies:
            # msgpack via flax: restores to plain nested dicts, no template
            # needed. Leading axis of every leaf indexes the (alpha, seed)
            # pair in row-major (alpha-major) order.
            (out / f"{key}_policies.msgpack").write_bytes(
                flax.serialization.msgpack_serialize(policies)
            )
        manifest["cells"][key] = {
            "timesteps": timesteps,
            "wall_seconds": round(wall, 1),
            "env_steps_total": timesteps * n_a * n_s,
            "git_rev": rev,
            "git_dirty": dirty,
        }
        print(
            f"[{spec.name}] {key}: {n_a} alphas x {n_s} seeds x "
            f"{timesteps:,} steps in {wall:.0f}s", flush=True,
        )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def load_policies(path: str | pathlib.Path):
    """Load a cell's stacked policy pytree; leaf leading axis = (alpha, seed)
    pair, alpha-major. ``jax.tree.map(lambda x: x[i], tree)`` selects one."""
    return flax.serialization.msgpack_restore(
        pathlib.Path(path).read_bytes()
    )
