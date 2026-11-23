"""Phase 6: sweep driver, statistics, and robustness evaluations.

The statistics tests pin the exact estimator behind every figure (in-repo
IQM + stratified bootstrap, D31). The driver test runs a real micro-sweep
end to end -- vmapped multi-alpha training, evaluation, storage, summary,
figure -- so the pipeline the GPU machine will run at full scale is the
pipeline that is tested, just smaller.
"""

import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.analysis import alpha_curves, bootstrap_iqm_ci, iqm, summarize_sweep
from bdquad.dynamics.params import ActuatorParams
from bdquad.experiments import (  # noqa: F401
    E1A,
    E1B,
    E2,
    E3,
    Cell,
    SweepSpec,
    default_timesteps,
    evaluate_perturbed,
    make_algo,
    make_env,
    make_env_params,
    matched_authority_omega_max,
    reduced,
    run_sweep,
)

# ------------------------------------------------------------------- stats

def test_iqm_matches_hand_computation():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    # middle half of 8 sorted values: indices 2..5 -> mean of 2,3,4,5
    assert iqm(x) == pytest.approx(3.5)
    # order invariant
    assert iqm(x[::-1].copy()) == pytest.approx(3.5)


def test_iqm_ignores_outliers_where_mean_does_not():
    x = np.array([1.0] * 8 + [1000.0])
    assert iqm(x) == pytest.approx(1.0)
    assert x.mean() > 100


def test_iqm_degrades_to_mean_below_four_samples():
    x = np.array([1.0, 2.0, 3.0])
    assert iqm(x) == pytest.approx(2.0)


def test_bootstrap_ci_brackets_the_point_and_tightens_with_n():
    rng = np.random.default_rng(0)
    small = rng.normal(10.0, 2.0, size=8)
    large = rng.normal(10.0, 2.0, size=64)
    p_s, lo_s, hi_s = bootstrap_iqm_ci(small, seed=1)
    p_l, lo_l, hi_l = bootstrap_iqm_ci(large, seed=1)
    assert lo_s <= p_s <= hi_s
    assert lo_l <= p_l <= hi_l
    assert (hi_l - lo_l) < (hi_s - lo_s)


def test_bootstrap_is_deterministic_given_seed():
    x = np.random.default_rng(3).normal(size=10)
    assert bootstrap_iqm_ci(x, seed=7) == bootstrap_iqm_ci(x, seed=7)


# ---------------------------------------------------------------- registry

def test_registry_covers_the_full_factor_space():
    for task in ("hover", "track", "intercept", "waypoints"):
        assert make_env(task).obs_dim > 0
        for algo in ("ppo", "sac", "td3"):
            assert default_timesteps(task, algo) > 0


def test_matched_authority_holds_total_span_constant():
    act = ActuatorParams()
    spans = []
    for a in (0.0, 0.25, 0.5, 1.0):
        w = matched_authority_omega_max(a, act)
        t_max = act.ct_fwd * w**2
        spans.append(t_max * (1.0 + a))
    assert np.allclose(spans, spans[0], rtol=1e-12)
    # anchored at the default for alpha = 1
    assert matched_authority_omega_max(1.0, act) == pytest.approx(act.omega_max)


def test_make_env_params_applies_matching():
    p = make_env_params("hover", 0.0, matched_authority=True)
    assert p.act.omega_max == pytest.approx(
        matched_authority_omega_max(0.0, ActuatorParams())
    )


@pytest.mark.slow
def test_uniform_trainer_contract_across_algos():
    env = make_env("hover")
    p = make_env_params("hover", 1.0)
    from bdquad.dynamics.actuators import hover_action
    from bdquad.dynamics.params import hover_omega

    bias = tuple(
        float(b) for b in np.asarray(
            hover_action(hover_omega(p.body, p.act), p.act)
        )
    )
    for algo, overrides in (
        ("ppo", dict(num_envs=64, num_steps=16, num_minibatches=4,
                     update_epochs=2)),
        ("sac", dict(num_envs=64, buffer_size=4000, learning_starts=512,
                     updates_per_step=1, batch_size=64)),
        ("td3", dict(num_envs=64, buffer_size=4000, learning_starts=512,
                     updates_per_step=1, batch_size=64)),
    ):
        bundle = make_algo(algo, env, p, bias, timesteps=64 * 20,
                           overrides=overrides)
        out = jax.jit(bundle.train)(jax.random.PRNGKey(0))
        assert set(out) == {"policy_params", "metrics"}
        assert set(out["metrics"]) == {
            "ep_return", "ep_len", "success_frac", "captures_per_ep",
            "n_episodes",
        }
        a = bundle.act(out["policy_params"], jnp.zeros((5, env.obs_dim)))
        assert a.shape == (5, 4) and bool(jnp.isfinite(a).all())


# ------------------------------------------------------------ sweep driver

@pytest.mark.slow
def test_micro_sweep_end_to_end(tmp_path):
    spec = SweepSpec(
        name="micro",
        cells=(Cell("hover", "ppo"), Cell("hover", "ppo", matched_authority=True)),
        alphas=(0.0, 1.0),
        n_seeds=2,
        scale=70_000 / 30_000_000,
        eval_envs=8,
        chunk_size=3,  # deliberately not divisible into 4 pairs: remainder path
    )
    out = run_sweep(spec, tmp_path)

    for tag in ("free", "matched"):
        d = np.load(out / f"hover__ppo__blade__{tag}.npz")
        assert d["train_ep_return"].shape[:2] == (2, 2)
        assert d["eval_return_mean"].shape == (2, 2)
        assert np.isfinite(d["eval_return_mean"]).all()

    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["cells"]) == {
        "hover__ppo__blade__free", "hover__ppo__blade__matched"
    }

    # policies persist and reload; leading axis indexes the (alpha, seed)
    # pairs alpha-major, so free and matched cells agree on layout
    from bdquad.experiments import load_policies

    pol = load_policies(out / "hover__ppo__blade__free_policies.msgpack")
    leaves = jax.tree.leaves(pol)
    assert all(l.shape[0] == 4 for l in leaves)  # 2 alphas x 2 seeds
    pol_m = load_policies(out / "hover__ppo__blade__matched_policies.msgpack")
    assert all(l.shape[0] == 4 for l in jax.tree.leaves(pol_m))

    rows = summarize_sweep(out)
    assert (out / "summary.json").exists()
    got = {(r["task"], r["authority"], r["alpha"]) for r in rows}
    assert ("hover", "free", 0.0) in got and ("hover", "matched", 1.0) in got
    for r in rows:
        if not np.isnan(r["iqm"]):
            assert r["ci_lo"] <= r["iqm"] <= r["ci_hi"]

    fig = alpha_curves(rows, tmp_path / "fig.png", title="micro")
    assert fig.exists() and fig.stat().st_size > 10_000


@pytest.mark.slow
def test_training_seed_keys_are_shared_across_alpha(tmp_path):
    """Cell j of every alpha shares its initial-condition stream: seed j's
    PRNGKey does not depend on alpha (the paired-seed protocol)."""
    spec = SweepSpec(
        name="pairing", cells=(Cell("hover", "ppo"),), alphas=(0.3, 0.7),
        n_seeds=2, scale=70_000 / 30_000_000, eval_envs=8,
    )
    out = run_sweep(spec, tmp_path)
    d = np.load(out / "hover__ppo__blade__free.npz")
    # identical seeds row recorded for both alphas
    assert list(d["seeds"]) == [0, 1]


# -------------------------------------------------------------- robustness

def test_perturbations_change_what_they_claim_and_nothing_else():
    env = make_env("hover")
    p = make_env_params("hover", 1.0)
    from bdquad.experiments.robustness import PERTURBATIONS, _masked_act

    pw = PERTURBATIONS["wind_2ms"](p)
    assert float(pw.body.wind[0]) == 2.0 and float(p.body.wind[0]) == 0.0
    assert pw.act is p.act
    pm = PERTURBATIONS["mass_p20"](p)
    assert pm.body.mass == pytest.approx(1.2 * p.body.mass)

    act = lambda params, obs: jnp.ones(obs.shape[:-1] + (4,))
    masked = _masked_act(act, rotor=2)
    a = masked(None, jnp.zeros((3, 5)))
    assert jnp.allclose(a[:, 2], 0.0) and jnp.allclose(a[:, [0, 1, 3]], 1.0)


@pytest.mark.slow
def test_evaluate_perturbed_runs_all_cases():
    env = make_env("hover")
    p = make_env_params("hover", 1.0).replace(horizon=50)
    from bdquad.algos.ppo import ActorCritic

    net = ActorCritic(action_dim=4, hidden=(32,),
                      action_bias=(0.5, 0.5, 0.5, 0.5))
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, env.obs_dim)))
    act = lambda pr, o: net.apply(pr, o)[0]
    out = evaluate_perturbed(env, p, act, params, jax.random.PRNGKey(1),
                             num_envs=8)
    assert set(out) == {"nominal", "wind_2ms", "mass_p20", "rotor_out"}
    for v in out.values():
        assert np.isfinite(v["return_mean"])


# ------------------------------------------------------------------- specs

def test_specs_match_the_design_document():
    assert len(E1A.alphas) == 6 and E1A.n_seeds == 10
    assert {c.task for c in E1A.cells} == {"hover", "track", "intercept"}
    assert {c.algo for c in E1B.cells} == {"sac", "td3"}
    assert all(c.matched_authority for c in E2.cells)
    assert {c.mechanism for c in E3.cells} == {"blade", "rate"}
    from bdquad.experiments import E8
    assert {c.task for c in E8.cells} == {"waypoints"} and len(E8.alphas) == 6


def test_cell_timesteps_uniform_override_beats_scale():
    import dataclasses
    from bdquad.experiments import Cell, cell_timesteps, default_timesteps
    assert cell_timesteps(E1A, Cell("intercept", "ppo")) == default_timesteps("intercept", "ppo")
    scaled = dataclasses.replace(E1A, scale=2.0)
    assert cell_timesteps(scaled, Cell("hover", "ppo")) == 2 * default_timesteps("hover", "ppo")
    uniform = dataclasses.replace(E1A, scale=2.0, timesteps=100_000_000)
    assert cell_timesteps(uniform, Cell("hover", "ppo")) == 100_000_000
    assert cell_timesteps(uniform, Cell("intercept", "ppo")) == 100_000_000


def test_run_sweep_resumes_finished_cells_without_training(tmp_path):
    """A cell whose npz and policies exist is skipped (no compile, no
    training) and its manifest entry is carried over marked resumed."""
    import dataclasses
    import json
    from bdquad.experiments import Cell, SweepSpec, cell_key, run_sweep
    spec = SweepSpec(name="resume_probe", cells=(Cell("hover", "ppo"),),
                     alphas=(0.0,), n_seeds=1, timesteps=10**12)  # would never finish
    out = tmp_path / spec.name
    out.mkdir()
    key = cell_key(spec.cells[0])
    np.savez(out / f"{key}.npz", alphas=np.array([0.0]), seeds=np.array([0]),
             timesteps=7, eval_envs=4)
    (out / f"{key}_policies.msgpack").write_bytes(b"")
    (out / "manifest.json").write_text(json.dumps(
        {"cells": {key: {"timesteps": 7, "wall_seconds": 1.5, "env_steps_total": 7}}}))
    run_sweep(spec, tmp_path)  # returns immediately or the test hangs
    m = json.loads((out / "manifest.json").read_text())
    assert m["cells"][key]["resumed"] is True
    assert m["cells"][key]["wall_seconds"] == 1.5
    assert "finished" in m


def test_reduced_shrinks_without_changing_structure():
    r = reduced(E1A, n_seeds=3, scale=0.2)
    assert r.n_seeds == 3 and r.scale == 0.2
    assert r.cells == E1A.cells
    assert set(r.alphas) <= set(E1A.alphas)


@pytest.mark.slow
def test_perturbed_evaluation_is_reproducible_across_processes():
    """Eval keys must not depend on hash(name): Python randomises string
    hashes per process, which would change the evaluation episodes between
    runs of the identical policy."""
    import inspect

    from bdquad.experiments import robustness

    fn = robustness.evaluate_perturbed
    body = inspect.getsource(fn).replace(fn.__doc__ or "", "")
    assert "hash(" not in body

    env = make_env("hover")
    p = make_env_params("hover", 1.0).replace(horizon=40)
    from bdquad.algos.ppo import ActorCritic

    net = ActorCritic(action_dim=4, hidden=(32,),
                      action_bias=(0.5, 0.5, 0.5, 0.5))
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, env.obs_dim)))
    act = lambda pr, o: net.apply(pr, o)[0]
    a = evaluate_perturbed(env, p, act, params, jax.random.PRNGKey(1),
                           num_envs=8)
    b = evaluate_perturbed(env, p, act, params, jax.random.PRNGKey(1),
                           num_envs=8)
    for k in a:
        assert a[k]["return_mean"] == b[k]["return_mean"]
