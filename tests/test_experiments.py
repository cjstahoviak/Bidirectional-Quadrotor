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
    E1,
    E6,
    E7,
    E8,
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


def test_free_authority_normalises_by_its_own_ceiling():
    """The reference rate is unset by default, so every free-authority run
    normalises exactly as before (D40 changes matched authority only)."""
    for task in ("hover", "track", "intercept", "waypoints"):
        act = make_env_params(task, 0.3).act
        assert act.omega_ref is None
        assert act.omega_norm == act.omega_max
        assert act.command_scale == 1.0  # a Python float: the costs are untouched


def test_matched_authority_normalises_by_the_default_ceiling():
    """Under matched authority the ceiling changes with alpha (sqrt(2)
    higher at alpha = 0). The power cost and the rotor observation must not
    change with it: the same physical state is priced and seen the same at
    every alpha (D40)."""
    from bdquad.dynamics.rigidbody import WR
    from bdquad.envs.obs import observe
    from bdquad.envs.rewards import reward_terms

    env = make_env("hover")
    default = ActuatorParams().omega_max
    costs, rotor_obs, action_costs, pursuit = [], [], [], []
    for alpha in (0.0, 0.5, 1.0):
        p = make_env_params("hover", alpha, matched_authority=True)
        assert float(p.act.omega_norm) == pytest.approx(default)
        _, state = env.reset(jax.random.PRNGKey(0), p)
        x = state.x.at[WR].set(jnp.array([1000.0, 1500.0, 2000.0, 2500.0]))
        zero = jnp.zeros(4)
        terms = reward_terms(x, zero, zero, state.task, jnp.asarray(False),
                             jnp.asarray(False), p)
        costs.append(float(terms["power"]))
        rotor_obs.append(np.asarray(observe(x, zero, state.task, p)[18:22]))
        # the same physical commands (rad/s), expressed as this
        # configuration's actions, cost the same to hold and to change
        cmd, prev = jnp.array([1200.0, 1300.0, 1400.0, 1500.0]), jnp.full(4, 1274.0)
        a, a_prev = cmd / p.act.omega_max, prev / p.act.omega_max
        t = reward_terms(x, a, a_prev, state.task, jnp.asarray(False),
                         jnp.asarray(False), p)
        action_costs.append((float(t["action"]), float(t["action_rate"])))
        from bdquad.envs.tasks.intercept import pursuit_reward
        ip = make_env_params("intercept", alpha, matched_authority=True)
        _, istate = make_env("intercept").reset(jax.random.PRNGKey(0), ip)
        pursuit.append(float(pursuit_reward(
            istate.x.at[WR].set(x[WR]), a, a_prev, istate.task,
            jnp.asarray(False), jnp.asarray(False), ip)))
    assert costs[0] == pytest.approx(costs[1]) == pytest.approx(costs[2])
    assert costs[0] < 0.0
    for other in action_costs[1:]:
        assert other == pytest.approx(action_costs[0], rel=1e-9)
    assert action_costs[0][0] < 0.0 and action_costs[0][1] < 0.0
    assert pursuit[0] == pytest.approx(pursuit[1]) == pytest.approx(pursuit[2])
    np.testing.assert_allclose(rotor_obs[0], rotor_obs[2], rtol=1e-12)
    np.testing.assert_allclose(rotor_obs[0], np.array([1000, 1500, 2000, 2500]) / default)
    # the ceiling itself still differs: that is the experiment
    lo = make_env_params("hover", 0.0, matched_authority=True).act.omega_max
    assert lo == pytest.approx(np.sqrt(2.0) * default)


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


def test_long_training_curves_are_block_averaged_by_episode():
    """Off-policy cells log hundreds of thousands of points per run. The
    figures compact them, and a block's value must be the mean over the
    episodes that ended in it, not over its updates (most of which are
    empty)."""
    from bdquad.analysis.figures import compact_curves

    rng = np.random.default_rng(0)
    T = 1000
    n = (rng.random((2, 3, T)) < 0.1).astype(np.float32)        # sparse episodes
    ret = np.where(n > 0, rng.normal(100.0, 20.0, n.shape), 0.0).astype(np.float32)
    d = dict(train_ep_return=ret, train_n_episodes=n, train_ep_len=ret * 2,
             eval_return_iqm=np.zeros((2, 3)), timesteps=np.asarray(1000))
    assert compact_curves(d, max_points=T) is d                   # short: untouched
    c = compact_curves(d, max_points=100)
    assert c["train_ep_return"].shape == (2, 3, 100)
    assert c["eval_return_iqm"] is d["eval_return_iqm"]           # only curves change
    np.testing.assert_allclose(c["train_n_episodes"].sum(-1), n.sum(-1))
    blocks_r, blocks_n = ret.reshape(2, 3, 100, 10), n.reshape(2, 3, 100, 10)
    expect = blocks_r.sum(-1) / np.maximum(blocks_n.sum(-1), 1)
    np.testing.assert_allclose(c["train_ep_return"], expect, rtol=1e-5)
    # the episode-weighted grand mean survives compaction; a plain mean would not
    grand = lambda r, m: (r * m).sum() / m.sum()
    assert grand(c["train_ep_return"], c["train_n_episodes"]) == pytest.approx(
        grand(ret, n), rel=1e-5)
    assert abs(ret.mean() - grand(ret, n)) > 50.0


def test_headline_figure_draws_one_line_per_cell(tmp_path):
    """Cells that share a task and algorithm -- two mechanisms (E8), or a
    task and its variants (E2-E4) -- must not be joined into one line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rows(task, algo="ppo", mechanism="blade", variant="", offset=0.0):
        return [dict(task=task, algo=algo, mechanism=mechanism, authority="free",
                     variant=variant, alpha=a, metric="return_iqm", iqm=1.0 + a + offset,
                     ci_lo=0.9 + a + offset, ci_hi=1.1 + a + offset, n_seeds=10)
                for a in (0.0, 0.5, 1.0)]

    captured = {}
    real_close = plt.close
    def keep(fig=None):
        captured["axes"] = fig.axes
    plt.close = keep
    try:
        for name, data, labels in (
            ("mechanisms", rows("hover") + rows("hover", mechanism="rate", offset=1.0),
             ["blade", "rate"]),
            ("variants", rows("hover") + rows("hover", variant="upset180", offset=1.0),
             ["reference", "upset180"]),
            ("algos", rows("hover", "sac") + rows("hover", "td3", offset=1.0),
             ["SAC", "TD3"]),
            ("single", rows("hover"), ["PPO"]),
        ):
            alpha_curves(data, tmp_path / f"{name}.png")
            ax = captured["axes"][0]
            assert [ln.get_label() for ln in ax.lines] == labels, name
            # each line is monotone in alpha: no cell's points leaked into another
            assert all(np.all(np.diff(ln.get_xdata()) > 0) for ln in ax.lines), name
            assert (ax.get_legend() is not None) == (len(labels) > 1), name
            real_close(captured["axes"][0].figure)
    finally:
        plt.close = real_close


# ------------------------------------------------------------------- specs

def test_specs_match_the_design_document():
    from bdquad.dynamics.params import ALPHA_SWEEP
    from bdquad.experiments import E2, E5, SWEEPS

    # every experiment: the same six alpha levels, ten seeds per cell (D39)
    assert list(SWEEPS) == [f"e{i}" for i in range(1, 9)]
    for key, spec in SWEEPS.items():
        assert spec.name.startswith(key + "_")
        assert spec.alphas == ALPHA_SWEEP and len(spec.alphas) == 6
        assert spec.n_seeds == 10
    # E1-E5 change the task
    assert {c.task for c in E1.cells} == {"hover", "track", "intercept"}
    assert [c.variant for c in E2.cells] == [
        "demand0.5g", "demand1.5g", "demand2g", "demand3g"]
    assert {c.task for c in E5.cells} == {"waypoints"}
    # E6-E8 change how the comparison is made, on E1's tasks
    assert {c.algo for c in E6.cells} == {"sac", "td3"}
    assert {c.task for c in E6.cells} == {c.task for c in E1.cells}
    assert all(c.matched_authority for c in E7.cells)
    assert {c.mechanism for c in E8.cells} == {"blade", "rate"}


def test_a_run_is_an_experiment_at_a_budget():
    from bdquad.experiments import (
        BUDGETS, E9_SOURCES, Cell, at_budget, cell_timesteps, run_name,
    )
    assert BUDGETS == (30_000_000, 100_000_000)
    assert run_name(E1, 30_000_000) == "e1_tasks_30m"
    run = at_budget(E6, 100_000_000)
    assert run.name == "e6_algorithms_100m" and run.cells == E6.cells
    # the budget is uniform: it overrides every registry default, off-policy too
    assert cell_timesteps(run, Cell("intercept", "td3")) == 100_000_000
    assert cell_timesteps(at_budget(E1, 30_000_000), Cell("intercept", "ppo")) == 30_000_000
    with pytest.raises(ValueError):
        run_name(E1, 30_500_000)
    assert E9_SOURCES == ("e1_tasks_100m", "e3_upset_100m")


def test_cell_timesteps_uniform_override_beats_scale():
    import dataclasses
    from bdquad.experiments import Cell, cell_timesteps, default_timesteps
    assert cell_timesteps(E1, Cell("intercept", "ppo")) == default_timesteps("intercept", "ppo")
    scaled = dataclasses.replace(E1, scale=2.0)
    assert cell_timesteps(scaled, Cell("hover", "ppo")) == 2 * default_timesteps("hover", "ppo")
    uniform = dataclasses.replace(E1, scale=2.0, timesteps=100_000_000)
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
        {"git_rev": "an-earlier-revision", "renamed_from": "old_name",
         "cells": {key: {"timesteps": 7, "wall_seconds": 1.5, "env_steps_total": 7}}}))
    run_sweep(spec, tmp_path)  # returns immediately or the test hangs
    m = json.loads((out / "manifest.json").read_text())
    assert m["cells"][key]["resumed"] is True
    assert m["cells"][key]["wall_seconds"] == 1.5
    # a resumed cell keeps the revision it was trained at, not this run's
    assert m["cells"][key]["git_rev"] == "an-earlier-revision"
    assert m["renamed_from"] == "old_name"
    assert "git_dirty" in m and "finished" in m


def test_reduced_shrinks_without_changing_structure():
    r = reduced(E1, n_seeds=3, scale=0.2)
    assert r.n_seeds == 3 and r.scale == 0.2
    assert r.cells == E1.cells
    assert set(r.alphas) <= set(E1.alphas)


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
