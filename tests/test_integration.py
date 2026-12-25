"""End-to-end integration tests covering data splits, training, QD, MuJoCo perturbations, and CLI."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from calibqd import (
    AgentConfig,
    AlwaysOnMPCBaseline,
    BaseBCPolicy,
    CalibQDConfig,
    ConformalConfig,
    DirectTakeoverBaseline,
    DualProcessAgent,
    DynamicsPerturbation,
    Episode,
    FastHorizonSampler,
    LatentActor,
    MondrianEnsembleCalibrator,
    MultiPolicyRouterBaseline,
    PolicySpec,
    QDConfig,
    SingleElitePolicyAgent,
    TrainConfig,
    ValueEnsemble,
    WorldModelConfig,
    compute_bc_descriptor,
    compute_bootstrapped_td_targets,
    compute_mc_returns,
    distill_archive,
    evaluate_policies_imagined_return,
    evaluate_uncertainty_ranking,
    evolve_repertoire,
    get_task_hooks,
    get_tensor_descriptor_fn,
    make_perturbed_env,
    paired_permutation_pvalue,
    sample_calibration_slices,
    spearman_rho,
    split_episodes,
    train_base_bc_policy,
    train_world_model,
)
from calibqd.cli import main as cli_main


def _make_dummy_episodes(count: int, length: int = 20, state_dim: int = 17, action_dim: int = 6) -> list[Episode]:
    rng = np.random.default_rng(123)
    desc_fn, aux_fn = get_task_hooks("walker2d")
    episodes: list[Episode] = []
    for idx in range(count):
        states = rng.normal(0.0, 1.0, size=(length, state_dim)).astype(np.float32)
        actions = rng.uniform(-1.0, 1.0, size=(length, action_dim)).astype(np.float32)
        next_states = np.vstack([states[1:], states[-1:] + 0.05 * rng.normal(size=(1, state_dim)).astype(np.float32)])
        rewards = (states[:, state_dim // 2] - 0.1 * np.sum(actions ** 2, axis=-1)).astype(np.float32)
        dones = np.zeros(length, dtype=bool)
        dones[-1] = True
        episodes.append(
            Episode(
                states=states,
                actions=actions,
                rewards=rewards,
                next_states=next_states,
                dones=dones,
                mc_returns=compute_mc_returns(rewards, gamma=0.99, truncated=False),
                descriptor=desc_fn(states, actions),
                aux_targets=aux_fn(next_states),
                episode_id=f"ep_{idx}",
            )
        )
    return episodes


def test_zero_leakage_split_tensor_descriptor_parity_and_stats() -> None:
    episodes = _make_dummy_episodes(200)
    split = split_episodes(episodes, train_frac=0.80, cal_frac=0.15, seed=42)
    assert len(split.train) == 160
    assert len(split.cal) == 30
    assert len(split.test) == 10
    assert {e.episode_id for e in split.train}.isdisjoint({e.episode_id for e in split.cal})
    assert {e.episode_id for e in split.train}.isdisjoint({e.episode_id for e in split.test})
    assert {e.episode_id for e in split.cal}.isdisjoint({e.episode_id for e in split.test})

    # Tensor descriptor must match offline NumPy descriptor bit-for-bit on [T+1, Ds] windows.
    desc_fn, _ = get_task_hooks("walker2d")
    tensor_fn = get_tensor_descriptor_fn("walker2d")
    ep = episodes[0]
    states_plus = np.vstack([ep.states, ep.next_states[-1:]])
    np_desc = desc_fn(states_plus, ep.actions)
    t_desc = tensor_fn(torch.as_tensor(states_plus), torch.as_tensor(ep.actions)).numpy()
    assert np.allclose(np_desc, t_desc, atol=1e-5)

    # Truncated MC tail bootstrap avoids zero-return drop at stationary time limits.
    flat_r = np.ones(100, dtype=np.float32)
    mc_trunc = compute_mc_returns(flat_r, gamma=0.99, truncated=True)
    assert np.isclose(mc_trunc[-1], 100.0, atol=1e-2)

    # One independent calibration slice per episode.
    slices = sample_calibration_slices(split.cal, horizon=5, rng=np.random.default_rng(1), device=torch.device("cpu"))
    assert slices["states"].shape == (len(split.cal), 6, 17)
    assert np.isclose(spearman_rho([1, 2, 2, 4], [10, 20, 20, 40]), 1.0)
    assert paired_permutation_pvalue([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]) < 0.05


def test_end_to_end_train_calibrate_evolve_distill_and_baselines() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    episodes = _make_dummy_episodes(160, length=12, state_dim=8, action_dim=3)
    rng = np.random.default_rng(9)
    wm = ValueEnsemble(
        state_dim=8, action_dim=3, desc_dim=2, aux_dim=2,
        config=WorldModelConfig(latent_dim=16, hidden_dim=32, ensemble_size=3, horizon=5, online_window=2),
    ).to(device)
    wm.fit_normalizers(episodes[:120])
    s_tr = np.concatenate([ep.states for ep in episodes[:120]], axis=0)
    train_cfg = TrainConfig(
        batch_size=16, epochs=3, steps_per_epoch=4, val_batches=2,
        distill_epochs=2, distill_steps_per_epoch=4, distill_batch_size=16,
    )

    train_sampler = FastHorizonSampler(episodes[:120], horizon=5, device=device, seed=9)
    val_sampler = FastHorizonSampler(episodes[120:140], horizon=5, device=device, seed=10)
    hist = train_world_model(
        wm,
        train_sampler.sample,
        val_sampler.sample,
        train_cfg,
        seed=9,
        device=device,
    )
    assert len(hist["train_wm_total"]) == 3
    assert np.all(np.isfinite(hist["val_wm_total"]))

    # Verify exact physical-unit unscaling of ValueEnsemble normalizer buffers.
    wm_scale = ValueEnsemble(
        state_dim=4, action_dim=2, desc_dim=2, aux_dim=2,
        config=WorldModelConfig(
            latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2
        ),
    )
    with torch.no_grad():
        for head in (wm_scale.reward_heads.out_layer, wm_scale.value_heads.out_layer):
            head.weight.zero_()
            head.bias.zero_()
    wm_scale.set_normalizers(
        obs_mean=torch.zeros(4), obs_std=torch.ones(4),
        return_mean=500.0, return_std=200.0, reward_mean=5.0, reward_std=2.0,
        aux_mean=torch.zeros(2), aux_std=torch.ones(2), delta_std=torch.ones(4),
    )
    rs = wm_scale.rollout_return_stats(torch.zeros(1, 4), torch.zeros(1, 2, 2), torch.zeros(1, 2), gamma=0.99)
    expected_ret = 5.0 + 0.99 * 5.0 + (0.99 ** 2) * 500.0
    assert np.isclose(float(rs.mean_return.item()), expected_ret, atol=1e-4)

    a_tr = np.concatenate([ep.actions for ep in episodes[:120]], axis=0)
    base_policy, bc_hist = train_base_bc_policy(
        wm,
        torch.as_tensor(s_tr[:512], dtype=torch.float32, device=device),
        torch.as_tensor(a_tr[:512], dtype=torch.float32, device=device),
        epochs=3,
        batch_size=64,
        seed=9,
    )
    assert len(bc_hist["val_mse"]) == 3
    assert np.all(np.isfinite(bc_hist["val_mse"]))

    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, fallback_strata=3, min_stratum_episodes=40))
    for horizon in (2, 5):
        slices = sample_calibration_slices(episodes, horizon, rng, device)
        preds, targets, val_sp, dyn_sp = compute_bootstrapped_td_targets(wm, slices, gamma=0.99)
        assert dyn_sp is not None
        val_ref, dyn_ref = float(np.median(val_sp)), float(np.median(dyn_sp))
        cal.fit_horizon(
            horizon, preds, targets, np.maximum(val_sp / val_ref, dyn_sp / dyn_ref),
            value_ref_scale=val_ref, state_delta_ref_scale=dyn_ref,
        )
    ranking = evaluate_uncertainty_ranking(
        wm, cal, horizon=2, slices=sample_calibration_slices(episodes, 2, rng, device), gamma=0.99, uncertainty_source="max"
    )
    assert "max" in ranking["spearman_rho"]

    start_states = torch.as_tensor(np.stack([ep.states[0] for ep in episodes[:4]], axis=0), device=device)
    spec = PolicySpec(latent_dim=16, hidden_dim=8, action_dim=3, residual_scale=0.75)
    qd_cfg = QDConfig(grid_dims=(4, 4), batch_size=6, num_emitters=1, iterations=2)
    qd, _ = evolve_repertoire(
        wm, cal, start_states, spec, get_tensor_descriptor_fn("walker2d"), qd_cfg, horizon=5,
        seed=9, uncertainty_source="max", unpenalized=False, threshold_min=None, require_state_anchor=True,
        base_policy=base_policy,
    )
    sols, descs, _ = qd.elites()
    assert sols.shape[0] >= 1

    j_imag = evaluate_policies_imagined_return(
        wm, sols[:1], start_states, spec, horizon=5, descriptor_fn=get_tensor_descriptor_fn("walker2d"),
        gamma=0.99, require_state_anchor=True, base_policy=base_policy,
    )
    assert j_imag.shape == (1,)
    assert np.isfinite(j_imag[0])

    actor = LatentActor(
        latent_dim=16, desc_dim=2, action_dim=3, hidden_dim=32, base_policy=base_policy, residual_scale=spec.residual_scale
    ).to(device)
    distill_archive(actor, wm, sols, descs, start_states, spec, train_cfg, seed=9, base_policy=base_policy)
    descs_t = torch.as_tensor(descs, dtype=torch.float32, device=device)
    agent_cfg = AgentConfig(online_window=2, mppi_horizon=3, mppi_samples=8, mppi_iterations=2)

    for runner in (
        DualProcessAgent(actor, wm, cal, descs_t, agent_cfg, uncertainty_source="max"),
        DirectTakeoverBaseline(actor, wm, cal, descs_t, agent_cfg, uncertainty_source="max"),
        AlwaysOnMPCBaseline(wm, descs_t[0], agent_cfg, beta_uncertainty=0.5, adapt_residual=True),
        SingleElitePolicyAgent(wm, sols[0], spec, niche_index=0, base_policy=base_policy),
        MultiPolicyRouterBaseline(wm, sols, descs, spec, cal, agent_cfg, uncertainty_source="max", allow_system2=True, base_policy=base_policy),
    ):
        runner.reset_episode()
        act, info = runner.act(start_states[0])
        assert act.shape == (3,)
        assert torch.all(torch.isfinite(act))
        assert float(act.abs().max().item()) <= 1.0 + 1e-6
        assert info.step_ms >= 0.0


def test_real_mujoco_perturbation_and_cli_entry() -> None:
    pytest.importorskip("mujoco")
    pert = DynamicsPerturbation("mass_1.5x_fric_0.5x", mass_scale=1.5, friction_scale=0.5, actuator_gain=0.7)
    env = make_perturbed_env("Walker2d-v5", pert, seed=0)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (17,)
        next_obs, reward, _, _, _ = env.step(np.zeros(6, dtype=np.float32))
        assert next_obs.shape == (17,)
        assert np.isfinite(reward)
    finally:
        env.close()

    assert cli_main(["check-env"]) == 0
    assert cli_main(["verify-config", "--config", "configs/walker2d_validation.json"]) == 0


def test_cli_verify_config_rejects_invalid_and_import_isolation(tmp_path: Path) -> None:
    for idx, payload in enumerate(
        (
            '{"qd": {"beta_val": NaN}}',
            '{"train": {"lr": Infinity}}',
            '{"qd": null}',
            '{"seed": true}',
        )
    ):
        cfg_file = tmp_path / f"bad_{idx}.json"
        cfg_file.write_text(payload, encoding="utf-8")
        assert cli_main(["verify-config", "--config", str(cfg_file)]) == 1

    # Verify calibqd.conformal and calibqd.qd remain isolated from MuJoCo/Minari/Gymnasium.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, calibqd.conformal, calibqd.qd; "
                "forbidden = {'mujoco', 'minari', 'gymnasium', 'gymnasium_robotics'}; "
                "leaked = sorted(m for m in sys.modules if m.split('.')[0] in forbidden); "
                "assert not leaked, f'Leaked optional deps: {leaked}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def _load_script_module(name: str, rel_path: str):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts_edge_cases_and_strict_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mujoco")
    run_val = _load_script_module("calibqd_test_run_validation", "scripts/run_validation.py")
    run_bench = _load_script_module("calibqd_test_run_benchmark", "scripts/run_benchmark.py")

    # 1. _sanitize_json strict JSON output across both scripts.
    dirty = {"inf": math.inf, "ninf": -math.inf, "nan": float("nan"), "nested": [np.float32(np.nan), 1.5, True]}
    for mod in (run_val, run_bench):
        clean = mod._sanitize_json(dirty)
        dumped = json.dumps(clean, allow_nan=False)
        assert json.loads(dumped) == {"inf": None, "ninf": None, "nan": None, "nested": [None, 1.5, True]}

    # 2. run_task_validation / run_single_seed ValueError when len(split.train) < 2.
    tiny_eps = _make_dummy_episodes(3, length=8)
    monkeypatch.setattr(run_val, "load_minari_episodes", lambda **kw: (tiny_eps, "Walker2d-v5", {}))
    monkeypatch.setattr(run_bench, "load_minari_episodes", lambda **kw: (tiny_eps, "Walker2d-v5", {}))
    small_cfg = CalibQDConfig(
        world_model=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2),
        agent=AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=4, mppi_iterations=1),
        train=TrainConfig(epochs=1, steps_per_epoch=1, val_batches=1, batch_size=4, device="cpu"),
        qd=QDConfig(grid_dims=(4, 4), batch_size=4, num_emitters=1, iterations=1),
    )
    tiny_splits = {"train_frac": 0.34, "cal_frac": 0.33}
    with pytest.raises(ValueError, match="at least 2 episodes"):
        run_val.run_task_validation("walker2d", ["dummy"], small_cfg, tiny_splits, {}, tmp_path)
    with pytest.raises(ValueError, match="at least 2 episodes"):
        run_bench.run_single_seed("walker2d", ["dummy"], small_cfg, tiny_splits, seed=0, eval_episodes=1, max_eval_steps=5, uncertainty_source="value")

    # 3. _collect_env_probe_slices / _evaluate_calibration_and_probes with num_slices=0,1 and empty-archive pen_gap is None.
    desc_fn, _ = get_task_hooks("walker2d")
    tensor_desc_fn = get_tensor_descriptor_fn("walker2d")
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="num_slices"):
        run_val._collect_env_probe_slices("Walker2d-v5", DynamicsPerturbation("nominal"), 2, 0, 0, cpu, desc_fn)
    one_slice = run_val._collect_env_probe_slices(
        "Walker2d-v5", DynamicsPerturbation("nominal"), 2, 1, 0, cpu, desc_fn, rollout_steps=5
    )
    assert one_slice["states"].shape == (1, 3, 17)

    eps = _make_dummy_episodes(6, length=10, state_dim=17, action_dim=6)
    wm = ValueEnsemble(17, 6, 2, aux_dim=2, config=small_cfg.world_model)
    wm.fit_normalizers(eps)
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=2))
    cal_slices = sample_calibration_slices(eps, horizon=2, rng=np.random.default_rng(0), device=cpu)
    preds, targets, val_sp, _ = compute_bootstrapped_td_targets(wm, cal_slices, gamma=0.99)
    cal.fit_horizon(2, preds, targets, val_sp)
    cal.fit_horizon(3, preds, targets, val_sp)

    spec = PolicySpec(latent_dim=8, hidden_dim=8, action_dim=6)
    base_pol = BaseBCPolicy(latent_dim=8, action_dim=6, hidden_dim=16)
    bc_agent = SingleElitePolicyAgent(wm, np.zeros(spec.param_dim, dtype=np.float32), spec, base_policy=base_pol)
    with pytest.raises(ValueError, match="probe_slices"):
        run_val._evaluate_calibration_and_probes(
            "walker2d", "Walker2d-v5", {}, wm, {"value": cal}, "value", eps, bc_agent, small_cfg, desc_fn, 0, cpu
        )
    _, probe_rho = run_val._evaluate_calibration_and_probes(
        "walker2d", "Walker2d-v5", {}, wm, {"value": cal}, "value", eps, bc_agent, small_cfg, desc_fn, 1, cpu
    )
    assert "value" in probe_rho

    # Force 0 admitted elites in penalized archive (u_max=1e-9 < min calibrated spread) to test pen_gap is None.
    cal._tables[3] = replace(cal.get_table(3), u_max=1e-9)
    qd_res = run_val._evaluate_archive_and_niches(
        task="walker2d",
        env_id="Walker2d-v5",
        env_kwargs={},
        world_model=wm,
        calibrator=cal,
        selected_source="value",
        wm_train_eps=eps,
        policy_spec=spec,
        base_policy=base_pol,
        tensor_desc_fn=tensor_desc_fn,
        cfg=small_cfg,
        thresholds={},
        top_elites_eval=1,
        eval_episodes=1,
        max_eval_steps=5,
        device=cpu,
    )
    assert qd_res["pen_gap"] is None
    assert qd_res["gap_reduction"] == 0.0
    json.dumps(run_val._sanitize_json({"pen_gap": qd_res["pen_gap"], "unpen_gap": qd_res["unpen_gap"]}), allow_nan=False)


def test_c_bc_anchoring_and_benchmark_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mujoco")
    run_val = _load_script_module("calibqd_test_run_val_cbc", "scripts/run_validation.py")
    run_bench = _load_script_module("calibqd_test_run_bench_cbc", "scripts/run_benchmark.py")

    eps = _make_dummy_episodes(18, length=10, state_dim=17, action_dim=6)
    small_cfg = CalibQDConfig(
        world_model=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2),
        conformal=ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=2, pac_delta=None),
        agent=AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=4, mppi_iterations=1),
        train=TrainConfig(epochs=1, steps_per_epoch=1, val_batches=1, batch_size=4, distill_epochs=1, distill_steps_per_epoch=1, distill_batch_size=4, device="cpu"),
        qd=QDConfig(grid_dims=(4, 4), batch_size=4, num_emitters=1, iterations=1),
    )

    # 1. Verify evolve_repertoire records history["bc_descriptor"] matching compute_bc_descriptor.
    wm = ValueEnsemble(17, 6, 2, aux_dim=2, config=small_cfg.world_model)
    wm.fit_normalizers(eps)
    cal = MondrianEnsembleCalibrator(small_cfg.conformal)
    slices = sample_calibration_slices(eps, horizon=3, rng=np.random.default_rng(0), device=torch.device("cpu"))
    preds, targets, val_sp, dyn_sp = compute_bootstrapped_td_targets(wm, slices, gamma=0.99)
    cal.fit_horizon(3, preds, targets, np.maximum(val_sp, dyn_sp))
    spec = PolicySpec(latent_dim=8, hidden_dim=8, action_dim=6)
    base_pol = BaseBCPolicy(latent_dim=8, action_dim=6, hidden_dim=16)
    start_states = torch.as_tensor(np.stack([ep.states[0] for ep in eps[:2]], axis=0), dtype=torch.float32)
    t_desc_fn = get_tensor_descriptor_fn("walker2d")
    expected_c_bc = compute_bc_descriptor(
        wm, cal, start_states, spec, t_desc_fn, horizon=3, uncertainty_source="max", base_policy=base_pol
    )
    _, qd_hist = evolve_repertoire(
        wm, cal, start_states, spec, t_desc_fn, small_cfg.qd, horizon=3,
        seed=0, uncertainty_source="max", require_state_anchor=True, base_policy=base_pol,
    )
    assert "bc_descriptor" in qd_hist
    assert len(qd_hist["bc_descriptor"]) == 2
    assert np.allclose(qd_hist["bc_descriptor"], expected_c_bc, atol=1e-6)

    # 2. Verify run_validation & run_benchmark anchor DualProcessAgent on c_bc (nominal_niche=0) and include bc_base.
    splits_cfg = {"train_frac": 0.67, "cal_frac": 0.17}
    monkeypatch.setattr(run_val, "load_minari_episodes", lambda **kw: (eps, "Walker2d-v5", {}))
    monkeypatch.setattr(run_bench, "load_minari_episodes", lambda **kw: (eps, "Walker2d-v5", {}))
    monkeypatch.setattr(run_bench, "STANDARD_PERTURBATIONS", (DynamicsPerturbation("nominal"),))

    recorded_agents: list[tuple[str, int, bool, np.ndarray]] = []
    recorded_c_bcs: list[np.ndarray] = []

    def _spy_evolve(tag: str, orig_fn):
        def _wrapped(*args, **kwargs):
            qd, hist = orig_fn(*args, **kwargs)
            if not kwargs.get("unpenalized", False) and "bc_descriptor" in hist:
                recorded_c_bcs.append(np.asarray(hist["bc_descriptor"], dtype=np.float64))
            return qd, hist
        return _wrapped

    def _spy_agent(tag: str, orig_cls):
        class _SpyDualProcessAgent(orig_cls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                recorded_agents.append(
                    (
                        tag,
                        self.nominal_niche,
                        self.use_base_on_nominal,
                        self.archive_descriptors[self.nominal_niche].detach().cpu().numpy().astype(np.float64),
                    )
                )
        return _SpyDualProcessAgent

    monkeypatch.setattr(run_val, "evolve_repertoire", _spy_evolve("val", run_val.evolve_repertoire))
    monkeypatch.setattr(run_val, "DualProcessAgent", _spy_agent("val", DualProcessAgent))
    monkeypatch.setattr(run_bench, "evolve_repertoire", _spy_evolve("bench", run_bench.evolve_repertoire))
    monkeypatch.setattr(run_bench, "DualProcessAgent", _spy_agent("bench", DualProcessAgent))

    val_res = run_val.run_task_validation(
        "walker2d", ["dummy"], small_cfg, splits_cfg, {}, tmp_path,
        probe_slices=1, top_elites_eval=1, eval_episodes=1, ra_mppi_episodes=1, max_eval_steps=5,
    )
    assert val_res["verdict"] in {"GO", "NO_GO"}
    assert any(tag == "val" and niche == 0 and use_bc for tag, niche, use_bc, _ in recorded_agents)
    val_c0 = [c0 for tag, _, _, c0 in recorded_agents if tag == "val"][-1]
    assert np.allclose(val_c0, recorded_c_bcs[0], atol=1e-5)

    seed0 = run_bench.run_single_seed(
        "walker2d", ["dummy"], small_cfg, splits_cfg, seed=0, eval_episodes=1, max_eval_steps=5, uncertainty_source="max"
    )
    seed1 = run_bench.run_single_seed(
        "walker2d", ["dummy"], small_cfg, splits_cfg, seed=1, eval_episodes=1, max_eval_steps=5, uncertainty_source="max"
    )
    assert "bc_base" in seed0["methods"]
    assert "calibqd" in seed0["methods"]
    bench_c0 = [c0 for tag, niche, use_bc, c0 in recorded_agents if tag == "bench" and niche == 0 and use_bc]
    assert len(bench_c0) >= 2
    assert np.allclose(bench_c0[0], recorded_c_bcs[1], atol=1e-5)

    agg = run_bench.aggregate_seed_runs([seed0, seed1])
    for metric_key in (
        "num_seeds",
        "return_mean",
        "return_ci95",
        "mean_step_ms",
        "p_value_vs_calibqd",
        "discounted_return_mean",
        "s2_rate_mean",
        "niche_switch_rate_mean",
        "adapted_rate_mean",
    ):
        assert metric_key in agg["nominal"]["calibqd"]
        assert metric_key in agg["nominal"]["bc_base"]


def test_benchmark_resume_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_bench = _load_script_module("calibqd_test_run_bench_resume", "scripts/run_benchmark.py")

    cfg_path = tmp_path / "cfg.json"
    CalibQDConfig().to_json(cfg_path)
    out_dir = tmp_path / "out"

    calls: list[int] = []

    def _fake_seed(task, dataset_ids, cfg, splits_cfg, seed, eval_episodes, max_eval_steps, uncertainty_source, max_episodes=None):
        calls.append(seed)
        base_summary = {
            "mean_return": 10.0 + seed,
            "mean_discounted_return": 8.0 + seed,
            "mean_step_ms": 1.0,
            "s2_rate": 0.1,
            "niche_switch_rate": 0.05,
            "adapted_rate": 0.02,
        }
        return {
            "seed": seed,
            "task": task,
            "env_id": "Walker2d-v5",
            "env_kwargs": {},
            "methods": {"calibqd": {"nominal": base_summary}, "bc_base": {"nominal": base_summary}},
        }

    monkeypatch.setattr(run_bench, "run_single_seed", _fake_seed)

    base_args = [
        "--config", str(cfg_path),
        "--task", "walker2d",
        "--seeds", "0", "1",
        "--eval-episodes", "1",
        "--max-eval-steps", "5",
        "--resume",
        "--output-dir", str(out_dir),
    ]
    assert run_bench.main(base_args) == 0
    assert calls == [0, 1]
    assert (out_dir / "walker2d" / "seed_0.json").is_file()
    assert (out_dir / "walker2d" / "seed_1.json").is_file()
    assert (out_dir / "walker2d" / "results.json").is_file()

    # Exact rerun with --resume skips both cached seeds.
    calls.clear()
    assert run_bench.main(base_args) == 0
    assert calls == []

    # Changing eval_episodes invalidates the cached seed_0.json and forces recomputation.
    calls.clear()
    changed_args = [
        "--config", str(cfg_path),
        "--task", "walker2d",
        "--seeds", "0",
        "--eval-episodes", "2",
        "--max-eval-steps", "5",
        "--resume",
        "--output-dir", str(out_dir),
    ]
    assert run_bench.main(changed_args) == 0
    assert calls == [0]

    # Tampering config inside seed_0.json also invalidates the cache on --resume.
    seed0_path = out_dir / "walker2d" / "seed_0.json"
    seed0_data = json.loads(seed0_path.read_text(encoding="utf-8"))
    seed0_data["config"]["world_model"]["horizon"] = 999
    seed0_path.write_text(json.dumps(seed0_data), encoding="utf-8")
    calls.clear()
    assert run_bench.main(changed_args) == 0
    assert calls == [0]


def test_benchmark_perturbation_suite_and_resume_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_bench = _load_script_module("calibqd_test_run_bench_suite", "scripts/run_benchmark.py")
    from calibqd.environments import get_task_perturbations

    cfg_path = tmp_path / "cfg.json"
    CalibQDConfig().to_json(cfg_path)
    out_dir = tmp_path / "out"

    def _dummy_summary(pert_name: str, seed: int) -> dict[str, Any]:
        return {
            "perturbation": pert_name,
            "mean_return": 10.0 + seed,
            "mean_discounted_return": 8.0 + seed,
            "mean_step_ms": 1.0,
            "s2_rate": 0.1,
            "niche_switch_rate": 0.05,
            "adapted_rate": 0.02,
        }

    # 1. Mock WITHOUT perturbation_suite parameter must stay compatible with --perturbation-suite standard.
    std_calls: list[int] = []

    def _legacy_fake_seed(task, dataset_ids, cfg, splits_cfg, seed, eval_episodes, max_eval_steps, uncertainty_source, max_episodes=None):
        std_calls.append(seed)
        return {
            "seed": seed,
            "task": task,
            "env_id": "Walker2d-v5",
            "env_kwargs": {},
            "methods": {
                "calibqd": {"nominal": _dummy_summary("nominal", seed)},
                "bc_base": {"nominal": _dummy_summary("nominal", seed)},
            },
        }

    monkeypatch.setattr(run_bench, "run_single_seed", _legacy_fake_seed)
    std_args = [
        "--config", str(cfg_path),
        "--task", "walker2d",
        "--seeds", "0",
        "--perturbation-suite", "standard",
        "--eval-episodes", "1",
        "--max-eval-steps", "5",
        "--resume",
        "--output-dir", str(out_dir),
    ]
    assert run_bench.main(std_args) == 0
    assert std_calls == [0]

    # 2. Switching to --perturbation-suite faults invalidates the stale standard seed_0.json and forwards suite.
    suite_calls: list[tuple[int, str]] = []

    def _suite_fake_seed(
        task, dataset_ids, cfg, splits_cfg, seed, eval_episodes, max_eval_steps, uncertainty_source,
        max_episodes=None, perturbation_suite="standard",
    ):
        suite_calls.append((seed, perturbation_suite))
        p_names = [p.name for p in get_task_perturbations(task, perturbation_suite)]
        return {
            "seed": seed,
            "task": task,
            "env_id": "Walker2d-v5",
            "env_kwargs": {},
            "perturbation_suite": perturbation_suite,
            "methods": {
                "calibqd": {name: _dummy_summary(name, seed) for name in p_names},
                "bc_base": {name: _dummy_summary(name, seed) for name in p_names},
            },
        }

    monkeypatch.setattr(run_bench, "run_single_seed", _suite_fake_seed)
    fault_args = [
        "--config", str(cfg_path),
        "--task", "walker2d",
        "--seeds", "0",
        "--perturbation-suite", "faults",
        "--eval-episodes", "1",
        "--max-eval-steps", "5",
        "--resume",
        "--output-dir", str(out_dir),
    ]
    assert run_bench.main(fault_args) == 0
    assert suite_calls == [(0, "faults")]

    eff_meta = json.loads((out_dir / "walker2d" / "effective_config.json").read_text(encoding="utf-8"))
    seed0_meta = json.loads((out_dir / "walker2d" / "seed_0.json").read_text(encoding="utf-8"))
    results_meta = json.loads((out_dir / "walker2d" / "results.json").read_text(encoding="utf-8"))
    assert eff_meta["perturbation_suite"] == "faults"
    assert seed0_meta["perturbation_suite"] == "faults"
    assert results_meta["perturbation_suite"] == "faults"

    # Exact rerun with faults hits cache; switching to all invalidates cache and forwards "all".
    suite_calls.clear()
    assert run_bench.main(fault_args) == 0
    assert suite_calls == []

    all_args = [
        "--config", str(cfg_path),
        "--task", "walker2d",
        "--seeds", "0",
        "--perturbation-suite", "all",
        "--eval-episodes", "1",
        "--max-eval-steps", "5",
        "--resume",
        "--output-dir", str(out_dir),
    ]
    assert run_bench.main(all_args) == 0
    assert suite_calls == [(0, "all")]

    # 3. Verify run_single_seed evaluates the requested faults suite without heavy MuJoCo rollouts.
    monkeypatch.undo()
    eps = _make_dummy_episodes(18, length=10, state_dim=17, action_dim=6)
    small_cfg = CalibQDConfig(
        world_model=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2),
        conformal=ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=2, pac_delta=None),
        agent=AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=4, mppi_iterations=1),
        train=TrainConfig(
            epochs=1, steps_per_epoch=1, val_batches=1, batch_size=4,
            distill_epochs=1, distill_steps_per_epoch=1, distill_batch_size=4, device="cpu",
        ),
        qd=QDConfig(grid_dims=(4, 4), batch_size=4, num_emitters=1, iterations=1),
    )
    monkeypatch.setattr(run_bench, "load_minari_episodes", lambda **kw: (eps, "Walker2d-v5", {}))

    from calibqd.environments import RolloutSummary

    monkeypatch.setattr(
        run_bench,
        "evaluate_agent_in_env",
        lambda env_id, agent, pert, num_episodes, max_steps, seed, device, gamma=0.99, env_kwargs=None: RolloutSummary(
            perturbation=pert.name,
            episode_returns=(1.0,),
            mean_return=1.0,
            std_return=0.0,
            mean_step_ms=0.5,
            mode_counts={"system1": 1},
            s2_rate=0.0,
            niche_switch_rate=0.0,
            discounted_returns=(1.0,),
            mean_discounted_return=1.0,
            adapted_rate=0.0,
        ),
    )
    res = run_bench.run_single_seed(
        "walker2d", ["dummy"], small_cfg, {"train_frac": 0.67, "cal_frac": 0.17},
        seed=0, eval_episodes=1, max_eval_steps=5, uncertainty_source="max", perturbation_suite="faults",
    )
    assert res["perturbation_suite"] == "faults"
    expected_faults = {p.name for p in get_task_perturbations("walker2d", "faults")}
    assert set(res["methods"]["calibqd"]) == expected_faults


def test_mid_episode_mass_fault_preserves_mujoco_qpos() -> None:
    """Mid-episode mass scaling must sync MuJoCo constants without teleporting live data.qpos to qpos0."""
    from calibqd.environments import DynamicsPerturbation, make_perturbed_env

    pert = DynamicsPerturbation("sudden_mass_2.0x_t10", mass_scale=2.0, fault_onset_step=10)
    env = make_perturbed_env("Walker2d-v5", pert)
    try:
        env.reset(seed=0)
        unwrapped = env.env.unwrapped
        orig_mass = np.array(unwrapped.model.body_mass, copy=True)
        qpos0 = np.array(unwrapped.model.qpos0, copy=True)
        action = np.full(env.action_space.shape, 0.3, dtype=np.float32)
        for _ in range(10):
            env.step(action)
        qpos_before = np.array(unwrapped.data.qpos, copy=True)
        assert np.max(np.abs(qpos_before - qpos0)) > 0.01
        assert np.allclose(unwrapped.model.body_mass, orig_mass)
        # Step 10 (0-indexed) triggers mass_scale=2.0 mid-episode; qpos must remain continuous, not reset to qpos0.
        env.step(action)
        qpos_after = np.array(unwrapped.data.qpos, copy=True)
        assert np.allclose(unwrapped.model.body_mass, orig_mass * 2.0)
        assert np.max(np.abs(qpos_after - qpos_before)) < 0.5
    finally:
        env.close()


def test_stage_checkpoints_roundtrip_invalidation_and_cuda_graph_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 5-stage checkpoint caching/invalidation, compute_mc_returns parity, and bit-exact CUDA Graph parity."""
    import calibqd.agent as agent_mod
    import calibqd.qd as qd_mod
    from calibqd.agent import ResidualDynamicsAdapter, score_mppi_batch
    from calibqd.environments import RolloutSummary
    from calibqd.world_model import load_checkpoint

    # 1. Exact compute_mc_returns parity (scipy lfilter vs pure-Python recurrence) on truncated=False and True.
    rng = np.random.default_rng(1234)
    rews = rng.normal(1.0, 2.0, 200).astype(np.float32)
    for trunc in (False, True):
        rew64 = rews.astype(np.float64)
        running = (float(np.mean(rew64[-10:])) / 0.01) if trunc else 0.0
        ref = np.empty_like(rew64)
        for idx in range(rew64.shape[0] - 1, -1, -1):
            running = float(rew64[idx]) + 0.99 * running
            ref[idx] = running
        got = compute_mc_returns(rews, gamma=0.99, truncated=trunc)
        assert np.allclose(got, ref.astype(np.float32), atol=1e-5, rtol=0.0)

    # 2. All 5 DAG stage checkpoints in run_benchmark: cold save -> warm bit-exact load -> downstream invalidation.
    run_bench = _load_script_module("calibqd_test_run_bench_stage_ckpts", "scripts/run_benchmark.py")
    eps = _make_dummy_episodes(18, length=10, state_dim=17, action_dim=6)
    small_cfg = CalibQDConfig(
        world_model=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2),
        conformal=ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=2, pac_delta=None),
        agent=AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=4, mppi_iterations=1),
        train=TrainConfig(
            epochs=1, steps_per_epoch=1, val_batches=1, batch_size=4,
            distill_epochs=1, distill_steps_per_epoch=1, distill_batch_size=4, device="cpu",
        ),
        qd=QDConfig(grid_dims=(4, 4), batch_size=4, num_emitters=1, iterations=1, beta_val=0.5),
    )
    ckpt_dir = tmp_path / "checkpoints" / "seed_0"
    mirror_wm = tmp_path / "seed_0_world_model.pt"

    counters = {"wm": 0, "cal": 0, "bc": 0, "qd": 0, "dist": 0}
    for key, attr in (
        ("wm", "train_world_model"),
        ("cal", "fit_calibrators"),
        ("bc", "train_base_bc_policy"),
        ("qd", "evolve_repertoire"),
        ("dist", "distill_archive"),
    ):
        orig_fn = getattr(run_bench, attr)

        def _make_wrapper(name: str, fn):
            def _wrapped(*args, **kwargs):
                counters[name] += 1
                return fn(*args, **kwargs)
            return _wrapped

        monkeypatch.setattr(run_bench, attr, _make_wrapper(key, orig_fn))

    monkeypatch.setattr(run_bench, "load_minari_episodes", lambda **kw: (eps, "Walker2d-v5", {}))
    monkeypatch.setattr(run_bench, "STANDARD_PERTURBATIONS", (DynamicsPerturbation("nominal"),))

    def _deterministic_eval(env_id, agent, pert, num_episodes, max_steps, seed, device, gamma=0.99, env_kwargs=None):
        torch.manual_seed(seed)
        agent.reset_episode()
        act, _ = agent.act(torch.zeros(17, dtype=torch.float32, device=device))
        val = float(act.detach().cpu().sum().item())
        return RolloutSummary(pert.name, (val,), val, 0.0, 0.5, {"system1": 1}, 0.0, 0.0, (val,), val, 0.0)

    monkeypatch.setattr(run_bench, "evaluate_agent_in_env", _deterministic_eval)

    res_cold = run_bench.run_single_seed(
        "walker2d", ["dummy"], small_cfg, {"train_frac": 0.67, "cal_frac": 0.17},
        seed=0, eval_episodes=1, max_eval_steps=5, uncertainty_source="rms",
        checkpoint_dir=ckpt_dir, world_model_mirror_path=mirror_wm,
    )
    assert counters["wm"] == 1
    assert counters["cal"] == 1
    assert counters["bc"] == 2
    assert counters["qd"] == 1
    for fname in ("world_model.pt", "calibrators.json", "priors.pt", "archive.npz", "archive_meta.json", "actor.pt"):
        assert (ckpt_dir / fname).is_file(), f"Missing stage artifact {fname}"
    assert mirror_wm.is_file()
    # Flat mirror must stay directly readable by legacy load_checkpoint().
    wm_mirror = load_checkpoint(mirror_wm, torch.device("cpu"))
    assert wm_mirror.state_dim == 17
    assert wm_mirror.action_dim == 6
    cal_payload = json.loads((ckpt_dir / "calibrators.json").read_text(encoding="utf-8"))
    assert set(cal_payload["calibrators"]) == {"value", "state_delta", "max", "rms"}

    # Warm hit: zero training/calibration/BC/QD/distill calls and bit-identical controller actions.
    counters.update(wm=0, cal=0, bc=0, qd=0, dist=0)
    res_warm = run_bench.run_single_seed(
        "walker2d", ["dummy"], small_cfg, {"train_frac": 0.67, "cal_frac": 0.17},
        seed=0, eval_episodes=1, max_eval_steps=5, uncertainty_source="rms",
        checkpoint_dir=ckpt_dir, world_model_mirror_path=mirror_wm,
    )
    assert counters == {"wm": 0, "cal": 0, "bc": 0, "qd": 0, "dist": 0}
    assert res_cold["methods"] == res_warm["methods"]

    # Changing qd.beta_val invalidates Stages 4 & 5 while reusing Stages 2, 3a, and 3b.
    counters.update(wm=0, cal=0, bc=0, qd=0, dist=0)
    cfg_beta = replace(small_cfg, qd=replace(small_cfg.qd, beta_val=2.5))
    run_bench.run_single_seed(
        "walker2d", ["dummy"], cfg_beta, {"train_frac": 0.67, "cal_frac": 0.17},
        seed=0, eval_episodes=1, max_eval_steps=5, uncertainty_source="rms",
        checkpoint_dir=ckpt_dir, world_model_mirror_path=mirror_wm,
    )
    assert counters["wm"] == 0
    assert counters["cal"] == 0
    assert counters["bc"] == 0
    assert counters["qd"] == 1

    # 3. Bit-exact (0.0) CUDA Graph vs eager parity on score_mppi_batch and _rollout_candidates_in_world_model.
    if torch.cuda.is_available():
        cuda = torch.device("cuda")
        torch.manual_seed(55)
        wm_c = ValueEnsemble(
            8, 3, 2, aux_dim=2, config=WorldModelConfig(latent_dim=16, hidden_dim=32, ensemble_size=4, horizon=5, online_window=2)
        ).to(cuda)
        wm_c.eval()
        s_c = torch.randn(8, device=cuda)
        acts_c = torch.randn(16, 2, 3, device=cuda).clamp(-1.0, 1.0)
        desc_c = torch.rand(16, 2, device=cuda)
        prior_c = torch.zeros(2, 3, device=cuda)
        ag_cfg = AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=16, mppi_iterations=2)
        adapter_c = ResidualDynamicsAdapter(8, 3, buffer_size=16, min_steps=3, ridge_lambda=10.0, delta_std=wm_c.state_delta_anchor.delta_std)
        for _ in range(5):
            adapter_c.add(torch.randn(8, device=cuda), torch.randn(3, device=cuda), torch.randn(8, device=cuda) * 0.1, nom_delta=torch.randn(8, device=cuda) * 0.1, reward_residual=0.05)
        adapter_c.fit()

        with torch.no_grad():
            g_unadp = score_mppi_batch(wm_c, s_c, acts_c, desc_c, ag_cfg, adapted=False, action_prior=prior_c, action_prior_weight=10.0)
            g_adp = score_mppi_batch(wm_c, s_c, acts_c, desc_c, ag_cfg, residual_adapter=adapter_c, adapted=True, action_prior=prior_c, action_prior_weight=10.0)
            with monkeypatch.context() as mp:
                mp.setattr(agent_mod, "_can_use_cuda_graph", lambda *a, **kw: False)
                e_unadp = score_mppi_batch(wm_c, s_c, acts_c, desc_c, ag_cfg, adapted=False, action_prior=prior_c, action_prior_weight=10.0)
                e_adp = score_mppi_batch(wm_c, s_c, acts_c, desc_c, ag_cfg, residual_adapter=adapter_c, adapted=True, action_prior=prior_c, action_prior_weight=10.0)
        assert float((g_unadp - e_unadp).abs().max().item()) == 0.0
        assert float((g_adp - e_adp).abs().max().item()) == 0.0

        # QD rollout CUDAGraph (capture + replay) vs eager parity.
        spec_c = PolicySpec(latent_dim=16, hidden_dim=8, action_dim=3, residual_scale=0.5)
        base_c = BaseBCPolicy(16, 3, hidden_dim=32).to(cuda).eval()
        start_c = torch.randn(4, 8, device=cuda)
        sols_c = np.random.default_rng(55).normal(0.0, 0.25, size=(12, spec_c.param_dim))
        tdesc_c = get_tensor_descriptor_fn("walker2d")
        cal_c = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=2, pac_delta=None))
        cal_c.fit_horizon(5, np.linspace(0.0, 10.0, 12), np.linspace(0.0, 10.0, 12) + 0.5, np.full(12, 0.5))
        with torch.no_grad():
            z_start_c = wm_c.encode(start_c, detach=True)
        runner = qd_mod._RolloutGraphRunner(
            world_model=wm_c,
            combined_s=start_c,
            z_start=z_start_c,
            split_b=None,
            policy_spec=spec_c,
            horizon=5,
            descriptor_fn=tdesc_c,
            discount=0.99,
            track_delta_spread=True,
            base_policy=base_c,
            bp_dev=start_c.device,
            bp_dt=torch.float32,
            uses_raw_state=False,
        )
        # Call 1 captures graph; Call 2 exercises CUDAGraph replay.
        _ = qd_mod.evaluate_candidates_in_world_model(
            wm_c, cal_c, sols_c, start_c, spec_c, 5, tdesc_c,
            uncertainty_source="rms", gamma=0.99, require_state_anchor=True, base_policy=base_c, _graph_runner=runner,
        )
        assert not runner._disabled
        assert runner._graph is not None
        g_out = qd_mod.evaluate_candidates_in_world_model(
            wm_c, cal_c, sols_c, start_c, spec_c, 5, tdesc_c,
            uncertainty_source="rms", gamma=0.99, require_state_anchor=True, base_policy=base_c, _graph_runner=runner,
        )
        e_out = qd_mod.evaluate_candidates_in_world_model(
            wm_c, cal_c, sols_c, start_c, spec_c, 5, tdesc_c,
            uncertainty_source="rms", gamma=0.99, require_state_anchor=True, base_policy=base_c, _graph_runner=None,
        )
        for arr_g, arr_e in zip(g_out, e_out, strict=True):
            assert np.all(np.isfinite(arr_g))
            assert float(np.max(np.abs(arr_g - arr_e))) == 0.0


def test_run_ablations_end_to_end_stage_reuse_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify scripts/run_ablations.py reuses run_benchmark 5-stage checkpoints, emits valid schemas, and resumes."""
    import calibqd.environments as env_mod
    from calibqd.environments import RolloutSummary

    run_bench = _load_script_module("calibqd_test_bench_for_ab", "scripts/run_benchmark.py")
    run_ab = _load_script_module("calibqd_test_run_ablations", "scripts/run_ablations.py")

    eps = _make_dummy_episodes(24, length=10, state_dim=17, action_dim=6)
    small_cfg = CalibQDConfig(
        world_model=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2),
        conformal=ConformalConfig(alpha=0.10, num_strata=2, fallback_strata=1, min_stratum_episodes=2, pac_delta=0.10),
        agent=AgentConfig(online_window=2, residual_min_steps=2, mppi_horizon=2, mppi_samples=4, mppi_iterations=1),
        train=TrainConfig(
            epochs=1, steps_per_epoch=1, val_batches=1, batch_size=4,
            distill_epochs=1, distill_steps_per_epoch=1, distill_batch_size=4, device="cpu",
        ),
        qd=QDConfig(grid_dims=(4, 4), batch_size=4, num_emitters=1, iterations=1, beta_val=2.0),
    )
    splits_cfg = {"train_frac": 0.67, "cal_frac": 0.17, "test_frac": 0.16}
    cfg_path = tmp_path / "tiny_config.json"
    cfg_json = {
        **small_cfg.to_dict(),
        "datasets": {"walker2d": ["dummy"]},
        "splits": splits_cfg,
        "validation_thresholds": {"min_niche_return_gain": 0.15},
    }
    cfg_path.write_text(json.dumps(cfg_json), encoding="utf-8")

    bench_dir = tmp_path / "benchmarks_v2"
    ckpt_dir = bench_dir / "walker2d" / "checkpoints" / "seed_0"

    class _DummyActionSpace:
        def __init__(self, dim: int) -> None:
            self._rng = np.random.default_rng(0)
            self._dim = dim

        def sample(self) -> np.ndarray:
            return self._rng.uniform(-1.0, 1.0, size=self._dim).astype(np.float32)

    class _DummyEnv:
        def __init__(self, pert: DynamicsPerturbation) -> None:
            self._pert = pert
            self.action_space = _DummyActionSpace(6)
            self._step = 0
            self._state = np.zeros(17, dtype=np.float32)

        def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
            rng = np.random.default_rng(0 if seed is None else seed)
            self._step = 0
            self._state = rng.normal(0.0, 0.2, size=17).astype(np.float32)
            return self._state.copy(), {}

        def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
            self._step += 1
            scale = float(self._pert.mass_scale)
            self._state = self._state + 0.05 * scale + 0.02 * float(np.mean(action))
            terminated = self._pert.name == "knee_locked_0.0x" and self._step >= 4
            return self._state.copy(), 1.0 / scale, terminated, False, {}

        def close(self) -> None:
            pass

    monkeypatch.setattr(run_bench, "load_minari_episodes", lambda **kw: (eps, "Walker2d-v5", {}))
    monkeypatch.setattr(run_bench, "STANDARD_PERTURBATIONS", (DynamicsPerturbation("nominal"),))
    monkeypatch.setattr(
        run_bench,
        "evaluate_agent_in_env",
        lambda env_id, agent, pert, num_episodes, max_steps, seed, device, gamma=0.99, env_kwargs=None: RolloutSummary(
            pert.name, (1.0,), 1.0, 0.0, 0.2, {"system1": 1}, 0.0, 0.0, (1.0,), 1.0, 0.0
        ),
    )
    run_bench.run_single_seed(
        "walker2d", ["dummy"], small_cfg, splits_cfg,
        seed=0, eval_episodes=1, max_eval_steps=5, uncertainty_source="rms",
        checkpoint_dir=ckpt_dir,
    )
    # Write a minimal paired locked seed_0.json to exercise posthoc_switch paired comparisons.
    locked_perts = env_mod.get_task_perturbations("walker2d", suite="all")
    locked_seed0 = {
        "seed": 0,
        "task": "walker2d",
        "methods": {
            m: {
                p.name: {
                    "mean_return": 10.0 if p.name == "nominal" else 2.0,
                    "mean_step_ms": 0.5,
                    "s2_rate": 0.1,
                    "niche_switch_rate": 0.05,
                }
                for p in locked_perts
            }
            for m in ("calibqd", "bc_base", "direct_takeover", "soda_mpc_style")
        },
    }
    (bench_dir / "walker2d" / "seed_0.json").write_text(json.dumps(locked_seed0), encoding="utf-8")

    # Monkeypatch dataset loader & dummy MuJoCo-free env for run_ablations on CPU.
    monkeypatch.setattr(run_ab, "load_minari_episodes", lambda **kw: (eps, "Walker2d-v5", {}))
    monkeypatch.setattr(run_ab, "make_perturbed_env", lambda env_id, pert, seed=None, env_kwargs=None: _DummyEnv(pert))
    monkeypatch.setattr(env_mod, "make_perturbed_env", lambda env_id, pert, seed=None, env_kwargs=None: _DummyEnv(pert))

    # Strict checkpoint verification: missing world_model.pt must fail loudly (never silently retrain).
    missing_dir = tmp_path / "missing_bench"
    with pytest.raises(FileNotFoundError, match="Missing required checkpoint"):
        run_ab.main([
            "--ablations", "1.1",
            "--benchmark-dir", str(missing_dir),
            "--output-dir", str(tmp_path / "ablations_fail"),
            "--config", str(cfg_path),
            "--tasks", "walker2d",
            "--seeds", "0",
            "--probe-slices", "3",
        ])

    out_dir = tmp_path / "ablations"
    rc = run_ab.main([
        "--ablations", "1.1", "1.2", "1.3", "1.4", "posthoc_switch",
        "--benchmark-dir", str(bench_dir),
        "--output-dir", str(out_dir),
        "--config", str(cfg_path),
        "--tasks", "walker2d",
        "--seeds", "0",
        "--eval-episodes", "1",
        "--max-eval-steps", "6",
        "--top-elites-eval", "2",
        "--probe-slices", "3",
    ])
    assert rc == 0

    j11 = json.loads((out_dir / "calibration_4tasks.json").read_text(encoding="utf-8"))
    rms11 = j11["tasks"]["walker2d"]["aggregated"]["rms"]
    assert "raw_gaussian_90_cov" in rms11
    assert "pac_simultaneous_ge_90" in rms11
    assert "ci95" in rms11["pac_min_stratum_cov"]
    s0_rms = j11["tasks"]["walker2d"]["per_seed"]["0"]["sources"]["rms"]
    assert set(s0_rms["pac_conformal"]["per_stratum"]["0"]) == {"coverage", "k", "n", "ci95"}

    j12 = json.loads((out_dir / "decoupled_prior.json").read_text(encoding="utf-8"))
    assert set(j12["tasks"]["walker2d"]["variants"]) == {"coupled_narrow", "coupled_broad", "decoupled_calibqd"}
    assert "paired_vs_decoupled_calibqd" in j12["tasks"]["walker2d"]["variants"]["coupled_narrow"]["aggregated"]

    j13 = json.loads((out_dir / "horizon_and_beta.json").read_text(encoding="utf-8"))
    assert set(j13["spread_modes"]) == {"all_latent", "all_state_anchored", "horizon_matched"}
    assert set(j13["beta_val_sweep"]) == {"1.0", "1.5", "2.0", "2.5", "3.0"}
    assert "h25_val_ref" in j13["spread_modes"]["all_state_anchored"]["per_seed"]["0"]

    j14 = json.loads((out_dir / "adapted_niche_scoring.json").read_text(encoding="utf-8"))
    assert set(j14["tasks"]["walker2d"]["eta_sweep"]) == {"0.0", "0.1", "0.25", "0.5", "1.0"}
    knee_e0 = j14["tasks"]["walker2d"]["eta_sweep"]["0.0"]["per_seed"]["0"]["per_condition"]["knee_locked_0.0x"]
    assert knee_e0["mean_episode_length"] == 4.0
    assert knee_e0["crash_rate"] == 1.0
    assert (knee_e0["switched_crash_rate"] is None) if knee_e0["switched_episodes"] == 0 else (knee_e0["switched_crash_rate"] is not None)

    jph = json.loads((out_dir / "posthoc_switch_gate.json").read_text(encoding="utf-8"))
    assert jph["posthoc_diagnostic"] is True
    assert jph["switch_margin"] == pytest.approx(1e-6)
    w2d_ph = jph["tasks"]["walker2d"]["aggregated"]
    assert len(w2d_ph["per_condition"]) == len(locked_perts)
    assert "paired_vs_locked_calibqd" in w2d_ph
    assert "all_shift_mean_norm" in jph["pooled_cross_task"]

    # Direct non-empty elites regression check for _evaluate_distill_val_mse (both raw-state and latent priors).
    ctx0 = run_ab.load_seed_context(
        task="walker2d",
        dataset_ids=["dummy"],
        cfg=small_cfg,
        splits_cfg=splits_cfg,
        seed=0,
        benchmark_dir=bench_dir,
        dataset_cache_dir=None,
    )
    wm0 = run_ab.require_stage2_world_model(ctx0, torch.device("cpu"))
    nom_bp, prior_bp = run_ab.require_stage3b_priors(ctx0, torch.device("cpu"))
    fake_sols = np.zeros((2, ctx0.policy_spec.param_dim), dtype=np.float64)
    fake_descs = np.array([[0.2, 0.3], [0.7, 0.8]], dtype=np.float64)
    fake_states = torch.zeros((20, ctx0.state_dim), dtype=torch.float32)
    for bp in (nom_bp, prior_bp):
        test_actor = LatentActor(
            small_cfg.world_model.latent_dim, ctx0.desc_dim, ctx0.action_dim, 16, base_policy=bp
        )
        mse = run_ab._evaluate_distill_val_mse(
            test_actor, wm0, fake_sols, fake_descs, fake_states, ctx0.policy_spec, seed=0, base_policy=bp
        )
        assert mse is not None
        assert np.isfinite(mse)
        assert mse >= 0.0

    # Warm --resume must skip all work (0 evolve_repertoire / distill_archive calls).
    calls = {"qd": 0, "dist": 0}
    monkeypatch.setattr(run_ab, "evolve_repertoire", lambda *a, **kw: calls.__setitem__("qd", calls["qd"] + 1))
    monkeypatch.setattr(run_ab, "distill_archive", lambda *a, **kw: calls.__setitem__("dist", calls["dist"] + 1))
    rc_resume = run_ab.main([
        "--ablations", "1.1", "1.2", "1.3", "1.4", "posthoc_switch",
        "--benchmark-dir", str(bench_dir),
        "--output-dir", str(out_dir),
        "--config", str(cfg_path),
        "--tasks", "walker2d",
        "--seeds", "0",
        "--eval-episodes", "1",
        "--max-eval-steps", "6",
        "--top-elites-eval", "2",
        "--probe-slices", "3",
        "--resume",
    ])
    assert rc_resume == 0
    assert calls == {"qd": 0, "dist": 0}



