"""End-to-end integration tests covering data splits, training, QD, MuJoCo perturbations, and CLI."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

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
    assert spec is not None and spec.loader is not None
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
