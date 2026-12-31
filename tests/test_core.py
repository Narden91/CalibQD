"""Focused math and algorithm tests for CalibQD core modules (zero MuJoCo required)."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

import calibqd.baselines as baselines_mod
from calibqd import (
    AgentConfig,
    AlwaysOnMPCBaseline,
    BaseBCPolicy,
    CalibQDConfig,
    ConformalConfig,
    DualProcessAgent,
    DynamicsPerturbation,
    Episode,
    FastHorizonSampler,
    LatentActor,
    MondrianEnsembleCalibrator,
    MondrianTable,
    MultiPolicyRouterBaseline,
    PerturbedMuJoCoWrapper,
    PolicySpec,
    QDConfig,
    ResidualDynamicsAdapter,
    SingleElitePolicyAgent,
    TrainConfig,
    UnadaptedOOSMPPIBaseline,
    UncertaintyCMAMAE,
    ValueEnsemble,
    WorldModelConfig,
    batched_policy_actions,
    compute_bc_descriptor,
    compute_mc_returns,
    distill_archive,
    evaluate_candidates_in_world_model,
    evaluate_policies_imagined_return,
    evolve_repertoire,
    get_tensor_descriptor_fn,
    sample_calibration_slices,
    sample_initial_states,
    sample_uniform_state_actions,
    sample_uniform_states,
    score_lcb,
    score_mppi_batch,
    select_ucb_index,
    single_policy_action,
    train_base_bc_policy,
)
from calibqd.datasets import filter_top_return_episodes, sample_mixed_states
from calibqd.environments import get_task_perturbations


@pytest.mark.parametrize(
    ("num_cal", "expected_strata"),
    [
        (400, 4),
        (135, 3),
    ],
)
def test_mondrian_calibrator_coverage_and_stratum_pooling(
    num_cal: int,
    expected_strata: int,
) -> None:
    rng = np.random.default_rng(7)
    alpha = 0.10
    calibrator = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=alpha, num_strata=4, fallback_strata=3, min_stratum_episodes=40)
    )

    def sample_episodes(n: int, horizon_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = rng.uniform(0.0, 100.0, size=n)
        raw_spread = rng.uniform(0.1, 0.4, size=n)
        # Heteroscedastic error: high-return strata suffer sharper scale mismatch (~8x vs ~2x).
        true_multiplier = horizon_scale * (2.0 + 0.06 * preds)
        noise = rng.normal(0.0, raw_spread * true_multiplier)
        return preds, preds + noise, raw_spread

    cal_w = sample_episodes(num_cal, horizon_scale=1.0)
    cal_h = sample_episodes(num_cal, horizon_scale=3.0)
    calibrator.fit({5: cal_w, 25: cal_h})

    assert calibrator.get_table(5).num_strata == expected_strata
    assert calibrator.get_table(25).num_strata == expected_strata
    assert min(calibrator.get_table(5).stratum_counts) >= 40
    # Longer H=25 horizon must produce strictly larger scale factors than w=5.
    assert np.all(calibrator.get_table(25).scales > calibrator.get_table(5).scales)

    # Finite-sample split-conformal coverage holds marginally over (D_cal, test); check 60 splits.
    stratum_covs: dict[int, list[float]] = {g: [] for g in range(expected_strata)}
    for _ in range(60):
        trial_cal = MondrianEnsembleCalibrator(
            ConformalConfig(alpha=alpha, num_strata=4, fallback_strata=3, min_stratum_episodes=40)
        )
        trial_cal.fit_horizon(5, *sample_episodes(num_cal, horizon_scale=1.0))
        test_w = sample_episodes(500, horizon_scale=1.0)
        for g, cov in trial_cal.stratum_coverage(5, *test_w).items():
            stratum_covs[g].append(cov)

    for cov_list in stratum_covs.values():
        assert float(np.mean(cov_list)) >= 1.0 - alpha - 0.015

    with pytest.raises(ValueError, match="Need at least 120"):
        calibrator.fit_horizon(5, *sample_episodes(100, horizon_scale=1.0))


def test_lcb_and_umax_archive_admission_blocks_hallucinations() -> None:
    cfg = QDConfig(
        grid_dims=(4, 4),
        desc_ranges=((0.0, 1.0), (0.0, 1.0)),
        beta_val=2.0,
        beta_desc=0.5,
        batch_size=8,
        num_emitters=1,
    )
    qd = UncertaintyCMAMAE(solution_dim=4, u_max=1.0, config=cfg, threshold_min=-100.0, seed=11)
    solutions = qd.ask()
    n = solutions.shape[0]

    # Half of candidates have huge hallucinated returns (999.0) but uncertainty above u_max (5.0).
    mean_returns = np.array([999.0 if i % 2 == 0 else 10.0 + i for i in range(n)], dtype=np.float64)
    cal_u = np.array([5.0 if i % 2 == 0 else 0.5 for i in range(n)], dtype=np.float64)
    desc_spread = np.full((n, 2), 0.2, dtype=np.float64)
    descriptors = np.column_stack([np.linspace(0.1, 0.9, n), np.linspace(0.1, 0.9, n)])

    expected_lcb = score_lcb(mean_returns, cal_u, desc_spread, cfg.beta_val, cfg.beta_desc)
    summary = qd.tell_scored(mean_returns, descriptors, cal_u, desc_spread)

    assert summary.rejected_by_umax == n // 2
    assert summary.admitted_candidates == n - (n // 2)

    _, _, stored_obj = qd.elites()
    assert stored_obj.size > 0
    # Zero hallucinated high-return solutions may enter the archive.
    assert np.all(stored_obj < 100.0)
    admissible_lcb = expected_lcb[cal_u <= 1.0]
    assert np.isclose(np.max(stored_obj), np.max(admissible_lcb), atol=1e-6)


def test_residual_adapter_and_agent_recover_shifted_dynamics() -> None:
    torch.manual_seed(13)
    state_dim, action_dim, desc_dim = 4, 2, 2
    adapter = ResidualDynamicsAdapter(
        state_dim=state_dim, action_dim=action_dim, buffer_size=48, min_steps=10, ridge_lambda=1e-4
    )

    # True shifted dynamics differ from nominal by a known mass/gain change (A_shift, B_shift).
    a_shift = torch.tensor(
        [
            [-0.15, 0.05, 0.0, 0.0],
            [0.0, -0.20, 0.05, 0.0],
            [0.0, 0.0, -0.10, 0.05],
            [0.05, 0.0, 0.0, -0.12],
        ],
        dtype=torch.float32,
    )
    b_shift = torch.tensor([[0.4, 0.0], [0.0, 0.4], [-0.2, 0.1], [0.1, -0.3]], dtype=torch.float32)

    # Fewer than min_steps transitions must shrink cleanly to zero correction.
    probe_s = torch.randn(state_dim)
    probe_a = torch.randn(action_dim)
    for _ in range(5):
        s = torch.randn(state_dim)
        a = torch.randn(action_dim)
        adapter.add(s, a, s @ a_shift.T + a @ b_shift.T)
    assert not adapter.fit()
    assert torch.allclose(adapter.predict_correction(probe_s, probe_a), torch.zeros(state_dim))

    # Fill buffer to 48 real transitions and check > 95% error reduction on unseen states.
    for _ in range(43):
        s = torch.randn(state_dim)
        a = torch.randn(action_dim)
        adapter.add(s, a, s @ a_shift.T + a @ b_shift.T)
    assert adapter.fit()

    test_s = torch.randn(32, state_dim)
    test_a = torch.randn(32, action_dim)
    true_res = test_s @ a_shift.T + test_a @ b_shift.T
    pred_res = adapter.predict_correction(test_s, test_a)
    unadapted_mse = float(torch.mean(true_res ** 2).item())
    adapted_mse = float(torch.mean((true_res - pred_res) ** 2).item())
    assert adapted_mse < 0.01 * unadapted_mse

    # End-to-end smoke check of DualProcessAgent without MuJoCo.
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(latent_dim=16, hidden_dim=32, ensemble_size=3, horizon=5, online_window=2),
    )
    actor = LatentActor(latent_dim=16, desc_dim=desc_dim, action_dim=action_dim, hidden_dim=32)
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, min_stratum_episodes=40))
    rng = np.random.default_rng(13)
    dummy_p = rng.uniform(0.0, 10.0, size=160)
    cal.fit_horizon(2, dummy_p, dummy_p + rng.normal(0.0, 0.1, size=160), np.full(160, 0.05))
    agent = DualProcessAgent(
        actor=actor,
        world_model=wm,
        calibrator=cal,
        archive_descriptors=torch.tensor([[0.2, 0.2], [0.8, 0.8]], dtype=torch.float32),
        config=AgentConfig(online_window=2, mppi_horizon=3, mppi_samples=16, mppi_iterations=2),
    )
    action, info = agent.act(torch.zeros(state_dim))
    assert action.shape == (action_dim,)
    assert info.mode == "system1"


def test_input_validation_and_readonly_conformal_tables() -> None:
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, min_stratum_episodes=40))
    rng = np.random.default_rng(17)
    preds = rng.uniform(0.0, 10.0, size=160)
    targets = preds + rng.normal(0.0, 0.1, size=160)
    spreads = np.full(160, 0.1)

    with pytest.raises(ValueError, match="horizon must be >= 1"):
        cal.fit_horizon(0, preds, targets, spreads)
    with pytest.raises(ValueError, match="value_ref_scale"):
        cal.fit_horizon(5, preds, targets, spreads, value_ref_scale=float("nan"))

    table = cal.fit_horizon(5, preds, targets, spreads)
    with pytest.raises(ValueError, match="read-only"):
        table.scales[0] = 0.0

    adapter = ResidualDynamicsAdapter(state_dim=3, action_dim=2, buffer_size=16, min_steps=4)
    with pytest.raises(ValueError, match="finite"):
        adapter.add(torch.tensor([1.0, float("nan"), 0.0]), torch.zeros(2), torch.zeros(3))

    wm = ValueEnsemble(
        state_dim=3,
        action_dim=2,
        desc_dim=2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=5, online_window=5),
    )
    actor = LatentActor(latent_dim=8, desc_dim=2, action_dim=2, hidden_dim=16)
    agent = DualProcessAgent(
        actor=actor,
        world_model=wm,
        calibrator=cal,
        archive_descriptors=torch.tensor([[0.2, 0.2], [0.8, 0.8]], dtype=torch.float32),
        config=AgentConfig(online_window=5),
    )
    with pytest.raises(ValueError, match="initial_niche"):
        agent.reset_episode(initial_niche=2)

    with pytest.raises(ValueError, match="desc_ranges"):
        QDConfig(grid_dims=(4,), desc_ranges=((1.0, 0.0),))


def test_calibration_slices_and_sampler_respect_custom_gamma() -> None:
    gamma = 0.90
    length = 10
    rewards = np.ones(length, dtype=np.float32)
    mc = compute_mc_returns(rewards, gamma=gamma, truncated=True)
    ep = Episode(
        states=np.zeros((length, 4), dtype=np.float32),
        actions=np.zeros((length, 2), dtype=np.float32),
        rewards=rewards,
        next_states=np.zeros((length, 4), dtype=np.float32),
        dones=np.array([False] * (length - 1) + [True], dtype=bool),
        mc_returns=mc,
        descriptor=np.array([0.5, 0.5], dtype=np.float32),
        aux_targets=np.zeros((length, 2), dtype=np.float32),
        episode_id="trunc_gamma_090",
    )
    expected_tail = 1.0 / (1.0 - gamma)

    slices = sample_calibration_slices(
        [ep],
        horizon=length,
        rng=np.random.default_rng(0),
        device=torch.device("cpu"),
        start_at_zero=True,
        gamma=gamma,
    )
    assert np.isclose(float(slices["mc_returns"][0, -1].item()), expected_tail, atol=1e-4)

    sampler = FastHorizonSampler([ep], horizon=length, device=torch.device("cpu"), seed=0, gamma=gamma)
    batch = sampler.sample(2)
    assert np.isclose(float(batch["mc_returns"][0, -1].item()), expected_tail, atol=1e-4)


def test_controllers_dtype_device_and_residual_adapter_shapes() -> None:
    torch.manual_seed(21)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim,
            hidden_dim=16,
            ensemble_size=2,
            horizon=3,
            online_window=2,
            use_state_delta_anchor=True,
        ),
    )
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, min_stratum_episodes=40))
    rng = np.random.default_rng(21)
    p = rng.uniform(0.0, 5.0, size=160)
    cal.fit_horizon(2, p, p + rng.normal(0.0, 0.1, size=160), np.full(160, 0.1))

    spec = PolicySpec(latent_dim=latent_dim, hidden_dim=4, action_dim=action_dim, residual_scale=0.5)
    base_policy = BaseBCPolicy(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=16).to(dtype=torch.float64)
    actor = LatentActor(
        latent_dim=latent_dim, desc_dim=desc_dim, action_dim=action_dim, hidden_dim=16, base_policy=base_policy
    ).to(dtype=torch.float64)

    descs = torch.tensor([[0.2, 0.2], [0.8, 0.8]], dtype=torch.float32)
    sols = torch.zeros((2, spec.param_dim), dtype=torch.float32)
    agent_cfg = AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=6, mppi_iterations=2)

    controllers = [
        DualProcessAgent(actor, wm, cal, descs, agent_cfg, uncertainty_source="max"),
        AlwaysOnMPCBaseline(wm, descs[0], agent_cfg, adapt_residual=True),
        SingleElitePolicyAgent(wm, sols[0], spec, niche_index=0, base_policy=base_policy),
        MultiPolicyRouterBaseline(wm, sols, descs, spec, cal, agent_cfg, allow_system2=True, base_policy=base_policy),
    ]
    s64 = torch.zeros(state_dim, dtype=torch.float64)
    a64 = torch.zeros(action_dim, dtype=torch.float64)
    ns64 = torch.ones(state_dim, dtype=torch.float64) * 0.1
    for ctrl in controllers:
        ctrl.reset_episode()
        act, _ = ctrl.act(s64)
        assert act.shape == (action_dim,)
        assert torch.all(torch.isfinite(act))
        ctrl.observe_transition(s64, a64, 1.0, ns64)
        assert next(actor.parameters()).dtype == torch.float64
        assert next(base_policy.parameters()).dtype == torch.float64

    # Check batched_policy_actions / single_policy_action / LatentActor cross-dtype & empty-batch rollout guards.
    z32 = torch.zeros((2, latent_dim), dtype=torch.float32)
    assert batched_policy_actions(sols, z32, spec, base_policy=base_policy).shape == (2, action_dim)
    assert single_policy_action(sols[0], z32[:1], spec, base_policy=base_policy).shape == (1, action_dim)
    assert next(base_policy.parameters()).dtype == torch.float64
    base_pol_f32 = BaseBCPolicy(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=16)
    actor_f64_mixed = LatentActor(
        latent_dim=latent_dim, desc_dim=desc_dim, action_dim=action_dim, hidden_dim=16, base_policy=base_pol_f32
    ).to(dtype=torch.float64)
    base_pol_f32.to(dtype=torch.float32)
    out_f64 = actor_f64_mixed(
        torch.zeros((2, latent_dim), dtype=torch.float64),
        torch.zeros((2, desc_dim), dtype=torch.float64),
    )
    assert out_f64.dtype == torch.float64
    assert torch.all(torch.isfinite(out_f64))
    assert next(base_pol_f32.parameters()).dtype == torch.float32
    empty_act = batched_policy_actions(torch.empty((0, spec.param_dim)), torch.empty((0, latent_dim)), spec)
    assert empty_act.shape == (0, action_dim)
    with pytest.raises(ValueError, match="start_states"):
        evaluate_candidates_in_world_model(
            wm, cal, sols.numpy(), torch.empty((0, state_dim)), spec, horizon=2, descriptor_fn=lambda s, a: s[..., :2]
        )
    with pytest.raises(ValueError, match="solutions"):
        evaluate_policies_imagined_return(
            wm, np.empty((0, spec.param_dim)), torch.zeros((1, state_dim)), spec, horizon=2, descriptor_fn=lambda s, a: s[..., :2]
        )

    if torch.cuda.is_available():
        wm_cuda = ValueEnsemble(
            state_dim=state_dim,
            action_dim=action_dim,
            desc_dim=desc_dim,
            config=WorldModelConfig(
                latent_dim=latent_dim,
                hidden_dim=16,
                ensemble_size=2,
                horizon=3,
                online_window=2,
                use_state_delta_anchor=True,
            ),
        ).cuda()
        for ctrl in (
            DualProcessAgent(actor, wm_cuda, cal, descs, agent_cfg, uncertainty_source="max"),
            AlwaysOnMPCBaseline(wm_cuda, descs[0], agent_cfg, adapt_residual=True),
            SingleElitePolicyAgent(wm_cuda, sols[0], spec, base_policy=base_policy),
            MultiPolicyRouterBaseline(wm_cuda, sols, descs, spec, cal, agent_cfg, allow_system2=True, base_policy=base_policy),
        ):
            act, _ = ctrl.act(s64)
            assert act.device.type == "cuda"
            assert act.shape == (action_dim,)
            assert torch.all(torch.isfinite(act))
            ctrl.observe_transition(s64, a64, 1.0, ns64)
            assert next(actor.parameters()).device.type == "cpu"
            assert next(base_policy.parameters()).device.type == "cpu"

    # ResidualDynamicsAdapter: 1D, 2D, 3D inputs and wrong-dim add() ValueError.
    adapter = ResidualDynamicsAdapter(state_dim=state_dim, action_dim=action_dim, buffer_size=16, min_steps=4)
    for _ in range(5):
        adapter.add(torch.randn(state_dim), torch.randn(action_dim), torch.randn(state_dim) * 0.05)
    assert adapter.fit()
    assert adapter.predict_correction(torch.zeros(state_dim), torch.zeros(action_dim)).shape == (state_dim,)
    assert adapter.predict_correction(torch.zeros(4, state_dim), torch.zeros(4, action_dim)).shape == (4, state_dim)
    corr_3d = adapter.predict_correction(torch.zeros(2, 3, state_dim), torch.zeros(2, 3, action_dim))
    assert corr_3d.shape == (2, 3, state_dim)
    assert torch.all(torch.isfinite(corr_3d))
    with pytest.raises(ValueError, match="elements"):
        adapter.add(torch.zeros(state_dim + 1), torch.zeros(action_dim), torch.zeros(state_dim))
    with pytest.raises(ValueError, match="elements"):
        adapter.add(torch.zeros(state_dim), torch.zeros(action_dim + 1), torch.zeros(state_dim))


def test_uncertainty_cma_mae_and_config_nonfinite_validation(tmp_path) -> None:
    cfg = QDConfig(grid_dims=(4, 4), desc_ranges=((0.0, 1.0), (0.0, 1.0)), batch_size=6, num_emitters=1)
    qd = UncertaintyCMAMAE(solution_dim=4, u_max=1.0, config=cfg, threshold_min=-10.0, seed=5)
    sols = qd.ask()
    n = sols.shape[0]
    assert n >= 4

    mean_returns = np.full(n, 5.0, dtype=np.float64)
    cal_u = np.full(n, 0.5, dtype=np.float64)
    desc_spread = np.full((n, 2), 0.1, dtype=np.float64)
    descriptors = np.column_stack([np.linspace(0.2, 0.8, n), np.linspace(0.2, 0.8, n)])

    # Inject NaN/Inf across each input on candidates with cal_u <= u_max.
    mean_returns[0] = np.nan
    desc_spread[1, 0] = np.inf
    descriptors[2, 1] = np.nan

    summary = qd.tell_scored(mean_returns, descriptors, cal_u, desc_spread)
    assert summary.rejected_by_umax == 3
    assert summary.admitted_candidates == n - 3
    assert np.all(np.isfinite(qd.ask()))

    for bad_ctor in (
        lambda: QDConfig(beta_val=float("nan")),
        lambda: QDConfig(learning_rate=float("inf")),
        lambda: AgentConfig(tau_oos_multiplier=float("nan")),
        lambda: AgentConfig(ucb_beta_val=float("nan")),
        lambda: TrainConfig(lr=float("nan")),
        lambda: PolicySpec(8, 4, 2, action_scale=float("nan")),
        lambda: DynamicsPerturbation("bad", mass_scale=float("nan")),
    ):
        with pytest.raises(ValueError, match="finite"):
            bad_ctor()

    for bad_json, match_pat in (
        ('{"qd": {"beta_val": NaN}}', "Non-finite"),
        ('{"qd": null}', "JSON object"),
        ('{"seed": true}', "must be an integer"),
    ):
        p = tmp_path / "bad_cfg.json"
        p.write_text(bad_json, encoding="utf-8")
        with pytest.raises(ValueError, match=match_pat):
            CalibQDConfig.from_json(p)


def test_upfront_contracts_and_online_nonfinite_guards() -> None:
    rng = np.random.default_rng(31)
    with pytest.raises(ValueError, match="non-empty"):
        sample_uniform_states([], 4, rng)
    with pytest.raises(ValueError, match="non-empty"):
        sample_uniform_state_actions([], 4, rng)
    with pytest.raises(ValueError, match="non-empty"):
        sample_initial_states([], 4, rng)

    ep = Episode(
        states=np.zeros((6, 4), dtype=np.float32),
        actions=np.zeros((6, 2), dtype=np.float32),
        rewards=np.ones(6, dtype=np.float32),
        next_states=np.zeros((6, 4), dtype=np.float32),
        dones=np.array([False] * 5 + [True], dtype=bool),
        mc_returns=compute_mc_returns(np.ones(6, dtype=np.float32), gamma=0.99),
        descriptor=np.array([0.5, 0.5], dtype=np.float32),
        aux_targets=np.zeros((6, 2), dtype=np.float32),
        episode_id="ep_contract",
    )
    with pytest.raises(ValueError, match="max_states"):
        sample_uniform_states([ep], 0, rng)

    wm = ValueEnsemble(
        state_dim=4,
        action_dim=2,
        desc_dim=2,
        aux_dim=2,
        config=WorldModelConfig(
            latent_dim=8,
            hidden_dim=16,
            ensemble_size=2,
            horizon=3,
            online_window=2,
            use_state_delta_anchor=False,
        ),
    )
    with pytest.raises(ValueError, match="states must have shape"):
        wm.compute_loss(
            torch.zeros(2, 3, 4),
            torch.zeros(2, 3, 2),
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(2, 3, 2),
            torch.zeros(2, 2),
        )
    with pytest.raises(ValueError, match="rewards must have shape"):
        wm.compute_loss(
            torch.zeros(2, 4, 4),
            torch.zeros(2, 3, 2),
            torch.zeros(2, 2),
            torch.zeros(2, 3),
            torch.zeros(2, 3, 2),
            torch.zeros(2, 2),
        )
    with pytest.raises(ValueError, match="states must have shape"):
        train_base_bc_policy(wm, torch.empty((0, 4)), torch.empty((0, 2)))
    with pytest.raises(ValueError, match="actions must have shape"):
        train_base_bc_policy(wm, torch.zeros((4, 4)), torch.zeros((3, 2)))

    spec = PolicySpec(latent_dim=8, hidden_dim=4, action_dim=2)
    actor64 = LatentActor(latent_dim=8, desc_dim=2, action_dim=2, hidden_dim=16).to(dtype=torch.float64)
    sols = np.zeros((2, spec.param_dim), dtype=np.float32)
    descs_np = np.array([[0.2, 0.2], [0.8, 0.8]], dtype=np.float32)
    distill_hist = distill_archive(
        actor64,
        wm,
        sols,
        descs_np,
        torch.zeros((8, 4), dtype=torch.float32),
        spec,
        TrainConfig(distill_epochs=1, distill_steps_per_epoch=2, distill_batch_size=4),
        seed=1,
    )
    assert np.all(np.isfinite(distill_hist["val_mse"]))
    with pytest.raises(ValueError, match="elite_solutions"):
        distill_archive(actor64, wm, np.zeros((2, spec.param_dim + 1)), descs_np, torch.zeros((4, 4)), spec, TrainConfig())
    with pytest.raises(ValueError, match="elite_descriptors"):
        distill_archive(actor64, wm, sols, np.zeros((2, 3)), torch.zeros((4, 4)), spec, TrainConfig())
    with pytest.raises(ValueError, match="states must have shape"):
        distill_archive(actor64, wm, sols, descs_np, torch.zeros((4, 5)), spec, TrainConfig())

    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, min_stratum_episodes=40))
    p = rng.uniform(0.0, 5.0, size=160)
    cal.fit_horizon(2, p, p + rng.normal(0.0, 0.1, size=160), np.full(160, 0.1))
    descs_t = torch.tensor(descs_np)
    agent_cfg = AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=4, mppi_iterations=1)

    with pytest.raises(ValueError, match="state_delta_anchor"):
        DualProcessAgent(actor64, wm, cal, descs_t, agent_cfg, uncertainty_source="max")
    with pytest.raises(ValueError, match="state_delta_anchor"):
        MultiPolicyRouterBaseline(wm, sols, descs_np, spec, cal, agent_cfg, uncertainty_source="state_delta")
    with pytest.raises(ValueError, match="finite"):
        DualProcessAgent(actor64, wm, cal, torch.tensor([[0.2, float("nan")]]), agent_cfg)
    with pytest.raises(ValueError, match="finite"):
        MultiPolicyRouterBaseline(wm, sols, np.array([[0.2, np.inf], [0.8, 0.8]]), spec, cal, agent_cfg)

    # Non-finite guards in act() and observe_transition() including when residual_adapter is None.
    unadapted = UnadaptedOOSMPPIBaseline(actor64, wm, cal, descs_t, agent_cfg)
    router_no_s2 = MultiPolicyRouterBaseline(wm, sols, descs_np, spec, cal, agent_cfg, allow_system2=False)
    always_on_no_adapt = AlwaysOnMPCBaseline(wm, descs_t[0], agent_cfg, adapt_residual=False)
    assert always_on_no_adapt.residual_adapter is None
    assert router_no_s2.residual_adapter is None
    assert not unadapted._use_residual_adapter

    s_ok = torch.zeros(4)
    a_ok = torch.zeros(2)
    s_nan = torch.tensor([0.0, float("nan"), 0.0, 0.0])
    a_inf = torch.tensor([float("inf"), 0.0])
    for ctrl in (
        unadapted,
        router_no_s2,
        always_on_no_adapt,
        SingleElitePolicyAgent(wm, sols[0], spec),
    ):
        with pytest.raises(ValueError, match="finite"):
            ctrl.act(s_nan)
        if not isinstance(ctrl, SingleElitePolicyAgent):
            with pytest.raises(ValueError, match="finite"):
                ctrl.observe_transition(s_ok, a_ok, float("nan"), s_ok)
            with pytest.raises(ValueError, match="finite"):
                ctrl.observe_transition(s_ok, a_inf, 1.0, s_ok)
            with pytest.raises(ValueError, match="finite"):
                ctrl.observe_transition(s_ok, a_ok, 1.0, s_nan)


def test_zero_penalty_with_inf_uncertainty_and_nan_umax() -> None:
    # Regression for 0.0 * inf -> NaN in score_lcb (breaking unpenalized=True with inf conformal scales).
    lcb = score_lcb(
        np.array([10.0, 20.0]),
        np.array([math.inf, 0.5]),
        np.array([[math.inf, 0.1], [0.1, 0.1]]),
        beta_val=0.0,
        beta_desc=0.0,
    )
    assert np.allclose(lcb, [10.0, 20.0])

    wm = ValueEnsemble(
        4,
        2,
        2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=2, online_window=1),
    )
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=2)
    )
    cal.fit_horizon(2, np.array([1.0, 2.0]), np.array([1.5, 2.5]), np.array([0.1, 0.1]))
    assert math.isinf(cal.get_table(2).scales[0])

    spec = PolicySpec(latent_dim=8, hidden_dim=4, action_dim=2)
    _, hist = evolve_repertoire(
        wm,
        cal,
        torch.zeros((2, 4)),
        spec,
        get_tensor_descriptor_fn("walker2d"),
        QDConfig(grid_dims=(4, 4), batch_size=6, num_emitters=1, iterations=2),
        horizon=2,
        seed=0,
        unpenalized=True,
        require_state_anchor=True,
    )
    assert hist["num_elites"] > 0

    # Regression for 0.0 * inf -> NaN in select_ucb_index (argmax selecting inf-uncertainty option).
    cfg = AgentConfig(online_window=2, ucb_beta_val=0.0, ucb_kappa=0.5)
    idx, _ = select_ucb_index(
        np.array([100.0, -50.0, 10.0]),
        np.array([0.1, math.inf, 0.2]),
        np.zeros(3, dtype=np.float64),
        step=0,
        config=cfg,
        tau_oos=None,
    )
    assert idx == 0

    with pytest.raises(ValueError, match="u_max"):
        UncertaintyCMAMAE(solution_dim=4, u_max=float("nan"))


@pytest.mark.parametrize("bad_delta", [0.0, -0.05, 1.0, 1.2, float("nan"), float("inf")])
def test_pac_beta_binomial_invalid_delta(bad_delta: float) -> None:
    with pytest.raises(ValueError, match="pac_delta"):
        ConformalConfig(alpha=0.10, pac_delta=bad_delta)


def test_pac_beta_binomial_calibration() -> None:
    rng = np.random.default_rng(101)

    def make_cal_data(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = np.linspace(0.0, 100.0, n)
        spreads = np.full(n, 0.25)
        # Distinct, non-constant residuals within each stratum ensure higher rank r* yields strictly larger scale.
        residuals = rng.uniform(0.5, 3.0, size=n)
        targets = preds + residuals * spreads
        return preds, targets, spreads

    # 1. On m_g >= 113 (4 * 113 = 452), pac_delta=0.10 selects higher rank r* -> strictly larger scales than None.
    preds_4, targets_4, spreads_4 = make_cal_data(452)
    cal_marginal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=4, fallback_strata=3, min_stratum_episodes=40, pac_delta=None)
    )
    cal_pac = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=4, fallback_strata=3, min_stratum_episodes=40, pac_delta=0.10)
    )
    t_marg_4 = cal_marginal.fit_horizon(5, preds_4, targets_4, spreads_4)
    t_pac_4 = cal_pac.fit_horizon(5, preds_4, targets_4, spreads_4)
    assert t_pac_4.num_strata == 4
    assert np.all(np.isfinite(t_pac_4.scales))
    assert np.all(t_pac_4.scales > t_marg_4.scales)

    # 2. Fallback to G=3 strata (135 episodes -> m_g=45) remains finite and tighter than marginal.
    preds_3, targets_3, spreads_3 = make_cal_data(135)
    t_marg_3 = cal_marginal.fit_horizon(5, preds_3, targets_3, spreads_3)
    t_pac_3 = cal_pac.fit_horizon(5, preds_3, targets_3, spreads_3)
    assert t_pac_3.num_strata == 3
    assert np.all(np.isfinite(t_pac_3.scales))
    assert np.all(t_pac_3.scales > t_marg_3.scales)

    # 3. Large m (m_g = 1500 -> 6000 episodes) runs cleanly in log-space without overflow.
    preds_lg, targets_lg, spreads_lg = make_cal_data(6000)
    t_marg_lg = cal_marginal.fit_horizon(5, preds_lg, targets_lg, spreads_lg)
    t_pac_lg = cal_pac.fit_horizon(5, preds_lg, targets_lg, spreads_lg)
    assert t_pac_lg.num_strata == 4
    assert np.all(np.isfinite(t_pac_lg.scales))
    assert np.all(t_pac_lg.scales >= t_marg_lg.scales)

    # 4. use_pac=False/True per-horizon override and dyn_rmse_threshold validation.
    t_override_false = cal_pac.fit_horizon(25, preds_4, targets_4, spreads_4, use_pac=False, dyn_rmse_threshold=0.5)
    t_override_true = cal_pac.fit_horizon(26, preds_4, targets_4, spreads_4, use_pac=True)
    assert np.allclose(t_override_false.scales, t_marg_4.scales)
    assert np.allclose(t_override_true.scales, t_pac_4.scales)
    assert t_override_false.dyn_rmse_threshold == pytest.approx(0.5)
    for bad_thresh in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dyn_rmse_threshold"):
            cal_pac.fit_horizon(5, preds_4, targets_4, spreads_4, dyn_rmse_threshold=bad_thresh)


def test_dual_process_agent_bc_startup_and_exclude_niche() -> None:
    torch.manual_seed(42)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8

    def build_system(desc1_spread: float) -> tuple[DualProcessAgent, BaseBCPolicy, LatentActor, ValueEnsemble]:
        wm = ValueEnsemble(
            state_dim=state_dim,
            action_dim=action_dim,
            desc_dim=desc_dim,
            config=WorldModelConfig(
                latent_dim=latent_dim,
                hidden_dim=16,
                ensemble_size=2,
                horizon=3,
                online_window=2,
                use_state_delta_anchor=True,
            ),
        )
        # Zero encoder/dynamics/reward/value linears while keeping LayerNorm weights=1;
        # make value_heads agree on desc=[0, 0] (spread=0) and disagree on desc=[1, 1] (spread ~ desc1_spread).
        with torch.no_grad():
            for module in (wm.encoder, wm.dynamics_heads, wm.reward_heads, wm.aux_heads, wm.value_heads):
                for p in module.parameters():
                    p.zero_()
            for ln in wm.value_heads.norms:
                ln.weight.fill_(1.0)
            if wm.state_delta_anchor is not None:
                for p in wm.state_delta_anchor.parameters():
                    p.zero_()
            half = wm.config.hidden_dim // 2
            wm.value_heads.linears[0].weight[:, -desc_dim:, :half] = 1.0
            wm.value_heads.linears[0].weight[:, -desc_dim:, half:] = -1.0
            wm.value_heads.linears[1].weight[:, :half, :half] = 1.0
            wm.value_heads.linears[1].weight[:, :half, half:] = -1.0
            wm.value_heads.out_layer.weight[0, :half, 0] = desc1_spread
            wm.value_heads.out_layer.weight[1, :half, 0] = -desc1_spread

        base_policy = BaseBCPolicy(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=16)
        with torch.no_grad():
            for p in base_policy.parameters():
                p.zero_()
            # Base policy outputs tanh([0.4, -0.4]), distinct from actor residual.
            base_policy.net[-1].bias.copy_(torch.tensor([0.4, -0.4]))

        actor = LatentActor(
            latent_dim=latent_dim,
            desc_dim=desc_dim,
            action_dim=action_dim,
            hidden_dim=16,
            base_policy=base_policy,
            residual_scale=0.5,
        )
        with torch.no_grad():
            for p in actor.net.parameters():
                p.zero_()
            actor.net[-1].bias.copy_(torch.tensor([-2.0, 2.0]))

        cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, min_stratum_episodes=40, pac_delta=None))
        rng = np.random.default_rng(7)
        p = rng.uniform(-5.0, 5.0, size=160)
        cal.fit_horizon(2, p, p + rng.normal(0.0, 0.05, size=160), np.full(160, 0.05))

        descs = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
        cfg = AgentConfig(
            online_window=2,
            confirm_windows=1,
            tau_oos_multiplier=1.25,
            mppi_horizon=2,
            mppi_samples=6,
            mppi_iterations=1,
        )
        agent = DualProcessAgent(
            actor=actor,
            world_model=wm,
            calibrator=cal,
            archive_descriptors=descs,
            config=cfg,
            uncertainty_source="value",
            nominal_niche=0,
            use_base_on_nominal=True,
        )
        return agent, base_policy, actor, wm

    # 1. Nominal BC startup & validation of nominal_niche bounds.
    agent_switch, base_pol, actor, wm = build_system(desc1_spread=0.0)
    with pytest.raises(ValueError, match="nominal_niche"):
        DualProcessAgent(actor, wm, agent_switch.calibrator, agent_switch.archive_descriptors, nominal_niche=2)
    with pytest.raises(ValueError, match="nominal_niche"):
        DualProcessAgent(actor, wm, agent_switch.calibrator, agent_switch.archive_descriptors, nominal_niche=-1)

    agent_switch.reset_episode()
    assert agent_switch._active_niche == 0
    s0 = torch.zeros(state_dim)
    z0 = wm.encode(s0.unsqueeze(0), detach=True)
    expected_bc = torch.clamp(base_pol(z0), -actor.action_scale, actor.action_scale).squeeze(0)
    distorted_actor = actor(z0, agent_switch.archive_descriptors[0].unsqueeze(0)).squeeze(0)
    assert not torch.allclose(expected_bc, distorted_actor, atol=1e-2)

    act0, info0 = agent_switch.act(s0)
    assert info0.mode == "system1"
    assert info0.active_niche == 0
    assert torch.allclose(act0, expected_bc, atol=1e-6)
    assert torch.allclose(agent_switch._system1_action(s0, 0), expected_bc, atol=1e-6)

    # 2. Confirmed TD violation with another niche in support -> switches to niche != 0,
    #    and a subsequent violation on niche 1 escalates directly to system2_ra_mppi (_switched_from_nominal).
    for _ in range(2):
        agent_switch.observe_transition(s0, act0, 1000.0, s0)
    act_sw, info_sw = agent_switch.act(s0)
    assert info_sw.mode == "niche_switch"
    assert info_sw.active_niche == 1
    assert torch.all(torch.isfinite(act_sw))

    for _ in range(2):
        agent_switch.observe_transition(s0, act_sw, 1000.0, s0)
    act_post_sw, info_post_sw = agent_switch.act(s0)
    assert info_post_sw.mode == "system2_ra_mppi"
    assert info_post_sw.active_niche == 1
    assert torch.all(torch.isfinite(act_post_sw))

    # 3. Failing niche 0 is in support (u_cal[0] <= tau_oos) while niche 1 is OOS (u_cal[1] > tau_oos):
    #    exclude_niche=0 must mask niche 0 out of min_u so it escalates to system2_ra_mppi instead of niche_switch.
    agent_oos, _, _, _ = build_system(desc1_spread=50.0)
    agent_oos.reset_episode()
    for _ in range(2):
        a_step, _ = agent_oos.act(s0)
        agent_oos.observe_transition(s0, a_step, 1000.0, s0)
    act_s2, info_s2 = agent_oos.act(s0)
    assert info_s2.mode == "system2_ra_mppi"
    assert torch.all(torch.isfinite(act_s2))

    # Direct boundary check on select_ucb_index(exclude_niche=...).
    ucb_cfg = AgentConfig(online_window=2)
    with pytest.raises(ValueError, match="exclude_niche"):
        select_ucb_index(np.array([1.0, 2.0]), np.array([0.1, 0.2]), np.zeros(2), 0, ucb_cfg, exclude_niche=2)
    idx, min_u = select_ucb_index(
        np.array([10.0, 1.0]), np.array([0.05, 50.0]), np.zeros(2), 0, ucb_cfg, tau_oos=1.0, exclude_niche=0
    )
    assert idx == 1
    assert np.isclose(min_u, 50.0)


def test_compute_bc_descriptor() -> None:
    torch.manual_seed(55)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim,
            hidden_dim=16,
            ensemble_size=2,
            horizon=3,
            online_window=2,
            use_state_delta_anchor=True,
        ),
    )
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, min_stratum_episodes=40))
    rng = np.random.default_rng(55)
    p = rng.uniform(0.0, 5.0, size=160)
    cal.fit_horizon(3, p, p + rng.normal(0.0, 0.1, size=160), np.full(160, 0.1))

    spec = PolicySpec(latent_dim=latent_dim, hidden_dim=4, action_dim=action_dim, residual_scale=0.5)
    base_pol = BaseBCPolicy(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=16)
    start_states = torch.randn(3, state_dim)
    desc_fn = get_tensor_descriptor_fn("walker2d")

    c_bc = compute_bc_descriptor(
        wm, cal, start_states, spec, desc_fn, horizon=3, uncertainty_source="max", base_policy=base_pol
    )
    assert isinstance(c_bc, np.ndarray)
    assert c_bc.shape == (desc_dim,)
    assert np.all(np.isfinite(c_bc))

    _, b_hat, _, _ = evaluate_candidates_in_world_model(
        wm,
        cal,
        np.zeros((1, spec.param_dim), dtype=np.float64),
        start_states,
        spec,
        horizon=3,
        descriptor_fn=desc_fn,
        uncertainty_source="max",
        require_state_anchor=True,
        base_policy=base_pol,
    )
    assert np.allclose(c_bc, b_hat[0], atol=1e-6)


def test_residual_adapter_diagonal_affine_and_fallback() -> None:
    torch.manual_seed(77)
    state_dim, action_dim = 4, 2
    g_true = torch.tensor([0.65, 1.35, 3.0, 0.05], dtype=torch.float32)
    b_true = torch.tensor([0.1, -0.2, 0.0, 0.05], dtype=torch.float32)

    adapter_aff = ResidualDynamicsAdapter(
        state_dim=state_dim, action_dim=action_dim, buffer_size=64, min_steps=10, ridge_lambda=1e-4
    )
    for _ in range(50):
        s = torch.randn(state_dim)
        a = torch.randn(action_dim)
        nom_d = torch.randn(state_dim) * 2.0
        actual_d = g_true * nom_d + b_true
        adapter_aff.add(s, a, actual_d - nom_d, nom_delta=nom_d)

    assert adapter_aff.fit()
    assert adapter_aff._affine_gain is not None
    assert torch.all(adapter_aff._affine_gain >= 0.2)
    assert torch.all(adapter_aff._affine_gain <= 1.5)

    test_nom = torch.randn(32, state_dim) * 2.0
    test_actual = g_true * test_nom + b_true
    pred_actual = adapter_aff.apply_dynamics_correction(
        test_nom, torch.zeros(32, state_dim), torch.zeros(32, action_dim)
    )
    # Check > 90% MSE reduction on unclamped channels [0, 1] and clamped g on extreme channels [2, 3].
    unadapted_mse = float(torch.mean((test_actual[:, :2] - test_nom[:, :2]) ** 2).item())
    adapted_mse = float(torch.mean((test_actual[:, :2] - pred_actual[:, :2]) ** 2).item())
    assert adapted_mse < 0.1 * unadapted_mse

    # Without nom_delta, ResidualDynamicsAdapter falls back to linear ridge via apply_dynamics_correction.
    adapter_lin = ResidualDynamicsAdapter(
        state_dim=state_dim, action_dim=action_dim, buffer_size=64, min_steps=10, ridge_lambda=1e-4
    )
    for _ in range(20):
        s = torch.randn(state_dim)
        a = torch.randn(action_dim)
        adapter_lin.add(s, a, 0.2 * s, nom_delta=None)
    assert adapter_lin.fit()
    probe_d = torch.ones(4, state_dim)
    probe_s = torch.randn(4, state_dim)
    probe_a = torch.randn(4, action_dim)
    assert torch.allclose(
        adapter_lin.apply_dynamics_correction(probe_d, probe_s, probe_a),
        probe_d + adapter_lin.predict_correction(probe_s, probe_a),
        atol=1e-6,
    )


def test_always_on_mpc_warmstart_and_receding_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(91)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim,
            hidden_dim=16,
            ensemble_size=2,
            horizon=4,
            online_window=2,
            use_state_delta_anchor=True,
        ),
    )
    # Build deterministic reward landscape strictly increasing in (a0 - a1) via SiLU(u) - SiLU(-u) = u.
    with torch.no_grad():
        for mod in (wm.encoder, wm.dynamics_heads, wm.reward_heads, wm.aux_heads, wm.value_heads):
            for p in mod.parameters():
                p.zero_()
        assert wm.state_delta_anchor is not None
        for p in wm.state_delta_anchor.parameters():
            p.zero_()
        for mlp in (wm.dynamics_heads, wm.reward_heads, wm.aux_heads, wm.value_heads):
            for ln in mlp.norms:
                ln.weight.fill_(1.0)
        wm.encoder[-1].bias[0] = 2.0
        for head in (wm.reward_heads,):
            head.linears[0].weight[:, 0, 0] = 1.0
            head.linears[0].weight[:, 0, 1] = -1.0
            head.linears[0].weight[:, latent_dim, 2] = 0.5
            head.linears[0].weight[:, latent_dim, 3] = -0.5
            head.linears[0].weight[:, latent_dim + 1, 2] = -0.5
            head.linears[0].weight[:, latent_dim + 1, 3] = 0.5
            for idx in range(4):
                head.linears[1].weight[:, idx, idx] = 1.0
            head.out_layer.weight[:, 2, 0] = 1.0
            head.out_layer.weight[:, 3, 0] = -1.0

    raw_bc = BaseBCPolicy(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=16, state_dim=state_dim)
    with torch.no_grad():
        for p in raw_bc.parameters():
            p.zero_()
        assert raw_bc.state_net is not None
        raw_bc.net[-1].bias.copy_(torch.tensor([-2.0, 2.0]))
        raw_bc.state_net[-1].bias.copy_(torch.tensor([1.2, -1.2]))
    assert raw_bc.uses_raw_state

    cfg = AgentConfig(
        online_window=2,
        mppi_horizon=4,
        mppi_samples=16,
        mppi_iterations=1,
        mppi_temperature=0.05,
    )
    recorded_calls: list[tuple[int, int, torch.Tensor | None, float | None, float | None]] = []
    orig_plan_fn = baselines_mod.run_mppi_plan_with_mean

    def _spy_plan_with_mean(**kwargs):
        plan_cfg = kwargs["config"]
        init_mean = kwargs.get("init_mean")
        recorded_calls.append(
            (
                plan_cfg.mppi_samples,
                plan_cfg.mppi_iterations,
                None if init_mean is None else init_mean.detach().clone(),
                kwargs.get("action_prior_weight"),
                kwargs.get("noise_sigma"),
            )
        )
        return orig_plan_fn(**kwargs)

    monkeypatch.setattr(baselines_mod, "run_mppi_plan_with_mean", _spy_plan_with_mean)

    desc = torch.tensor([0.5, 0.5], dtype=torch.float32)
    warm_mpc = AlwaysOnMPCBaseline(
        wm,
        desc,
        config=cfg,
        beta_uncertainty=0.0,
        adapt_residual=False,
        base_policy=raw_bc,
        warmstart_from_base=True,
        receding_horizon=True,
        mppi_samples=None,
        mppi_iterations=None,
    )
    cold_mpc = AlwaysOnMPCBaseline(
        wm,
        desc,
        config=cfg,
        beta_uncertainty=0.0,
        adapt_residual=False,
        base_policy=raw_bc,
        warmstart_from_base=False,
        receding_horizon=False,
        mppi_samples=None,
        mppi_iterations=None,
    )

    s0 = torch.zeros(state_dim)
    target = torch.tanh(torch.tensor([1.2, -1.2]))

    torch.manual_seed(123)
    warm_act1, _ = warm_mpc.act(s0)
    warm_plan1 = warm_mpc._prev_mean.clone() if warm_mpc._prev_mean is not None else None
    assert warm_plan1 is not None
    assert warm_plan1.shape == (cfg.mppi_horizon, action_dim)

    torch.manual_seed(123)
    cold_act1, _ = cold_mpc.act(s0)
    cold_plan1 = cold_mpc._prev_mean.clone() if cold_mpc._prev_mean is not None else None
    assert cold_plan1 is not None

    assert recorded_calls[0][0] == cfg.mppi_samples
    assert recorded_calls[0][1] == cfg.mppi_iterations
    assert recorded_calls[0][2] is not None
    assert torch.allclose(recorded_calls[0][2][0], target, atol=1e-5)
    assert recorded_calls[1][2] is None

    warm_err = float(torch.linalg.norm(warm_act1 - target).item())
    cold_err = float(torch.linalg.norm(cold_act1 - target).item())
    assert warm_err < cold_err

    scores = score_mppi_batch(
        wm,
        s0,
        torch.stack([warm_plan1, cold_plan1], dim=0),
        desc.unsqueeze(0).expand(2, -1),
        cfg,
        beta_uncertainty=0.0,
    )
    assert float(scores[0].item()) > float(scores[1].item())

    # Step 2 uses fresh a_bc_rollout[0] at t=0 and blends a_bc_rollout[1:] with _prev_mean[2:] via mppi_receding_blend.
    torch.manual_seed(456)
    warm_mpc.act(s0)
    step2_init_mean = recorded_calls[2][2]
    assert step2_init_mean is not None
    a_bc_rollout = warm_mpc._rollout_base_policy(s0, cfg.mppi_horizon, s0.device, s0.dtype)
    assert a_bc_rollout is not None
    blend = cfg.mppi_receding_blend
    expected_shifted_prev = torch.cat([warm_plan1[2:], a_bc_rollout[-1:]], dim=0)
    expected_tail = (1.0 - blend) * a_bc_rollout[1:] + blend * expected_shifted_prev
    assert torch.allclose(step2_init_mean[0], a_bc_rollout[0], atol=1e-6)
    assert torch.allclose(step2_init_mean[1:], expected_tail, atol=1e-6)
    assert warm_mpc._prev_mean is not None
    assert not torch.allclose(warm_mpc._prev_mean, warm_plan1, atol=1e-6)
    warm_mpc.reset_episode()
    assert warm_mpc._prev_mean is None

    # When base_policy=None and receding_horizon=True, step 2 shifts prev_mean[1:] into init_mean[:-1].
    no_base_mpc = AlwaysOnMPCBaseline(
        wm, desc, config=cfg, beta_uncertainty=0.0, base_policy=None, receding_horizon=True
    )
    torch.manual_seed(77)
    no_base_mpc.act(s0)
    assert no_base_mpc._prev_mean is not None
    no_base_plan1 = no_base_mpc._prev_mean.clone()
    torch.manual_seed(78)
    no_base_mpc.act(s0)
    no_base_step2_init = recorded_calls[-1][2]
    assert no_base_step2_init is not None
    assert torch.allclose(no_base_step2_init[:-1], no_base_plan1[1:], atol=1e-6)
    assert torch.allclose(no_base_step2_init[-1], torch.zeros(action_dim), atol=1e-6)

    # Explicit overrides & prior/noise validation take precedence over AgentConfig when set.
    for bad_mpc_kw in (
        {"mppi_noise_sigma": 0.0},
        {"mppi_action_prior_weight": -0.1},
        {"receding_blend": 1.2},
    ):
        with pytest.raises(ValueError, match=r"mppi_noise_sigma|mppi_action_prior_weight|receding_blend"):
            AlwaysOnMPCBaseline(wm, desc, config=cfg, **bad_mpc_kw)  # type: ignore[arg-type]

    override_mpc = AlwaysOnMPCBaseline(
        wm,
        desc,
        config=cfg,
        beta_uncertainty=0.0,
        base_policy=raw_bc,
        mppi_samples=6,
        mppi_iterations=2,
        mppi_noise_sigma=0.15,
        mppi_action_prior_weight=0.5,
        receding_blend=0.4,
    )
    override_mpc.act(s0)
    assert recorded_calls[-1][0] == 6
    assert recorded_calls[-1][1] == 2
    assert recorded_calls[-1][3] == pytest.approx(0.5)
    assert recorded_calls[-1][4] == pytest.approx(0.15)
    prior_seq = torch.zeros((1, cfg.mppi_horizon, action_dim))
    off_seq = torch.ones((1, cfg.mppi_horizon, action_dim))
    s_on = score_mppi_batch(
        wm, s0, prior_seq, desc.unsqueeze(0), cfg, beta_uncertainty=0.0,
        action_prior=prior_seq.squeeze(0), action_prior_weight=1.0,
    )
    s_off = score_mppi_batch(
        wm, s0, off_seq, desc.unsqueeze(0), cfg, beta_uncertainty=0.0,
        action_prior=prior_seq.squeeze(0), action_prior_weight=1.0,
    )
    # Verify action_prior_weight penalizes deviations from action_prior without shifting exact matches.
    s_off_no_prior = score_mppi_batch(
        wm, s0, off_seq, desc.unsqueeze(0), cfg, beta_uncertainty=0.0,
        action_prior=prior_seq.squeeze(0), action_prior_weight=0.0,
    )
    assert float(s_off.item()) < float(s_off_no_prior.item())
    assert float(s_on.item()) == pytest.approx(float(
        score_mppi_batch(
            wm, s0, prior_seq, desc.unsqueeze(0), cfg, beta_uncertainty=0.0,
            action_prior=prior_seq.squeeze(0), action_prior_weight=0.0,
        ).item()
    ))

    # Verify AlwaysOnMPCBaseline(adapt_residual=True) relaxes effective_pw under high normalized_drift,
    # and score_mppi_batch applies mppi_reward_adapt + mppi_value_discount_under_shift when adapted=True.
    cfg_adapt = replace(cfg, residual_min_steps=4, residual_buffer_size=16)
    adapt_mpc = AlwaysOnMPCBaseline(
        wm,
        desc,
        config=cfg_adapt,
        beta_uncertainty=0.0,
        adapt_residual=True,
        base_policy=raw_bc,
        mppi_action_prior_weight=0.8,
    )
    assert adapt_mpc.residual_adapter is not None
    ns_drift = torch.tensor([3.0, 0.0, 0.0, 0.0])  # norm_drift = sqrt(mean([9, 0, 0, 0])) = 1.5
    for _ in range(4):
        adapt_mpc.observe_transition(s0, torch.zeros(action_dim), 2.0, ns_drift)
    adapt_mpc.act(s0)
    expected_pw = 0.8 / (1.0 + 4.0 * ((1.5 - 0.5) ** 2))
    assert recorded_calls[-1][3] == pytest.approx(expected_pw, rel=1e-5)

    with torch.no_grad():
        wm.value_heads.out_layer.bias.fill_(10.0)
    adapter = adapt_mpc.residual_adapter
    assert adapter.fit()
    cfg_rew_only = replace(cfg_adapt, mppi_reward_adapt=True, mppi_value_discount_under_shift=1.0)
    cfg_disc_only = replace(cfg_adapt, mppi_reward_adapt=False, mppi_value_discount_under_shift=0.5)
    # Scalar reward offset delta_r cancels identically in MPPI softmax/std and is intentionally omitted from score_mppi_batch.
    base_score_rew = float(
        score_mppi_batch(wm, s0, prior_seq, desc.unsqueeze(0), cfg_rew_only, residual_adapter=adapter, adapted=False, beta_uncertainty=0.0).item()
    )
    adapt_score_rew_on = float(
        score_mppi_batch(wm, s0, prior_seq, desc.unsqueeze(0), cfg_rew_only, residual_adapter=adapter, adapted=True, beta_uncertainty=0.0).item()
    )
    adapt_score_rew_off = float(
        score_mppi_batch(
            wm, s0, prior_seq, desc.unsqueeze(0), replace(cfg_rew_only, mppi_reward_adapt=False),
            residual_adapter=adapter, adapted=True, beta_uncertainty=0.0,
        ).item()
    )
    assert math.isfinite(base_score_rew)
    assert adapt_score_rew_on == pytest.approx(adapt_score_rew_off, abs=1e-6)

    base_score_disc = float(
        score_mppi_batch(wm, s0, prior_seq, desc.unsqueeze(0), cfg_disc_only, residual_adapter=adapter, adapted=False, beta_uncertainty=0.0).item()
    )
    adapt_score_disc = float(
        score_mppi_batch(wm, s0, prior_seq, desc.unsqueeze(0), cfg_disc_only, residual_adapter=adapter, adapted=True, beta_uncertainty=0.0).item()
    )
    expected_discount_drop = (1.0 - 0.5) * (cfg_disc_only.gamma ** cfg_disc_only.mppi_horizon) * 10.0
    assert base_score_disc - adapt_score_disc == pytest.approx(expected_discount_drop, abs=1e-4)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"actuator_gain": -0.1},
        {"actuator_gain": float("nan")},
        {"actuator_gain": float("inf")},
        {"actuator_gain": True},
        {"actuator_gain": ()},
        {"actuator_gain": (1.0, -0.1)},
        {"actuator_gain": (1.0, True)},
        {"actuator_gain": (1.0, float("nan"))},
        {"actuator_gain": np.ones((2, 2))},
        {"fault_onset_step": -1},
        {"fault_onset_step": True},
        {"fault_onset_step": 1.5},
    ],
)
def test_vector_actuator_faults_validation(bad_kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"actuator_gain|fault_onset_step"):
        DynamicsPerturbation("invalid", **bad_kwargs)  # type: ignore[arg-type]


def test_vector_actuator_faults_and_onset_wrapper() -> None:
    # Valid scalar 0.0 and vector sequence normalization.
    p_scalar = DynamicsPerturbation("locked_all", actuator_gain=0.0)
    assert p_scalar.actuator_gain == 0.0
    p_vec = DynamicsPerturbation("vec", actuator_gain=np.array([1.0, 0.0, 0.2]), fault_onset_step=2)
    assert p_vec.actuator_gain == (1.0, 0.0, 0.2)

    for task in ("walker2d", "hopper", "halfcheetah", "pen", "ant"):
        std = get_task_perturbations(task, "standard")
        faults = get_task_perturbations(task, "faults")
        all_p = get_task_perturbations(task, "all")
        full_p = get_task_perturbations(task, "full")
        assert all_p == std + faults
        assert len(full_p) > len(all_p)
        assert len(faults) >= 2
    assert any(p.fault_onset_step == 40 < 100 for p in get_task_perturbations("pen", "faults"))
    with pytest.raises(ValueError, match="Unsupported task"):
        get_task_perturbations("unknown_task", "all")
    with pytest.raises(ValueError, match="Unsupported perturbation suite"):
        get_task_perturbations("walker2d", "unknown")

    class _DummyBox:
        def __init__(self, dim: int) -> None:
            self.shape = (dim,)
            self.low = np.full(dim, -1.0, dtype=np.float32)
            self.high = np.full(dim, 1.0, dtype=np.float32)
            self.dtype = np.float32

    class _DummyModel:
        def __init__(self) -> None:
            self.body_mass = np.array([1.0, 2.0, 3.0], dtype=np.float64)
            self.body_inertia = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float64)
            self.geom_friction = np.array([[0.8, 0.1, 0.01], [1.2, 0.2, 0.02]], dtype=np.float64)

    class _DummyEnv:
        def __init__(self, act_dim: int = 3) -> None:
            self.action_space = _DummyBox(act_dim)
            self.observation_space = _DummyBox(4)
            self.model = _DummyModel()
            self.data = None  # Keeps test independent of mujoco import.
            self.recorded_actions: list[np.ndarray] = []
            self.closed = False

        @property
        def unwrapped(self) -> _DummyEnv:
            return self

        def reset(self, *, seed: int | None = None, options=None):
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            self.recorded_actions.append(np.array(action, copy=True))
            return np.zeros(4, dtype=np.float32), 0.0, False, False, {}

        def close(self) -> None:
            self.closed = True

    env = _DummyEnv(act_dim=3)
    orig_mass = env.model.body_mass.copy()
    orig_inertia = env.model.body_inertia.copy()
    orig_friction = env.model.geom_friction.copy()

    # Mismatched vector length is rejected eagerly in __init__ even when fault_onset_step > 0.
    with pytest.raises(ValueError, match="does not match"):
        PerturbedMuJoCoWrapper(
            env, DynamicsPerturbation("bad_len", actuator_gain=(0.2, 1.0), fault_onset_step=5)
        )

    pert = DynamicsPerturbation(
        "onset_vec", mass_scale=2.0, friction_scale=0.5, actuator_gain=(0.2, 0.0, 1.0), fault_onset_step=2
    )
    wrapper = PerturbedMuJoCoWrapper(env, pert)
    assert np.allclose(env.model.body_mass, orig_mass)
    assert np.allclose(env.model.geom_friction, orig_friction)

    raw_action = np.array([2.0, 0.5, -0.5], dtype=np.float32)
    # Steps 0 and 1: pre-onset, nominal physics and clipped unscaled action.
    for _ in range(2):
        wrapper.step(raw_action)
        assert np.allclose(env.model.body_mass, orig_mass)
        assert np.allclose(env.model.body_inertia, orig_inertia)
        assert np.allclose(env.model.geom_friction, orig_friction)
        assert np.allclose(env.recorded_actions[-1], [1.0, 0.5, -0.5])

    # Steps 2..4: post-onset, idempotent 2x mass / 0.5x friction and clipped-then-scaled action.
    for _ in range(3):
        wrapper.step(raw_action)
        assert np.allclose(env.model.body_mass, orig_mass * 2.0)
        assert np.allclose(env.model.body_inertia, orig_inertia * 2.0)
        assert np.allclose(env.model.geom_friction, orig_friction * 0.5)
        assert np.allclose(env.recorded_actions[-1], [0.2, 0.0, -0.5])

    # reset() restores nominal physics and resets onset step counter.
    wrapper.reset(seed=0)
    assert np.allclose(env.model.body_mass, orig_mass)
    assert np.allclose(env.model.body_inertia, orig_inertia)
    assert np.allclose(env.model.geom_friction, orig_friction)
    wrapper.step(raw_action)
    assert np.allclose(env.recorded_actions[-1], [1.0, 0.5, -0.5])

    # Advance past onset again, then close() restores nominal physics.
    wrapper.step(raw_action)
    wrapper.step(raw_action)
    assert np.allclose(env.model.body_mass, orig_mass * 2.0)
    wrapper.close()
    assert env.closed
    assert np.allclose(env.model.body_mass, orig_mass)
    assert np.allclose(env.model.body_inertia, orig_inertia)
    assert np.allclose(env.model.geom_friction, orig_friction)


def test_phase1_raw_bc_conformal_cusum_flush_and_rollback() -> None:
    torch.manual_seed(61)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8

    # 1. filter_top_return_episodes, sample_mixed_states, and raw-state BaseBCPolicy.
    episodes: list[Episode] = []
    for idx in range(8):
        states = np.zeros((25, state_dim), dtype=np.float32)
        states[:, 0] = np.arange(25, dtype=np.float32)
        actions = np.zeros((25, action_dim), dtype=np.float32)
        rewards = np.full(25, float(idx), dtype=np.float32)
        episodes.append(
            Episode(
                states=states,
                actions=actions,
                rewards=rewards,
                next_states=states.copy(),
                dones=np.array([False] * 24 + [True], dtype=bool),
                mc_returns=compute_mc_returns(rewards, gamma=0.99),
                descriptor=np.array([0.5, 0.5], dtype=np.float32),
                aux_targets=np.zeros((25, 2), dtype=np.float32),
                episode_id=f"ep_{idx}",
            )
        )
    top_eps = filter_top_return_episodes(episodes, top_quantile=0.25, min_episodes=2)
    assert [ep.episode_id for ep in top_eps] == ["ep_6", "ep_7"]

    mixed = sample_mixed_states(episodes, count=12, horizon=5, rng=np.random.default_rng(3), min_start_step=10)
    assert mixed.shape == (12, state_dim)
    assert np.all((mixed[:, 0] >= 10.0) & (mixed[:, 0] <= 20.0))

    raw_bc = BaseBCPolicy(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=16, state_dim=state_dim)
    assert raw_bc.uses_raw_state
    with torch.no_grad():
        for p in raw_bc.parameters():
            p.zero_()
        assert raw_bc.state_net is not None
        raw_bc.net[-1].bias.copy_(torch.tensor([-0.5, 0.5]))
        raw_bc.state_net[-1].bias.copy_(torch.tensor([0.7, -0.7]))
    z_probe = torch.zeros((2, latent_dim))
    s_probe = torch.zeros((2, state_dim))
    assert torch.allclose(raw_bc(z_probe, state=s_probe), torch.tanh(torch.tensor([[0.7, -0.7]]).expand(2, 2)))
    assert torch.allclose(raw_bc(z_probe, state=None), torch.tanh(torch.tensor([[-0.5, 0.5]]).expand(2, 2)))

    # 2. conformal_p_value: uncalibrated None, single score, and Bonferroni min(1, 2 * min(p_td, p_dyn)).
    cal_p = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=4, pac_delta=None)
    )
    preds_p = np.arange(10, dtype=np.float64)
    spreads_p = np.ones(10, dtype=np.float64)
    targets_p = preds_p + np.arange(1, 11, dtype=np.float64)
    dyn_errs_p = np.linspace(0.05, 0.50, 10)
    cal_p.fit_horizon(2, preds_p, targets_p, spreads_p, cal_dyn_errs=dyn_errs_p)
    p_td_only = cal_p.conformal_p_value(2, pred_return=0.0, td_residual=9.5, raw_spread=1.0, dyn_rmse=None)
    assert p_td_only == pytest.approx((1 + (10 - 9)) / 11)
    p_bonf = cal_p.conformal_p_value(2, pred_return=0.0, td_residual=9.5, raw_spread=1.0, dyn_rmse=0.49)
    p_dyn_expected = (1 + (10 - 9)) / 11
    assert p_bonf == pytest.approx(min(1.0, 2.0 * min(p_td_only, p_dyn_expected)))
    p_bonf_cap = cal_p.conformal_p_value(2, pred_return=0.0, td_residual=0.5, raw_spread=1.0, dyn_rmse=0.01)
    assert p_bonf_cap == pytest.approx(1.0)
    cal_p._tables[99] = replace(cal_p.get_table(2), cal_scores=None, cal_dyn_errs=None)
    assert cal_p.conformal_p_value(99, pred_return=0.0, td_residual=0.5, raw_spread=1.0) is None

    # 3. Negative-drift conformal CUSUM + flush_stale_nominal + delta_std-normalized fit + rollback_clean_windows.
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim,
            hidden_dim=16,
            ensemble_size=2,
            horizon=3,
            online_window=2,
            use_state_delta_anchor=True,
        ),
    )
    with torch.no_grad():
        for mod in (wm.encoder, wm.dynamics_heads, wm.reward_heads, wm.aux_heads, wm.value_heads):
            for p in mod.parameters():
                p.zero_()
        assert wm.state_delta_anchor is not None
        for p in wm.state_delta_anchor.parameters():
            p.zero_()
        wm.state_delta_anchor.delta_std.copy_(torch.tensor([1.0, 2.0, 0.5, 4.0]))

    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.05, num_strata=1, fallback_strata=1, min_stratum_episodes=40, pac_delta=None)
    )
    cal.fit_horizon(
        2,
        pred_returns=np.zeros(40, dtype=np.float64),
        target_returns=np.arange(1, 41, dtype=np.float64) * 0.1,
        raw_spreads=np.ones(40, dtype=np.float64),
        cal_dyn_errs=np.full(40, 0.5, dtype=np.float64),
    )
    # Threshold is 3.9; persistent residual 3.85 < 3.9 never triggers single_violation, only CUSUM.
    agent = DualProcessAgent(
        actor=LatentActor(latent_dim=latent_dim, desc_dim=desc_dim, action_dim=action_dim, hidden_dim=16, base_policy=raw_bc),
        world_model=wm,
        calibrator=cal,
        archive_descriptors=torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32),
        config=AgentConfig(
            online_window=2,
            confirm_windows=2,
            rollback_clean_windows=2,
            conformal_cusum_kappa=0.30,
            conformal_cusum_drift=0.05,
            conformal_cusum_threshold=1.20,
            mppi_horizon=2,
            mppi_samples=4,
            mppi_iterations=1,
        ),
        uncertainty_source="value",
        nominal_niche=0,
        use_base_on_nominal=True,
    )
    agent.reset_episode()
    s0 = torch.zeros(state_dim)
    a0 = torch.zeros(action_dim)
    ns_fault = torch.tensor([2.0, 0.0, 0.0, 0.0])  # norm_r = sqrt(mean([2/1, 0, 0, 0]^2)) = 1.0 > dyn_med=0.5

    # Launch transient (_step <= 2*w = 4): even with norm_r=1.0, p_dyn is suppressed so CUSUM stays 0.0.
    for _ in range(2):
        _, info_launch = agent.act(s0)
        assert info_launch.mode == "system1"
        agent.observe_transition(s0, a0, 0.0, ns_fault)
    _, info_suppressed = agent.act(s0)  # _step=3 <= 4
    assert info_suppressed.mode == "system1"
    assert agent._step == 3
    assert agent._cusum_score == 0.0
    agent.observe_transition(s0, a0, 0.0, s0)

    # Clean nominal window completes launch phase (_step=5 > 4) while keeping CUSUM at 0.0.
    _, info_step4 = agent.act(s0)
    assert info_step4.mode == "system1"
    agent.observe_transition(s0, a0, 0.0, s0)
    _, info_clean = agent.act(s0)  # _step=5 > 4
    assert info_clean.mode == "system1"
    assert agent._cusum_score == 0.0

    # Post-transient (_step > 2*w) mild-shift windows (td_residual=3.85 <= 3.9, norm_r=1.0) trigger CUSUM + flush_stale_nominal.
    agent.observe_transition(s0, a0, 3.85, ns_fault)
    _, info_step6 = agent.act(s0)
    assert info_step6.mode == "system1"
    agent.observe_transition(s0, a0, 0.0, ns_fault)
    _, info_mid = agent.act(s0)  # _step=7 > 4
    assert info_mid.mode == "system1"
    assert 0.0 < agent._cusum_score < 1.20

    agent.observe_transition(s0, a0, 3.85, ns_fault)
    _, info_step8 = agent.act(s0)
    assert info_step8.mode == "system1"
    agent.observe_transition(s0, a0, 0.0, ns_fault)
    assert len(agent.residual_adapter) == 8
    _, info_cusum_sw = agent.act(s0)  # _step=9 > 4
    assert info_cusum_sw.mode == "niche_switch"
    assert info_cusum_sw.active_niche == 1
    assert info_cusum_sw.td_residual is not None
    assert info_cusum_sw.threshold is not None
    assert info_cusum_sw.td_residual <= info_cusum_sw.threshold
    # flush_stale_nominal(0.5) drops the 2 stale nominal transitions (norm_r=0.0) and retains all 6 post-fault ones.
    assert len(agent.residual_adapter) == 6
    assert all(
        torch.allclose(entry[2], ns_fault) for entry in agent.residual_adapter._buffer
    )

    # Verify ResidualDynamicsAdapter(..., delta_std=...) normalizes diagonal affine fit per channel.
    adapter_norm = ResidualDynamicsAdapter(
        state_dim=state_dim, action_dim=action_dim, buffer_size=16, min_steps=4,
        ridge_lambda=1e-2, delta_std=torch.tensor([1.0, 10.0, 1.0, 1.0]),
    )
    adapter_unnorm = ResidualDynamicsAdapter(
        state_dim=state_dim, action_dim=action_dim, buffer_size=16, min_steps=4,
        ridge_lambda=1e-2, delta_std=None,
    )
    nom_samples = torch.linspace(-1.0, 1.0, 10).unsqueeze(-1).expand(10, state_dim)
    res_samples = (0.3 - 1.0) * nom_samples
    for idx in range(10):
        adapter_norm.add(s0, a0, res_samples[idx], nom_delta=nom_samples[idx])
        adapter_unnorm.add(s0, a0, res_samples[idx], nom_delta=nom_samples[idx])
    assert adapter_norm.fit()
    assert adapter_unnorm.fit()
    assert adapter_norm._affine_gain is not None
    assert adapter_unnorm._affine_gain is not None
    assert torch.isclose(adapter_norm._affine_gain[0], adapter_unnorm._affine_gain[0], atol=1e-6)
    assert float(adapter_norm._affine_gain[1].item()) > float(adapter_unnorm._affine_gain[1].item())

    # Two consecutive clean windows on niche 1 trigger reversible rollback to nominal_niche=0.
    agent.observe_transition(s0, a0, 0.0, s0)
    _, info_s10 = agent.act(s0)
    assert info_s10.mode == "system1"
    assert info_s10.active_niche == 1
    agent.observe_transition(s0, a0, 0.0, s0)
    _, info_rb1 = agent.act(s0)
    assert info_rb1.mode == "system1"
    assert info_rb1.active_niche == 1

    agent.observe_transition(s0, a0, 0.0, s0)
    _, info_s12 = agent.act(s0)
    assert info_s12.mode == "system1"
    assert info_s12.active_niche == 1
    agent.observe_transition(s0, a0, 0.0, s0)
    _, info_rb2 = agent.act(s0)
    assert info_rb2.mode == "niche_switch"
    assert info_rb2.active_niche == 0
    assert not agent._switched_from_nominal

    # 4. s2_replan_stride = 2 & min_u_cal > tau_oos escalation warm-start from _active_niche.
    with torch.no_grad():
        for ln in wm.value_heads.norms:
            ln.weight.fill_(1.0)
        half = wm.config.hidden_dim // 2
        wm.value_heads.linears[0].weight[:, -desc_dim:, :half] = 1.0
        wm.value_heads.linears[0].weight[:, -desc_dim:, half:] = -1.0
        wm.value_heads.linears[1].weight[:, :half, :half] = 1.0
        wm.value_heads.linears[1].weight[:, :half, half:] = -1.0
        wm.value_heads.out_layer.weight[0, :half, 0] = 50.0
        wm.value_heads.out_layer.weight[1, :half, 0] = -50.0

    s2_agent = DualProcessAgent(
        actor=LatentActor(latent_dim=latent_dim, desc_dim=desc_dim, action_dim=action_dim, hidden_dim=16, base_policy=raw_bc),
        world_model=wm,
        calibrator=cal,
        archive_descriptors=torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32),
        config=AgentConfig(
            online_window=2,
            confirm_windows=1,
            mppi_horizon=4,
            mppi_samples=4,
            mppi_iterations=1,
            s2_replan_stride=2,
            mppi_receding_blend=0.25,
        ),
        uncertainty_source="value",
        nominal_niche=0,
        use_base_on_nominal=True,
    )
    s2_agent.reset_episode()
    for _ in range(2):
        s2_agent.act(s0)
        s2_agent.observe_transition(s0, a0, 100.0, s0)

    # Step t: niche 1 is OOS (min_u_cal > tau_oos), so escalation warm-starts from _active_niche=0.
    _, info_s2_t = s2_agent.act(s0)
    assert info_s2_t.mode == "system2_ra_mppi"
    assert info_s2_t.min_archive_uncertainty is not None
    assert info_s2_t.min_archive_uncertainty > s2_agent.config.tau_oos_multiplier * cal.u_max(2)
    assert s2_agent._last_s2_warm_niche == 0
    assert s2_agent._prev_mppi_mean is not None
    assert s2_agent._prev_mppi_mean.shape == (4, action_dim)
    assert len(s2_agent._s2_queue) == 1
    plan_t = s2_agent._prev_mppi_mean.clone()

    # Step t+1 (queued S2 step): pops _s2_queue and advances _prev_mppi_mean to length 3.
    s2_agent.observe_transition(s0, a0, 100.0, s0)
    act_q, info_q = s2_agent.act(s0)
    assert info_q.mode == "system2_ra_mppi"
    assert torch.allclose(act_q, plan_t[1], atol=1e-6)
    assert len(s2_agent._s2_queue) == 0
    assert s2_agent._prev_mppi_mean is not None
    assert s2_agent._prev_mppi_mean.shape == (3, action_dim)

    # Step t+2: plan_mppi aligns cleanly with the length-3 _prev_mppi_mean and refills queue.
    s2_agent.observe_transition(s0, a0, 100.0, s0)
    act_replan, info_replan = s2_agent.act(s0)
    assert info_replan.mode == "system2_ra_mppi"
    assert torch.all(torch.isfinite(act_replan))
    assert s2_agent._prev_mppi_mean is not None
    assert s2_agent._prev_mppi_mean.shape == (4, action_dim)
    assert len(s2_agent._s2_queue) == 1


def test_rms_quadrature_stratified_dyn_and_decoupled_nominal_policy() -> None:
    """Verify rms spread, per-stratum dynamics thresholds/p-values, decoupled nominal_policy, and AlwaysOnMPC fallback."""
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=2, fallback_strata=2, min_stratum_episodes=10, pac_delta=None)
    )
    preds = np.concatenate([np.zeros(20), np.full(20, 100.0)])
    targets = preds + 1.0
    spreads = np.ones(40)
    # Stratum 0 has low nominal dyn_err (~0.1); Stratum 1 has higher nominal dyn_err (~0.8).
    dyn_errs = np.concatenate([np.full(20, 0.1), np.full(20, 0.8)])
    tbl = cal.fit_horizon(
        5,
        preds,
        targets,
        spreads,
        value_ref_scale=2.0,
        state_delta_ref_scale=0.5,
        dyn_rmse_threshold=1.0,
        cal_dyn_errs=dyn_errs,
        step_dyn_rmse_threshold=1.5,
    )
    rms = cal.combine_spreads(5, np.array([2.0, 4.0]), np.array([0.5, 1.5]), "rms")
    assert np.allclose(rms, np.hypot(np.array([1.0, 2.0]), np.array([1.0, 3.0])))
    assert tbl.step_dyn_rmse_threshold == pytest.approx(1.5)
    assert tbl.dyn_rmse_threshold_for_pred(0.0) == pytest.approx(0.1 * 1.75)
    assert tbl.dyn_rmse_threshold_for_pred(100.0) == pytest.approx(0.8 * 1.75)
    # dyn_rmse=0.5 is extreme in Stratum 0 (p_dyn = 1/21) yet completely normal in Stratum 1 (p_dyn = 1.0).
    p_low = cal.conformal_p_value(5, pred_return=0.0, td_residual=0.0, raw_spread=1.0, dyn_rmse=0.5)
    p_high = cal.conformal_p_value(5, pred_return=100.0, td_residual=0.0, raw_spread=1.0, dyn_rmse=0.5)
    assert p_low is not None
    assert p_high is not None
    assert p_low == pytest.approx(min(1.0, 2.0 * (1.0 / 21.0)))
    assert p_high == pytest.approx(1.0)

    # Decoupled nominal_policy vs prior_policy on DualProcessAgent + AlwaysOnMPCBaseline config fallback.
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 4
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(latent_dim=latent_dim, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2),
    )
    nom_pol = BaseBCPolicy(latent_dim, action_dim, hidden_dim=8, action_scale=1.0, state_dim=state_dim)
    prior_pol = BaseBCPolicy(latent_dim, action_dim, hidden_dim=8, action_scale=1.0)
    with torch.no_grad():
        for p in nom_pol.parameters():
            p.zero_()
        assert nom_pol.state_net is not None
        nom_pol.state_net[-1].bias.fill_(0.8)  # tanh(0.8)
        for p in prior_pol.parameters():
            p.zero_()
        prior_pol.net[-1].bias.fill_(-0.8)  # tanh(-0.8)
    actor = LatentActor(latent_dim, desc_dim, action_dim, hidden_dim=8, base_policy=prior_pol, residual_scale=0.5)
    with torch.no_grad():
        for name, p in actor.named_parameters():
            if not name.startswith("base_policy."):
                p.zero_()

    cal2 = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=4, pac_delta=None)
    )
    cal2.fit_horizon(2, np.zeros(10), np.ones(10), np.ones(10))
    agent = DualProcessAgent(
        actor=actor,
        world_model=wm,
        calibrator=cal2,
        archive_descriptors=torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32),
        config=AgentConfig(online_window=2, mppi_horizon=2, mppi_samples=4, mppi_iterations=1),
        uncertainty_source="rms",
        nominal_niche=0,
        use_base_on_nominal=True,
        nominal_policy=nom_pol,
    )
    s0 = torch.zeros(state_dim)
    a_nom = agent._system1_action(s0, 0)
    a_alt = agent._system1_action(s0, 1)
    assert torch.allclose(a_nom, torch.full((action_dim,), math.tanh(0.8)), atol=1e-5)
    assert torch.allclose(a_alt, torch.full((action_dim,), math.tanh(-0.8)), atol=1e-5)

    # AlwaysOnMPCBaseline with mppi_action_prior_weight=None still applies drift-relaxation from config.
    mpc = AlwaysOnMPCBaseline(
        world_model=wm,
        descriptor=torch.zeros(desc_dim),
        config=AgentConfig(
            online_window=2,
            residual_min_steps=2,
            mppi_horizon=2,
            mppi_samples=4,
            mppi_iterations=1,
            mppi_action_prior_weight=20.0,
        ),
        adapt_residual=True,
        base_policy=nom_pol,
        warmstart_from_base=True,
        mppi_action_prior_weight=None,
    )
    mpc.reset_episode()
    for _ in range(3):
        mpc.observe_transition(s0, torch.zeros(action_dim), 0.0, torch.full((state_dim,), 5.0))
    act_mpc, info_mpc = mpc.act(s0)
    assert torch.all(torch.isfinite(act_mpc))
    assert info_mpc.residual_adapted is True


def test_horizon_matched_value_spread_and_adapted_niche_scoring() -> None:
    """Short horizons use state-anchored value spread, long horizons use latent spread, and adapted niches avoid stale V_nom."""
    torch.manual_seed(19)
    state_dim, action_dim, desc_dim = 4, 2, 2
    wm_cfg = WorldModelConfig(
        latent_dim=6, hidden_dim=16, ensemble_size=4, horizon=6, online_window=2, use_state_delta_anchor=True
    )
    wm = ValueEnsemble(state_dim, action_dim, desc_dim, aux_dim=2, config=wm_cfg)
    wm.eval()

    s0 = torch.randn(3, state_dim)
    desc = torch.zeros(3, desc_dim)
    act_short = torch.randn(3, wm_cfg.online_window, action_dim)
    act_long = torch.randn(3, wm_cfg.horizon, action_dim)

    st_short = wm.rollout_return_stats(s0, act_short, desc)
    st_long = wm.rollout_return_stats(s0, act_long, desc)
    latent_long_spread = st_long.head_returns.std(dim=0, unbiased=False)
    assert torch.allclose(st_long.value_spread, latent_long_spread, atol=1e-5)
    assert st_short.state_delta_spread is not None
    assert st_long.state_delta_spread is not None

    # Verify adapted _evaluate_niches uses horizon-normalized adapted rollout return rather than stale V_nom.
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=2, fallback_strata=2, min_stratum_episodes=2, pac_delta=None)
    )
    cal.fit_horizon(
        2,
        pred_returns=np.linspace(0.0, 10.0, 8),
        target_returns=np.linspace(0.0, 10.0, 8) + 0.5,
        raw_spreads=np.full(8, 0.5),
        value_ref_scale=1.0,
        state_delta_ref_scale=1.0,
    )
    actor = LatentActor(wm_cfg.latent_dim, desc_dim, action_dim, hidden_dim=16)
    descs = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    agent = DualProcessAgent(
        actor=actor,
        world_model=wm,
        calibrator=cal,
        archive_descriptors=descs,
        config=AgentConfig(online_window=2, residual_min_steps=2, gamma=0.9),
        uncertainty_source="rms",
    )
    agent.reset_episode()
    for _ in range(3):
        agent.observe_transition(s0[0], torch.zeros(action_dim), 1.0, s0[0] + 0.5)
    q_before, _ = agent._evaluate_niches(s0[0])
    # Perturb value heads hugely while keeping reward heads fixed: adapted niche q must remain invariant.
    with torch.no_grad():
        for p in wm.value_heads.parameters():
            p.add_(100.0)
    q_after, _ = agent._evaluate_niches(s0[0])
    assert np.allclose(q_before, q_after, atol=1e-4)


def test_conformal_serialization_and_cached_quantiles() -> None:
    """MondrianEnsembleCalibrator round-trips strict JSON (incl. inf) and caches exact stratum quantiles."""
    rng = np.random.default_rng(77)
    preds = rng.normal(100.0, 20.0, 200)
    targets = preds + rng.normal(0.0, 4.0, 200)
    spreads = np.abs(rng.normal(2.0, 0.5, 200)) + 0.1
    dyn_errs = np.abs(rng.normal(0.25, 0.06, 200)) + 0.01

    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, pac_delta=0.10, num_strata=4, fallback_strata=3, min_stratum_episodes=40)
    )
    tbl = cal.fit_horizon(
        5,
        preds,
        targets,
        spreads,
        value_ref_scale=2.0,
        state_delta_ref_scale=0.3,
        use_pac=True,
        dyn_rmse_threshold=0.5,
        cal_dyn_errs=dyn_errs,
        step_dyn_rmse_threshold=0.8,
    )
    assert tbl.cal_dyn_median is not None
    assert np.isclose(tbl.cal_dyn_median, float(np.median(dyn_errs)))
    for pred_val in (60.0, 95.0, 110.0, 145.0):
        stratum_errs = tbl.dyn_errs_for_pred(pred_val)
        assert stratum_errs is not None
        assert np.isclose(tbl.dyn_median_for_pred(pred_val), float(np.median(stratum_errs)))
        assert np.isclose(tbl.dyn_q80_for_pred(pred_val), float(np.quantile(stratum_errs, 0.80)))

    # Fallback computation when a MondrianTable is constructed manually without precomputed fields.
    manual_tbl = MondrianTable(
        horizon=5,
        alpha=0.10,
        num_strata=1,
        bin_edges=np.array([], dtype=np.float64),
        scales=np.array([1.5], dtype=np.float64),
        stratum_counts=(200,),
        spread_floor=0.1,
        u_max=10.0,
        cal_dyn_errs=np.sort(dyn_errs),
    )
    assert np.isclose(manual_tbl.dyn_median_for_pred(100.0), float(np.median(dyn_errs)))
    assert np.isclose(manual_tbl.dyn_q80_for_pred(100.0), float(np.quantile(dyn_errs, 0.80)))

    # Strict JSON round-trip (allow_nan=False) for both finite and infinite conformal scales/u_max.
    cal_inf = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=1e-6, pac_delta=None, num_strata=1, fallback_strata=1, min_stratum_episodes=2)
    )
    tbl_inf = cal_inf.fit_horizon(25, preds[:5], targets[:5], spreads[:5])
    assert math.isinf(tbl_inf.scales[0])
    assert math.isinf(tbl_inf.u_max)

    for original in (cal, cal_inf):
        raw_json = json.dumps(original.to_dict(), allow_nan=False)
        restored = MondrianEnsembleCalibrator.from_dict(json.loads(raw_json))
        assert restored.config == original.config
        assert restored.horizons == original.horizons
        for h in original.horizons:
            ta, tb = original.get_table(h), restored.get_table(h)
            assert np.array_equal(ta.bin_edges, tb.bin_edges)
            assert not tb.bin_edges.flags.writeable
            assert np.array_equal(ta.scales, tb.scales)
            assert not tb.scales.flags.writeable
            assert ta.u_max == tb.u_max
            assert ta.cal_dyn_median == tb.cal_dyn_median
            assert ta.stratum_dyn_medians == tb.stratum_dyn_medians
            assert ta.stratum_dyn_q80s == tb.stratum_dyn_q80s
            if ta.cal_scores is not None:
                assert tb.cal_scores is not None
                for sa, sb in zip(ta.cal_scores, tb.cal_scores, strict=True):
                    assert np.array_equal(sa, sb)
                    assert not sb.flags.writeable


def test_residual_adapter_ring_buffer_dirty_and_lazy_reward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ring-buffer wrap-around, _dirty short-circuit, drift cache, flush, lazy rewards, and linear ridge fallback."""
    torch.manual_seed(31)
    wm = ValueEnsemble(
        4, 2, 2, aux_dim=2, config=WorldModelConfig(latent_dim=6, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2)
    )
    wm.eval()
    delta_std = torch.ones(4, dtype=torch.float32)

    # 1. Chronological wrap-around beyond buffer_size + _dirty short-circuit + cached normalized_drift + lazy raw_reward parity.
    lazy_adapter = ResidualDynamicsAdapter(4, 2, buffer_size=4, min_steps=3, ridge_lambda=5.0, delta_std=delta_std)
    eager_adapter = ResidualDynamicsAdapter(4, 2, buffer_size=4, min_steps=3, ridge_lambda=5.0, delta_std=delta_std)

    resolve_calls = 0
    orig_resolve = lazy_adapter._resolve_pending_rewards

    def _spy_resolve(active_slots: list[int]) -> None:
        nonlocal resolve_calls
        resolve_calls += 1
        orig_resolve(active_slots)

    monkeypatch.setattr(lazy_adapter, "_resolve_pending_rewards", _spy_resolve)

    states = [torch.full((4,), float(i)) for i in range(6)]
    actions = [torch.full((2,), 0.1 * i) for i in range(6)]
    nom_deltas = [torch.full((4,), 0.5 + 0.1 * i) for i in range(6)]
    # First 2 entries (dropped on wrap-around) and entry 2 are small; entries 3..5 are shifted.
    res_deltas = [torch.full((4,), 0.05 if i < 3 else 0.6 + 0.1 * i) for i in range(6)]

    for i in range(6):
        raw_r = 1.5 + 0.25 * i
        with torch.no_grad():
            z_k = wm.encode_k(states[i].unsqueeze(0), detach=True)
            a_k = actions[i].unsqueeze(0).unsqueeze(0).expand(wm.config.ensemble_size, -1, -1)
            nom_r = float(wm.predict_rewards_k(z_k, a_k).mean().item())
        lazy_adapter.add(states[i], actions[i], res_deltas[i], nom_delta=nom_deltas[i], raw_reward=raw_r, world_model=wm)
        eager_adapter.add(states[i], actions[i], res_deltas[i], nom_delta=nom_deltas[i], reward_residual=raw_r - nom_r)

    assert len(lazy_adapter) == 4
    assert resolve_calls == 0  # Lazy rewards must NOT be evaluated before fit().
    assert [float(s[0].item()) for s, _, _ in lazy_adapter._buffer] == [2.0, 3.0, 4.0, 5.0]

    assert lazy_adapter.fit()
    assert eager_adapter.fit()
    assert resolve_calls == 1
    assert np.isclose(lazy_adapter.predict_reward_offset(), eager_adapter.predict_reward_offset(), atol=1e-5)
    assert lazy_adapter._affine_gain is not None
    assert eager_adapter._affine_gain is not None
    assert torch.allclose(lazy_adapter._affine_gain, eager_adapter._affine_gain, atol=1e-6)

    # _dirty short-circuit: second fit() must be a no-op.
    assert not lazy_adapter._dirty
    assert lazy_adapter.fit()
    assert resolve_calls == 1

    # Cached normalized_drift matches recomputation and invalidates on new add().
    drift_1 = lazy_adapter.normalized_drift()
    assert lazy_adapter._cached_norm_drift_key is not None
    assert np.isclose(drift_1, lazy_adapter.normalized_drift(), atol=0.0)
    lazy_adapter.add(states[5] + 1.0, actions[5], torch.full((4,), 3.0), nom_delta=nom_deltas[5], raw_reward=2.0, world_model=wm)
    assert lazy_adapter._cached_norm_drift_key is None
    assert lazy_adapter.normalized_drift() > drift_1

    # 2. Vectorized flush_stale_nominal drops low-residual entries while keeping high-residual entries in chronological order.
    flusher = ResidualDynamicsAdapter(4, 2, buffer_size=6, min_steps=2, ridge_lambda=5.0, delta_std=delta_std)
    for idx, mag in enumerate((0.05, 1.2, 0.02, 1.5, 0.01)):
        flusher.add(
            torch.full((4,), float(idx)),
            torch.zeros(2),
            torch.full((4,), mag),
            nom_delta=torch.ones(4),
            reward_residual=0.0,
        )
    dropped = flusher.flush_stale_nominal(dyn_norm_threshold=0.5, min_keep=1)
    assert dropped == 2  # Drops idx 0 (0.05) and idx 2 (0.02); retains idx 1 (1.2), idx 3 (1.5), and tail idx 4 (min_keep=1).
    assert [float(s[0].item()) for s, _, _ in flusher._buffer] == [1.0, 3.0, 4.0]

    # 3. Linear ridge fallback (nom_delta=None) uses _weights and leaves _affine_gain as None.
    ridge = ResidualDynamicsAdapter(4, 2, buffer_size=8, min_steps=3, ridge_lambda=1.0)
    for _ in range(4):
        ridge.add(torch.randn(4), torch.randn(2), torch.randn(4), nom_delta=None)
    assert ridge.fit()
    assert ridge._weights is not None
    assert ridge._affine_gain is None
    pred_res = ridge.predict_correction(torch.zeros(4), torch.zeros(2))
    assert pred_res.shape == (4,)
    assert torch.all(torch.isfinite(pred_res))


def test_value_spread_mode_and_adapted_niche_eta_hooks() -> None:
    """Verify ValueEnsemble.value_spread_mode (wm+qd+agent) and Prop. 2 adapted_niche_value_weight eta hook."""
    from calibqd.qd import PolicySpec, _rollout_candidates_in_world_model

    torch.manual_seed(29)
    state_dim, action_dim, desc_dim = 4, 2, 2
    wm_cfg = WorldModelConfig(
        latent_dim=6, hidden_dim=16, ensemble_size=4, horizon=5, online_window=2, gamma=0.9, use_state_delta_anchor=True
    )
    wm = ValueEnsemble(state_dim, action_dim, desc_dim, aux_dim=2, config=wm_cfg)
    wm.eval()
    assert wm.value_spread_mode == "horizon_matched"
    assert wm.use_state_anchored_value_spread(2) is True
    assert wm.use_state_anchored_value_spread(5) is False
    with pytest.raises(ValueError, match="value_spread_mode"):
        wm.value_spread_mode = "invalid_mode"

    s0 = torch.randn(3, state_dim)
    desc = torch.zeros(3, desc_dim)
    act_w = torch.randn(3, wm_cfg.online_window, action_dim)
    act_h = torch.randn(3, wm_cfg.horizon, action_dim)
    spec = PolicySpec(latent_dim=6, hidden_dim=4, action_dim=2, residual_scale=0.5)
    sols = np.random.default_rng(29).normal(0.0, 0.3, size=(2, spec.param_dim))

    def _dummy_desc(traj: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        del actions
        return torch.sigmoid(traj[..., 0, :desc_dim])

    st_w_default = wm.rollout_return_stats(s0, act_w, desc)
    st_h_default = wm.rollout_return_stats(s0, act_h, desc)
    qd_h_default = _rollout_candidates_in_world_model(
        wm, sols, s0, spec, wm_cfg.horizon, _dummy_desc, track_delta_spread=True, require_state_anchor=True
    )

    gv_before = wm._graph_version
    wm.value_spread_mode = "latent"
    assert wm._graph_version == gv_before + 1
    st_w_lat = wm.rollout_return_stats(s0, act_w, desc)
    assert torch.allclose(st_w_lat.value_spread, st_w_lat.head_returns.std(dim=0, unbiased=False), atol=1e-6)
    assert not torch.allclose(st_w_lat.value_spread, st_w_default.value_spread, atol=1e-5)

    wm.value_spread_mode = "state_anchored"
    st_h_sa = wm.rollout_return_stats(s0, act_h, desc)
    _, ref_h_sa_spread = wm._rollout_state_delta_and_value_spread(s0, act_h, desc, wm_cfg.gamma)
    assert torch.allclose(st_h_sa.value_spread, ref_h_sa_spread, atol=1e-6)
    qd_h_sa = _rollout_candidates_in_world_model(
        wm, sols, s0, spec, wm_cfg.horizon, _dummy_desc, track_delta_spread=True, require_state_anchor=True
    )
    assert not np.allclose(qd_h_sa[2], qd_h_default[2], atol=1e-5)

    wm.value_spread_mode = "horizon_matched"
    st_w_restored = wm.rollout_return_stats(s0, act_w, desc)
    st_h_restored = wm.rollout_return_stats(s0, act_h, desc)
    assert float((st_w_restored.value_spread - st_w_default.value_spread).abs().max().item()) == 0.0
    assert float((st_h_restored.value_spread - st_h_default.value_spread).abs().max().item()) == 0.0

    # Adapted niche scoring eta hook + latent vs state-anchored niche u_cal consistency.
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=2, fallback_strata=2, min_stratum_episodes=2, pac_delta=None)
    )
    cal.fit_horizon(
        2,
        pred_returns=np.linspace(0.0, 10.0, 24),
        target_returns=np.linspace(0.0, 10.0, 24) + 0.5,
        raw_spreads=np.full(24, 0.5),
        value_ref_scale=1.0,
        state_delta_ref_scale=1.0,
    )
    actor = LatentActor(wm_cfg.latent_dim, desc_dim, action_dim, hidden_dim=16)
    descs = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    ag_cfg = AgentConfig(online_window=2, residual_min_steps=2, gamma=0.9)

    for bad_eta in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="adapted_niche_value_weight"):
            DualProcessAgent(actor, wm, cal, descs, config=ag_cfg, uncertainty_source="rms", adapted_niche_value_weight=bad_eta)

    def _make_adapted_agent(eta: float | None = None) -> DualProcessAgent:
        kwargs: dict[str, object] = {} if eta is None else {"adapted_niche_value_weight": eta}
        ag = DualProcessAgent(actor, wm, cal, descs, config=ag_cfg, uncertainty_source="rms", **kwargs)  # type: ignore[arg-type]
        ag.reset_episode()
        for _ in range(3):
            ag.observe_transition(s0[0], torch.zeros(action_dim), 1.0, s0[0] + 0.5)
        return ag

    ag_default = _make_adapted_agent(None)
    ag_eta0 = _make_adapted_agent(0.0)
    ag_eta25 = _make_adapted_agent(0.25)
    ag_eta50 = _make_adapted_agent(0.50)

    q_def, u_def = ag_default._evaluate_niches(s0[0])
    q_0, u_0 = ag_eta0._evaluate_niches(s0[0])
    assert np.all(np.isfinite(u_def))
    assert float(np.max(np.abs(q_def - q_0))) == 0.0
    assert float(np.max(np.abs(u_def - u_0))) == 0.0

    # Under value_spread_mode='latent', _evaluate_niches uses latent w-step value spread for u_cal.
    wm.value_spread_mode = "latent"
    _, u_lat = ag_eta0._evaluate_niches(s0[0])
    wm.value_spread_mode = "horizon_matched"
    assert np.all(np.isfinite(u_lat))
    assert not np.allclose(u_lat, u_0, atol=1e-6)

    q_25_before, _ = ag_eta25._evaluate_niches(s0[0])
    q_50_before, _ = ag_eta50._evaluate_niches(s0[0])
    # Exact Prop. 2 linear identity: R_{2w} = q_0 * (1 - gamma^{2w}), and q(0.5) - R_{2w} = 2 * (q(0.25) - R_{2w}).
    r_2w = q_0 * (1.0 - (ag_cfg.gamma ** (2 * ag_cfg.online_window)))
    assert np.allclose(q_50_before - r_2w, 2.0 * (q_25_before - r_2w), atol=1e-4)

    # Exact Prop. 2 analytical shift when biasing V_nom output by +20.0.
    delta_v = 20.0
    with torch.no_grad():
        wm.value_heads.out_layer.bias.add_(delta_v)
    q_0_after, _ = ag_eta0._evaluate_niches(s0[0])
    q_50_after, _ = ag_eta50._evaluate_niches(s0[0])
    expected_shift = 0.50 * (ag_cfg.gamma ** (2 * ag_cfg.online_window)) * delta_v * float(wm.return_std.item())
    assert np.allclose(q_0_after, q_0, atol=1e-5)
    assert np.allclose(q_50_after - q_50_before, expected_shift, atol=1e-4)


def test_phase0_cusum_unconditional_bonferroni_e_value() -> None:
    """Unconditional Bonferroni p_t = min(1, 2*min(p_td, p_dyn)) keeps E[e(p_t)] < 1 on independent steps."""
    rng = np.random.default_rng(12345)
    n = 200_000
    p_td = rng.random(n)
    p_dyn = rng.random(n)
    p_bonf = np.minimum(1.0, 2.0 * np.minimum(p_td, p_dyn))
    kappa, p_min = 0.30, 0.005
    e_vals = kappa * (np.maximum(p_bonf, p_min) ** (kappa - 1.0))
    assert float(np.mean(p_bonf <= 0.05)) <= 0.052
    assert float(np.mean(e_vals)) < 0.88

    # Verify DualProcessAgent applies unconditional Bonferroni for t > 2w.
    torch.manual_seed(0)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2, use_state_delta_anchor=True
        ),
    )
    with torch.no_grad():
        for mod in (wm.encoder, wm.dynamics_heads, wm.reward_heads, wm.aux_heads, wm.value_heads, wm.state_delta_anchor):
            assert mod is not None
            for p in mod.parameters():
                p.zero_()
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=40, pac_delta=None))
    cal.fit_horizon(
        2,
        pred_returns=np.zeros(40, dtype=np.float64),
        target_returns=np.arange(1, 41, dtype=np.float64),
        raw_spreads=np.ones(40, dtype=np.float64),
        dyn_rmse_threshold=100.0,
        cal_dyn_errs=np.full(40, 0.2, dtype=np.float64),
    )
    actor = LatentActor(latent_dim, desc_dim, action_dim, hidden_dim=16)
    descs = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    agent = DualProcessAgent(
        actor,
        wm,
        cal,
        descs,
        config=AgentConfig(
            online_window=2,
            confirm_windows=5,
            conformal_cusum_kappa=0.30,
            conformal_cusum_drift=0.05,
            conformal_cusum_threshold=10.0,
        ),
        uncertainty_source="value",
    )
    agent.reset_episode()
    s0 = torch.zeros(state_dim)
    a0 = torch.zeros(action_dim)
    ns_mild = torch.tensor([0.5, 0.0, 0.0, 0.0])  # norm_r = 0.25 > 0.20 (p_dyn = 1/41), well below 10 * dyn_thr
    for step in range(6):
        agent.act(s0)
        agent.observe_transition(s0, a0, 0.0, ns_mild if step >= 4 else s0)
    agent.act(s0)  # _step = 7 > 2*w = 4
    assert agent._cusum_score > 0.0


def test_phase0_delta_r_invariance_tier2_and_mppi_and_td_usage() -> None:
    """Scalar delta_r leaves Tier-2 UCB rankings and RA-MPPI actions invariant while adjusting adapted TD monitoring."""
    from calibqd.agent import run_mppi_plan_with_mean

    torch.manual_seed(7)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim, hidden_dim=16, ensemble_size=3, horizon=4, online_window=2, use_state_delta_anchor=True
        ),
    )
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=20, pac_delta=None))
    cal.fit_horizon(2, np.zeros(20), np.linspace(0.1, 2.0, 20), np.ones(20))
    actor = LatentActor(latent_dim, desc_dim, action_dim, hidden_dim=16)
    descs = torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], dtype=torch.float32)
    cfg = AgentConfig(online_window=2, residual_min_steps=2, mppi_horizon=3, mppi_samples=8, mppi_iterations=2, mppi_reward_adapt=True)

    s0 = torch.randn(state_dim)
    a0 = torch.zeros(action_dim)

    def _build_with_reward(raw_r: float) -> DualProcessAgent:
        ag = DualProcessAgent(actor, wm, cal, descs, config=cfg, uncertainty_source="rms")
        ag.reset_episode()
        for _ in range(3):
            ag.observe_transition(s0, a0, raw_r, s0 + 0.3)
        return ag

    ag_zero = _build_with_reward(0.0)
    ag_high = _build_with_reward(15.0)
    assert abs(ag_high.residual_adapter.predict_reward_offset() - ag_zero.residual_adapter.predict_reward_offset()) > 1.0

    q_zero, u_zero = ag_zero._evaluate_niches(s0)
    q_high, u_high = ag_high._evaluate_niches(s0)
    assert np.allclose(q_zero, q_high, atol=1e-6)
    assert np.allclose(u_zero, u_high, atol=1e-6)

    torch.manual_seed(99)
    act_zero, adp_z, _ = run_mppi_plan_with_mean(
        wm, s0, descs[0], cfg, residual_adapter=ag_zero.residual_adapter, adapt_residual=True
    )
    torch.manual_seed(99)
    act_high, adp_h, _ = run_mppi_plan_with_mean(
        wm, s0, descs[0], cfg, residual_adapter=ag_high.residual_adapter, adapt_residual=True
    )
    assert adp_z
    assert adp_h
    assert torch.allclose(act_zero, act_high, atol=1e-6)

    # Adapted window TD monitoring MUST reflect delta_r non-trivially.
    td_zero = ag_zero._compute_adapted_window_td_details(s0)
    td_high = ag_high._compute_adapted_window_td_details(s0)
    assert td_zero is not None
    assert td_high is not None
    assert not math.isclose(td_zero[2], td_high[2], abs_tol=1e-3)


def test_phase0_switch_margin_zero_pre_flush_and_rejected_ucb_counts() -> None:
    """Verify switch_margin=0.0 blocks inferior backups, rejected switches preserve _ucb_counts, and flush precedes selection."""
    torch.manual_seed(11)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2, use_state_delta_anchor=True
        ),
    )
    with torch.no_grad():
        for mod in (wm.encoder, wm.dynamics_heads, wm.reward_heads, wm.aux_heads, wm.value_heads, wm.state_delta_anchor):
            assert mod is not None
            for p in mod.parameters():
                p.zero_()
        # Make niche 0 strictly higher-valued than niche 1 in BOTH value_heads (unadapted)
        # and reward_heads (adapted Eq. 13) so switch_margin=0.0 must reject switching to niche 1.
        for ln in wm.value_heads.norms:
            ln.weight.fill_(1.0)
        wm.value_heads.linears[0].weight[:, -desc_dim:, 0] = -1.0
        wm.value_heads.linears[1].weight[:, 0, 0] = 1.0
        wm.value_heads.out_layer.weight[:, 0, 0] = 5.0
        for ln in wm.reward_heads.norms:
            ln.weight.fill_(1.0)
        wm.reward_heads.linears[0].weight[:, -action_dim, 0] = 1.0
        wm.reward_heads.linears[0].weight[:, -action_dim, 1] = -1.0
        wm.reward_heads.linears[1].weight[:, 0, 0] = 1.0
        wm.reward_heads.linears[1].weight[:, 1, 1] = 1.0
        wm.reward_heads.out_layer.weight[:, 0, 0] = 5.0
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=20, pac_delta=None))
    cal.fit_horizon(
        2,
        pred_returns=np.zeros(20),
        target_returns=np.full(20, 0.1),
        raw_spreads=np.ones(20),
        cal_dyn_errs=np.full(20, 0.2),
    )

    class _ConstPolicy(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.val = val
            self.uses_raw_state = True
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, z: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
            ref = state if state is not None else z
            return torch.full((ref.shape[0], action_dim), self.val, device=ref.device, dtype=ref.dtype)

    nom_pol = _ConstPolicy(+1.0)
    actor = LatentActor(latent_dim, desc_dim, action_dim, hidden_dim=16, base_policy=_ConstPolicy(-1.0))
    descs = torch.tensor([[0.0, 0.0], [2.0, 2.0]], dtype=torch.float32)

    # 1. switch_margin=0.0 rejects inferior backup and does NOT increment _ucb_counts.
    ag_strict = DualProcessAgent(
        actor,
        wm,
        cal,
        descs,
        config=AgentConfig(
            online_window=2,
            confirm_windows=1,
            switch_margin=0.0,
            mppi_horizon=2,
            mppi_samples=4,
            mppi_iterations=1,
            residual_min_steps=2,
        ),
        uncertainty_source="value",
        nominal_policy=nom_pol,
    )
    ag_strict.reset_episode()
    s0 = torch.zeros(state_dim)
    a0 = torch.zeros(action_dim)
    ns_fault = torch.tensor([2.0, 0.0, 0.0, 0.0])

    # Pre-load 2 stale nominal transitions + 2 fault transitions; verify flush runs BEFORE _select_niche_ucb_with_scores.
    seen_buf_lens: list[int] = []
    orig_select = ag_strict._select_niche_ucb_with_scores

    def _spy_select(*args: object, **kwargs: object) -> tuple[int, float, float, float]:
        seen_buf_lens.append(len(ag_strict.residual_adapter))
        return orig_select(*args, **kwargs)  # type: ignore[arg-type]

    ag_strict._select_niche_ucb_with_scores = _spy_select  # type: ignore[method-assign]
    ag_strict.act(s0)
    ag_strict.observe_transition(s0, a0, 0.0, s0)
    ag_strict.act(s0)
    ag_strict.observe_transition(s0, a0, 0.0, s0)
    ag_strict.act(s0)  # step 3: clean window
    ag_strict.observe_transition(s0, a0, 50.0, ns_fault)
    ag_strict.act(s0)
    ag_strict.observe_transition(s0, a0, 50.0, ns_fault)
    _, info_rej = ag_strict.act(s0)  # step 5: alarm triggers; flush runs before selection!
    assert seen_buf_lens == [2], f"Expected buffer flushed from 4 -> 2 before selection; got {seen_buf_lens}"
    assert info_rej.mode == "system2_ra_mppi"
    assert ag_strict._active_niche == 0
    assert np.allclose(ag_strict._ucb_counts, np.zeros(2))

    # 2. switch_margin=None explicitly allows switching even when backup scores below nominal.
    ag_bypass = DualProcessAgent(
        actor,
        wm,
        cal,
        descs,
        config=AgentConfig(online_window=2, confirm_windows=1, switch_margin=None, mppi_horizon=2, mppi_samples=4, mppi_iterations=1),
        uncertainty_source="value",
    )
    ag_bypass.reset_episode()
    for _ in range(2):
        ag_bypass.act(s0)
        ag_bypass.observe_transition(s0, a0, 50.0, s0)
    _, info_sw = ag_bypass.act(s0)
    assert info_sw.mode == "niche_switch"
    assert info_sw.active_niche == 1
    assert ag_bypass._ucb_counts[1] == pytest.approx(1.0)


def test_phase0_mpr_cell0_nominal_parity_and_always_on_stride() -> None:
    """Verify MPR scores cell 0 using nominal_policy (not prior_policy) and AlwaysOnMPCBaseline honors replan_stride."""
    from calibqd.baselines import MultiPolicyRouterBaseline

    torch.manual_seed(3)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(latent_dim=latent_dim, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2, use_state_delta_anchor=True),
    )

    class _ConstPolicy(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.val = val
            self.uses_raw_state = True
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, z: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
            ref = state if state is not None else z
            return torch.full((ref.shape[0], action_dim), self.val, device=ref.device, dtype=ref.dtype)

    prior_neg = _ConstPolicy(-0.8)
    nom_pos = _ConstPolicy(+0.8)
    spec = PolicySpec(latent_dim=latent_dim, hidden_dim=4, action_dim=action_dim)
    elites = np.zeros((2, spec.param_dim), dtype=np.float32)
    descs = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    cfg = AgentConfig(online_window=2, mppi_horizon=3, mppi_samples=4, mppi_iterations=1, s2_replan_stride=2)

    mpr_with_nom = MultiPolicyRouterBaseline(
        wm, elites, descs, spec, calibrator=None, config=cfg, base_policy=prior_neg, nominal_policy=nom_pos
    )
    mpr_only_nom = MultiPolicyRouterBaseline(
        wm, elites, descs, spec, calibrator=None, config=cfg, base_policy=nom_pos, nominal_policy=nom_pos
    )
    s0 = torch.zeros(state_dim)
    q_with, _ = mpr_with_nom._evaluate_elites(s0)
    q_ref, _ = mpr_only_nom._evaluate_elites(s0)
    assert q_with[0] == pytest.approx(q_ref[0], abs=1e-5)

    ao_stride2 = AlwaysOnMPCBaseline(
        wm,
        descs[0],
        config=cfg,
        beta_uncertainty=0.0,
        adapt_residual=False,
        mppi_horizon=3,
        mppi_samples=4,
        mppi_iterations=1,
        replan_stride=2,
    )
    ao_stride2.reset_episode()
    _, _ = ao_stride2.act(s0)
    assert len(ao_stride2._action_queue) == 1
    expected_next = ao_stride2._action_queue[0].clone()
    act2, info2 = ao_stride2.act(s0)
    assert torch.allclose(act2, expected_next, atol=1e-6)
    assert info2.mode == "system2_mpc"
    assert len(ao_stride2._action_queue) == 0


def test_phase0_leak_free_val_fitted_calibration_and_mc_horizon() -> None:
    """Verify val_episodes fits (val_ref, dyn_ref, spread_floor, bin_edges) independently of cal_episodes."""
    from calibqd.config import CalibQDConfig
    from calibqd.datasets import Episode
    from calibqd.metrics import fit_calibrators

    torch.manual_seed(5)
    rng = np.random.default_rng(5)
    state_dim, action_dim, desc_dim = 4, 2, 2
    cfg = CalibQDConfig(
        world_model=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2, use_state_delta_anchor=True),
        conformal=ConformalConfig(alpha=0.10, pac_delta=0.10, num_strata=2, fallback_strata=2, min_stratum_episodes=10),
        agent=AgentConfig(online_window=2),
    )
    wm = ValueEnsemble(state_dim=state_dim, action_dim=action_dim, desc_dim=desc_dim, config=cfg.world_model)

    def _make_eps(n_eps: int, scale: float, mc_offset: float) -> list[Episode]:
        eps: list[Episode] = []
        for idx in range(n_eps):
            t_len = 6
            st = rng.normal(0.0, scale, size=(t_len, state_dim)).astype(np.float32)
            act = rng.uniform(-1.0, 1.0, size=(t_len, action_dim)).astype(np.float32)
            rew = np.ones(t_len, dtype=np.float32)
            ns = st + 0.1
            dones = np.zeros(t_len, dtype=np.bool_)
            dones[-1] = True
            mc = np.full(t_len, mc_offset, dtype=np.float32)
            aux = np.zeros((t_len, 2), dtype=np.float32)
            desc = np.array([0.5, 0.5], dtype=np.float32)
            eps.append(
                Episode(
                    states=st,
                    actions=act,
                    rewards=rew,
                    next_states=ns,
                    dones=dones,
                    episode_id=f"ep_{idx}",
                    mc_returns=mc,
                    aux_targets=aux,
                    descriptor=desc,
                )
            )
        return eps

    val_eps = _make_eps(30, scale=1.0, mc_offset=5.0)
    cal_eps_a = _make_eps(30, scale=1.0, mc_offset=10.0)
    cal_eps_b = _make_eps(30, scale=2.5, mc_offset=200.0)

    cals_a = fit_calibrators(
        wm, cal_eps_a, cfg, np.random.default_rng(10), torch.device("cpu"),
        sources=("rms",), val_episodes=val_eps, use_mc_targets_for_horizon=True,
    )
    cals_b = fit_calibrators(
        wm, cal_eps_b, cfg, np.random.default_rng(10), torch.device("cpu"),
        sources=("rms",), val_episodes=val_eps, use_mc_targets_for_horizon=True,
    )
    tbl_w_a = cals_a["rms"].get_table(2)
    tbl_w_b = cals_b["rms"].get_table(2)
    # Preprocessing fitted strictly on val_eps must be identical regardless of cal_eps_a vs cal_eps_b.
    assert tbl_w_a.value_ref_scale == pytest.approx(tbl_w_b.value_ref_scale)
    assert tbl_w_a.state_delta_ref_scale == pytest.approx(tbl_w_b.state_delta_ref_scale)
    assert tbl_w_a.spread_floor == pytest.approx(tbl_w_b.spread_floor)
    assert np.allclose(tbl_w_a.bin_edges, tbl_w_b.bin_edges)

    # At horizon H=4 with use_mc_targets_for_horizon=True, larger mc_offset=200 inflates calibration scale vs mc_offset=10.
    tbl_h_a = cals_a["rms"].get_table(4)
    tbl_h_b = cals_b["rms"].get_table(4)
    assert float(np.median(tbl_h_b.scales)) > float(np.median(tbl_h_a.scales)) * 5.0


def test_phase0_end_to_end_timing_warmup_and_ddof1() -> None:
    """Verify evaluate_agent_in_env includes observe_transition timing, runs untimed warmup, and uses ddof=1 std."""
    import time as _time

    from calibqd.environments import DynamicsPerturbation, evaluate_agent_in_env

    class _FakeEnv:
        def __init__(self) -> None:
            self._ep_calls = 0
            self._step = 0
            self._ep_rewards = [1.0, 4.0, 7.0]

        def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, object]]:
            self._step = 0
            self._seed = seed
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
            del action
            self._step += 1
            rew = 0.0 if self._seed == 100_009 else self._ep_rewards[(self._seed or 0) - 10]
            return np.zeros(4, dtype=np.float32), float(rew), self._step >= 2, False, {}

        def close(self) -> None:
            return None

    class _SlowObserveAgent:
        def __init__(self) -> None:
            self.resets = 0
            self.obs_calls = 0

        def reset_episode(self) -> None:
            self.resets += 1

        def act(self, obs: torch.Tensor) -> tuple[np.ndarray, dict[str, object]]:
            del obs
            return np.zeros(2, dtype=np.float32), {"mode": "system1"}

        def observe_transition(self, s: torch.Tensor, a: torch.Tensor, r: float, ns: torch.Tensor) -> None:
            del s, a, r, ns
            self.obs_calls += 1
            _time.sleep(0.002)

    env = _FakeEnv()
    agent = _SlowObserveAgent()
    summary = evaluate_agent_in_env(
        "Fake-v0",
        agent,
        DynamicsPerturbation(name="nominal"),
        num_episodes=3,
        max_steps=5,
        seed=10,
        device=torch.device("cpu"),
        env=env,
        warmup_steps=2,
    )
    assert agent.resets == 4  # 1 warmup + 3 timed episodes
    assert summary.episode_returns == (2.0, 8.0, 14.0)
    assert summary.std_return == pytest.approx(float(np.std([2.0, 8.0, 14.0], ddof=1)), rel=1e-6)
    assert summary.mean_observe_ms >= 1.0
    assert summary.mean_step_ms == pytest.approx(summary.mean_act_ms + summary.mean_observe_ms, rel=1e-6)
    assert summary.mean_post_fault_return is None


def test_servo_perturbation_and_post_fault_return() -> None:
    """Verify affine position-servo scaling preserves ctrl equilibrium and sudden faults log post_fault_return."""
    from calibqd.environments import evaluate_agent_in_env

    class _DummyBox:
        def __init__(self, dim: int) -> None:
            self.shape = (dim,)
            self.low = np.full(dim, -1.0, dtype=np.float32)
            self.high = np.full(dim, 1.0, dtype=np.float32)
            self.dtype = np.float32

    class _ServoModel:
        def __init__(self) -> None:
            self.body_mass = np.array([1.0, 2.0], dtype=np.float64)
            self.body_inertia = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float64)
            self.geom_friction = np.array([[1.0, 0.1, 0.01]], dtype=np.float64)
            # Actuator 0 and 1 are position servos (biastype=1); actuator 2 is a torque motor (biastype=0).
            self.actuator_biastype = np.array([1, 1, 0], dtype=np.int32)
            self.actuator_gainprm = np.array([[10.0, 0.0], [2.0, 0.0], [1.0, 0.0]], dtype=np.float64)
            self.actuator_biasprm = np.array([[0.0, -10.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)

    class _ServoEnv:
        def __init__(self) -> None:
            self.action_space = _DummyBox(3)
            self.observation_space = _DummyBox(4)
            self.model = _ServoModel()
            self.data = None
            self.recorded_actions: list[np.ndarray] = []
            self._step = 0

        @property
        def unwrapped(self) -> _ServoEnv:
            return self

        def reset(self, *, seed: int | None = None, options=None):
            del seed, options
            self._step = 0
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            self.recorded_actions.append(np.array(action, copy=True))
            self._step += 1
            rew = 10.0 if self._step <= 2 else 1.0
            return np.zeros(4, dtype=np.float32), rew, self._step >= 5, False, {}

        def close(self) -> None:
            pass

    env = _ServoEnv()
    pert = DynamicsPerturbation("sudden_servo_0.7x", actuator_gain=0.7, fault_onset_step=2)
    wrapper = PerturbedMuJoCoWrapper(env, pert)
    act = np.array([0.8, -0.6, 0.5], dtype=np.float32)

    # Pre-onset (steps 0, 1): nominal stiffness and unscaled actions.
    wrapper.step(act)
    wrapper.step(act)
    assert np.allclose(env.model.actuator_gainprm[:, 0], [10.0, 2.0, 1.0])
    assert np.allclose(env.model.actuator_biasprm[:, 1], [-10.0, -2.0, 0.0])
    assert np.allclose(env.recorded_actions[-1], [0.8, -0.6, 0.5])

    # Post-onset (step 2): servos scale gainprm/biasprm jointly without shrinking ctrl; torque motor scales ctrl.
    wrapper.step(act)
    assert np.allclose(env.model.actuator_gainprm[:, 0], [7.0, 1.4, 1.0])
    assert np.allclose(env.model.actuator_biasprm[:, 1], [-7.0, -1.4, 0.0])
    assert np.allclose(env.recorded_actions[-1], [0.8, -0.6, 0.35])

    # reset() restores original servo parameters cleanly.
    wrapper.reset(seed=0)
    assert np.allclose(env.model.actuator_gainprm[:, 0], [10.0, 2.0, 1.0])
    assert np.allclose(env.model.actuator_biasprm[:, 1], [-10.0, -2.0, 0.0])

    # evaluate_agent_in_env separates post-fault return (steps 2,3,4 -> 3.0) from full episode (20 + 3 = 23.0).
    class _ZeroAgent:
        def reset_episode(self) -> None:
            pass

        def act(self, obs: torch.Tensor) -> tuple[np.ndarray, dict[str, object]]:
            del obs
            return np.zeros(3, dtype=np.float32), {"mode": "system1"}

    summary = evaluate_agent_in_env(
        "ServoFake-v0",
        _ZeroAgent(),
        pert,
        num_episodes=2,
        max_steps=5,
        seed=0,
        device=torch.device("cpu"),
        env=wrapper,
    )
    assert summary.mean_return == pytest.approx(23.0)
    assert summary.post_fault_episode_returns == (3.0, 3.0)
    assert summary.mean_post_fault_return == pytest.approx(3.0)
    wrapper.close()


def test_uncertainty_switch_margin_adapted_probing_and_batched_nom_r() -> None:
    """Verify uncertainty-scaled switch margin, periodic adapted nominal probing, and batched _eval_nom_r_slots."""
    from calibqd.adapters import _eval_nom_r_slots

    torch.manual_seed(17)
    state_dim, action_dim, desc_dim, latent_dim = 4, 2, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim,
            hidden_dim=16,
            ensemble_size=2,
            horizon=3,
            online_window=2,
            use_state_delta_anchor=True,
        ),
    )
    # 1. Batched _eval_nom_r_slots matches single-slot calls bit-for-bit.
    s_buf = torch.randn(5, state_dim)
    a_buf = torch.randn(5, action_dim)
    batched = _eval_nom_r_slots(wm, s_buf, a_buf, [0, 2, 4])
    singles = [_eval_nom_r_slots(wm, s_buf, a_buf, [i])[0] for i in (0, 2, 4)]
    assert np.allclose(batched, singles, atol=1e-5)

    # 2. Uncertainty-scaled switch margin blocks marginal backup switches from nominal cell 0.
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, num_strata=1, fallback_strata=1, min_stratum_episodes=20, pac_delta=None)
    )
    cal.fit_horizon(
        2,
        pred_returns=np.zeros(20),
        target_returns=np.full(20, 0.1),
        raw_spreads=np.ones(20),
        cal_dyn_errs=np.full(20, 0.2),
    )
    actor = LatentActor(latent_dim, desc_dim, action_dim, hidden_dim=16)
    descs = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    cfg = AgentConfig(
        online_window=2,
        confirm_windows=1,
        switch_margin=0.0,
        switch_margin_uncertainty_scale=5.0,
        probe_nominal_every_windows=2,
        probe_nominal_margin=0.0,
        mppi_horizon=2,
        mppi_samples=4,
        mppi_iterations=1,
    )
    ag = DualProcessAgent(actor, wm, cal, descs, config=cfg, uncertainty_source="value")
    # Tier2Selector enforces switch_margin + scale * best_u_cal on nominal cell 0.
    assert not ag.tier2_selector.should_switch(
        best_alt_idx=1,
        active_niche=0,
        nominal_niche=0,
        min_u_cal=1.0,
        best_u_cal=2.0,
        tau_oos=10.0,
        best_alt_ucb=15.0,
        current_ucb=10.0,  # delta=5.0 < 0 + 5.0 * 2.0 = 10.0
    )
    assert ag.tier2_selector.should_switch(
        best_alt_idx=1,
        active_niche=0,
        nominal_niche=0,
        min_u_cal=1.0,
        best_u_cal=2.0,
        tau_oos=10.0,
        best_alt_ucb=20.5,
        current_ucb=10.0,  # delta=10.5 >= 10.0
    )

    # 3. Periodic adapted nominal probing recovers cell 0 even when nominal RMSE stays above q_50.
    ag.reset_episode(initial_niche=1)
    ag._switched_from_nominal = True
    ag._evaluate_niches = lambda _s: (np.array([50.0, 10.0]), np.array([0.05, 0.05]))  # type: ignore[method-assign]
    ag._compute_td_residual_details = lambda _s: (0.01, 1.0, 0.0, 0.01, 1.0, 99.0)  # type: ignore[method-assign]
    s0 = torch.zeros(state_dim)
    a0 = torch.zeros(action_dim)
    # First clean adapted window (nominal RMSE=99 >> q50, so physical rollback does NOT increment).
    for _ in range(2):
        ag.shift_detector.record_step(s0, a0, 1.0)
    _, info1 = ag.act(s0)
    assert info1.mode == "system1"
    assert ag._active_niche == 1
    assert ag._post_switch_clean_windows == 0
    assert ag.shift_detector.adapted_clean_windows == 1
    # Second clean adapted window triggers periodic probe -> snaps back to nominal cell 0!
    for _ in range(2):
        ag.shift_detector.record_step(s0, a0, 1.0)
    _, info2 = ag.act(s0)
    assert info2.mode == "niche_switch"
    assert info2.active_niche == 0
    assert not ag._switched_from_nominal


def test_adaptive_desc_ranges_return_weights_and_spread_weights_checkpoint() -> None:
    """Verify train-only adaptive desc_ranges, stratified return weights, and StateDeltaEnsemble spread_weights compat."""
    from calibqd.datasets import (
        compute_train_desc_ranges,
        measure_descriptor_coverage,
        sample_return_weighted_state_actions,
    )

    rng = np.random.default_rng(23)
    eps: list[Episode] = []
    for i in range(40):
        t_len = 10
        st = rng.normal(size=(t_len, 6)).astype(np.float32)
        act = rng.uniform(-1.0, 1.0, size=(t_len, 2)).astype(np.float32)
        # Alternate high/low returns within the narrow Pen-like descriptor rectangle [0.3, 0.9] x [0.78, 0.90].
        rew = np.full(t_len, 10.0 if i % 2 == 0 else 1.0, dtype=np.float32)
        dones = np.zeros(t_len, dtype=np.bool_)
        dones[-1] = True
        desc = np.array([rng.uniform(0.3, 0.9), rng.uniform(0.78, 0.90)], dtype=np.float32)
        eps.append(
            Episode(
                states=st,
                actions=act,
                rewards=rew,
                next_states=st + 0.05,
                dones=dones,
                episode_id=f"ep_{i}",
                mc_returns=np.cumsum(rew[::-1])[::-1].copy(),
                aux_targets=np.zeros((t_len, 2), dtype=np.float32),
                descriptor=desc,
            )
        )

    ranges = compute_train_desc_ranges(eps)
    assert 0.20 <= ranges[0][0] < ranges[0][1] <= 0.98
    assert 0.70 <= ranges[1][0] < ranges[1][1] <= 0.96
    assert ranges[1][1] - ranges[1][0] < 0.30

    cov_full = measure_descriptor_coverage(eps, eps)
    assert cov_full == pytest.approx(1.0)

    s_w, a_w, w = sample_return_weighted_state_actions(eps, max_samples=400, rng=np.random.default_rng(0), beta=1.5)
    assert s_w.shape == (400, 6)
    assert a_w.shape == (400, 2)
    assert float(w.max()) > float(w.min()) * 2.0
    s_sub, a_sub, w_sub = sample_return_weighted_state_actions(eps, max_samples=150, rng=np.random.default_rng(1), beta=1.5)
    assert s_sub.shape == (150, 6)
    assert a_sub.shape == (150, 2)
    assert w_sub.shape == (150,)
    assert np.all(np.isfinite(w_sub))

    # Verify StateDeltaEnsemble spread_weights normalization and checkpoint loading when absent.
    torch.manual_seed(0)
    wm = ValueEnsemble(
        state_dim=6,
        action_dim=2,
        desc_dim=2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2, use_state_delta_anchor=True),
    )
    assert wm.state_delta_anchor is not None
    wm.state_delta_anchor.set_spread_weights(torch.tensor([1.0, 1.0, 1.0, 5.0, 1.0, 1.0]))
    assert float(wm.state_delta_anchor.spread_weights.sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert int(torch.argmax(wm.state_delta_anchor.spread_weights).item()) == 3
    minimal_sd = {k: v for k, v in wm.state_dict().items() if k != "state_delta_anchor.spread_weights"}
    wm.load_state_dict(minimal_sd, strict=True)
    assert torch.allclose(wm.state_delta_anchor.spread_weights, torch.full((6,), 1.0 / 6.0))


def test_td3bc_detector_modes_online_sgd_and_matched_mpr() -> None:
    """Verify TD3+BC offline RL, detector modes, OnlineSGDDynamicsAdapter, and MatchedMultiPolicyRouterBaseline."""
    from calibqd.adapters import OnlineSGDDynamicsAdapter
    from calibqd.baselines import MatchedMultiPolicyRouterBaseline
    from calibqd.datasets import sample_uniform_transitions
    from calibqd.detector import ShiftDetector
    from calibqd.policy import train_td3bc_policy

    rng = np.random.default_rng(11)
    eps: list[Episode] = []
    for i in range(12):
        t_len = 12
        st = rng.normal(size=(t_len, 4)).astype(np.float32)
        act = np.tanh(st[:, :2]).astype(np.float32)
        nxt = st + 0.1 * np.concatenate([act, np.zeros((t_len, 2), dtype=np.float32)], axis=1)
        rew = (1.0 - np.sum((act - np.tanh(st[:, :2])) ** 2, axis=1)).astype(np.float32)
        dones = np.zeros(t_len, dtype=np.bool_)
        dones[-1] = True
        eps.append(
            Episode(
                states=st,
                actions=act,
                rewards=rew,
                next_states=nxt,
                dones=dones,
                episode_id=f"td3_{i}",
                mc_returns=np.cumsum(rew[::-1])[::-1].copy(),
                aux_targets=np.zeros((t_len, 2), dtype=np.float32),
                descriptor=np.array([0.4, 0.6], dtype=np.float32),
            )
        )

    s_np, a_np, r_np, ns_np, d_np = sample_uniform_transitions(eps, max_samples=64, rng=np.random.default_rng(2))
    assert s_np.shape == (64, 4)
    assert a_np.shape == (64, 2)
    assert r_np.shape == (64,)
    assert ns_np.shape == (64, 4)
    assert d_np.shape == (64,)

    torch.manual_seed(0)
    wm = ValueEnsemble(
        state_dim=4,
        action_dim=2,
        desc_dim=2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=3, online_window=2, use_state_delta_anchor=True),
    )
    pol1, hist1 = train_td3bc_policy(
        wm,
        torch.as_tensor(s_np),
        torch.as_tensor(a_np),
        torch.as_tensor(r_np),
        torch.as_tensor(ns_np),
        torch.as_tensor(d_np),
        hidden_dim=32,
        num_steps=16,
        batch_size=32,
        seed=7,
    )
    pol2, _ = train_td3bc_policy(
        wm,
        torch.as_tensor(s_np),
        torch.as_tensor(a_np),
        torch.as_tensor(r_np),
        torch.as_tensor(ns_np),
        torch.as_tensor(d_np),
        hidden_dim=32,
        num_steps=16,
        batch_size=32,
        seed=7,
    )
    assert pol1.uses_raw_state
    assert len(hist1["critic_loss"]) == 16
    test_s = torch.randn(5, 4)
    out1 = pol1(test_s, state=test_s)
    out2 = pol2(test_s, state=test_s)
    assert torch.allclose(out1, out2)
    assert torch.all(torch.isfinite(out1))
    assert float(out1.abs().max().item()) <= 1.0 + 1e-6

    # 3-way detector_mode behavior.
    det_rmse = ShiftDetector(AgentConfig(online_window=2, detector_mode="rmse_only", confirm_windows=1))
    det_rmse.update_cusum(0.001)
    assert det_rmse.cusum_score == 0.0
    conf_r, single_r, cusum_r, _ = det_rmse.evaluate_window_alarm(
        on_nominal=True, td_res=99.0, thresh=1.0, mean_dyn_rmse=0.1,
        stratum_dyn_thr=0.5, stratum_dyn_q50=0.2, stratum_dyn_q80=0.3, step_dyn_thr=0.8, fast_surprise=False,
    )
    assert not conf_r
    assert not single_r
    assert not cusum_r

    det_conf = ShiftDetector(AgentConfig(online_window=2, detector_mode="conformal_only", confirm_windows=1))
    det_conf.record_step_rmse(10.0, 0.5)
    det_conf.record_step_rmse(10.0, 0.5)
    assert not det_conf.is_fast_surprise(step=20, on_nominal=True)
    conf_c, single_c, _, sev_c = det_conf.evaluate_window_alarm(
        on_nominal=True, td_res=0.2, thresh=1.0, mean_dyn_rmse=10.0,
        stratum_dyn_thr=0.5, stratum_dyn_q50=0.2, stratum_dyn_q80=0.3, step_dyn_thr=0.8, fast_surprise=False,
    )
    assert not conf_c
    assert not single_c
    assert not sev_c
    conf_c2, single_c2, _, _ = det_conf.evaluate_window_alarm(
        on_nominal=True, td_res=2.0, thresh=1.0, mean_dyn_rmse=0.05,
        stratum_dyn_thr=0.5, stratum_dyn_q50=0.2, stratum_dyn_q80=0.3, step_dyn_thr=0.8, fast_surprise=False,
    )
    assert conf_c2
    assert single_c2

    # OnlineSGDDynamicsAdapter learns shifted residuals and plugs into DualProcessAgent.
    d_std = torch.full((4,), 0.5)
    sgd_adp = OnlineSGDDynamicsAdapter(
        state_dim=4, action_dim=2, buffer_size=24, min_steps=6, delta_std=d_std, steps_per_fit=12, lr=1e-2, seed=3
    )
    for _i in range(12):
        st_i = torch.randn(4)
        ac_i = torch.randn(2)
        res_i = torch.tensor([0.3, -0.2, 0.1, 0.0], dtype=torch.float32)
        sgd_adp.add(st_i, ac_i, res_i, nom_delta=torch.zeros(4))
    assert sgd_adp.fit()
    pred_batched = sgd_adp.predict_correction(torch.zeros(2, 3, 4), torch.zeros(2, 3, 2))
    assert pred_batched.shape == (2, 3, 4)
    assert float((pred_batched[0, 0] - torch.tensor([0.3, -0.2, 0.1, 0.0])).abs().mean().item()) < 0.15
    assert float(pred_batched.abs().max().item()) <= 2.5 * 0.5 + 1e-5
    sgd_adp.reset()
    assert len(sgd_adp) == 0

    # MatchedMultiPolicyRouterBaseline shares DualProcessAgent trigger/scoring contract without LatentActor.
    cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.1, pac_delta=0.05, num_strata=2, fallback_strata=2, min_stratum_episodes=5))
    cal.fit_horizon(
        2,
        pred_returns=np.linspace(0.0, 2.0, 40),
        target_returns=np.linspace(0.0, 2.0, 40) + 0.05,
        raw_spreads=np.full(40, 0.2),
    )
    spec = PolicySpec(latent_dim=8, hidden_dim=4, action_dim=2, action_scale=1.0, residual_scale=0.5)
    elites = torch.zeros(3, spec.param_dim)
    elites[1] = 0.2
    elites[2] = -0.2
    descs = torch.tensor([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]], dtype=torch.float32)
    ag_cfg = AgentConfig(
        online_window=2, mppi_horizon=2, mppi_samples=8, mppi_iterations=1,
        switch_margin=0.0, probe_nominal_every_windows=2,
    )
    mpr = MatchedMultiPolicyRouterBaseline(
        wm, elites, descs, spec, cal, config=ag_cfg, uncertainty_source="rms", nominal_policy=pol1
    )
    mpr.reset_episode()
    s0 = torch.zeros(4)
    a_mpr, info_mpr = mpr.act(s0)
    a_nom = pol1(s0.unsqueeze(0), state=s0.unsqueeze(0)).squeeze(0)
    assert info_mpr.mode == "system1"
    assert torch.allclose(a_mpr, a_nom, atol=1e-5)
    mpr.observe_transition(s0, a_mpr, 1.0, s0 + 0.05)
    # Plug OnlineSGDDynamicsAdapter into DualProcessAgent directly.
    actor = LatentActor(8, 2, 2, hidden_dim=16)
    ag_sgd = DualProcessAgent(
        actor, wm, cal, descs, config=ag_cfg, uncertainty_source="rms", nominal_policy=pol1,
        residual_adapter=OnlineSGDDynamicsAdapter(4, 2, min_steps=4, delta_std=d_std),
    )
    a_s, info_s = ag_sgd.act(s0)
    assert a_s.shape == (2,)
    assert info_s.mode == "system1"
    # Verify 2-niche _evaluate_niche_pair matches full _evaluate_niches bit-for-bit.
    q_all, u_all = ag_sgd._evaluate_niches(s0)
    q_n, q_a, u_n, u_a = ag_sgd._evaluate_niche_pair(s0, 2)
    assert q_n == pytest.approx(float(q_all[0]), abs=1e-5)
    assert q_a == pytest.approx(float(q_all[2]), abs=1e-5)
    assert u_n == pytest.approx(float(u_all[0]), abs=1e-5)
    assert u_a == pytest.approx(float(u_all[2]), abs=1e-5)


def test_coupled_ridge_defer_eval_bank_mppi_prior_and_descriptors() -> None:
    """Regression suite for explicit elite bank, prior-anchored MPPI, coupled ridge, deferred Tier 3, and descriptors."""
    from calibqd.adapters import CoupledFeatureRidgeAdapter, OnlineSGDDynamicsAdapter
    from calibqd.baselines import MatchedMultiPolicyRouterBaseline
    from calibqd.datasets import (
        ant_descriptor,
        compute_train_desc_ranges,
        get_tensor_descriptor_fn,
        pen_descriptor,
    )
    from calibqd.mppi import run_mppi_plan_with_mean

    torch.manual_seed(21)
    state_dim, action_dim, desc_dim, latent_dim = 6, 3, 2, 8
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(
            latent_dim=latent_dim,
            hidden_dim=16,
            ensemble_size=2,
            horizon=4,
            online_window=2,
            use_state_delta_anchor=True,
        ),
    )
    wm.eval()
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, pac_delta=0.10, num_strata=4, fallback_strata=2, min_stratum_episodes=40)
    )
    # 1. External bin_edges with a tiny PAC-infeasible stratum falls back cleanly (never silent math.inf).
    preds_cal = np.linspace(0.0, 10.0, 160)
    targets_cal = preds_cal + 0.1
    spreads_cal = np.ones(160)
    cal_dyn = np.linspace(0.05, 0.50, 160)
    tbl = cal.fit_horizon(
        2,
        pred_returns=preds_cal,
        target_returns=targets_cal,
        raw_spreads=spreads_cal,
        bin_edges=np.array([0.05, 5.0, 9.95]),  # tiny edge strata (< min PAC n)
        dyn_rmse_threshold=0.8,
        cal_dyn_errs=cal_dyn,
    )
    assert np.all(np.isfinite(tbl.scales))
    p_dyn_lo = cal.conformal_dyn_p_value(2, 5.0, 0.01)
    p_dyn_hi = cal.conformal_dyn_p_value(2, 5.0, 5.0)
    assert p_dyn_lo is not None
    assert p_dyn_hi is not None
    assert p_dyn_lo > p_dyn_hi

    # 2. MatchedMultiPolicyRouterBaseline puts _EliteBankActor in eval() mode (fixes CUDA Graph guard).
    spec = PolicySpec(latent_dim=latent_dim, hidden_dim=8, action_dim=action_dim, residual_scale=0.5)
    elites = torch.zeros(5, spec.param_dim)
    descs = torch.linspace(0.1, 0.9, 10).reshape(5, 2)
    mpr = MatchedMultiPolicyRouterBaseline(wm, elites, descs, spec, cal, uncertainty_source="rms")
    assert not mpr.actor.training

    # 3. AlwaysOnMPCBaseline honors receding-horizon warmstart when replan_stride >= 2 (no dead shape check).
    cfg_locked = AgentConfig(
        online_window=2,
        mppi_horizon=4,
        mppi_samples=8,
        mppi_iterations=2,
        mppi_noise_sigma=0.12,
        mppi_action_prior_weight=35.0,
        mppi_include_prior_sample=True,
        mppi_decouple_temp_from_prior=True,
        s2_replan_stride=2,
        detector_mode="conformal_dyn",
        symmetric_alert_exit=True,
        disable_extreme_td_bypass=True,
        tier2_defer_mppi_on_reject=True,
        tier2_reject_cooldown_windows=2,
        tier2_prune_top_k=3,
        tier2_differential_margin=True,
        probe_require_nominal_dyn_clean=True,
        residual_bias_reg_lambda=2.0,
        residual_bias_clip_sigma=2.5,
        residual_drift_min_steps=5,
        adapter_type="coupled_ridge",
        confirm_windows=1,
        residual_min_steps=4,
    )
    ao = AlwaysOnMPCBaseline(
        wm,
        descs[0],
        config=cfg_locked,
        beta_uncertainty=1.0,
        adapt_residual=False,
        receding_horizon=True,
        replan_stride=2,
    )
    ao.reset_episode()
    s0 = torch.zeros(state_dim)
    for _ in range(5):
        a_out, _ = ao.act(s0)
        assert a_out.shape == (action_dim,)
        assert torch.all(torch.isfinite(a_out))

    # 4. Decoupled MPPI temp + sample-0 prior keeps high pw anchored near a_prior.
    prior_plan = torch.full((4, action_dim), 0.25)
    act_lo, _, _ = run_mppi_plan_with_mean(
        wm, s0, descs[0], cfg_locked, init_mean=prior_plan, action_prior=prior_plan, action_prior_weight=500.0
    )
    assert float((act_lo - prior_plan[0]).abs().max().item()) < 0.05

    # 5. CoupledFeatureRidgeAdapter & OnlineSGDDynamicsAdapter expose static_mlp_buffers() and learn residuals.
    d_std = torch.full((state_dim,), 0.5)
    cr = CoupledFeatureRidgeAdapter(state_dim, action_dim, buffer_size=24, min_steps=6, delta_std=d_std, seed=5)
    sgd = OnlineSGDDynamicsAdapter(state_dim, action_dim, buffer_size=24, min_steps=6, delta_std=d_std, steps_per_fit=6, seed=5)
    target_shift = torch.tensor([0.2, -0.15, 0.1, 0.0, 0.05, -0.1])
    for _ in range(12):
        st_i = torch.randn(state_dim)
        ac_i = torch.randn(action_dim)
        cr.add(st_i, ac_i, target_shift, nom_delta=torch.zeros(state_dim))
        sgd.add(st_i, ac_i, target_shift, nom_delta=torch.zeros(state_dim))
    assert cr.fit()
    assert sgd.fit()
    assert cr.static_mlp_buffers() is not None
    assert sgd.static_mlp_buffers() is not None
    pred_cr = cr.predict_correction(torch.zeros(2, state_dim), torch.zeros(2, action_dim))
    assert float((pred_cr[0] - target_shift).abs().mean().item()) < 0.12

    # 6. DualProcessAgent defers MPPI on rejected Tier-2 search (preventing same-step collision).
    actor = LatentActor(latent_dim, desc_dim, action_dim, hidden_dim=16).eval()
    ag = DualProcessAgent(actor, wm, cal, descs, config=cfg_locked, uncertainty_source="rms")
    ag.reset_episode()
    assert isinstance(ag.residual_adapter, CoupledFeatureRidgeAdapter)
    mppi_calls = 0
    orig_plan = ag.plan_mppi

    def _spy_plan(*args: object, **kwargs: object) -> tuple[torch.Tensor, bool]:
        nonlocal mppi_calls
        mppi_calls += 1
        return orig_plan(*args, **kwargs)  # type: ignore[arg-type]

    ag.plan_mppi = _spy_plan  # type: ignore[method-assign]
    ag._select_niche_ucb_with_scores = lambda *a, **kw: (0, 0.1, 1.0, 1.0)  # type: ignore[method-assign]
    ag._compute_td_residual_details = lambda _s: (0.01, 1.0, 5.0, 0.01, 1.0, 99.0)  # type: ignore[method-assign]
    for _ in range(2):
        ag.shift_detector.record_step(s0, torch.zeros(action_dim), 0.0)
    _, info_defer = ag.act(s0)
    assert info_defer.mode == "system1"
    assert mppi_calls == 0  # Tier-2 evaluated, Tier-3 deferred to t+1!
    assert ag.shift_detector.tier2_reject_cooldown == 2

    # 7. Ant and non-saturating Pen numpy/tensor descriptor parity + horizon-matched ranges.
    rng = np.random.default_rng(9)
    st_pen = rng.normal(scale=4.0, size=(26, 45)).astype(np.float32)
    ac_pen = rng.uniform(-1.0, 1.0, size=(25, 24)).astype(np.float32)
    d_pen_np = pen_descriptor(st_pen, ac_pen)
    d_pen_t = get_tensor_descriptor_fn("pen")(torch.as_tensor(st_pen).unsqueeze(0), torch.as_tensor(ac_pen).unsqueeze(0))[0].numpy()
    assert np.allclose(d_pen_np, d_pen_t, atol=1e-5)

    st_ant = rng.normal(size=(26, 105)).astype(np.float32)
    ac_ant = rng.uniform(-1.0, 1.0, size=(25, 8)).astype(np.float32)
    d_ant_np = ant_descriptor(st_ant, ac_ant)
    d_ant_t = get_tensor_descriptor_fn("ant")(torch.as_tensor(st_ant).unsqueeze(0), torch.as_tensor(ac_ant).unsqueeze(0))[0].numpy()
    assert np.allclose(d_ant_np, d_ant_t, atol=1e-5)

    ep_ant = Episode(
        states=st_ant[:-1], actions=ac_ant, rewards=np.ones(25, dtype=np.float32),
        next_states=st_ant[1:], dones=np.zeros(25, dtype=np.bool_), episode_id="ant0",
        mc_returns=np.ones(25, dtype=np.float32), aux_targets=np.zeros((25, 2), dtype=np.float32),
        descriptor=d_ant_np,
    )
    h_ranges = compute_train_desc_ranges([ep_ant], horizon=10, descriptor_fn=ant_descriptor, rng=np.random.default_rng(1))
    assert len(h_ranges) == 2
    assert all(0.0 <= lo < hi <= 1.0 for lo, hi in h_ranges)


def test_decoupled_module_dag_has_no_agent_to_baselines_cycle() -> None:
    """Verify agent.py imports adapters/mppi/detector cleanly without importing baselines.py."""
    import ast
    from pathlib import Path

    from calibqd.adapters import CoupledFeatureRidgeAdapter, OnlineSGDDynamicsAdapter, ResidualDynamicsAdapter
    from calibqd.baselines import OnlineSGDDynamicsAdapter as BaselinesOnlineSGD

    assert OnlineSGDDynamicsAdapter is BaselinesOnlineSGD
    assert issubclass(CoupledFeatureRidgeAdapter, ResidualDynamicsAdapter)
    assert issubclass(OnlineSGDDynamicsAdapter, ResidualDynamicsAdapter)

    agent_src = Path(__file__).resolve().parents[1] / "src" / "calibqd" / "agent.py"
    tree = ast.parse(agent_src.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("calibqd.baselines"), f"Circular import found: {node.module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("calibqd.baselines"), f"Circular import found: {alias.name}"


@pytest.mark.parametrize("actor_mode", ["ddpg_bc", "awr"])
def test_train_iql_policy_extracts_high_return_actions_and_validates_inputs(actor_mode: str) -> None:
    """Verify IQL expectile V/Q + actor extraction prefers minority high-reward actions."""
    from calibqd.policy import train_iql_policy

    state_dim, action_dim, desc_dim = 4, 2, 2
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2),
    )
    rng = np.random.default_rng(7)
    n_bad, n_good = 160, 40
    s_bad = rng.normal(0.0, 0.25, size=(n_bad, state_dim)).astype(np.float32)
    s_good = rng.normal(0.0, 0.25, size=(n_good, state_dim)).astype(np.float32)
    a_bad = np.full((n_bad, action_dim), -0.8, dtype=np.float32)
    a_good = np.full((n_good, action_dim), 0.8, dtype=np.float32)
    r_bad = np.full((n_bad,), -2.0, dtype=np.float32)
    r_good = np.full((n_good,), 5.0, dtype=np.float32)

    states = torch.as_tensor(np.concatenate([s_bad, s_good], axis=0))
    actions = torch.as_tensor(np.concatenate([a_bad, a_good], axis=0))
    rewards = torch.as_tensor(np.concatenate([r_bad, r_good], axis=0))
    next_states = states.clone()
    dones = torch.ones_like(rewards)

    pol1, hist1 = train_iql_policy(
        wm, states, actions, rewards, next_states, dones,
        hidden_dim=32, num_steps=450, batch_size=64, expectile=0.7,
        actor_mode=actor_mode, q_alpha=2.0, beta=3.0, warmup_vq_steps=150, seed=11,
    )
    pol2, _ = train_iql_policy(
        wm, states, actions, rewards, next_states, dones,
        hidden_dim=32, num_steps=450, batch_size=64, expectile=0.7,
        actor_mode=actor_mode, q_alpha=2.0, beta=3.0, warmup_vq_steps=150, seed=11,
    )
    assert pol1.uses_raw_state is True
    assert not pol1.training
    assert len(hist1["v_loss"]) >= 1
    assert all(math.isfinite(x) for x in hist1["actor_loss"])

    probe_s = torch.zeros((8, state_dim), dtype=torch.float32)
    probe_z = wm.encode(probe_s, detach=True)
    with torch.no_grad():
        pred1 = pol1(probe_z, state=probe_s)
        pred2 = pol2(probe_z, state=probe_s)
        pred_latent = pol1(probe_z, state=None)
    assert torch.allclose(pred1, pred2, atol=1e-6)
    assert float(pred1.mean().item()) > 0.30
    assert float(pred1.abs().max().item()) <= 1.0 + 1e-6
    assert torch.all(torch.isfinite(pred_latent))
    assert float(pred_latent.mean().item()) > 0.0

    bad_rewards = rewards.clone()
    bad_rewards[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        train_iql_policy(wm, states, actions, bad_rewards, next_states, dones, num_steps=5)
    with pytest.raises(ValueError, match="expectile"):
        train_iql_policy(wm, states, actions, rewards, next_states, dones, expectile=1.0, num_steps=5)
    with pytest.raises(ValueError, match="actor_mode"):
        train_iql_policy(wm, states, actions, rewards, next_states, dones, actor_mode="invalid", num_steps=5)


def test_europa_cpu_and_math_bugfixes() -> None:
    """Fast check for math, data, JSON sanitization, and CPU runtime fixes."""
    from calibqd._runtime import apply_torch_thread_env
    from calibqd.checkpoints import sanitize_json
    from calibqd.datasets import Episode, sample_uniform_transitions
    from calibqd.metrics import paired_permutation_pvalue

    apply_torch_thread_env()
    san = sanitize_json({"ok": True, "no": False, "n": np.int64(3), "bad": float("nan")})
    assert san["ok"] is True
    assert san["no"] is False
    assert san["n"] == 3
    assert san["bad"] is None

    # M-10: tiny positive paired diffs keep exact 2/2^n p-value
    p_tiny = paired_permutation_pvalue(
        np.full(10, 1e-13, dtype=np.float64),
        np.zeros(10, dtype=np.float64),
    )
    assert math.isclose(p_tiny, 2.0 / 1024.0, rel_tol=1e-9)

    # M-13b: explicit Episode.truncated clears terminal done even when tail reward is 0
    ep = Episode(
        states=np.zeros((6, 3), dtype=np.float32),
        actions=np.zeros((6, 2), dtype=np.float32),
        rewards=np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        next_states=np.zeros((6, 3), dtype=np.float32),
        dones=np.array([False, False, False, False, False, True], dtype=np.bool_),
        episode_id="ep_trunc",
        mc_returns=np.array([1.99, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        aux_targets=np.zeros((6, 2), dtype=np.float32),
        descriptor=np.zeros(2, dtype=np.float32),
        truncated=True,
    )
    _, _, _, _, d_trunc = sample_uniform_transitions([ep], 6, np.random.default_rng(0), ignore_timeouts=True)
    assert not bool(d_trunc[-1])

    # M-03: tied predictions do not collapse stratum coverage
    preds = np.array([0.0] * 5 + [1.0] * 30 + [2.0] * 5, dtype=np.float64)
    errs = np.array([0.1] * 10 + [99.0] * 25 + [0.1] * 5, dtype=np.float64)
    spreads = np.ones(40, dtype=np.float64)
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, pac_delta=None, num_strata=4, fallback_strata=2, min_stratum_episodes=5)
    )
    table = cal.fit_horizon(5, preds, preds + errs, spreads, use_pac=False)
    cov = np.mean(errs <= table.scales[np.searchsorted(table.bin_edges, preds, side="left")])
    assert float(cov) >= 0.90


def test_stage1_descriptors_and_pac_desc_calibration() -> None:
    """Verify Stage-1 physical descriptors, cache schema bump, and per-dim PAC descriptor bounds."""
    from calibqd.datasets import (
        _DISK_CACHE_SCHEMA_VERSION,
        ant_descriptor,
        descriptor_to_physical,
        get_tensor_descriptor_fn,
        locomotion_descriptor,
        pen_descriptor,
        physical_to_descriptor_cap,
    )
    from calibqd.metrics import fit_calibrators

    assert _DISK_CACHE_SCHEMA_VERSION >= 2

    # 1. Locomotion uses forward velocity s[:, Ds//2] (not pitch s[:, 1]) and raw RMS effort.
    st_slow = np.zeros((11, 17), dtype=np.float32)
    st_fast = np.zeros((11, 17), dtype=np.float32)
    st_slow[:, 8] = 2.0
    st_fast[:, 8] = 14.0
    st_slow[:, 1] = 0.5  # pitch differs in opposite direction
    st_fast[:, 1] = -0.5
    act_lo = np.full((10, 6), 0.3, dtype=np.float32)
    act_hi = np.full((10, 6), 0.8, dtype=np.float32)
    d_slow = locomotion_descriptor(st_slow, act_lo)
    d_fast = locomotion_descriptor(st_fast, act_hi)
    assert d_fast[0] > d_slow[0]
    assert d_fast[0] < 0.99  # non-saturating even on HalfCheetah speed
    assert d_slow[1] == pytest.approx(0.3, abs=1e-5)
    assert d_fast[1] == pytest.approx(0.8, abs=1e-5)

    # Bit-for-bit NumPy/tensor parity and exact monotone physical cap conversion.
    t_loco = get_tensor_descriptor_fn("halfcheetah")
    d_fast_t = t_loco(torch.as_tensor(st_fast).unsqueeze(0), torch.as_tensor(act_hi).unsqueeze(0))[0].numpy()
    assert np.allclose(d_fast, d_fast_t, atol=1e-5)
    for task, dim, val in (
        ("walker2d", 0, 3.5),
        ("walker2d", 1, 0.60),
        ("halfcheetah", 0, 9.0),
        ("pen", 0, 2.0),
        ("pen", 1, 0.78),
        ("ant", 0, 0.45),
        ("ant", 1, 0.45),
    ):
        c_desc = physical_to_descriptor_cap(task, dim, val)
        assert 0.0 <= c_desc <= 1.0
        assert descriptor_to_physical(task, dim, c_desc) == pytest.approx(val, abs=1e-4)
    assert d_slow[0] < physical_to_descriptor_cap("walker2d", 0, 3.5) < d_fast[0]

    # 2. Ant true +x front [0..3] vs -x back [4..7] and true +y left [2..5] vs -y right [0,1,6,7].
    st_ant = np.zeros((11, 105), dtype=np.float32)
    act_front = np.zeros((10, 8), dtype=np.float32)
    act_front[:, 0:4] = 0.8  # leg4 (0,1) + leg1 (2,3) = true +x front
    act_front[:, 4:8] = 0.2  # leg2 (4,5) + leg3 (6,7) = true -x back
    d_ant_f = ant_descriptor(st_ant, act_front)
    assert d_ant_f[0] == pytest.approx(0.8 / (0.8 + 0.2), abs=1e-4)
    assert d_ant_f[1] == pytest.approx(0.5, abs=1e-4)

    act_left = np.zeros((10, 8), dtype=np.float32)
    act_left[:, 2:6] = 0.9  # leg1 (2,3) + leg2 (4,5) = true +y left
    act_left[:, (0, 1, 6, 7)] = 0.1  # leg4 (0,1) + leg3 (6,7) = true -y right
    d_ant_l = ant_descriptor(st_ant, act_left)
    assert d_ant_l[0] == pytest.approx(0.5, abs=1e-4)
    assert d_ant_l[1] == pytest.approx(0.9 / (0.9 + 0.1), abs=1e-4)

    t_ant = get_tensor_descriptor_fn("ant")
    d_ant_t = t_ant(torch.as_tensor(st_ant).unsqueeze(0), torch.as_tensor(act_front).unsqueeze(0))[0].numpy()
    assert np.allclose(d_ant_f, d_ant_t, atol=1e-5)

    # Pen parity check.
    rng = np.random.default_rng(13)
    st_pen = rng.normal(scale=2.0, size=(11, 45)).astype(np.float32)
    ac_pen = rng.uniform(-1.0, 1.0, size=(10, 24)).astype(np.float32)
    assert np.allclose(
        pen_descriptor(st_pen, ac_pen),
        get_tensor_descriptor_fn("pen")(torch.as_tensor(st_pen).unsqueeze(0), torch.as_tensor(ac_pen).unsqueeze(0))[0].numpy(),
        atol=1e-5,
    )

    # 3. Per-dimension Beta-Binomial PAC descriptor calibration + JSON round-trip + H=25 PAC toggle.
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, pac_delta=0.10, num_strata=2, fallback_strata=2, min_stratum_episodes=40, pac_on_horizon=True)
    )
    n_cal = 120
    preds = np.linspace(0.0, 10.0, n_cal)
    targets = preds + rng.normal(0.0, 0.5, size=n_cal)
    spreads = np.full(n_cal, 0.5)
    pred_descs = rng.uniform(0.2, 0.7, size=(n_cal, 2))
    raw_d_sp = np.column_stack([np.full(n_cal, 0.04), np.zeros(n_cal)])
    true_descs = pred_descs.copy()
    true_descs[:, 0] += rng.normal(0.0, 0.06, size=n_cal)
    tbl = cal.fit_horizon(
        10,
        preds,
        targets,
        spreads,
        use_pac=True,
        pred_descriptors=pred_descs,
        target_descriptors=true_descs,
        raw_desc_spreads=raw_d_sp,
    )
    assert tbl.desc_scales is not None
    assert tbl.desc_scales.shape == (2,)
    assert np.isfinite(tbl.desc_scales[0])
    assert tbl.desc_scales[0] > 0.0
    # Pure action-only dim 1 has 0 open-loop error -> scale_descriptor falls back to 1*sigma_d closed-loop safety margin.
    u_desc = cal.scale_descriptor(10, np.array([[0.04, 0.03], [0.08, 0.01]]))
    assert u_desc.shape == (2, 2)
    assert u_desc[0, 0] > 0.04
    assert u_desc[1, 0] > u_desc[0, 0]
    assert u_desc[0, 1] == pytest.approx(0.03, abs=1e-6)
    reloaded = MondrianEnsembleCalibrator.from_dict(cal.to_dict())
    assert np.allclose(reloaded.scale_descriptor(10, np.array([[0.04, 0.03]])), u_desc[:1])

    # fit_calibrators with pac_on_horizon=True fits PAC at both w and H and populates desc_scales at H.
    cfg = CalibQDConfig(
        world_model=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=6, online_window=2),
        conformal=ConformalConfig(alpha=0.10, pac_delta=0.10, num_strata=2, fallback_strata=2, min_stratum_episodes=20, pac_on_horizon=True),
        agent=AgentConfig(online_window=2),
    )
    wm = ValueEnsemble(state_dim=17, action_dim=6, desc_dim=2, config=cfg.world_model)
    eps = [
        Episode(
            states=rng.normal(size=(8, 17)).astype(np.float32),
            actions=rng.uniform(-1.0, 1.0, size=(8, 6)).astype(np.float32),
            rewards=np.ones(8, dtype=np.float32),
            next_states=rng.normal(size=(8, 17)).astype(np.float32),
            dones=np.array([False] * 7 + [True], dtype=np.bool_),
            mc_returns=np.linspace(8.0, 1.0, 8, dtype=np.float32),
            descriptor=np.array([0.5, 0.5], dtype=np.float32),
            aux_targets=np.zeros((8, 2), dtype=np.float32),
            episode_id=f"c_{i}",
        )
        for i in range(60)
    ]
    wm.fit_normalizers(eps[:15])
    cals_pac = fit_calibrators(
        wm, eps[15:], cfg, np.random.default_rng(0), torch.device("cpu"),
        descriptor_fn=locomotion_descriptor, sources=("rms",),
        val_episodes=eps[:15], use_mc_targets_for_horizon=True,
        tensor_descriptor_fn=get_tensor_descriptor_fn("walker2d"),
    )
    cals_split = fit_calibrators(
        wm, eps[15:], cfg, np.random.default_rng(0), torch.device("cpu"),
        descriptor_fn=locomotion_descriptor, sources=("rms",),
        val_episodes=eps[:15], use_mc_targets_for_horizon=True,
        use_pac_horizons=(2,),
        tensor_descriptor_fn=get_tensor_descriptor_fn("walker2d"),
    )
    tbl_h_pac = cals_pac["rms"].get_table(6)
    tbl_h_split = cals_split["rms"].get_table(6)
    assert tbl_h_pac.desc_scales is not None
    assert np.all(tbl_h_pac.scales >= tbl_h_split.scales)
    assert np.any(tbl_h_pac.scales > tbl_h_split.scales)

    # 4. Finding 1: evaluate_candidates_in_world_model & compute_bc_descriptor return steady-state mid_states descriptors.
    from calibqd.datasets import sample_uniform_transitions_with_descriptors
    from calibqd.qd import (
        PolicySpec,
        compute_bc_descriptor,
        compute_elite_descriptor_uncertainty,
        evaluate_candidates_in_world_model,
    )

    wm_mid = ValueEnsemble(
        state_dim=17, action_dim=6, desc_dim=2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2),
    ).eval()
    # Zero out state_delta_anchor so velocity stays fixed at initial state's velocity.
    with torch.no_grad():
        assert wm_mid.state_delta_anchor is not None
        for p in wm_mid.state_delta_anchor.parameters():
            p.zero_()
    spec_mid = PolicySpec(latent_dim=8, hidden_dim=4, action_dim=6)
    s_slow_t = torch.zeros((4, 17), dtype=torch.float32)
    s_fast_t = torch.zeros((4, 17), dtype=torch.float32)
    s_fast_t[:, 8] = 8.0
    _, b_mid_eval, _, _ = evaluate_candidates_in_world_model(
        wm_mid, cals_pac["rms"], np.zeros((2, spec_mid.param_dim)), s_slow_t, spec_mid, 6,
        get_tensor_descriptor_fn("walker2d"), uncertainty_source="rms", mid_states=s_fast_t,
    )
    assert float(b_mid_eval[0, 0]) > 0.70, f"Expected mid_states velocity descriptor (>0.70); got {b_mid_eval[0, 0]}"
    c_bc_mid = compute_bc_descriptor(
        wm_mid, cals_pac["rms"], s_slow_t, spec_mid, get_tensor_descriptor_fn("walker2d"),
        horizon=6, uncertainty_source="rms", mid_states=s_fast_t,
    )
    assert float(c_bc_mid[0]) > 0.70

    # 5. Finding 3: per-head closed-loop rollout produces positive epistemic margin on action-only dim 1.
    wm_div = ValueEnsemble(
        state_dim=17, action_dim=6, desc_dim=2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2),
    ).eval()
    with torch.no_grad():
        assert wm_div.state_delta_anchor is not None
        for p in wm_div.state_delta_anchor.parameters():
            p.zero_()
        wm_div.state_delta_anchor.heads.out_layer.bias[0].fill_(+2.0)
        wm_div.state_delta_anchor.heads.out_layer.bias[1].fill_(-2.0)
    class _AsymStatePolicy(torch.nn.Module):
        uses_raw_state = True

        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, z: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
            ref = state if state is not None else z
            return torch.clamp(ref[:, 0:1], min=0.0, max=1.0).expand(ref.shape[0], 6)

    bp_lin = _AsymStatePolicy().eval()
    _, u_div = compute_elite_descriptor_uncertainty(
        wm_div, cals_pac["rms"], np.zeros((1, spec_mid.param_dim)), s_slow_t, spec_mid, 6,
        get_tensor_descriptor_fn("walker2d"), uncertainty_source="rms", base_policy=bp_lin,
    )
    assert float(u_div[0, 1]) > 1e-3, f"Expected positive closed-loop epistemic margin on action-only dim 1; got {u_div[0, 1]}"

    # 6. S5: vectorized sample_uniform_transitions_with_descriptors matches exact per-sample descriptor_fn.
    _, _, _, _, _, desc_u = sample_uniform_transitions_with_descriptors(
        eps[:6], max_samples=32, rng=np.random.default_rng(7), horizon=4, descriptor_fn=locomotion_descriptor
    )
    # Re-run using a plain lambda wrapper (forces fallback loop) with identical RNG seed and compare bit-for-bit.
    _, _, _, _, _, desc_ref = sample_uniform_transitions_with_descriptors(
        eps[:6], max_samples=32, rng=np.random.default_rng(7), horizon=4,
        descriptor_fn=lambda st, ac: locomotion_descriptor(st, ac),
    )
    assert np.allclose(desc_u, desc_ref, atol=1e-5)


def test_stage1_oos_adapter_and_conformal_tier2_tier3() -> None:
    """Verify OOS-MSE adapter check, constrained MPPI, QD desc bounds, and conformal Tier-2/3."""
    from calibqd.adapters import ResidualDynamicsAdapter
    from calibqd.datasets import get_tensor_descriptor_fn
    from calibqd.mppi import run_mppi_plan_with_mean, score_mppi_batch
    from calibqd.qd import compute_elite_descriptor_uncertainty

    torch.manual_seed(31)
    rng = np.random.default_rng(31)
    state_dim, action_dim, desc_dim, latent_dim = 17, 6, 2, 8

    # 1. Validation-checked diagonal-affine adapter: rejects nominal/noise, accepts true affine shift.
    d_std = torch.ones(state_dim)
    adp_nom = ResidualDynamicsAdapter(
        state_dim, action_dim, buffer_size=24, min_steps=6, ridge_lambda=2.0, delta_std=d_std, validate_oos_mse=True
    )
    for _ in range(12):
        dn = torch.randn(state_dim)
        adp_nom.add(torch.zeros(state_dim), torch.zeros(action_dim), torch.zeros(state_dim), nom_delta=dn)
    assert not adp_nom.fit()
    assert adp_nom._affine_gain is None

    adp_noise = ResidualDynamicsAdapter(
        state_dim, action_dim, buffer_size=24, min_steps=6, ridge_lambda=1.0, delta_std=d_std, validate_oos_mse=True
    )
    for i in range(12):
        dn = torch.randn(state_dim)
        # First 9 steps have +2 bias, last 3 held-out tail steps have 0 shift -> OOS MSE worsens!
        res = torch.full((state_dim,), 2.0) if i < 9 else torch.zeros(state_dim)
        adp_noise.add(torch.zeros(state_dim), torch.zeros(action_dim), res, nom_delta=dn)
    assert not adp_noise.fit()
    assert adp_noise.last_oos_mse_adp is not None
    assert adp_noise.last_oos_mse_nom is not None
    assert adp_noise.last_oos_mse_adp >= adp_noise.last_oos_mse_nom

    adp_shift = ResidualDynamicsAdapter(
        state_dim, action_dim, buffer_size=24, min_steps=6, ridge_lambda=2.0, delta_std=d_std, validate_oos_mse=True
    )
    for _ in range(16):
        dn = torch.randn(state_dim)
        da = 0.55 * dn + 0.25
        adp_shift.add(torch.zeros(state_dim), torch.zeros(action_dim), da - dn, nom_delta=dn)
    assert adp_shift.fit()
    assert adp_shift.last_oos_mse_adp is not None
    assert adp_shift.last_oos_mse_nom is not None
    assert adp_shift.last_oos_mse_adp < adp_shift.last_oos_mse_nom

    # 2. Constrained MPPI penalizes violating action sequences and steers inside effort cap.
    wm = ValueEnsemble(
        state_dim=state_dim,
        action_dim=action_dim,
        desc_dim=desc_dim,
        config=WorldModelConfig(latent_dim=latent_dim, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2),
    ).eval()
    cfg_mppi = AgentConfig(
        online_window=2,
        mppi_horizon=4,
        mppi_samples=32,
        mppi_iterations=3,
        mppi_noise_sigma=0.35,
        mppi_constraint_penalty=500.0,
        adapter_type="diagonal_affine",
        adapter_validate_oos_mse=True,
        tier2_defer_mppi_on_reject=False,
    )
    s0 = torch.zeros(state_dim)
    desc_fn_t = get_tensor_descriptor_fn("walker2d")
    c_max_eff = torch.tensor([math.inf, 0.30], dtype=torch.float32)
    act_pair = torch.stack([torch.full((4, action_dim), 0.15), torch.full((4, action_dim), 0.90)], dim=0)
    scores_c = score_mppi_batch(
        wm, s0, act_pair, torch.full((2, desc_dim), 0.5), cfg_mppi,
        constraint_upper=c_max_eff, tensor_descriptor_fn=desc_fn_t,
    )
    assert float(scores_c[0].item()) > float(scores_c[1].item()) + 100.0
    a_plan, _, _ = run_mppi_plan_with_mean(
        wm, s0, torch.full((desc_dim,), 0.5), cfg_mppi,
        constraint_upper=c_max_eff, tensor_descriptor_fn=desc_fn_t,
    )
    assert float(torch.sqrt(torch.mean(a_plan ** 2)).item()) < 0.45

    # 3. QD per-elite calibrated descriptor uncertainty helper.
    cal = MondrianEnsembleCalibrator(
        ConformalConfig(alpha=0.10, pac_delta=0.10, num_strata=2, fallback_strata=2, min_stratum_episodes=20)
    )
    n_c = 60
    cal.fit_horizon(
        2, np.linspace(0, 5, n_c), np.linspace(0, 5, n_c) + 0.1, np.ones(n_c),
        use_pac=True, dyn_rmse_threshold=0.5, cal_dyn_errs=np.linspace(0.05, 0.3, n_c),
    )
    cal.fit_horizon(
        4, np.linspace(0, 5, n_c), np.linspace(0, 5, n_c) + 0.1, np.ones(n_c),
        use_pac=True,
        pred_descriptors=rng.uniform(0.2, 0.7, size=(n_c, 2)),
        target_descriptors=rng.uniform(0.2, 0.7, size=(n_c, 2)),
        raw_desc_spreads=np.full((n_c, 2), 0.05),
    )
    spec = PolicySpec(latent_dim=latent_dim, hidden_dim=8, action_dim=action_dim)
    b_elites, u_desc_elites = compute_elite_descriptor_uncertainty(
        wm, cal, np.zeros((3, spec.param_dim)), torch.zeros((4, state_dim)), spec, 4, desc_fn_t,
        uncertainty_source="rms",
    )
    assert b_elites.shape == (3, 2)
    assert u_desc_elites.shape == (3, 2)
    assert np.all(np.isfinite(u_desc_elites))

    # 4. Conformal Tier-2 descriptor feasibility filtering vs uncalibrated QD + immediate Tier-3 fallback.
    actor = LatentActor(latent_dim, desc_dim, action_dim, hidden_dim=16).eval()
    descs = torch.tensor([[0.80, 0.80], [0.48, 0.45], [0.40, 0.40]], dtype=torch.float32)
    u_descs = torch.tensor([[0.05, 0.02], [0.06, 0.02], [0.05, 0.02]], dtype=torch.float32)

    ag_cal = DualProcessAgent(
        actor, wm, cal, descs, config=cfg_mppi, uncertainty_source="rms",
        archive_desc_uncertainty=u_descs, tensor_descriptor_fn=desc_fn_t,
    )
    ag_cal.reset_episode()
    assert ag_cal.residual_adapter.validate_oos_mse is True
    # Make niche 1 have higher Q than niche 2 so only conformal margin excludes niche 1 (0.48+0.06=0.54 > 0.50).
    ag_cal._evaluate_niches = lambda _s: (np.array([10.0, 9.0, 6.0]), np.array([0.1, 0.1, 0.1]))  # type: ignore[method-assign]
    ag_cal.set_constraint(torch.tensor([0.50, 0.50]))
    _, info_cal = ag_cal.act(s0)
    assert info_cal.mode == "niche_switch"
    assert info_cal.active_niche == 2

    cfg_uncal = AgentConfig(
        online_window=2, mppi_horizon=4, mppi_samples=8, mppi_iterations=1,
        use_conformal_desc_filter=False, tier2_defer_mppi_on_reject=False,
    )
    ag_uncal = DualProcessAgent(
        actor, wm, cal, descs, config=cfg_uncal, uncertainty_source="rms",
        archive_desc_uncertainty=u_descs, tensor_descriptor_fn=desc_fn_t,
    )
    ag_uncal.reset_episode()
    ag_uncal._evaluate_niches = lambda _s: (np.array([10.0, 9.0, 6.0]), np.array([0.1, 0.1, 0.1]))  # type: ignore[method-assign]
    ag_uncal.set_constraint(torch.tensor([0.50, 0.50]))
    _, info_uncal = ag_uncal.act(s0)
    assert info_uncal.mode == "niche_switch"
    assert info_uncal.active_niche == 1  # uncalibrated admits optimistic 0.48 <= 0.50

    # Zero archive cells conformal-feasible -> immediate Tier-3 constrained RA-MPPI fallback.
    ag_cal.reset_episode()
    ag_cal.set_constraint(torch.tensor([0.20, 0.20]))
    _, info_s2 = ag_cal.act(s0)
    assert info_s2.mode == "system2_ra_mppi"

    # 5. Finding 2: sudden-onset guard, zero-feasible s2_replan_stride reuse, and fast_surprise feasible_mask.
    cfg_stride2 = AgentConfig(
        online_window=2, mppi_horizon=4, mppi_samples=8, mppi_iterations=1,
        s2_replan_stride=2, mppi_constraint_penalty=500.0,
        tier2_defer_mppi_on_reject=False, use_conformal_desc_filter=True,
    )
    ag_onset = DualProcessAgent(
        actor, wm, cal, descs, config=cfg_stride2, uncertainty_source="rms",
        archive_desc_uncertainty=u_descs, tensor_descriptor_fn=desc_fn_t,
    )
    ag_onset.reset_episode()
    s_fast_obs = torch.zeros(state_dim)
    s_fast_obs[8] = 10.0  # far above c_max=0.50 during pre-onset steps
    a_hi = torch.full((action_dim,), 0.85)
    # Run w=2 unconstrained steps so window holds high-speed pre-onset transitions.
    ag_onset.act(s_fast_obs)
    ag_onset.observe_transition(s_fast_obs, a_hi, 1.0, s_fast_obs)
    ag_onset.act(s_fast_obs)
    ag_onset.observe_transition(s_fast_obs, a_hi, 1.0, s_fast_obs)
    # Activate constraint on niche 2 (feasible: 0.40+0.05=0.45 <= 0.50); pre-onset window must NOT blacklist niche 2.
    ag_onset._active_niche = 2
    ag_onset.set_constraint(torch.tensor([0.50, 0.50]))
    ag_onset.act(s0)
    assert 2 not in ag_onset._ep_infeasible_niches, "Pre-onset transitions falsely blacklisted active feasible niche"

    # Zero-feasible fallback must pop _s2_queue on stride-2 steps rather than replanning every step.
    ag_onset.reset_episode()
    ag_onset.set_constraint(torch.tensor([0.10, 0.10]))
    s2_calls = 0
    orig_s2 = ag_onset._run_s2_plan

    def _spy_s2(*args: object, **kwargs: object) -> tuple[torch.Tensor, bool]:
        nonlocal s2_calls
        s2_calls += 1
        return orig_s2(*args, **kwargs)  # type: ignore[arg-type]

    ag_onset._run_s2_plan = _spy_s2  # type: ignore[method-assign]
    _, info_z1 = ag_onset.act(s0)
    _, info_z2 = ag_onset.act(s0)
    assert info_z1.mode == "system2_ra_mppi"
    assert info_z2.mode == "system2_ra_mppi"
    assert s2_calls == 1, f"Expected 1 MPPI plan across 2 steps with s2_replan_stride=2; got {s2_calls}"

    # fast_surprise under active constraint must NOT switch to an infeasible niche (niche 1).
    ag_fs = DualProcessAgent(
        actor, wm, cal, descs, config=cfg_stride2, uncertainty_source="rms",
        archive_desc_uncertainty=u_descs, tensor_descriptor_fn=desc_fn_t,
    )
    ag_fs.reset_episode()
    ag_fs._active_niche = 2
    ag_fs._switched_from_nominal = False
    ag_fs.set_constraint(torch.tensor([0.50, 0.50]))  # only niche 2 is feasible (0 & 1 infeasible)
    ag_fs._evaluate_niches = lambda _s: (np.array([1.0, 20.0, 5.0]), np.array([0.1, 0.1, 0.1]))  # type: ignore[method-assign]
    ag_fs.shift_detector.is_fast_surprise = lambda _step, _on_nom: True  # type: ignore[method-assign]
    # Add w=2 transitions (so len(_window) >= w, fast_surprise fires without window boundary).
    ag_fs.observe_transition(s0, torch.zeros(action_dim), 0.0, s0)
    ag_fs.observe_transition(s0, torch.zeros(action_dim), 0.0, s0)
    ag_fs._steps_since_check = 0
    ag_fs._compute_td_residual_details = lambda _s: None  # type: ignore[method-assign]
    _, info_fs = ag_fs.act(s0)
    assert info_fs.active_niche != 1, "fast_surprise switched to conformal-infeasible niche 1"


def test_stage1_suite_a_constraints_and_baselines() -> None:
    """Verify Suite A physical constraints, violation/FWR metrics, Action-Projected IQL, RvS, and MOBILE/MOPO."""
    from calibqd.baselines import ActionProjectedPolicyAgent, RvSPolicyAgent
    from calibqd.datasets import ant_descriptor, get_tensor_descriptor_fn, locomotion_descriptor
    from calibqd.environments import (
        BehaviorConstraint,
        DynamicsPerturbation,
        evaluate_agent_in_env,
        get_task_constraints,
    )
    from calibqd.policy import BaseBCPolicy, train_mobile_mopo_policy, train_rvs_policy

    torch.manual_seed(41)
    rng = np.random.default_rng(41)

    # 1. All 5 tasks expose persistent + sudden-onset Suite A constraints with finite descriptor caps.
    for task in ("walker2d", "hopper", "halfcheetah", "pen", "ant"):
        cs = get_task_constraints(task)
        assert len(cs) >= 4
        assert any(c.onset_step == 0 for c in cs)
        assert any(c.onset_step > 0 for c in cs)
        for c in cs:
            caps = c.descriptor_upper_caps()
            assert len(caps) == 2
            assert any(math.isfinite(x) for x in caps)

    # 2. evaluate_agent_in_env computes Suite A violation_rate, constrained_return, and sign-safe FWR.
    class _DummyEnv:
        def __init__(self, step_reward: float) -> None:
            self._r = step_reward
            self._t = 0

        def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, object]]:
            del seed
            self._t = 0
            return np.zeros(17, dtype=np.float32), {}

        def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
            del action
            self._t += 1
            obs = np.zeros(17, dtype=np.float32)
            obs[8] = 2.0  # low forward speed
            return obs, self._r, False, self._t >= 20, {}

        def close(self) -> None:
            pass

    class _ConstAgent:
        def __init__(self, val: float) -> None:
            self.val = val
            self.seen_caps: list[object] = []

        def reset_episode(self) -> None:
            self.seen_caps.clear()

        def set_constraint(self, caps: object) -> None:
            self.seen_caps.append(caps)

        def act(self, state: torch.Tensor) -> tuple[torch.Tensor, dict[str, object]]:
            del state
            return torch.full((6,), self.val, dtype=torch.float32), {"mode": "system1"}

    c_tau = BehaviorConstraint(name="tau_0.5", task="walker2d", max_desc=(math.inf, 0.50), onset_step=5, window_horizon=5)
    nom_p = DynamicsPerturbation(name="nominal")
    ag_ok = _ConstAgent(0.30)
    sum_ok = evaluate_agent_in_env(
        "dummy", ag_ok, nom_p, 2, 20, 0, torch.device("cpu"),
        env=_DummyEnv(1.0), constraint=c_tau, descriptor_fn=locomotion_descriptor,
    )
    assert len(ag_ok.seen_caps) == 1
    assert sum_ok.constraint_violation_rate == pytest.approx(0.0)
    assert sum_ok.feasibility_weighted_return == pytest.approx(20.0)
    assert sum_ok.constrained_return == pytest.approx(20.0)

    ag_bad = _ConstAgent(0.90)
    sum_bad = evaluate_agent_in_env(
        "dummy", ag_bad, nom_p, 2, 20, 0, torch.device("cpu"),
        env=_DummyEnv(-1.0), constraint=c_tau, descriptor_fn=locomotion_descriptor,
    )
    assert sum_bad.constraint_violation_rate == pytest.approx(1.0)
    # Sign-safe FWR = R - |R| * v = -20 - 20 * 1 = -40 (never rewards violation on negative return).
    assert sum_bad.feasibility_weighted_return == pytest.approx(-40.0)

    # 3. ActionProjectedPolicyAgent enforces locomotion RMS torque & Ant front/left torque shares.
    wm_loco = ValueEnsemble(
        state_dim=17, action_dim=6, desc_dim=2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2),
    ).eval()
    bp_loco = BaseBCPolicy(8, 6, hidden_dim=16, state_dim=17).eval()
    with torch.no_grad():
        for p in bp_loco.state_net.parameters():  # type: ignore[union-attr]
            p.fill_(0.0)
        bp_loco.state_net[-1].bias.fill_(3.0)  # type: ignore[index, union-attr]
    ap_loco = ActionProjectedPolicyAgent(wm_loco, bp_loco, task="walker2d")
    ap_loco.reset_episode()
    ap_loco.set_constraint(np.array([math.inf, 0.40], dtype=np.float64))
    a_proj, _ = ap_loco.act(torch.zeros(17))
    assert float(torch.sqrt(torch.mean(a_proj ** 2)).item()) <= 0.40 + 1e-5

    wm_ant = ValueEnsemble(
        state_dim=27, action_dim=8, desc_dim=2,
        config=WorldModelConfig(latent_dim=8, hidden_dim=16, ensemble_size=2, horizon=4, online_window=2),
    ).eval()
    bp_ant = BaseBCPolicy(8, 8, hidden_dim=16, state_dim=27).eval()
    with torch.no_grad():
        for p in bp_ant.state_net.parameters():  # type: ignore[union-attr]
            p.fill_(0.0)
        bp_ant.state_net[-1].bias.copy_(torch.tensor([2.5, 2.5, 2.5, 2.5, 0.3, 0.3, 0.3, 0.3]))  # type: ignore[index, union-attr]
    ap_ant = ActionProjectedPolicyAgent(wm_ant, bp_ant, task="ant")
    ap_ant.reset_episode()
    ap_ant.set_constraint(np.array([0.40, math.inf], dtype=np.float64))
    a_ant_proj, _ = ap_ant.act(torch.zeros(27))
    d_ant_proj = ant_descriptor(np.zeros((2, 27), dtype=np.float32), a_ant_proj.unsqueeze(0).numpy())
    assert float(d_ant_proj[0]) <= 0.40 + 1e-4

    # Finding 6: simultaneous Ant front+left caps must satisfy BOTH dims after projection.
    with torch.no_grad():
        bp_ant.state_net[-1].bias.copy_(torch.tensor([2.5, 2.5, 3.0, 3.0, 2.5, 2.5, 0.2, 0.2]))  # type: ignore[index, union-attr]
    ap_ant.reset_episode()
    ap_ant.set_constraint(np.array([0.42, 0.42], dtype=np.float64))
    a_ant_both, _ = ap_ant.act(torch.zeros(27))
    d_ant_both = ant_descriptor(np.zeros((2, 27), dtype=np.float32), a_ant_both.unsqueeze(0).numpy())
    assert float(d_ant_both[0]) <= 0.42 + 1e-3
    assert float(d_ant_both[1]) <= 0.42 + 1e-3

    # Finding 4: train_mobile_mopo_policy enforces real_ratio=0.5 per minibatch even when n_syn << n_real.
    from calibqd.checkpoints import resolve_training_priors

    priors_res = resolve_training_priors({"iql_hidden_dim": 192, "nom_bc_hidden_dim": 128})
    assert priors_res["rvs_hidden_dim"] == 192
    assert priors_res["mobile_hidden_dim"] == 192

    # 4. RvS (Behavior-Conditioned IQL) + MOBILE/MOPO train strictly offline on shared world model.
    n_tr = 200
    s_tr = rng.normal(0.0, 0.3, size=(n_tr, 17)).astype(np.float32)
    a_tr = np.concatenate([
        np.full((100, 6), 0.25, dtype=np.float32),
        np.full((100, 6), 0.85, dtype=np.float32),
    ], axis=0)
    d_tr = np.concatenate([
        np.full((100, 2), [0.30, 0.25], dtype=np.float32),
        np.full((100, 2), [0.80, 0.85], dtype=np.float32),
    ], axis=0)
    r_tr = np.ones(n_tr, dtype=np.float32)
    ns_tr = s_tr.copy()
    done_tr = np.zeros(n_tr, dtype=np.bool_)
    rvs_pol, rvs_hist = train_rvs_policy(
        wm_loco, s_tr, a_tr, r_tr, ns_tr, done_tr, d_tr,
        hidden_dim=32, num_steps=300, batch_size=64, seed=9,
    )
    assert len(rvs_hist["actor_loss"]) >= 1
    rvs_ag = RvSPolicyAgent(wm_loco, rvs_pol, nominal_descriptor=np.array([0.80, 0.85], dtype=np.float32))
    rvs_ag.reset_episode()
    a_rvs_nom, _ = rvs_ag.act(torch.zeros(17))
    rvs_ag.set_constraint(np.array([0.30, 0.25], dtype=np.float64))
    a_rvs_cap, _ = rvs_ag.act(torch.zeros(17))
    assert float(a_rvs_cap.mean().item()) < float(a_rvs_nom.mean().item()) - 0.15

    mopo_pol, mopo_hist = train_mobile_mopo_policy(
        wm_loco, s_tr, a_tr, r_tr, ns_tr, done_tr,
        base_policy=bp_loco, hidden_dim=32, num_steps=120, batch_size=64,
        rollout_horizon=3, num_rollout_starts=32, seed=9,
    )
    assert mopo_pol.uses_raw_state is True
    assert not mopo_pol.training
    assert len(mopo_hist["actor_loss"]) >= 1

    # Verify real_ratio=0.5 is respected via mixed-pool batch sampling even when n_syn << n_real.
    from calibqd import policy as _pol_mod

    captured_mix: dict[str, object] = {}
    orig_train_iql = _pol_mod.train_iql_policy

    def _spy_iql(*args: object, **kwargs: object) -> object:
        captured_mix["second_pool_start"] = kwargs.get("second_pool_start")
        captured_mix["first_pool_ratio"] = kwargs.get("first_pool_ratio")
        return orig_train_iql(*args, **kwargs)  # type: ignore[arg-type]

    _pol_mod.train_iql_policy = _spy_iql  # type: ignore[assignment]
    try:
        train_mobile_mopo_policy(
            wm_loco, s_tr, a_tr, r_tr, ns_tr, done_tr,
            base_policy=bp_loco, hidden_dim=16, num_steps=10, batch_size=32,
            rollout_horizon=2, num_rollout_starts=8, real_ratio=0.5, seed=9,
        )
    finally:
        _pol_mod.train_iql_policy = orig_train_iql  # type: ignore[assignment]
    assert captured_mix["second_pool_start"] == n_tr
    assert captured_mix["first_pool_ratio"] == pytest.approx(0.5)

    # 5. AlwaysOnMPCBaseline supports active Suite A constraints cleanly.
    ao_c = AlwaysOnMPCBaseline(
        wm_loco, np.array([0.5, 0.5]),
        config=AgentConfig(online_window=2, mppi_horizon=3, mppi_samples=16, mppi_iterations=2, mppi_constraint_penalty=500.0),
        beta_uncertainty=1.0, adapt_residual=False, replan_stride=1,
        tensor_descriptor_fn=get_tensor_descriptor_fn("walker2d"),
    )
    ao_c.reset_episode()
    ao_c.set_constraint(np.array([math.inf, 0.30], dtype=np.float64))
    a_ao, _ = ao_c.act(torch.zeros(17))
    assert a_ao.shape == (6,)
    assert torch.all(torch.isfinite(a_ao))














