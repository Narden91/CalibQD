"""Focused math and algorithm tests for CalibQD core modules (zero MuJoCo required)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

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
    MultiPolicyRouterBaseline,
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
    select_ucb_index,
    single_policy_action,
    train_base_bc_policy,
)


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
    assert out_f64.dtype == torch.float64 and torch.all(torch.isfinite(out_f64))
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
        with pytest.raises(ValueError):
            bad_ctor()

    for bad_json in ('{"qd": {"beta_val": NaN}}', '{"qd": null}', '{"seed": true}'):
        p = tmp_path / "bad_cfg.json"
        p.write_text(bad_json, encoding="utf-8")
        with pytest.raises(ValueError):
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
    assert always_on_no_adapt.residual_adapter is None and router_no_s2.residual_adapter is None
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
    assert torch.all(adapter_aff._affine_gain >= 0.2) and torch.all(adapter_aff._affine_gain <= 1.5)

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
