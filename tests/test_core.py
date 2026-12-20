"""Focused math and algorithm tests for CalibQD core modules (zero MuJoCo required)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from calibqd import (
    AgentConfig,
    ConformalConfig,
    DualProcessAgent,
    Episode,
    FastHorizonSampler,
    LatentActor,
    MondrianEnsembleCalibrator,
    QDConfig,
    ResidualDynamicsAdapter,
    UncertaintyCMAMAE,
    ValueEnsemble,
    WorldModelConfig,
    compute_mc_returns,
    sample_calibration_slices,
    score_lcb,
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
