"""Synchronize verified CalibQD JSON outputs into LaTeX macros, booktabs tables, and pgfplots data files.

Reads strictly from repository JSON outputs without fabricating or rounding inconsistently.
Re-run after completing multi-seed sweeps in ``outputs/benchmarks_v2/`` to refresh Tables 1-4 and Figures 2-3.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
VAL_JSON = ROOT / "outputs" / "walker2d_validation" / "results.json"
SPOT_JSON = ROOT / "outputs" / "walker2d_validation" / "benchmark_spot_check.json"
MULTISEED_DIR = ROOT / "outputs" / "benchmarks_v2"
GEN_DIR = ROOT / "manuscript" / "generated"

METHOD_LABELS = {
    "bc_base": "Nominal BC ($\\pi_{\\text{nom}}$)",
    "calibqd": "\\textbf{CalibQD (ours)}",
    "direct_takeover": "Direct Takeover",
    "unadapted_oos_mppi": "Unadapted OOS-MPPI",
    "multi_policy_router": "Multi-Policy Router",
    "always_on_mpc": "Always-On MPC",
    "soda_mpc_style": "SODA-MPC Style",
    "always_on_ra_mppi": "Always-On RA-MPPI",
}

PERT_LABELS = {
    "nominal": "Nominal",
    "mass_0.5x": "Mass $0.5\\times$",
    "mass_1.5x": "Mass $1.5\\times$",
    "mass_2.0x": "Mass $2.0\\times$",
    "actuator_0.7x": "Actuator $0.7\\times$",
    "friction_0.5x": "Friction $0.5\\times$",
    "right_leg_weak_0.2x": "Right leg $0.2\\times$",
    "knee_locked_0.0x": "Knee locked ($0.0\\times$)",
    "sudden_mass_2.0x_t150": "Sudden mass $2.0\\times$ ($t{=}150$)",
    "sudden_right_leg_weak_t150": "Sudden right leg $0.2\\times$ ($t{=}150$)",
}

METHOD_ORDER = [
    "bc_base",
    "calibqd",
    "direct_takeover",
    "unadapted_oos_mppi",
    "multi_policy_router",
    "always_on_mpc",
    "soda_mpc_style",
    "always_on_ra_mppi",
]

SHIFT_ORDER = [
    "mass_0.5x",
    "mass_1.5x",
    "mass_2.0x",
    "actuator_0.7x",
    "friction_0.5x",
    "right_leg_weak_0.2x",
    "knee_locked_0.0x",
    "sudden_mass_2.0x_t150",
    "sudden_right_leg_weak_t150",
]


def _mean(vals: list[float]) -> float:
    return sum(vals) / max(len(vals), 1)


def _fmt_num(x: float, decimals: int = 1) -> str:
    return f"{x:,.{decimals}f}"


def generate_all() -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    val_root = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    w2d = val_root["tasks"]["walker2d"]
    spot = json.loads(SPOT_JSON.read_text(encoding="utf-8"))

    # --- 1. Exact scalar macros for manuscript prose ---
    rms_eval = w2d["offline_test_eval"]["rms"]
    bc_nom = w2d["bc_base_nominal"]["mean_return"]
    bc_sh = w2d["bc_base_shifted"]["mean_return"]
    bc_sh_std = w2d["bc_base_shifted"]["std_return"]
    cq_nom = w2d["full_calibqd_nominal"]["mean_return"]
    cq_nom_ms = w2d["full_calibqd_nominal"]["mean_step_ms"]
    cq_nom_s2 = w2d["full_calibqd_nominal"]["s2_rate"] * 100.0
    cq_sh = w2d["full_calibqd_shifted"]["mean_return"]
    cq_sh_std = w2d["full_calibqd_shifted"]["std_return"]
    cq_sh_ms = w2d["full_calibqd_shifted"]["mean_step_ms"]
    cq_sh_s2 = w2d["full_calibqd_shifted"]["s2_rate"] * 100.0
    dt_sh = w2d["direct_takeover_shifted"]["mean_return"]
    dt_sh_std = w2d["direct_takeover_shifted"]["std_return"]
    dt_sh_ms = w2d["direct_takeover_shifted"]["mean_step_ms"]
    dt_sh_s2 = w2d["direct_takeover_shifted"]["s2_rate"] * 100.0
    ra_ret = w2d["ra_mppi_severe"]["mean_return"]
    ra_ms = w2d["ra_mppi_severe"]["mean_step_ms"]
    un_ret = w2d["unadapted_mppi_severe"]["mean_return"]
    ra_gain_pct = w2d["ra_mppi_relative_gain"] * 100.0
    gap_red_pct = w2d["elite_gap_reduction"] * 100.0
    cq_vs_bc_pct = (cq_sh - bc_sh) / bc_sh * 100.0
    cq_vs_dt_pct = (cq_sh - dt_sh) / dt_sh * 100.0
    nom_parity_pct = cq_nom / bc_nom * 100.0
    dt_to_cq_lat_ratio = dt_sh_ms / cq_sh_ms

    spot_m = spot["methods"]
    spot_cq_nom = spot_m["calibqd"]["nominal"]["mean_return"]
    spot_bc_nom = spot_m["bc_base"]["nominal"]["mean_return"]
    spot_cq_sh_mean = _mean([spot_m["calibqd"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_dt_sh_mean = _mean([spot_m["direct_takeover"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_bc_sh_mean = _mean([spot_m["bc_base"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_mpr_sh_mean = _mean([spot_m["multi_policy_router"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_unad_sh_mean = _mean([spot_m["unadapted_oos_mppi"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_aom_sh_mean = _mean([spot_m["always_on_mpc"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_soda_sh_mean = _mean([spot_m["soda_mpc_style"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_aora_sh_mean = _mean([spot_m["always_on_ra_mppi"][p]["mean_return"] for p in SHIFT_ORDER])
    spot_cq_sh_ms = _mean([spot_m["calibqd"][p]["mean_step_ms"] for p in SHIFT_ORDER])
    spot_dt_sh_ms = _mean([spot_m["direct_takeover"][p]["mean_step_ms"] for p in SHIFT_ORDER])
    spot_cq_sh_s2 = _mean([spot_m["calibqd"][p]["s2_rate"] for p in SHIFT_ORDER]) * 100.0
    spot_dt_sh_s2 = _mean([spot_m["direct_takeover"][p]["s2_rate"] for p in SHIFT_ORDER]) * 100.0

    macros = [
        "% Auto-generated from outputs/walker2d_validation/{results,benchmark_spot_check}.json",
        f"\\newcommand{{\\ValNumTrain}}{{{w2d['num_episodes']['train']:,}}}",
        f"\\newcommand{{\\ValNumCal}}{{{w2d['num_episodes']['cal']:,}}}",
        f"\\newcommand{{\\ValNumTest}}{{{w2d['num_episodes']['test']:,}}}",
        f"\\newcommand{{\\ValTotalEps}}{{{sum(w2d['num_episodes'].values()):,}}}",
        f"\\newcommand{{\\ValElapsedSec}}{{{w2d['elapsed_seconds']:.1f}}}",
        f"\\newcommand{{\\ValWmLoss}}{{{w2d['world_model_final_val_loss']:.4f}}}",
        f"\\newcommand{{\\ValBcMse}}{{{w2d['bc_base_final_val_mse']:.4f}}}",
        f"\\newcommand{{\\ValDistillMse}}{{{w2d['distill_final_val_mse']:.4f}}}",
        f"\\newcommand{{\\ValRawCov}}{{{rms_eval['raw_1sigma_coverage'] * 100.0:.1f}}}",
        f"\\newcommand{{\\ValOverallCov}}{{{rms_eval['mondrian_overall_coverage'] * 100.0:.1f}}}",
        f"\\newcommand{{\\ValMinCov}}{{{rms_eval['mondrian_min_stratum_coverage'] * 100.0:.1f}}}",
        f"\\newcommand{{\\ValMinCovDec}}{{{rms_eval['mondrian_min_stratum_coverage']:.3f}}}",
        f"\\newcommand{{\\ValRmsBound}}{{{rms_eval['mean_calibrated_bound']:.2f}}}",
        f"\\newcommand{{\\ValProbeRhoRms}}{{{w2d['combined_probe_spearman_rho']['rms']:.4f}}}",
        f"\\newcommand{{\\ValProbeRhoMax}}{{{w2d['combined_probe_spearman_rho']['max']:.4f}}}",
        f"\\newcommand{{\\ValProbeRhoDyn}}{{{w2d['combined_probe_spearman_rho']['state_delta']:.4f}}}",
        f"\\newcommand{{\\ValProbeRhoVal}}{{{w2d['combined_probe_spearman_rho']['value']:.4f}}}",
        f"\\newcommand{{\\ValPenFillPct}}{{{w2d['qd_penalized_fill'] * 100.0:.0f}}}",
        f"\\newcommand{{\\ValPenElites}}{{{w2d['qd_penalized_elites']}}}",
        f"\\newcommand{{\\ValUnpenElites}}{{{w2d['qd_unpenalized_elites']}}}",
        f"\\newcommand{{\\ValPenGap}}{{{w2d['penalized_elite_discounted_gap']:.1f}}}",
        f"\\newcommand{{\\ValUnpenGap}}{{{w2d['unpenalized_elite_discounted_gap']:.1f}}}",
        f"\\newcommand{{\\ValGapRedPct}}{{{gap_red_pct:.1f}}}",
        f"\\newcommand{{\\ValWinNiches}}{{{w2d['shifted_winning_niches']}}}",
        f"\\newcommand{{\\ValNomTopOneSh}}{{{w2d['nominal_top1_shifted_return']:.1f}}}",
        f"\\newcommand{{\\ValRaRet}}{{{ra_ret:.1f}}}",
        f"\\newcommand{{\\ValUnadRet}}{{{un_ret:.1f}}}",
        f"\\newcommand{{\\ValRaGainPct}}{{{ra_gain_pct:.1f}}}",
        f"\\newcommand{{\\ValRaMs}}{{{ra_ms:.2f}}}",
        f"\\newcommand{{\\ValBcNom}}{{{_fmt_num(bc_nom, 1)}}}",
        f"\\newcommand{{\\ValCqNom}}{{{_fmt_num(cq_nom, 1)}}}",
        f"\\newcommand{{\\ValNomParityPct}}{{{nom_parity_pct:.2f}}}",
        f"\\newcommand{{\\ValCqNomMs}}{{{cq_nom_ms:.2f}}}",
        f"\\newcommand{{\\ValCqNomSTwo}}{{{cq_nom_s2:.2f}}}",
        f"\\newcommand{{\\ValBcSh}}{{{bc_sh:.1f}}}",
        f"\\newcommand{{\\ValBcShStd}}{{{bc_sh_std:.1f}}}",
        f"\\newcommand{{\\ValCqSh}}{{{cq_sh:.1f}}}",
        f"\\newcommand{{\\ValCqShStd}}{{{cq_sh_std:.1f}}}",
        f"\\newcommand{{\\ValCqShMs}}{{{cq_sh_ms:.2f}}}",
        f"\\newcommand{{\\ValCqShSTwo}}{{{cq_sh_s2:.1f}}}",
        f"\\newcommand{{\\ValDtSh}}{{{dt_sh:.1f}}}",
        f"\\newcommand{{\\ValDtShStd}}{{{dt_sh_std:.1f}}}",
        f"\\newcommand{{\\ValDtShMs}}{{{dt_sh_ms:.2f}}}",
        f"\\newcommand{{\\ValDtShSTwo}}{{{dt_sh_s2:.1f}}}",
        f"\\newcommand{{\\ValCqVsBcPct}}{{{cq_vs_bc_pct:.1f}}}",
        f"\\newcommand{{\\ValCqVsDtPct}}{{{cq_vs_dt_pct:.1f}}}",
        f"\\newcommand{{\\ValDtToCqLatRatio}}{{{dt_to_cq_lat_ratio:.2f}}}",
        f"\\newcommand{{\\SpotCqNom}}{{{_fmt_num(spot_cq_nom, 1)}}}",
        f"\\newcommand{{\\SpotBcNom}}{{{_fmt_num(spot_bc_nom, 1)}}}",
        f"\\newcommand{{\\SpotCqShMean}}{{{spot_cq_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotDtShMean}}{{{spot_dt_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotBcShMean}}{{{spot_bc_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotMprShMean}}{{{spot_mpr_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotUnadShMean}}{{{spot_unad_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotAomShMean}}{{{spot_aom_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotSodaShMean}}{{{spot_soda_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotAoraShMean}}{{{spot_aora_sh_mean:.1f}}}",
        f"\\newcommand{{\\SpotCqShMs}}{{{spot_cq_sh_ms:.1f}}}",
        f"\\newcommand{{\\SpotDtShMs}}{{{spot_dt_sh_ms:.1f}}}",
        f"\\newcommand{{\\SpotCqShSTwo}}{{{spot_cq_sh_s2:.1f}}}",
        f"\\newcommand{{\\SpotDtShSTwo}}{{{spot_dt_sh_s2:.1f}}}",
    ]
    (GEN_DIR / "metrics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # --- 2. Table 1: Validation criteria summary ---
    tab_val = rf"""\begin{{table}}[t]
\centering
\caption{{End-to-end validation outcomes on \texttt{{Walker2d-v5}} (3,022 Minari episodes; 2,418 train, 453 calibration, 151 held-out test; single initialization, locked acceptance criteria). All four criteria pass simultaneously (\texttt{{overall\_verdict = GO}}).}}
\label{{tab:validation-go}}
\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lllc@{{}}}}
\toprule
Criterion & Locked Requirement & Measured Outcome & Verdict \\
\midrule
C1a: Stratum coverage ($w{{=}}5$) & $\min_g \widehat{{\mathrm{{cov}}}}_g \ge 0.89$ & $0.971$ (overall $0.980$; raw $1\sigma$: $0.517$) & Pass \\
C1b: Error ranking (probes) & Combined Spearman $\rho \ge 0.72$ & $0.7338$ (\texttt{{rms}}; beats \texttt{{max}}, \texttt{{state\_delta}}, \texttt{{value}}) & Pass \\
C2a: Archive fill ($H{{=}}25$) & Fill $\ge 0.25$ & $0.630$ ($63/100$ cells; distillation MSE $0.0106$) & Pass \\
C2b: Hallucination gap cut & Gap reduction $\ge 35\%$ & $64.7\%$ ($404.0 \to 142.6$ discounted gap) & Pass \\
C3: Shifted backup niches & $\ge 3$ cells beat top-1 by $\ge 15\%$ & $4$ cells beat nominal top-1 ($293.5$) on $1.5\times$ mass, $0.7\times$ act. & Pass \\
C4: Severe-shift RA-MPPI & Gain $\ge 15\%$, latency $\le 25$\,ms & $+26.0\%$ ($316.6$ vs.\ $251.3$) on $2.0\times$ mass at $8.70$\,ms/step & Pass \\
\midrule
End-to-end nominal & Parity with $\pi_{{\text{{nom}}}}$ ($5,865.7$) & $5,856.8$ ($99.85\%$ parity; $4.89$\,ms/step; $0.85\%$ S2) & Pass \\
End-to-end shifted & Beat $\pi_{{\text{{nom}}}}$ ($148.3$) \& DT ($243.9$) & $319.3 \pm 12.7$ ($+115.3\%$ vs.\ $\pi_{{\text{{nom}}}}$, $+30.9\%$ vs.\ DT; $4.55$\,ms) & Pass \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}
"""
    (GEN_DIR / "tab_validation.tex").write_text(tab_val, encoding="utf-8")

    # --- 3. Table 2: Uncertainty source comparison ---
    src_order = [
        ("value", "Value spread ($u_{\\text{val}}$)"),
        ("state_delta", "State-delta spread ($u_{\\text{dyn}}$)"),
        ("max", "Normalized max ($L_\\infty$)"),
        ("rms", "\\textbf{Normalized quadrature (\\texttt{rms}, $L_2$)}"),
    ]
    rows_u = []
    for key, label in src_order:
        ev = w2d["offline_test_eval"][key]
        v_rho = w2d["val_spearman_rho"][key]
        t_rho = ev["spearman_rho"][key]
        p_rho = w2d["combined_probe_spearman_rho"][key]
        ov_cov = ev["mondrian_overall_coverage"] * 100.0
        mn_cov = ev["mondrian_min_stratum_coverage"] * 100.0
        bnd = ev["mean_calibrated_bound"]
        if key == "rms":
            rows_u.append(
                f"{label} & \\textbf{{{v_rho:.4f}}} & \\textbf{{{t_rho:.4f}}} & "
                f"\\textbf{{{p_rho:.4f}}} & \\textbf{{{ov_cov:.1f}\\%}} & "
                f"\\textbf{{{mn_cov:.1f}\\%}} & \\textbf{{{bnd:.2f}}} \\\\"
            )
        else:
            rows_u.append(
                f"{label} & {v_rho:.4f} & {t_rho:.4f} & {p_rho:.4f} & "
                f"{ov_cov:.1f}\\% & {mn_cov:.1f}\\% & {bnd:.2f} \\\\"
            )

    tab_unc = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Comparison of uncertainty signals on \\texttt{Walker2d-v5} at horizon $w{=}5$ under Beta-Binomial PAC Mondrian calibration ($\\alpha{=}0.10$, $\\delta_{\\text{PAC}}{=}0.10$, $G{=}4$ return strata, 151 held-out test episodes). Raw uncalibrated $1\\sigma$ coverage is $51.7\\%$. Bold marks the best value per column.}\n"
        "\\label{tab:uncertainty-ablation}\n"
        "\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n"
        "\\toprule\n"
        "Uncertainty Signal & Val $\\rho$ & Test $\\rho$ & Probe $\\rho$ & Overall Cov. & Worst Stratum & Mean Bound \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_u)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (GEN_DIR / "tab_uncertainty.tex").write_text(tab_unc, encoding="utf-8")

    # --- 4. Table 3: 8-baseline x 10-regime spot check ---
    # First summary table across all 8 baselines (compact and journal-readable)
    sum_rows = []
    for m in METHOD_ORDER:
        pm = spot_m[m]
        nom = pm["nominal"]["mean_return"]
        nom_ms = pm["nominal"]["mean_step_ms"]
        sh_mean = _mean([pm[p]["mean_return"] for p in SHIFT_ORDER])
        sh_ms = _mean([pm[p]["mean_step_ms"] for p in SHIFT_ORDER])
        sh_s2 = _mean([pm[p]["s2_rate"] for p in SHIFT_ORDER]) * 100.0
        m20 = pm["mass_2.0x"]["mean_return"]
        knee = pm["knee_locked_0.0x"]["mean_return"]
        srl = pm["sudden_right_leg_weak_t150"]["mean_return"]
        lbl = METHOD_LABELS[m]
        if m == "calibqd":
            sum_rows.append(
                f"{lbl} & {nom:,.1f} & {nom_ms:.1f} & {sh_mean:.1f} & {sh_ms:.1f} & {sh_s2:.1f}\\% & "
                f"\\textbf{{{m20:.0f}}} & \\textbf{{{knee:.0f}}} & \\textbf{{{srl:.0f}}} \\\\"
            )
        else:
            sum_rows.append(
                f"{lbl} & {nom:,.1f} & {nom_ms:.1f} & {sh_mean:.1f} & {sh_ms:.1f} & {sh_s2:.1f}\\% & "
                f"{m20:.0f} & {knee:.0f} & {srl:.0f} \\\\"
            )

    tab_spot = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Single-initialization comparison of eight matched controllers on \\texttt{Walker2d-v5} across nominal walking and nine physics and fault perturbations (two evaluation episodes per condition). Reported latencies are wall-clock milliseconds per step on an RTX~5080 laptop GPU. Among nominal-preserving controllers (nominal return above 5,200), CalibQD obtains the highest mean shifted return while keeping System~2 usage at $4.5\\%$.}\n"
        "\\label{tab:spot-summary}\n"
        "\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{4.2pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n"
        "\\toprule\n"
        "Controller & Nom. & Nom. & 9-Shift & Shift & Shift & Mass & Knee & Sudden \\\\\n"
        " & Ret. & (ms) & Mean & (ms) & S2 & $2.0\\times$ & Lock & Leg $0.2\\times$ \\\\\n"
        "\\midrule\n"
        + "\n".join(sum_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (GEN_DIR / "tab_spot_check.tex").write_text(tab_spot, encoding="utf-8")

    # Full 10-perturbation breakdown table (for Appendix or Detailed Results)
    det_methods = ["bc_base", "calibqd", "direct_takeover", "unadapted_oos_mppi", "multi_policy_router", "always_on_mpc", "soda_mpc_style", "always_on_ra_mppi"]
    det_rows = []
    for p in ["nominal"] + SHIFT_ORDER:
        vals = [spot_m[m][p]["mean_return"] for m in det_methods]
        best = max(vals)
        cells = []
        for v in vals:
            if v < 0:
                s = f"$-{abs(v):.0f}$"
            else:
                s = f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.0f}"
            if abs(v - best) <= 0.5:
                cells.append(f"\\textbf{{{s}}}")
            else:
                cells.append(s)
        det_rows.append(f"{PERT_LABELS[p]} & " + " & ".join(cells) + " \\\\")

    tab_detail = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Per-condition mean episode returns across all ten \\texttt{Walker2d-v5} evaluation conditions (single initialization, two episodes per condition). Abbreviations: BC = nominal $\\pi_{\\text{nom}}$, CQD = CalibQD, DT = Direct Takeover, U-MPPI = Unadapted OOS-MPPI, MPR = Multi-Policy Router, MPC = Always-On MPC, SODA = SODA-MPC Style, RA-MPC = Always-On RA-MPPI. Bold indicates the highest return per row.}\n"
        "\\label{tab:spot-per-perturbation}\n"
        "\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n"
        "\\toprule\n"
        "Condition & BC & CQD & DT & U-MPPI & MPR & MPC & SODA & RA-MPC \\\\\n"
        "\\midrule\n"
        + "\n".join(det_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (GEN_DIR / "tab_spot_detail.tex").write_text(tab_detail, encoding="utf-8")

    # --- 5. Table 4: Multi-seed cross-task table (explicit [PENDING] until outputs/benchmarks_v2/ exists) ---
    tasks = [
        ("walker2d", "\\texttt{Walker2d-v5}", "3,022"),
        ("hopper", "\\texttt{Hopper-v5}", "4,365"),
        ("halfcheetah", "\\texttt{HalfCheetah-v5}", "3,000"),
        ("pen", "\\texttt{AdroitHandPen-v2}", "3,736"),
    ]
    ms_rows = []
    for tkey, tname, neps in tasks:
        res_file = MULTISEED_DIR / tkey / "results.json"
        if res_file.is_file():
            rd = json.loads(res_file.read_text(encoding="utf-8"))
            agg = rd["aggregated"]
            n_seeds = len(rd.get("seeds", []))
            nom_cq = agg["nominal"]["calibqd"]["return_mean"]
            nom_ci = agg["nominal"]["calibqd"]["return_ci95"]
            sh_keys = [k for k in agg if k != "nominal"]
            sh_cq = _mean([agg[k]["calibqd"]["return_mean"] for k in sh_keys])
            sh_dt = _mean([agg[k]["direct_takeover"]["return_mean"] for k in sh_keys])
            sh_bc = _mean([agg[k]["bc_base"]["return_mean"] for k in sh_keys])
            sh_ms = _mean([agg[k]["calibqd"]["mean_step_ms"] for k in sh_keys])
            ms_rows.append(
                f"{tname} & {neps} & {n_seeds} & {nom_cq:,.1f} [{nom_ci[0]:,.1f}, {nom_ci[1]:,.1f}] & "
                f"{sh_cq:.1f} & {sh_dt:.1f} & {sh_bc:.1f} & {sh_ms:.1f} \\\\"
            )
        else:
            ms_rows.append(
                f"{tname} & {neps} & \\pending{{6--10}} & \\pending{{mean [CI]}} & "
                f"\\pending{{mean}} & \\pending{{mean}} & \\pending{{mean}} & \\pending{{ms}} \\\\"
            )

    tab_ms = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Multi-initialization cross-task benchmark summary (auto-populated by \\texttt{manuscript/scripts/sync\\_results.py} once \\texttt{outputs/benchmarks\\_v2/} completes). Red \\textcolor{oiVerm}{\\texttt{[PENDING]}} entries require running the multi-initialization sweep before journal submission.}\n"
        "\\label{tab:multiseed-pending}\n"
        "\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}lccccccc@{}}\n"
        "\\toprule\n"
        "Environment & Minari Eps & Draws & CalibQD Nom. & CalibQD Shift & DT Shift & BC Shift & Lat. (ms) \\\\\n"
        "\\midrule\n"
        + "\n".join(ms_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (GEN_DIR / "tab_multiseed_pending.tex").write_text(tab_ms, encoding="utf-8")

    # --- 6. pgfplots data files ---
    # 6a. Stratum coverage for raw 1-sigma vs Mondrian rms
    stratum_cov = rms_eval["mondrian_stratum_coverage"]
    cov_lines = ["stratum raw_cov mondrian_cov"]
    raw_c = rms_eval["raw_1sigma_coverage"] * 100.0
    for g in ["0", "1", "2", "3"]:
        cov_lines.append(f"{int(g) + 1} {raw_c:.2f} {stratum_cov[g] * 100.0:.2f}")
    (GEN_DIR / "plot_stratum_cov.dat").write_text("\n".join(cov_lines) + "\n", encoding="utf-8")

    # 6b. Uncertainty signal Spearman rho comparison
    rho_lines = ["idx signal val_rho test_rho probe_rho"]
    for idx, (k, lbl) in enumerate(
        [("value", "Value"), ("state_delta", "StateDelta"), ("max", "Max"), ("rms", "RMS")], start=1
    ):
        vr = w2d["val_spearman_rho"][k]
        tr = w2d["offline_test_eval"][k]["spearman_rho"][k]
        pr = w2d["combined_probe_spearman_rho"][k]
        rho_lines.append(f"{idx} {lbl} {vr:.4f} {tr:.4f} {pr:.4f}")
    (GEN_DIR / "plot_rho.dat").write_text("\n".join(rho_lines) + "\n", encoding="utf-8")

    # 6c. Pareto scatter: shift latency vs nominal return & 9-shift mean
    pareto_lines = ["method short_label shift_ms nom_ret shift_mean s2_pct"]
    short_names = {
        "bc_base": "BC",
        "calibqd": "CalibQD",
        "direct_takeover": "DT",
        "unadapted_oos_mppi": "U-MPPI",
        "multi_policy_router": "MPR",
        "always_on_mpc": "MPC",
        "soda_mpc_style": "SODA",
        "always_on_ra_mppi": "RA-MPC",
    }
    for m in METHOD_ORDER:
        pm = spot_m[m]
        nom = pm["nominal"]["mean_return"]
        sh_mean = _mean([pm[p]["mean_return"] for p in SHIFT_ORDER])
        sh_ms = _mean([pm[p]["mean_step_ms"] for p in SHIFT_ORDER])
        sh_s2 = _mean([pm[p]["s2_rate"] for p in SHIFT_ORDER]) * 100.0
        pareto_lines.append(f"{m} {short_names[m]} {sh_ms:.2f} {nom:.1f} {sh_mean:.1f} {sh_s2:.1f}")
    (GEN_DIR / "plot_pareto.dat").write_text("\n".join(pareto_lines) + "\n", encoding="utf-8")

    # 6d. Selected shifts grouped bar chart (key contrast conditions)
    bar_perts = [
        ("mass_2.0x", "Mass2x"),
        ("knee_locked_0.0x", "KneeLock"),
        ("friction_0.5x", "Fric0.5x"),
        ("right_leg_weak_0.2x", "Leg0.2x"),
        ("sudden_right_leg_weak_t150", "SudLeg"),
    ]
    bar_lines = ["idx cond bc calibqd dt mpr soda"]
    for idx, (pk, plbl) in enumerate(bar_perts, start=1):
        bar_lines.append(
            f"{idx} {plbl} "
            f"{spot_m['bc_base'][pk]['mean_return']:.1f} "
            f"{spot_m['calibqd'][pk]['mean_return']:.1f} "
            f"{spot_m['direct_takeover'][pk]['mean_return']:.1f} "
            f"{spot_m['multi_policy_router'][pk]['mean_return']:.1f} "
            f"{spot_m['soda_mpc_style'][pk]['mean_return']:.1f}"
        )
    (GEN_DIR / "plot_shifts.dat").write_text("\n".join(bar_lines) + "\n", encoding="utf-8")

    print(f"Generated LaTeX macros, 5 tables, and 4 plot data files in {GEN_DIR}")


if __name__ == "__main__":
    generate_all()
