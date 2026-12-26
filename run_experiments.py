"""Run full Monte Carlo experiments comparing Lyft-style Exogenous Dispatch
against Endogenous Rational-Screening Dispatch.

Evaluates:
  0. Nondisclosure Baseline (N, Type-Neutral Spatial Dispatch, optimal R2 bonus z)
  1A. Lyft Exogenous Benchmark (Static Pre-Disclosure p_d, Disclosure Rollout)
  1B. Lyft Exogenous Benchmark (Retrained Heterogeneity-Aware p_{r,d})
  1C. Lyft Exogenous Benchmark (Retrained Homogeneous-Acceptance p_r)
  2A. Endogenous Rational-Screening (Platform-Profit / Unconstrained Efficiency)
  2B. Endogenous Rational-Screening (Social-Welfare Optimizer)
  2C. Endogenous Rational-Screening (Novice-Protected, q_L >= q - x_hat)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List
import numpy as np
from scipy.optimize import linear_sum_assignment

from simulator import (
    BatchInstance,
    MarketplaceConfig,
    evaluate_driver_decision,
    generate_batch,
    simulate_historical_logs,
)
from exogenous_benchmark import ExogenousAcceptanceModel, LyftExogenousDispatcher
from endogenous_model import EndogenousRationalDispatcher, EndogenousScreeningModel


def evaluate_policy_on_batches(
    cfg: MarketplaceConfig,
    batches: List[BatchInstance],
    disclosed: bool,
    dispatch_r1_fn: Callable[[BatchInstance], np.ndarray],
    bonus_r2_fn: Callable[[bool, bool, float, bool], float],
) -> Dict[str, float]:
    """Evaluate a dispatch & Round-2 bonus policy on pre-generated CRN batches."""
    n_batches = len(batches)
    n_orders = cfg.n_orders_per_batch

    # Per-batch accumulators (normalized per order or per driver for clean comparison with paper)
    batch_completion_rate = np.zeros(n_batches)
    batch_r1_completion_rate = np.zeros(n_batches)
    batch_r2_recovery_rate = np.zeros(n_batches)

    batch_total_sw_per_order = np.zeros(n_batches)
    batch_platform_profit_per_order = np.zeros(n_batches)
    batch_rider_cs_per_order = np.zeros(n_batches)
    batch_driver_surplus_per_driver = np.zeros(n_batches)

    batch_expert_surplus_per_expert = np.zeros(n_batches)
    batch_novice_surplus_per_novice = np.zeros(n_batches)
    batch_expert_completions = np.zeros(n_batches)
    batch_novice_completions = np.zeros(n_batches)
    batch_easy_share_experts = np.zeros(n_batches)
    batch_easy_share_novices = np.zeros(n_batches)
    batch_routing_cost_per_order = np.zeros(n_batches)
    batch_bonus_per_reoffer = []

    rider_cs_r1 = cfg.rider_gross_value - cfg.rider_fare
    rider_cs_r2 = rider_cs_r1 - cfg.rider_wait_cost_w
    plat_margin_base = cfg.rider_fare - cfg.platform_base_pay

    for b_idx, batch in enumerate(batches):
        assigned_drivers = dispatch_r1_fn(batch)

        # Compute realized group easy shares q_H and q_L in this batch
        exp_assigned_mask = batch.is_expert[assigned_drivers]
        q_H_batch = float(np.mean(batch.is_easy[exp_assigned_mask]))
        q_L_batch = float(np.mean(batch.is_easy[~exp_assigned_mask]))
        batch_easy_share_experts[b_idx] = q_H_batch
        batch_easy_share_novices[b_idx] = q_L_batch

        completed = 0
        r1_completed = 0
        r2_attempted = 0
        r2_completed = 0

        plat_profit = 0.0
        rider_cs = 0.0
        exp_surplus = 0.0
        nov_surplus = 0.0
        exp_jobs = 0
        nov_jobs = 0
        total_rc = 0.0

        for r in range(n_orders):
            d = int(assigned_drivers[r])
            d_is_exp = bool(batch.is_expert[d])
            easy = bool(batch.is_easy[r])
            q_group = q_H_batch if d_is_exp else q_L_batch

            acc1 = evaluate_driver_decision(
                cfg=cfg,
                disclosed=disclosed,
                is_easy=easy,
                true_risk=float(batch.true_risk[r]),
                recognizes_signal=bool(batch.r1_recognizes[r, d]),
                is_available=bool(batch.r1_available[r, d]),
                taste_shock=float(batch.r1_taste_shock[r, d]),
                bonus=0.0,
                group_easy_share_q_i=q_group,
                is_reoffer=False,
            )

            if acc1:
                completed += 1
                r1_completed += 1
                rc = float(batch.routing_costs[r, d])
                total_rc += rc

                # Realized payoffs (Eq. 1 of paper: u = b + s - c * 1{V_E=B} * Y)
                exc_cost = 0.0 if easy else (cfg.exception_cost_c * float(batch.realized_exception[r]))
                w_payoff = cfg.driver_base_net_b - exc_cost

                if d_is_exp:
                    exp_surplus += w_payoff
                    exp_jobs += 1
                else:
                    nov_surplus += w_payoff
                    nov_jobs += 1

                rider_cs += rider_cs_r1
                plat_profit += plat_margin_base - rc
            else:
                # Round-1 offer declined or timed out
                if not bool(batch.rider_stays_for_r2[r]):
                    # Rider abandons/reneges immediately
                    plat_profit -= cfg.platform_failure_penalty_k
                else:
                    r2_attempted += 1
                    r2_exp = bool(batch.r2_is_expert[r])
                    r2_rc = float(batch.r2_routing_cost[r])
                    s2 = bonus_r2_fn(easy, r2_exp, r2_rc, d_is_exp)
                    batch_bonus_per_reoffer.append(s2)

                    acc2 = evaluate_driver_decision(
                        cfg=cfg,
                        disclosed=disclosed,
                        is_easy=easy,
                        true_risk=float(batch.true_risk[r]),
                        recognizes_signal=bool(batch.r2_recognizes[r]),
                        is_available=bool(batch.r2_available[r]),
                        taste_shock=float(batch.r2_taste_shock[r]),
                        bonus=s2,
                        group_easy_share_q_i=cfg.easy_share_q,
                        is_reoffer=True,
                    )

                    if acc2:
                        completed += 1
                        r2_completed += 1
                        total_rc += r2_rc

                        exc_cost = (
                            0.0
                            if easy
                            else (cfg.exception_cost_c * float(batch.realized_exception[r]))
                        )
                        w_payoff = cfg.driver_base_net_b + s2 - exc_cost
                        if r2_exp:
                            exp_surplus += w_payoff
                            exp_jobs += 1
                        else:
                            nov_surplus += w_payoff
                            nov_jobs += 1

                        rider_cs += rider_cs_r2
                        plat_profit += plat_margin_base - s2 - r2_rc
                    else:
                        # Missed final service commitment
                        plat_profit -= cfg.platform_failure_penalty_k

        batch_completion_rate[b_idx] = completed / n_orders
        batch_r1_completion_rate[b_idx] = r1_completed / n_orders
        batch_r2_recovery_rate[b_idx] = (
            (r2_completed / r2_attempted) if r2_attempted > 0 else 1.0
        )

        batch_platform_profit_per_order[b_idx] = plat_profit / n_orders
        batch_rider_cs_per_order[b_idx] = rider_cs / n_orders
        batch_driver_surplus_per_driver[b_idx] = (exp_surplus + nov_surplus) / n_orders
        batch_total_sw_per_order[b_idx] = (
            rider_cs + exp_surplus + nov_surplus + plat_profit
        ) / n_orders

        batch_expert_surplus_per_expert[b_idx] = exp_surplus / cfg.n_experts_per_batch
        batch_novice_surplus_per_novice[b_idx] = nov_surplus / cfg.n_novices_per_batch
        batch_expert_completions[b_idx] = exp_jobs / cfg.n_experts_per_batch
        batch_novice_completions[b_idx] = nov_jobs / cfg.n_novices_per_batch
        batch_routing_cost_per_order[b_idx] = total_rc / max(completed, 1)

    def mean_se(arr: np.ndarray) -> tuple[float, float]:
        return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(len(arr)))

    comp_m, comp_se = mean_se(batch_completion_rate)
    r1_m, _ = mean_se(batch_r1_completion_rate)
    r2_rec_m, _ = mean_se(batch_r2_recovery_rate)
    sw_m, sw_se = mean_se(batch_total_sw_per_order)
    pi_m, pi_se = mean_se(batch_platform_profit_per_order)
    cs_m, _ = mean_se(batch_rider_cs_per_order)
    dw_m, _ = mean_se(batch_driver_surplus_per_driver)
    wh_m, wh_se = mean_se(batch_expert_surplus_per_expert)
    wl_m, wl_se = mean_se(batch_novice_surplus_per_novice)

    return {
        "completion_rate": comp_m,
        "completion_rate_se": comp_se,
        "r1_completion_rate": r1_m,
        "r2_recovery_rate": r2_rec_m,
        "total_welfare_per_order": sw_m,
        "total_welfare_se": sw_se,
        "platform_profit_per_order": pi_m,
        "platform_profit_se": pi_se,
        "rider_cs_per_order": cs_m,
        "driver_surplus_mean": dw_m,
        "expert_surplus": wh_m,
        "expert_surplus_se": wh_se,
        "novice_surplus": wl_m,
        "novice_surplus_se": wl_se,
        "expert_completions_per_driver": float(np.mean(batch_expert_completions)),
        "novice_completions_per_driver": float(np.mean(batch_novice_completions)),
        "easy_share_experts_qH": float(np.mean(batch_easy_share_experts)),
        "easy_share_novices_qL": float(np.mean(batch_easy_share_novices)),
        "avg_bonus_on_reoffer": float(np.mean(batch_bonus_per_reoffer))
        if batch_bonus_per_reoffer
        else 0.0,
        "avg_routing_cost_completed": float(np.mean(batch_routing_cost_per_order)),
    }


def main() -> None:
    cfg = MarketplaceConfig()
    print("1. Simulating historical trip & pilot logs...")
    logs = simulate_historical_logs(
        cfg, n_nondisclosure_batches=150, n_disclosure_pilot_batches=200, seed=101
    )
    print(
        f"   Generated {len(logs['pre_disclosure'])} pre-disclosure offers and "
        f"{len(logs['disclosure_pilot'])} disclosure-pilot offers."
    )

    print("\n2. Fitting Lyft-style Exogenous Acceptance Benchmarks...")
    exo_static = ExogenousAcceptanceModel.fit(
        logs["pre_disclosure"], mode="static_pre_disclosure"
    )
    exo_het = ExogenousAcceptanceModel.fit(
        logs["disclosure_pilot"], mode="retrained_heterogeneous"
    )
    exo_hom = ExogenousAcceptanceModel.fit(
        logs["disclosure_pilot"], mode="retrained_homogeneous"
    )

    disp_exo_static = LyftExogenousDispatcher(cfg, exo_static)
    disp_exo_het = LyftExogenousDispatcher(cfg, exo_het)
    disp_exo_hom = LyftExogenousDispatcher(cfg, exo_hom)

    print("\n3. Estimating Endogenous Rational-Screening Structural Model via MLE...")
    endo_model = EndogenousScreeningModel.fit_mle(logs["disclosure_pilot"])
    p_hat = endo_model.params
    print("   True vs. MLE-Estimated Structural Parameters:")
    print(f"     b        : true={cfg.driver_base_net_b:.3f} | est={p_hat.b:.3f}")
    print(f"     c_l(c*rl): true={cfg.exception_cost_c * cfg.low_risk_r_l:.3f} | est={p_hat.c_l:.3f}")
    print(f"     c_h(c*rh): true={cfg.exception_cost_c * cfg.high_risk_r_h:.3f} | est={p_hat.c_h:.3f}")
    print(f"     p(Pr rh) : true={cfg.high_risk_prob_p:.3f} | est={p_hat.p:.3f}")
    print(f"     alpha_H  : true={cfg.alpha_expert:.3f} | est={p_hat.alpha_H:.3f}")
    print(f"     alpha_L  : true={cfg.alpha_novice:.3f} | est={p_hat.alpha_L:.3f}")
    print(f"     eps      : true={cfg.unavailability_eps:.3f} | est={p_hat.eps:.3f}")
    print(f"     sigma    : true={cfg.taste_shock_scale:.3f} | est={p_hat.sigma:.3f}")

    true_d_L = cfg.high_risk_prob_p * cfg.alpha_novice
    true_z = cfg.high_risk_shortfall_z
    true_m = cfg.prior_expected_exception_m
    true_x_hat = ((1.0 - cfg.easy_share_q) * true_d_L * true_z) / (true_m - true_d_L * true_z)
    est_x_hat = p_hat.critical_novice_shift_x_hat(cfg.easy_share_q)
    print(f"     x_hat    : true={true_x_hat:.4f} | est={est_x_hat:.4f}")

    disp_endo_profit = EndogenousRationalDispatcher(
        cfg, endo_model, objective="platform_profit"
    )
    disp_endo_sw = EndogenousRationalDispatcher(
        cfg, endo_model, objective="social_welfare"
    )
    disp_endo_protected = EndogenousRationalDispatcher(
        cfg, endo_model, objective="social_welfare_novice_protected"
    )

    print("\n4. Generating 500 out-of-sample CRN evaluation batches (20,000 trip requests)...")
    eval_rng = np.random.default_rng(20261226)
    eval_batches = [generate_batch(cfg, eval_rng) for _ in range(500)]

    def neutral_spatial_r1(b: BatchInstance) -> np.ndarray:
        _, col_ind = linear_sum_assignment(b.routing_costs)
        return col_ind

    results: Dict[str, dict] = {}

    # 0. Pre-Disclosure Reference Baseline (N)
    results["0_nondisclosure_baseline"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=False,
        dispatch_r1_fn=neutral_spatial_r1,
        bonus_r2_fn=lambda easy, r2_exp, r2_rc, prev_exp: 0.0 if easy else 2.5,
    )

    # 0b. Disclosure Fixed-Assignment Experiment Benchmark (F, x=0, optimal clearing bonus)
    results["0b_disclosure_fixed_dispatch"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=True,
        dispatch_r1_fn=neutral_spatial_r1,
        bonus_r2_fn=disp_endo_sw.choose_round2_bonus,
    )

    # 1A. Lyft Exogenous Benchmark (Static Pre-Disclosure)
    results["1a_lyft_exogenous_static"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=True,
        dispatch_r1_fn=disp_exo_static.dispatch_round1,
        bonus_r2_fn=disp_exo_static.choose_round2_bonus,
    )

    # 1B. Lyft Exogenous Benchmark (Retrained Heterogeneity-Aware)
    results["1b_lyft_exogenous_retrained_het"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=True,
        dispatch_r1_fn=disp_exo_het.dispatch_round1,
        bonus_r2_fn=disp_exo_het.choose_round2_bonus,
    )

    # 1C. Lyft Exogenous Benchmark (Retrained Homogeneous-Acceptance)
    results["1c_lyft_exogenous_retrained_hom"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=True,
        dispatch_r1_fn=disp_exo_hom.dispatch_round1,
        bonus_r2_fn=disp_exo_hom.choose_round2_bonus,
    )

    # 2A. Endogenous Rational-Screening (Platform-Profit Optimizer)
    results["2a_endogenous_rational_profit"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=True,
        dispatch_r1_fn=disp_endo_profit.dispatch_round1,
        bonus_r2_fn=disp_endo_profit.choose_round2_bonus,
    )

    # 2B. Endogenous Rational-Screening (Social-Welfare Optimizer)
    results["2b_endogenous_rational_welfare"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=True,
        dispatch_r1_fn=disp_endo_sw.dispatch_round1,
        bonus_r2_fn=disp_endo_sw.choose_round2_bonus,
    )

    # 2C. Endogenous Rational-Screening (Novice-Protected Guardrail, q_L >= q - x_hat)
    results["2c_endogenous_novice_protected"] = evaluate_policy_on_batches(
        cfg=cfg,
        batches=eval_batches,
        disclosed=True,
        dispatch_r1_fn=disp_endo_protected.dispatch_round1,
        bonus_r2_fn=disp_endo_protected.choose_round2_bonus,
    )

    print("\n5. Summary across 20,000 simulated orders:")
    header = (
        f"{'Policy':<34} | {'Comp%':>6} | {'R1%':>5} | {'R2Rec%':>6} | "
        f"{'TotSW':>6} | {'PlatPi':>6} | {'ExpW':>6} | {'NovW':>6} | {'q_H':>5} | {'q_L':>5} | {'NovJobs':>7}"
    )
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<34} | "
            f"{100*m['completion_rate']:>5.2f}% | "
            f"{100*m['r1_completion_rate']:>4.1f}% | "
            f"{100*m['r2_recovery_rate']:>5.1f}% | "
            f"{m['total_welfare_per_order']:>6.3f} | "
            f"{m['platform_profit_per_order']:>6.3f} | "
            f"{m['expert_surplus']:>6.3f} | "
            f"{m['novice_surplus']:>6.3f} | "
            f"{m['easy_share_experts_qH']:>5.3f} | "
            f"{m['easy_share_novices_qL']:>5.3f} | "
            f"{m['novice_completions_per_driver']:>7.4f}"
        )

    # 6. Sensitivity sweep across Rider Abandonment Hazard rho in [0.0, 0.05, 0.15, 0.30]
    sweep_abandon = []
    for rho in [0.0, 0.08, 0.15, 0.25, 0.35]:
        cfg_rho = MarketplaceConfig(rider_abandon_prob=rho)
        rng_rho = np.random.default_rng(999)
        batches_rho = [generate_batch(cfg_rho, rng_rho) for _ in range(150)]

        d_exo = LyftExogenousDispatcher(cfg_rho, exo_het)
        d_endo_sw = EndogenousRationalDispatcher(cfg_rho, endo_model, objective="social_welfare")
        d_endo_prot = EndogenousRationalDispatcher(
            cfg_rho, endo_model, objective="social_welfare_novice_protected"
        )

        m_exo = evaluate_policy_on_batches(
            cfg_rho, batches_rho, True, d_exo.dispatch_round1, d_exo.choose_round2_bonus
        )
        m_endo = evaluate_policy_on_batches(
            cfg_rho, batches_rho, True, d_endo_sw.dispatch_round1, d_endo_sw.choose_round2_bonus
        )
        m_prot = evaluate_policy_on_batches(
            cfg_rho, batches_rho, True, d_endo_prot.dispatch_round1, d_endo_prot.choose_round2_bonus
        )
        sweep_abandon.append(
            {
                "abandon_prob": rho,
                "exo_het": {
                    "completion_rate": m_exo["completion_rate"],
                    "total_welfare": m_exo["total_welfare_per_order"],
                    "novice_surplus": m_exo["novice_surplus"],
                    "platform_profit": m_exo["platform_profit_per_order"],
                },
                "endo_welfare": {
                    "completion_rate": m_endo["completion_rate"],
                    "total_welfare": m_endo["total_welfare_per_order"],
                    "novice_surplus": m_endo["novice_surplus"],
                    "platform_profit": m_endo["platform_profit_per_order"],
                },
                "endo_protected": {
                    "completion_rate": m_prot["completion_rate"],
                    "total_welfare": m_prot["total_welfare_per_order"],
                    "novice_surplus": m_prot["novice_surplus"],
                    "platform_profit": m_prot["platform_profit_per_order"],
                },
            }
        )

    out_payload = {
        "structural_estimation": {
            "true": {
                "b": cfg.driver_base_net_b,
                "c_l": cfg.exception_cost_c * cfg.low_risk_r_l,
                "c_h": cfg.exception_cost_c * cfg.high_risk_r_h,
                "p": cfg.high_risk_prob_p,
                "alpha_H": cfg.alpha_expert,
                "alpha_L": cfg.alpha_novice,
                "eps": cfg.unavailability_eps,
                "sigma": cfg.taste_shock_scale,
                "x_hat": true_x_hat,
            },
            "estimated": {
                "b": p_hat.b,
                "c_l": p_hat.c_l,
                "c_h": p_hat.c_h,
                "p": p_hat.p,
                "alpha_H": p_hat.alpha_H,
                "alpha_L": p_hat.alpha_L,
                "eps": p_hat.eps,
                "sigma": p_hat.sigma,
                "x_hat": est_x_hat,
            },
        },
        "main_results": results,
        "abandonment_sensitivity": sweep_abandon,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved full experimental results to {out_path}")

    try:
        from plot_results import generate_plots

        print("\n6. Generating summary graphs in ./figures/...")
        generate_plots(results_path=out_path)
    except ImportError:
        print(
            "\nNote: Install matplotlib (`py -m pip install matplotlib`) "
            "and run `py plot_results.py` to generate summary graphs."
        )


if __name__ == "__main__":
    main()
