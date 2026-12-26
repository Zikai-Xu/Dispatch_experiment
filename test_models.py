"""Verification tests for the spatial dispatch and rational-screening benchmarks."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from simulator import MarketplaceConfig, generate_batch, simulate_historical_logs
from exogenous_benchmark import ExogenousAcceptanceModel, LyftExogenousDispatcher
from endogenous_model import EndogenousRationalDispatcher, EndogenousScreeningModel
from run_experiments import evaluate_policy_on_batches


def test_accounting_identity_and_novice_guardrail() -> None:
    cfg = MarketplaceConfig()
    logs = simulate_historical_logs(cfg, n_nondisclosure_batches=40, n_disclosure_pilot_batches=60, seed=7)

    exo = ExogenousAcceptanceModel.fit(logs["disclosure_pilot"], mode="retrained_heterogeneous")
    endo = EndogenousScreeningModel.fit_mle(logs["disclosure_pilot"])

    disp_exo = LyftExogenousDispatcher(cfg, exo)
    disp_prot = EndogenousRationalDispatcher(
        cfg, endo, objective="social_welfare_novice_protected"
    )

    rng = np.random.default_rng(123)
    batches = [generate_batch(cfg, rng) for _ in range(25)]

    for disp in (disp_exo, disp_prot):
        metrics = evaluate_policy_on_batches(
            cfg, batches, True, disp.dispatch_round1, disp.choose_round2_bonus
        )
        # Verify exact accounting identity: Total SW == Rider CS + Platform Profit + Mean Driver Surplus
        lhs = metrics["total_welfare_per_order"]
        rhs = (
            metrics["rider_cs_per_order"]
            + metrics["platform_profit_per_order"]
            + metrics["driver_surplus_mean"]
        )
        assert abs(lhs - rhs) < 1e-9, f"Accounting mismatch: {lhs} != {rhs}"

        # Verify mean driver surplus == 0.5 * (Expert surplus + Novice surplus)
        mean_w = 0.5 * (metrics["expert_surplus"] + metrics["novice_surplus"])
        assert abs(metrics["driver_surplus_mean"] - mean_w) < 1e-9

    # Verify MILP guardrail holds on individual batches
    x_hat = endo.params.critical_novice_shift_x_hat(cfg.easy_share_q)
    for b in batches[:10]:
        col_ind = disp_prot.dispatch_round1(b)
        novice_orders = b.is_easy[~b.is_expert[col_ind]]
        q_batch = float(np.mean(b.is_easy))
        min_expected = min(
            float(np.sum(b.is_easy)),
            max(0.0, np.ceil(len(novice_orders) * max(0.0, q_batch - x_hat) - 1e-6)),
        )
        assert np.sum(novice_orders) >= min_expected - 1e-6

    print("All accounting identities and MILP fairness constraints verified!")


if __name__ == "__main__":
    test_accounting_identity_and_novice_guardrail()
