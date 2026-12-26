"""2D spatial ride-hailing / delivery dispatch simulator with rational worker screening.

Implements the structural environment from:
  "Who Gets the Easy Orders? Disclosure, Worker Expertise, and Platform Dispatch"
embedded in a spatial cycle-based dispatch marketplace inspired by Lyft's
matching pipeline (Azagirre et al., 2024; Ekbatani et al., 2026).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class MarketplaceConfig:
    """Structural primitives of the spatial dispatch marketplace."""

    # Market size per dispatch window (mass of orders = N_orders, 50/50 H and L drivers)
    n_orders_per_batch: int = 40
    n_experts_per_batch: int = 20
    n_novices_per_batch: int = 20

    # Order composition & latent exception risk (calibrated to Section 6 & Appendix A)
    easy_share_q: float = 0.40          # Pr(V_E = G)
    high_risk_prob_p: float = 0.50      # Pr(V_R = r_h)
    low_risk_r_l: float = 0.20          # r_l
    high_risk_r_h: float = 0.80         # r_h

    # Payoffs and costs
    rider_gross_value: float = 18.0     # Rider gross valuation of a completed trip
    rider_fare: float = 13.0            # Price paid by rider to platform on completion
    driver_base_net_b: float = 6.0      # Base pay net of ordinary effort & time (b > 0)
    platform_base_pay: float = 9.0      # Gross base payout to driver (includes 3.0 ordinary cost)
    exception_cost_c: float = 10.0      # Extra driver effort cost when V_E=B and Y=1

    # Spatial routing cost in [0, 1]^2: c_route(r, d) = spatial_cost_scale * ||x_r - x_d||^2
    # At N=40 in [0,1]^2, E[d^2_nearest] ~ 0.0085 => ~$0.32 baseline pickup cost and interior sorting x*
    spatial_cost_scale: float = 38.0

    # Worker expertise (private signal recognition probabilities, 0 < alpha_L < alpha_H <= 1)
    alpha_expert: float = 0.95
    alpha_novice: float = 0.50

    # Behavioral & operational frictions (Appendix A availability + discrete-choice taste shock)
    unavailability_eps: float = 0.04    # Independent probability first offer expires/times out
    taste_shock_scale: float = 0.25     # Logistic scale sigma for idiosyncratic driver shock

    # Delay, rider abandonment (reneging), and missed-deadline penalty
    rider_wait_cost_w: float = 1.5      # Rider waiting loss from an extra dispatch round
    rider_abandon_prob: float = 0.15    # Probability rider cancels immediately after Round-1 rejection
    platform_failure_penalty_k: float = 8.0  # Platform goodwill/SLA penalty if uncompleted

    @property
    def prior_mean_risk_mu(self) -> float:
        return (1.0 - self.high_risk_prob_p) * self.low_risk_r_l + self.high_risk_prob_p * self.high_risk_r_h

    @property
    def prior_expected_exception_m(self) -> float:
        return self.exception_cost_c * self.prior_mean_risk_mu

    @property
    def high_risk_shortfall_z(self) -> float:
        return self.exception_cost_c * self.high_risk_r_h - self.driver_base_net_b


@dataclass
class BatchInstance:
    """A single spatial dispatch batch of orders and Round-1/Round-2 drivers."""

    order_coords: np.ndarray        # (N, 2) in [0, 1]^2
    is_easy: np.ndarray             # (N,) bool: True if V_E = G, False if V_E = B
    true_risk: np.ndarray           # (N,) float: V_R in {r_l, r_h}
    realized_exception: np.ndarray  # (N,) int: Y ~ Bernoulli(V_R)

    driver_coords: np.ndarray       # (N, 2) in [0, 1]^2
    is_expert: np.ndarray           # (N,) bool: True if H, False if L
    routing_costs: np.ndarray       # (N, N) pairwise spatial routing cost matrix

    # Pre-drawn Round-1 driver signals, availability, and taste shocks for common-random-numbers variance reduction
    r1_recognizes: np.ndarray       # (N_orders, N_drivers) bool
    r1_available: np.ndarray        # (N_orders, N_drivers) bool
    r1_taste_shock: np.ndarray      # (N_orders, N_drivers) float ~ Logistic(0, sigma)

    # Pre-drawn Round-2rider patience & reserve driver pool attributes (1 reserve draw per order)
    rider_stays_for_r2: np.ndarray  # (N,) bool: True if rider does NOT abandon after R1 rejection
    r2_is_expert: np.ndarray        # (N,) bool: uniform draw from workforce (50/50 H and L)
    r2_recognizes: np.ndarray       # (N,) bool
    r2_available: np.ndarray        # (N,) bool
    r2_taste_shock: np.ndarray      # (N,) float ~ Logistic(0, sigma)
    r2_routing_cost: np.ndarray     # (N,) float: pickup routing cost for R2 reserve driver


def generate_batch(cfg: MarketplaceConfig, rng: np.random.Generator) -> BatchInstance:
    """Generate a single spatial batch with Common Random Numbers (CRN) across algorithms."""
    n = cfg.n_orders_per_batch
    assert cfg.n_experts_per_batch + cfg.n_novices_per_batch == n

    order_coords = rng.uniform(0.0, 1.0, size=(n, 2))
    is_easy = rng.uniform(0.0, 1.0, size=n) < cfg.easy_share_q
    is_high_risk = rng.uniform(0.0, 1.0, size=n) < cfg.high_risk_prob_p
    true_risk = np.where(is_high_risk, cfg.high_risk_r_h, cfg.low_risk_r_l)
    realized_exception = (rng.uniform(0.0, 1.0, size=n) < true_risk).astype(int)

    driver_coords = rng.uniform(0.0, 1.0, size=(n, 2))
    is_expert = np.array(
        [True] * cfg.n_experts_per_batch + [False] * cfg.n_novices_per_batch,
        dtype=bool,
    )
    rng.shuffle(is_expert)

    # Pairwise squared Euclidean distance * spatial_cost_scale
    diff = order_coords[:, None, :] - driver_coords[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    routing_costs = cfg.spatial_cost_scale * dist_sq

    alpha_vec = np.where(is_expert, cfg.alpha_expert, cfg.alpha_novice)
    r1_recognizes = rng.uniform(0.0, 1.0, size=(n, n)) < alpha_vec[None, :]
    r1_available = rng.uniform(0.0, 1.0, size=(n, n)) >= cfg.unavailability_eps
    r1_taste_shock = rng.logistic(loc=0.0, scale=cfg.taste_shock_scale, size=(n, n))

    rider_stays_for_r2 = rng.uniform(0.0, 1.0, size=n) >= cfg.rider_abandon_prob
    r2_is_expert = rng.uniform(0.0, 1.0, size=n) < (cfg.n_experts_per_batch / n)
    r2_alpha = np.where(r2_is_expert, cfg.alpha_expert, cfg.alpha_novice)
    r2_recognizes = rng.uniform(0.0, 1.0, size=n) < r2_alpha
    r2_available = rng.uniform(0.0, 1.0, size=n) >= cfg.unavailability_eps
    r2_taste_shock = rng.logistic(loc=0.0, scale=cfg.taste_shock_scale, size=n)

    # Reserve driver distance: drawn from typical nearby idle driver distance in [0,1]^2
    r2_partner_coords = rng.uniform(0.0, 1.0, size=(n, 2))
    # Pick closest of 5 nearby idle workforce drivers to reflect realistic Round-2 dispatch radius
    r2_candidates = rng.uniform(0.0, 1.0, size=(n, 6, 2))
    r2_dists_sq = np.min(np.sum((order_coords[:, None, :] - r2_candidates) ** 2, axis=-1), axis=1)
    r2_routing_cost = cfg.spatial_cost_scale * r2_dists_sq

    return BatchInstance(
        order_coords=order_coords,
        is_easy=is_easy,
        true_risk=true_risk,
        realized_exception=realized_exception,
        driver_coords=driver_coords,
        is_expert=is_expert,
        routing_costs=routing_costs,
        r1_recognizes=r1_recognizes,
        r1_available=r1_available,
        r1_taste_shock=r1_taste_shock,
        rider_stays_for_r2=rider_stays_for_r2,
        r2_is_expert=r2_is_expert,
        r2_recognizes=r2_recognizes,
        r2_available=r2_available,
        r2_taste_shock=r2_taste_shock,
        r2_routing_cost=r2_routing_cost,
    )


def rational_posterior_risk_on_reoffer(
    cfg: MarketplaceConfig,
    first_driver_was_expert: Optional[bool] = None,
) -> float:
    """Bayes-consistent posterior E[V_R | B, unaccepted in Round 1] (Appendix A, p. 22)."""
    eps = cfg.unavailability_eps
    p = cfg.high_risk_prob_p
    if first_driver_was_expert is None:
        alpha_bar = 0.5 * (cfg.alpha_expert + cfg.alpha_novice)
    else:
        alpha_bar = cfg.alpha_expert if first_driver_was_expert else cfg.alpha_novice

    # Under disclosure, low-risk B is almost always accepted when available;
    # high-risk B goes unaccepted via unavailability OR active screening recognition.
    prob_unacc_given_rh = eps + (1.0 - eps) * alpha_bar
    prob_unacc_given_rl = eps
    denom = p * prob_unacc_given_rh + (1.0 - p) * prob_unacc_given_rl
    post_prob_rh = (p * prob_unacc_given_rh) / max(denom, 1e-12)
    return post_prob_rh * cfg.high_risk_r_h + (1.0 - post_prob_rh) * cfg.low_risk_r_l


def evaluate_driver_decision(
    cfg: MarketplaceConfig,
    disclosed: bool,
    is_easy: bool,
    true_risk: float,
    recognizes_signal: bool,
    is_available: bool,
    taste_shock: float,
    bonus: float,
    group_easy_share_q_i: float,
    is_reoffer: bool = False,
) -> bool:
    """Rational worker acceptance rule under Nondisclosure (N) or Disclosure (F)."""
    if not is_available:
        return False

    if recognizes_signal:
        r_post = true_risk
    else:
        if is_reoffer and disclosed and (not is_easy):
            # Under Disclosure (F), an unclaimed review offer reveals active screening + eps (Sec 4.1 & App A)
            r_post = rational_posterior_risk_on_reoffer(cfg, first_driver_was_expert=None)
        else:
            # Under Nondisclosure (N), Round-1 non-acceptance is due to independent interruption eps (App A)
            r_post = cfg.prior_mean_risk_mu

    if not disclosed and not is_reoffer:
        # Nondisclosure (Eq. 5): expected gain = b + s - (1 - q_i) * c * r_post
        expected_net_utility = (
            cfg.driver_base_net_b
            + bonus
            - (1.0 - group_easy_share_q_i) * cfg.exception_cost_c * r_post
            + taste_shock
        )
    else:
        # Disclosure (Eq. 6) or final-round offer: instruction V_E is visible
        expected_exception_loss = 0.0 if is_easy else (cfg.exception_cost_c * r_post)
        expected_net_utility = (
            cfg.driver_base_net_b + bonus - expected_exception_loss + taste_shock
        )

    return bool(expected_net_utility >= 0.0)


def simulate_historical_logs(
    cfg: MarketplaceConfig,
    n_nondisclosure_batches: int = 120,
    n_disclosure_pilot_batches: int = 150,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    """Simulate historical trip & offer logs for model estimation.

    Produces:
      1. `pre_disclosure`: logs under Nondisclosure (N) with type-neutral spatial matching.
      2. `disclosure_pilot`: logs under a fixed-assignment (x=0) Disclosure (F) pilot
         with randomized Round-1/Round-2 bonus variations (as in Section 7.1) so both
         the reduced-form ML acceptance benchmark and the structural rational-screening
         model can be estimated solely from observable offer/acceptance records.
    """
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(seed)
    pre_logs: List[dict] = []
    pilot_logs: List[dict] = []

    # 1. Pre-disclosure (N) historical logs
    for b_idx in range(n_nondisclosure_batches):
        batch = generate_batch(cfg, rng)
        row_ind, col_ind = linear_sum_assignment(batch.routing_costs)
        for r, d in zip(row_ind, col_ind):
            acc = evaluate_driver_decision(
                cfg=cfg,
                disclosed=False,
                is_easy=bool(batch.is_easy[r]),
                true_risk=float(batch.true_risk[r]),
                recognizes_signal=bool(batch.r1_recognizes[r, d]),
                is_available=bool(batch.r1_available[r, d]),
                taste_shock=float(batch.r1_taste_shock[r, d]),
                bonus=0.0,
                group_easy_share_q_i=cfg.easy_share_q,
                is_reoffer=False,
            )
            pre_logs.append(
                {
                    "batch_id": b_idx,
                    "round": 1,
                    "disclosed": 0,
                    "is_easy": int(batch.is_easy[r]),
                    "is_expert": int(batch.is_expert[d]),
                    "routing_cost": float(batch.routing_costs[r, d]),
                    "bonus": 0.0,
                    "accepted": int(acc),
                    "prev_rejected_by_expert": -1,
                }
            )

    # 2. Fixed-assignment (x=0) Disclosure (F) pilot logs with randomized bonus grid
    bonus_grid_r1 = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    bonus_grid_r2 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])

    for b_idx in range(n_disclosure_pilot_batches):
        batch = generate_batch(cfg, rng)
        row_ind, col_ind = linear_sum_assignment(batch.routing_costs)
        for r, d in zip(row_ind, col_ind):
            s1 = float(rng.choice(bonus_grid_r1))
            acc1 = evaluate_driver_decision(
                cfg=cfg,
                disclosed=True,
                is_easy=bool(batch.is_easy[r]),
                true_risk=float(batch.true_risk[r]),
                recognizes_signal=bool(batch.r1_recognizes[r, d]),
                is_available=bool(batch.r1_available[r, d]),
                taste_shock=float(batch.r1_taste_shock[r, d]),
                bonus=s1,
                group_easy_share_q_i=cfg.easy_share_q,
                is_reoffer=False,
            )
            pilot_logs.append(
                {
                    "batch_id": b_idx,
                    "round": 1,
                    "disclosed": 1,
                    "is_easy": int(batch.is_easy[r]),
                    "is_expert": int(batch.is_expert[d]),
                    "routing_cost": float(batch.routing_costs[r, d]),
                    "bonus": s1,
                    "accepted": int(acc1),
                    "prev_rejected_by_expert": -1,
                }
            )

            if (not acc1) and bool(batch.rider_stays_for_r2[r]):
                s2 = float(rng.choice(bonus_grid_r2))
                acc2 = evaluate_driver_decision(
                    cfg=cfg,
                    disclosed=True,
                    is_easy=bool(batch.is_easy[r]),
                    true_risk=float(batch.true_risk[r]),
                    recognizes_signal=bool(batch.r2_recognizes[r]),
                    is_available=bool(batch.r2_available[r]),
                    taste_shock=float(batch.r2_taste_shock[r]),
                    bonus=s2,
                    group_easy_share_q_i=cfg.easy_share_q,
                    is_reoffer=True,
                )
                pilot_logs.append(
                    {
                        "batch_id": b_idx,
                        "round": 2,
                        "disclosed": 1,
                        "is_easy": int(batch.is_easy[r]),
                        "is_expert": int(batch.r2_is_expert[r]),
                        "routing_cost": float(batch.r2_routing_cost[r]),
                        "bonus": s2,
                        "accepted": int(acc2),
                        "prev_rejected_by_expert": int(batch.is_expert[d]),
                        "prev_bonus": s1,
                    }
                )

    return {"pre_disclosure": pre_logs, "disclosure_pilot": pilot_logs}
