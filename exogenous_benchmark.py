"""Lyft-style Exogenous-Acceptance Dispatch Benchmark.

Models driver acceptance as an exogenous, conditionally independent Bernoulli
probability p_{r,d}(s) estimated via reduced-form logistic regression on
observable offer covariates (trip type, driver tier, offered bonus, routing cost),
following the cycle-based matching framework in Ekbatani et al. (2026).

Includes three exogenous variants from the Lyft dispatch literature:
  1. `static_pre_disclosure`: Trained on pre-disclosure (N) logs, assuming
     driver acceptance probabilities remain invariant after disclosure rollout.
  2. `retrained_heterogeneous`: Retrained on post-disclosure Round-1 logs with
     driver-tier heterogeneity p_{r,d} ("heterogeneity-aware matching").
  3. `retrained_homogeneous`: Retrained on post-disclosure Round-1 logs pooling
     driver tiers into a common p_r ("homogeneous-acceptance matching", noted in
     Ekbatani et al. 2026 "for fairness or simplicity").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

from simulator import BatchInstance, MarketplaceConfig


ExogenousMode = Literal[
    "static_pre_disclosure",
    "retrained_heterogeneous",
    "retrained_homogeneous",
]


def _build_features(
    is_easy: np.ndarray,
    is_expert: np.ndarray,
    bonus: np.ndarray,
    routing_cost: np.ndarray,
    mode: ExogenousMode,
) -> np.ndarray:
    """Construct observable reduced-form feature matrix for exogenous acceptance."""
    easy = is_easy.astype(float)
    expert = is_expert.astype(float) if mode != "retrained_homogeneous" else np.zeros_like(easy)
    s = bonus.astype(float)
    rc = routing_cost.astype(float)

    if mode == "static_pre_disclosure":
        # Under Nondisclosure (N), instruction V_E was not shown on the offer screen
        return np.column_stack([expert, s, rc])

    if mode == "retrained_homogeneous":
        # Pools across driver types (ignores expert vs novice heterogeneity)
        return np.column_stack([easy, s, (1.0 - easy) * s, rc])

    # Heterogeneity-aware reduced-form acceptance model p_{r,d}(s)
    return np.column_stack(
        [
            easy,
            expert,
            easy * expert,
            (1.0 - easy) * expert,
            s,
            (1.0 - easy) * s,
            rc,
        ]
    )


@dataclass
class ExogenousAcceptanceModel:
    """Reduced-form exogenous acceptance classifier p_hat(accept | x_r, x_d, s)."""

    mode: ExogenousMode
    clf: LogisticRegression

    @classmethod
    def fit(cls, logs: List[dict], mode: ExogenousMode) -> "ExogenousAcceptanceModel":
        if mode == "static_pre_disclosure":
            subset = [row for row in logs if row["round"] == 1]
        else:
            # Standard exogenous pair-acceptance model treats each offer acceptance
            # as an independent function of observable trip-driver features on fresh offers
            subset = [row for row in logs if row["round"] == 1]

        is_easy = np.array([r["is_easy"] for r in subset], dtype=float)
        is_expert = np.array([r["is_expert"] for r in subset], dtype=float)
        bonus = np.array([r["bonus"] for r in subset], dtype=float)
        routing_cost = np.array([r["routing_cost"] for r in subset], dtype=float)
        y = np.array([r["accepted"] for r in subset], dtype=int)

        X = _build_features(is_easy, is_expert, bonus, routing_cost, mode)
        clf = LogisticRegression(C=10.0, max_iter=500)
        clf.fit(X, y)
        return cls(mode=mode, clf=clf)

    def predict_prob(
        self,
        is_easy: np.ndarray,
        is_expert: np.ndarray,
        bonus: np.ndarray,
        routing_cost: np.ndarray,
    ) -> np.ndarray:
        X = _build_features(is_easy, is_expert, bonus, routing_cost, self.mode)
        return self.clf.predict_proba(X)[:, 1]


class LyftExogenousDispatcher:
    """Cycle-based bipartite dispatcher using exogenous acceptance probabilities.

    Because the exogenous model assumes independent Bernoulli acceptances across
    drivers without latent common-value risk V_R or Bayesian belief updating:
      - In Round 2, it chooses bonus s_2 >= 0 maximizing expected platform net
        return using its unconditional acceptance curve p_hat(V_E, i_2, s_2).
      - In Round 1, it solves a maximum-weight bipartite matching (via linear_sum_assignment)
        maximizing expected single-order platform payoff across all (r, d) pairs.
    """

    def __init__(
        self,
        cfg: MarketplaceConfig,
        model: ExogenousAcceptanceModel,
        bonus_candidates: np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.bonus_candidates = (
            bonus_candidates
            if bonus_candidates is not None
            else np.linspace(0.0, 4.0, 41)
        )

    def choose_round2_bonus(
        self,
        is_easy: bool,
        r2_is_expert: bool,
        r2_routing_cost: float,
        prev_rejected_by_expert: bool,
    ) -> float:
        """Select Round-2 bonus s_2 under the exogenous (history-independent) belief."""
        del prev_rejected_by_expert  # Exogenous model ignores Round-1 adverse selection!
        s_grid = self.bonus_candidates
        n_g = len(s_grid)

        p_acc = self.model.predict_prob(
            is_easy=np.full(n_g, float(is_easy)),
            is_expert=np.full(n_g, float(r2_is_expert)),
            bonus=s_grid,
            routing_cost=np.full(n_g, r2_routing_cost),
        )

        # Platform payoff in Round 2 if accepted vs failed:
        # Accepted: (rider_fare - platform_base_pay - s_2 - r2_routing_cost)
        # Failed:   -platform_failure_penalty_k
        net_if_accept = (
            self.cfg.rider_fare - self.cfg.platform_base_pay - s_grid - r2_routing_cost
        )
        net_if_fail = -self.cfg.platform_failure_penalty_k
        expected_r2_profit = p_acc * net_if_accept + (1.0 - p_acc) * net_if_fail

        best_idx = int(np.argmax(expected_r2_profit))
        return float(s_grid[best_idx])

    def _expected_r2_continuation_profit(self, is_easy: bool, avg_r2_rc: float) -> float:
        """Expected platform continuation value if a Round-1 offer is rejected."""
        stay_prob = 1.0 - self.cfg.rider_abandon_prob
        abandon_loss = -self.cfg.platform_failure_penalty_k

        exp_r2_vals = []
        for r2_exp in (False, True):
            s2 = self.choose_round2_bonus(
                is_easy=is_easy,
                r2_is_expert=r2_exp,
                r2_routing_cost=avg_r2_rc,
                prev_rejected_by_expert=False,
            )
            p2 = float(
                self.model.predict_prob(
                    is_easy=np.array([float(is_easy)]),
                    is_expert=np.array([float(r2_exp)]),
                    bonus=np.array([s2]),
                    routing_cost=np.array([avg_r2_rc]),
                )[0]
            )
            val = p2 * (
                self.cfg.rider_fare - self.cfg.platform_base_pay - s2 - avg_r2_rc
            ) + (1.0 - p2) * (-self.cfg.platform_failure_penalty_k)
            exp_r2_vals.append(val)

        mean_r2 = 0.5 * (exp_r2_vals[0] + exp_r2_vals[1])
        return (1.0 - stay_prob) * abandon_loss + stay_prob * mean_r2

    def dispatch_round1(self, batch: BatchInstance) -> np.ndarray:
        """Solve Round-1 weighted bipartite matching -> driver index for each order r."""
        n = len(batch.is_easy)
        easy_grid = np.broadcast_to(batch.is_easy[:, None], (n, n)).ravel()
        expert_grid = np.broadcast_to(batch.is_expert[None, :], (n, n)).ravel()
        bonus_grid = np.zeros(n * n, dtype=float)
        rc_grid = batch.routing_costs.ravel()

        p1_matrix = self.model.predict_prob(
            is_easy=easy_grid,
            is_expert=expert_grid,
            bonus=bonus_grid,
            routing_cost=rc_grid,
        ).reshape(n, n)

        avg_r2_rc = float(np.mean(batch.r2_routing_cost))
        cont_easy = self._expected_r2_continuation_profit(is_easy=True, avg_r2_rc=avg_r2_rc)
        cont_review = self._expected_r2_continuation_profit(is_easy=False, avg_r2_rc=avg_r2_rc)
        cont_vec = np.where(batch.is_easy, cont_easy, cont_review)[:, None]

        # Platform Round-1 payoff if accepted at s_1 = 0:
        #   rider_fare - platform_base_pay - routing_costs[r, d]
        r1_accept_payoff = (
            self.cfg.rider_fare - self.cfg.platform_base_pay - batch.routing_costs
        )
        expected_edge_score = p1_matrix * r1_accept_payoff + (1.0 - p1_matrix) * cont_vec

        # Maximize expected_edge_score <=> minimize -expected_edge_score
        _, col_ind = linear_sum_assignment(-expected_edge_score)
        return col_ind
