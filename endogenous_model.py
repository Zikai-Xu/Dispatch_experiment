"""Endogenous Rational-Screening Structural Estimator and Dispatcher.

Structurally estimates worker private-signal precision (alpha_H, alpha_L),
latent exception costs (c_l = c * r_l, c_h = c * r_h), high-risk prior (p),
base utility (b), random unavailability (eps), and taste-shock scale (sigma)
via Maximum Likelihood Estimation (MLE) solely from observable offer/acceptance logs.

Uses the structural estimates to:
  1. Perform Bayesian adverse-selection updating Pr(V_R = r_h | rejected in R1)
     and set rational market-clearing Round-2 bonuses s_2^*.
  2. Account for latent expected driver exception costs E[c * Y | accept] when
     optimizing Round-1 spatial bipartite assignments.
  3. Optionally enforce the paper's Proposition 1 / Appendix B novice-welfare
     protection constraint q_L >= q - x_hat via exact MILP bipartite matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp, minimize
from scipy.special import expit

from simulator import BatchInstance, MarketplaceConfig


EndogenousObjective = Literal[
    "platform_profit",
    "social_welfare",
    "social_welfare_novice_protected",
]


@dataclass
class StructuralScreeningParams:
    """Estimated structural primitives of the rational screening model."""

    b: float
    c_l: float          # c * r_l
    c_h: float          # c * r_h
    p: float            # Pr(V_R = r_h)
    alpha_H: float      # Expert recognition probability
    alpha_L: float      # Novice recognition probability
    eps: float          # Unavailability / timeout rate
    sigma: float        # Logistic taste-shock scale

    @property
    def prior_expected_cost_m(self) -> float:
        return (1.0 - self.p) * self.c_l + self.p * self.c_h

    @property
    def high_risk_shortfall_z(self) -> float:
        return max(0.0, self.c_h - self.b)

    def critical_novice_shift_x_hat(self, easy_share_q: float) -> float:
        """Compute critical transfer x_hat = g_L / l_L from Eq. (13) of the paper."""
        d_L = self.p * self.alpha_L
        z = self.high_risk_shortfall_z
        m = self.prior_expected_cost_m
        denom = max(m - d_L * z, 1e-6)
        return ((1.0 - easy_share_q) * d_L * z) / denom


class EndogenousScreeningModel:
    """Structural rational-screening model estimated via Maximum Likelihood."""

    def __init__(self, params: StructuralScreeningParams) -> None:
        self.params = params

    @staticmethod
    def _round1_state_acc_probs(
        is_easy: np.ndarray,
        is_expert: np.ndarray,
        bonus: np.ndarray,
        prm: StructuralScreeningParams,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (P(acc | r_h), P(acc | r_l)) in Round 1 under Disclosure."""
        avail = 1.0 - prm.eps
        alpha = np.where(is_expert > 0.5, prm.alpha_H, prm.alpha_L)
        m = prm.prior_expected_cost_m

        # Easy orders (V_E = G) carry 0 exception cost regardless of V_R
        p_easy = avail * expit((prm.b + bonus) / prm.sigma)

        # Review orders (V_E = B)
        p_rec_rh = expit((prm.b + bonus - prm.c_h) / prm.sigma)
        p_rec_rl = expit((prm.b + bonus - prm.c_l) / prm.sigma)
        p_unrec = expit((prm.b + bonus - m) / prm.sigma)

        p_rev_rh = avail * (alpha * p_rec_rh + (1.0 - alpha) * p_unrec)
        p_rev_rl = avail * (alpha * p_rec_rl + (1.0 - alpha) * p_unrec)

        p_acc_rh = np.where(is_easy > 0.5, p_easy, p_rev_rh)
        p_acc_rl = np.where(is_easy > 0.5, p_easy, p_rev_rl)
        return p_acc_rh, p_acc_rl

    @classmethod
    def reoffer_uninformed_cost(cls, prm: StructuralScreeningParams) -> float:
        """Bayes-updated expected exception cost E[c * V_R | B, unaccepted in R1 at s1=0]."""
        alpha_bar = 0.5 * (prm.alpha_H + prm.alpha_L)
        m = prm.prior_expected_cost_m
        avail = 1.0 - prm.eps

        p1_rh = avail * (
            alpha_bar * float(expit((prm.b - prm.c_h) / prm.sigma))
            + (1.0 - alpha_bar) * float(expit((prm.b - m) / prm.sigma))
        )
        p1_rl = avail * (
            alpha_bar * float(expit((prm.b - prm.c_l) / prm.sigma))
            + (1.0 - alpha_bar) * float(expit((prm.b - m) / prm.sigma))
        )
        unacc_rh = 1.0 - p1_rh
        unacc_rl = 1.0 - p1_rl
        denom = prm.p * unacc_rh + (1.0 - prm.p) * unacc_rl
        post_p_rh = (prm.p * unacc_rh) / max(denom, 1e-12)
        return post_p_rh * prm.c_h + (1.0 - post_p_rh) * prm.c_l

    @classmethod
    def fit_mle(cls, pilot_logs: List[dict]) -> "EndogenousScreeningModel":
        """Estimate structural screening parameters via Maximum Likelihood on pilot logs."""
        rnd = np.array([r["round"] for r in pilot_logs], dtype=int)
        is_easy = np.array([r["is_easy"] for r in pilot_logs], dtype=float)
        is_expert = np.array([r["is_expert"] for r in pilot_logs], dtype=float)
        bonus = np.array([r["bonus"] for r in pilot_logs], dtype=float)
        accepted = np.array([r["accepted"] for r in pilot_logs], dtype=float)
        prev_exp = np.array([r["prev_rejected_by_expert"] for r in pilot_logs], dtype=float)
        prev_bonus = np.array([r.get("prev_bonus", 0.0) for r in pilot_logs], dtype=float)

        r1_mask = rnd == 1
        r2_mask = rnd == 2

        def unpack(x: np.ndarray) -> StructuralScreeningParams:
            b = float(x[0])
            c_l = float(x[1])
            c_h = float(x[2])
            p = float(x[3])
            alpha_H = float(x[4])
            alpha_L = float(x[5])
            eps = float(x[6])
            sigma = float(x[7])
            return StructuralScreeningParams(
                b=b,
                c_l=c_l,
                c_h=c_h,
                p=p,
                alpha_H=alpha_H,
                alpha_L=alpha_L,
                eps=eps,
                sigma=sigma,
            )

        def neg_log_likelihood(x: np.ndarray) -> float:
            prm = unpack(x)
            if prm.c_h <= prm.c_l + 0.2 or prm.alpha_H < prm.alpha_L:
                return 1e9

            # 1. Round-1 likelihood
            p1_rh, p1_rl = cls._round1_state_acc_probs(
                is_easy[r1_mask], is_expert[r1_mask], bonus[r1_mask], prm
            )
            p1_marg = prm.p * p1_rh + (1.0 - prm.p) * p1_rl

            # 2. Round-2 likelihood (conditioned on Round-1 rejection at prev_bonus!)
            if np.any(r2_mask):
                p1_prev_rh, p1_prev_rl = cls._round1_state_acc_probs(
                    is_easy[r2_mask],
                    prev_exp[r2_mask],
                    prev_bonus[r2_mask],
                    prm,
                )
                unacc_rh = 1.0 - p1_prev_rh
                unacc_rl = 1.0 - p1_prev_rl
                post_rh = (prm.p * unacc_rh) / np.maximum(
                    prm.p * unacc_rh + (1.0 - prm.p) * unacc_rl, 1e-12
                )

                avail = 1.0 - prm.eps
                alpha2 = np.where(is_expert[r2_mask] > 0.5, prm.alpha_H, prm.alpha_L)
                m_reoffer = cls.reoffer_uninformed_cost(prm)

                p2_easy = avail * expit((prm.b + bonus[r2_mask]) / prm.sigma)
                p2_rev_rh = avail * (
                    alpha2 * expit((prm.b + bonus[r2_mask] - prm.c_h) / prm.sigma)
                    + (1.0 - alpha2) * expit((prm.b + bonus[r2_mask] - m_reoffer) / prm.sigma)
                )
                p2_rev_rl = avail * (
                    alpha2 * expit((prm.b + bonus[r2_mask] - prm.c_l) / prm.sigma)
                    + (1.0 - alpha2) * expit((prm.b + bonus[r2_mask] - m_reoffer) / prm.sigma)
                )

                p2_rh = np.where(is_easy[r2_mask] > 0.5, p2_easy, p2_rev_rh)
                p2_rl = np.where(is_easy[r2_mask] > 0.5, p2_easy, p2_rev_rl)
                p2_marg = post_rh * p2_rh + (1.0 - post_rh) * p2_rl

                all_probs = np.concatenate([p1_marg, p2_marg])
                all_y = np.concatenate([accepted[r1_mask], accepted[r2_mask]])
            else:
                all_probs = p1_marg
                all_y = accepted[r1_mask]

            all_probs = np.clip(all_probs, 1e-9, 1.0 - 1e-9)
            ll = np.sum(all_y * np.log(all_probs) + (1.0 - all_y) * np.log(1.0 - all_probs))
            return float(-ll)

        # Multi-start L-BFGS-B optimization over plausible structural bounds
        bounds = Bounds(
            lb=[2.0, 0.2, 4.0, 0.10, 0.20, 0.05, 0.005, 0.08],
            ub=[10.0, 5.5, 14.0, 0.90, 0.995, 0.95, 0.20, 1.50],
        )
        starts = [
            np.array([5.5, 2.5, 7.5, 0.45, 0.85, 0.45, 0.05, 0.35]),
            np.array([6.5, 1.8, 8.5, 0.55, 0.92, 0.55, 0.03, 0.22]),
            np.array([5.0, 3.0, 9.0, 0.50, 0.80, 0.35, 0.06, 0.40]),
        ]
        best_res = None
        for x0 in starts:
            res = minimize(neg_log_likelihood, x0=x0, method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        assert best_res is not None
        return cls(params=unpack(best_res.x))

    def posterior_high_risk_after_r1_rejection(
        self, is_easy: bool, r1_was_expert: bool, s1: float = 0.0
    ) -> float:
        """Exact Bayesian posterior Pr(V_R = r_h | A_1 = 0, V_E, i_1)."""
        if is_easy:
            return self.params.p
        p1_rh, p1_rl = self._round1_state_acc_probs(
            np.array([0.0]),
            np.array([float(r1_was_expert)]),
            np.array([s1]),
            self.params,
        )
        unacc_rh = 1.0 - float(p1_rh[0])
        unacc_rl = 1.0 - float(p1_rl[0])
        denom = self.params.p * unacc_rh + (1.0 - self.params.p) * unacc_rl
        return float((self.params.p * unacc_rh) / max(denom, 1e-12))

    def predict_round2_state_probs(
        self, is_easy: bool, r2_is_expert: bool, bonus_grid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (P(A_2=1 | r_h, s_2), P(A_2=1 | r_l, s_2)) for rational R2 worker."""
        prm = self.params
        avail = 1.0 - prm.eps
        if is_easy:
            p_e = avail * expit((prm.b + bonus_grid) / prm.sigma)
            return p_e, p_e

        alpha2 = prm.alpha_H if r2_is_expert else prm.alpha_L
        m_reoffer = self.reoffer_uninformed_cost(prm)
        p_rh = avail * (
            alpha2 * expit((prm.b + bonus_grid - prm.c_h) / prm.sigma)
            + (1.0 - alpha2) * expit((prm.b + bonus_grid - m_reoffer) / prm.sigma)
        )
        p_rl = avail * (
            alpha2 * expit((prm.b + bonus_grid - prm.c_l) / prm.sigma)
            + (1.0 - alpha2) * expit((prm.b + bonus_grid - m_reoffer) / prm.sigma)
        )
        return p_rh, p_rl


class EndogenousRationalDispatcher:
    """Dispatcher grounded in the estimated endogenous rational-screening model."""

    def __init__(
        self,
        cfg: MarketplaceConfig,
        model: EndogenousScreeningModel,
        objective: EndogenousObjective = "social_welfare",
        bonus_candidates: np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.objective = objective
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
        """Choose Round-2 bonus s_2 accounting for Bayesian adverse selection."""
        prm = self.model.params
        post_rh = self.model.posterior_high_risk_after_r1_rejection(
            is_easy=is_easy, r1_was_expert=prev_rejected_by_expert, s1=0.0
        )
        s_grid = self.bonus_candidates
        p2_rh, p2_rl = self.model.predict_round2_state_probs(
            is_easy=is_easy, r2_is_expert=r2_is_expert, bonus_grid=s_grid
        )
        p2_marg = post_rh * p2_rh + (1.0 - post_rh) * p2_rl

        if self.objective == "platform_profit":
            # Platform chooses s_2 maximizing its own Round-2 expected profit
            net_acc = (
                self.cfg.rider_fare - self.cfg.platform_base_pay - s_grid - r2_routing_cost
            )
            net_fail = -self.cfg.platform_failure_penalty_k
            obj = p2_marg * net_acc + (1.0 - p2_marg) * net_fail
        else:
            # Social-welfare-aligned Round-2 clearing bonus (subject to self-financing cap
            # s_2 <= rider_fare - platform_base_pay, with slight 0.05 transfer administration weight
            # so minimal market-clearing bonus is selected)
            rider_cs_r2 = (
                self.cfg.rider_gross_value - self.cfg.rider_fare - self.cfg.rider_wait_cost_w
            )
            plat_margin = self.cfg.rider_fare - self.cfg.platform_base_pay - r2_routing_cost
            exp_exc_cost = 0.0 if is_easy else (post_rh * prm.c_h + (1.0 - post_rh) * prm.c_l)
            sw_if_acc = rider_cs_r2 + (prm.b - exp_exc_cost) + plat_margin - 0.05 * s_grid
            sw_if_fail = -self.cfg.platform_failure_penalty_k
            obj = p2_marg * sw_if_acc + (1.0 - p2_marg) * sw_if_fail

        return float(s_grid[int(np.argmax(obj))])

    def _pair_expected_value_matrix(self, batch: BatchInstance) -> np.ndarray:
        """Compute (N, N) expected objective matrix across all (order r, driver d) pairs."""
        prm = self.model.params
        n = len(batch.is_easy)
        stay_prob = 1.0 - self.cfg.rider_abandon_prob
        avg_r2_rc = float(np.mean(batch.r2_routing_cost))

        # Precompute Round-1 state-conditional acceptance probabilities for (is_easy, is_expert)
        # combinations (only 4 combinations!) and add spatial routing cost directly.
        score_matrix = np.zeros((n, n), dtype=float)

        rider_cs_r1 = self.cfg.rider_gross_value - self.cfg.rider_fare
        rider_cs_r2 = rider_cs_r1 - self.cfg.rider_wait_cost_w
        plat_margin_before_rc = self.cfg.rider_fare - self.cfg.platform_base_pay

        for easy_val in (False, True):
            r_idx = np.where(batch.is_easy == easy_val)[0]
            if len(r_idx) == 0:
                continue

            for exp_val in (False, True):
                d_idx = np.where(batch.is_expert == exp_val)[0]
                if len(d_idx) == 0:
                    continue

                p1_rh_arr, p1_rl_arr = self.model._round1_state_acc_probs(
                    np.array([float(easy_val)]),
                    np.array([float(exp_val)]),
                    np.array([0.0]),
                    prm,
                )
                p1_rh = float(p1_rh_arr[0])
                p1_rl = float(p1_rl_arr[0])

                # Expected Round-2 outcome conditional on R1 rejection in each latent state k in {rh, rl}
                r2_profit_given_state = {True: 0.0, False: 0.0}
                r2_sw_given_state = {True: 0.0, False: 0.0}

                for r2_exp in (False, True):
                    s2 = self.choose_round2_bonus(
                        is_easy=easy_val,
                        r2_is_expert=r2_exp,
                        r2_routing_cost=avg_r2_rc,
                        prev_rejected_by_expert=exp_val,
                    )
                    p2_rh_arr, p2_rl_arr = self.model.predict_round2_state_probs(
                        is_easy=easy_val,
                        r2_is_expert=r2_exp,
                        bonus_grid=np.array([s2]),
                    )
                    for is_rh_state, p2_k in ((True, float(p2_rh_arr[0])), (False, float(p2_rl_arr[0]))):
                        c_k = 0.0 if easy_val else (prm.c_h if is_rh_state else prm.c_l)
                        # Platform R2 profit
                        prof_k = p2_k * (plat_margin_before_rc - s2 - avg_r2_rc) + (1.0 - p2_k) * (
                            -self.cfg.platform_failure_penalty_k
                        )
                        # Social welfare R2 (CS + Driver W + Platform Profit; s2 cancels!)
                        sw_acc_k = rider_cs_r2 + (prm.b - c_k) + (plat_margin_before_rc - avg_r2_rc)
                        sw_k = p2_k * sw_acc_k + (1.0 - p2_k) * (-self.cfg.platform_failure_penalty_k)

                        r2_profit_given_state[is_rh_state] += 0.5 * prof_k
                        r2_sw_given_state[is_rh_state] += 0.5 * sw_k

                # Combine Round 1 + Round 2 across prior p = Pr(r_h) and 1-p = Pr(r_l)
                rc_sub = batch.routing_costs[np.ix_(r_idx, d_idx)]

                if self.objective == "platform_profit":
                    # Platform profit conditional on state
                    val_rh = p1_rh * (plat_margin_before_rc - rc_sub) + (1.0 - p1_rh) * (
                        (1.0 - stay_prob) * (-self.cfg.platform_failure_penalty_k)
                        + stay_prob * r2_profit_given_state[True]
                    )
                    val_rl = p1_rl * (plat_margin_before_rc - rc_sub) + (1.0 - p1_rl) * (
                        (1.0 - stay_prob) * (-self.cfg.platform_failure_penalty_k)
                        + stay_prob * r2_profit_given_state[False]
                    )
                else:
                    # True Expected Social Welfare (internalizing worker exception costs c_k & rider wait/abandonment)
                    c_rh = 0.0 if easy_val else prm.c_h
                    c_rl = 0.0 if easy_val else prm.c_l
                    sw1_rh = rider_cs_r1 + (prm.b - c_rh) + (plat_margin_before_rc - rc_sub)
                    sw1_rl = rider_cs_r1 + (prm.b - c_rl) + (plat_margin_before_rc - rc_sub)

                    val_rh = p1_rh * sw1_rh + (1.0 - p1_rh) * (
                        (1.0 - stay_prob) * (-self.cfg.platform_failure_penalty_k)
                        + stay_prob * r2_sw_given_state[True]
                    )
                    val_rl = p1_rl * sw1_rl + (1.0 - p1_rl) * (
                        (1.0 - stay_prob) * (-self.cfg.platform_failure_penalty_k)
                        + stay_prob * r2_sw_given_state[False]
                    )

                score_matrix[np.ix_(r_idx, d_idx)] = prm.p * val_rh + (1.0 - prm.p) * val_rl

        return score_matrix

    def dispatch_round1(self, batch: BatchInstance) -> np.ndarray:
        """Solve Round-1 optimal bipartite assignment (with optional novice guardrail)."""
        score_matrix = self._pair_expected_value_matrix(batch)
        n = len(batch.is_easy)

        if self.objective != "social_welfare_novice_protected":
            _, col_ind = linear_sum_assignment(-score_matrix)
            return col_ind

        # Enforce Proposition 1 / Appendix B constraint: q_L >= q_batch - x_hat
        # Use ceil so integer assignment strictly satisfies the novice welfare lower bound.
        q_batch = float(np.mean(batch.is_easy))
        x_hat = self.model.params.critical_novice_shift_x_hat(easy_share_q=self.cfg.easy_share_q)
        n_novices = int(np.sum(~batch.is_expert))
        n_easy_total = int(np.sum(batch.is_easy))
        min_easy_for_novices = min(
            float(n_easy_total),
            max(0.0, np.ceil(n_novices * max(0.0, q_batch - x_hat) - 1e-6)),
        )

        # Formulate exact LP/MILP bipartite matching over n*n binary variables x_{r, d}
        c_vec = -score_matrix.ravel()
        n_vars = n * n

        # Row constraints: sum_d x_{r, d} == 1 for each order r
        # Col constraints: sum_r x_{r, d} == 1 for each driver d
        # Guardrail constraint: sum_{r in Easy, d in Novice} x_{r, d} >= min_easy_for_novices
        A_rows = np.zeros((2 * n + 1, n_vars), dtype=float)
        lb_rows = np.zeros(2 * n + 1, dtype=float)
        ub_rows = np.zeros(2 * n + 1, dtype=float)

        for r in range(n):
            A_rows[r, r * n : (r + 1) * n] = 1.0
            lb_rows[r] = 1.0
            ub_rows[r] = 1.0

        for d in range(n):
            A_rows[n + d, d::n] = 1.0
            lb_rows[n + d] = 1.0
            ub_rows[n + d] = 1.0

        easy_novice_mask = np.outer(batch.is_easy, ~batch.is_expert).ravel().astype(float)
        A_rows[2 * n, :] = easy_novice_mask
        lb_rows[2 * n] = min_easy_for_novices
        ub_rows[2 * n] = float(n)

        res = milp(
            c=c_vec,
            integrality=np.ones(n_vars, dtype=int),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(A_rows, lb_rows, ub_rows),
        )
        if not res.success:
            _, col_ind = linear_sum_assignment(-score_matrix)
            return col_ind

        x_sol = res.x.reshape(n, n)
        return np.argmax(x_sol, axis=1)
