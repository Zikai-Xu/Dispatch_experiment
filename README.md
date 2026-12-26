# Dispatch Experiment: Lyft-Style Exogenous Acceptance vs. Endogenous Rational Screening

Reproducible simulation, structural estimation, and dispatch optimization suite comparing **Lyft-style exogenous-acceptance dispatch** ([Azagirre et al., 2024](https://arxiv.org/abs/2310.13810); [Ekbatani et al., 2026](https://arxiv.org/abs/2603.21531)) against **endogenous rational-screening dispatch** grounded in *Who Gets the Easy Orders? Disclosure, Worker Expertise, and Platform Dispatch*.

---

## Table of Contents

1. [Overview & Research Motivation](#1-overview--research-motivation)
2. [Repository Structure](#2-repository-structure)
3. [Quick Start (Installation & Reproduction)](#3-quick-start-installation--reproduction)
4. [Step-by-Step Guide to Implementing the Experiment](#4-step-by-step-guide-to-implementing-the-experiment)
   - [Step 1: Configure Marketplace & Structural Primitives](#step-1-configure-marketplace--structural-primitives)
   - [Step 2: Simulate Spatial Trip Data & Driver Screening Logs](#step-2-simulate-spatial-trip-data--driver-screening-logs)
   - [Step 3: Estimate & Build the Lyft Exogenous-Acceptance Benchmark](#step-3-estimate--build-the-lyft-exogenous-acceptance-benchmark)
   - [Step 4: Estimate & Build the Endogenous Rational-Screening Model](#step-4-estimate--build-the-endogenous-rational-screening-model)
   - [Step 5: Run Out-of-Sample Evaluation & Welfare Accounting](#step-5-run-out-of-sample-evaluation--welfare-accounting)
5. [Reference Benchmark Results](#5-reference-benchmark-results)
6. [Customizing Experiments & Adapting to Real Platform Data](#6-customizing-experiments--adapting-to-real-platform-data)

---

## 1. Overview & Research Motivation

Modern ride-hailing and delivery platforms disclose upfront task details (e.g., trip destination, fare split, or substitution/handoff instructions) on the offer screen before a worker accepts. Industry dispatch algorithms typically treat a worker's acceptance probability $p_{r,d}$ as an **exogenous, conditionally independent Bernoulli parameter** estimated from historical logs.

This repository implements a complete experimental pipeline showing two distinct failures of exogenous-acceptance dispatch when workers **rationally screen offers using heterogeneous local expertise**:

1. **Efficiency & Completion-Rate Loss (Missed Adverse Selection):** When experienced workers ($H$) recognize unpriced local hassle/exception risk more often than novices ($L$, $\alpha_H > \alpha_L$), declined Round-1 offers are heavily adversely selected toward high risk ($V_R = r_h$), and rational Round-2 workers update their beliefs accordingly. An exogenous model that treats Round-2 acceptance as conditionally independent of Round-1 refusal under-prices Round-2 completion bonuses, causing repeated rejections, rider abandonment, and lower completion rates.
2. **Distributional Welfare Reversal for Novices:** Once retrained on post-disclosure data, a heterogeneity-aware dispatcher observes higher refusal rates among experts on complex/review orders ($d_H > d_L$) and shifts easy orders ($G$) to experts while routing complex orders ($B$) to novices. Even though *both* groups gain in a fixed-assignment UI experiment ($g_H > g_L > 0$), endogenous dispatch reassignment can push novice net welfare strictly below the pre-disclosure baseline ($\Delta W_L < 0$).

---

## 2. Repository Structure

| File | Role |
| :--- | :--- |
| `simulator.py` | 2D spatial marketplace configuration (`MarketplaceConfig`), Common Random Numbers batch generator (`generate_batch`), rational Bayesian worker decision rule (`evaluate_driver_decision`), and observable historical/pilot log generator (`simulate_historical_logs`). |
| `exogenous_benchmark.py` | Reduced-form logistic acceptance classifier (`ExogenousAcceptanceModel`) and cycle-based bipartite dispatcher (`LyftExogenousDispatcher`) supporting `static_pre_disclosure`, `retrained_heterogeneous`, and `retrained_homogeneous` modes. |
| `endogenous_model.py` | Structural Maximum Likelihood estimator (`EndogenousScreeningModel.fit_mle`) and belief-consistent dispatcher (`EndogenousRationalDispatcher`) supporting `platform_profit`, `social_welfare`, and MILP-constrained `social_welfare_novice_protected` ($q_L \ge q - \widehat{x}$). |
| `run_experiments.py` | End-to-end experiment runner: simulates training logs, fits both benchmarks, evaluates 8 policies across 500 out-of-sample batches (20,000 orders), runs rider-abandonment sensitivity sweeps, and writes `results.json`. |
| `test_models.py` | Automated verification tests checking exact social-welfare accounting identities and batch-level MILP novice-protection constraints. |
| `results.json` | Saved JSON output containing true vs. MLE-estimated structural parameters, 20,000-order evaluation metrics with standard errors, and abandonment sensitivity sweeps. |
| `requirements.txt` | Python dependencies (`numpy`, `scipy`, `scikit-learn`). |

---

## 3. Quick Start (Installation & Reproduction)

Requires **Python 3.10+**.

```bash
# 1. Clone the repository
git clone https://github.com/Zikai-Xu/Dispatch_experiment.git
cd Dispatch_experiment

# 2. (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run verification tests (checks welfare accounting & MILP constraints)
python3 test_models.py

# 5. Reproduce the full 20,000-order experiment and regenerate results.json
python3 run_experiments.py
```

---

## 4. Step-by-Step Guide to Implementing the Experiment

If you are implementing this experiment from scratch, extending it for a paper revision, or embedding individual modules into your own notebook, follow the five stages below.

### Step 1: Configure Marketplace & Structural Primitives

All structural parameters live in `MarketplaceConfig` (`simulator.py`). By default, they are calibrated to the selective-avoidance regime ($m < b < c r_h$ and $q > z / (c r_h)$) from Section 3.4 & Section 6 of the paper, embedded in a 2D city $[0, 1]^2$:

```python
from simulator import MarketplaceConfig

cfg = MarketplaceConfig(
    # Batch size & workforce composition (50% Experts H, 50% Novices L)
    n_orders_per_batch=40,
    n_experts_per_batch=20,
    n_novices_per_batch=20,

    # Order mix & latent exception risk
    easy_share_q=0.40,           # Pr(V_E = G); 1 - q = 0.60 review orders (V_E = B)
    high_risk_prob_p=0.50,       # Pr(V_R = r_h)
    low_risk_r_l=0.20,           # Low exception probability r_l
    high_risk_r_h=0.80,          # High exception probability r_h

    # Economic payoffs & spatial routing cost
    rider_gross_value=18.0,      # Rider gross valuation of completed service
    rider_fare=13.0,             # Rider price paid to platform upon completion
    driver_base_net_b=6.0,       # Driver base payout net of ordinary effort/time (b)
    platform_base_pay=9.0,       # Gross base payout from platform to driver
    exception_cost_c=10.0,       # Driver cost c when V_E = B and exception Y = 1
    spatial_cost_scale=38.0,     # Pickup routing cost = scale * ||x_r - x_d||^2

    # Heterogeneous worker expertise & operational frictions
    alpha_expert=0.95,           # Pr(Expert recognizes latent risk V_R)
    alpha_novice=0.50,           # Pr(Novice recognizes latent risk V_R)
    unavailability_eps=0.04,     # Independent timeout/interruption rate (Appendix A)
    taste_shock_scale=0.25,      # Logistic taste shock scale sigma

    # Multi-round delay & abandonment dynamics
    rider_wait_cost_w=1.5,       # Rider waiting disutility if delayed to Round 2
    rider_abandon_prob=0.15,     # Probability rider cancels after Round-1 rejection
    platform_failure_penalty_k=8.0,  # SLA/goodwill loss on uncompleted order
)
```

> **Checking the Theoretical Regime:**
> Under these defaults, prior mean risk is $\mu = 0.50$, prior expected exception cost is $m = c\mu = 5.0$, and high-risk shortfall is $z = c r_h - b = 2.0$. Because $m = 5.0 < b = 6.0 < c r_h = 8.0$ and $q = 0.40 > z / (c r_h) = 0.25$, all available drivers accept under **Nondisclosure ($N$)**, whereas under **Disclosure ($F$)** drivers rationally reject review orders ($B$) whenever they recognize high risk ($r_h$).

---

### Step 2: Simulate Spatial Trip Data & Driver Screening Logs

Call `simulate_historical_logs` (`simulator.py`) to generate the **observable** historical offer datasets that a platform actually records:

```python
from simulator import simulate_historical_logs

logs = simulate_historical_logs(
    cfg,
    n_nondisclosure_batches=150,     # Pre-disclosure historical operations (6,000 offers)
    n_disclosure_pilot_batches=200,  # Fixed-dispatch (x=0) disclosure pilot (~9,350 offers)
    seed=101,
)
```

**Important implementation details in `simulator.py`:**
1. **Endogenous Spatial Routing Cost $C(x)$:** Orders and drivers are drawn uniformly on $[0, 1]^2$. Type-neutral nearest-neighbor matching (`scipy.optimize.linear_sum_assignment` on `routing_costs`) minimizes pickup travel distance; shifting easy orders to experts requires progressively longer cross-zone detours, generating a strictly convex routing cost $C(x)$ organically from 2D geometry.
2. **Strict Observability Boundary:** Each logged record contains *only* observable platform fields:
   - `round` (`1` or `2`), `disclosed` (`0` or `1`), `is_easy` ($V_E \in \{0, 1\}$), `is_expert` ($i_d \in \{0, 1\}$), `routing_cost`, `bonus` ($s_t$), `accepted` ($A \in \{0, 1\}$), `prev_rejected_by_expert`, and `prev_bonus`.
   - **Hidden from all estimators:** True latent risk $V_R$, whether the worker recognized the private signal, taste shocks, and realized exception outcomes $Y$.
3. **Pilot Bonus Variation (Section 7.1 Identification):** During the fixed-dispatch disclosure pilot, `simulate_historical_logs` randomizes bonus offers over `[0.0, ..., 3.5]`. As discussed in Section 7.1 of the paper, randomized payment variation provides incentive-compatible choice variation in dollar units to identify workers' latent reservation thresholds.

---

### Step 3: Estimate & Build the Lyft Exogenous-Acceptance Benchmark

`exogenous_benchmark.py` implements the standard industry pipeline where pair-level acceptance $\hat{p}^{\text{exo}}_{r,d}(s)$ is estimated via logistic regression on observable features and treated as conditionally independent across dispatch rounds:

```python
from exogenous_benchmark import ExogenousAcceptanceModel, LyftExogenousDispatcher

# 1A. Static pre-disclosure model (assumes acceptance behavior is invariant to disclosure)
exo_static = ExogenousAcceptanceModel.fit(logs["pre_disclosure"], mode="static_pre_disclosure")

# 1B. Retrained heterogeneity-aware model (uses driver tier, order type, bonus, routing cost)
exo_het = ExogenousAcceptanceModel.fit(logs["disclosure_pilot"], mode="retrained_heterogeneous")

# 1C. Retrained homogeneous-acceptance model (pools across driver tiers "for fairness/simplicity")
exo_hom = ExogenousAcceptanceModel.fit(logs["disclosure_pilot"], mode="retrained_homogeneous")

disp_exo_het = LyftExogenousDispatcher(cfg, exo_het)
```

**How `LyftExogenousDispatcher` makes decisions:**
- **Round 1:** Computes $\hat{p}_1(r, d) = \hat{p}^{\text{exo}}(V_{E,r}, i_d, s_1=0, c_{\text{route}}(r,d))$ for all $N \times N$ pairs and solves a maximum-weight bipartite assignment maximizing expected platform return:
  $$\max_{M} \sum_{(r,d) \in M} \Big[ \hat{p}_1(r,d)\big(P_{\text{fare}} - P_{\text{base}} - c_{\text{route}}(r,d)\big) + \big(1 - \hat{p}_1(r,d)\big) V^{\text{exo}}_{\text{R2}}(V_{E,r}) \Big]$$
- **Round 2:** If a Round-1 offer is declined and the rider does not abandon, it chooses bonus $s_2 \ge 0$ maximizing expected Round-2 profit under its unconditional curve $\hat{p}^{\text{exo}}(V_{E,r}, i_2, s_2, c_{\text{route},2})$—ignoring that Round-1 refusal signals high latent risk $V_R = r_h$.

---

### Step 4: Estimate & Build the Endogenous Rational-Screening Model

`endogenous_model.py` replaces reduced-form acceptance prediction with structural estimation of workers' rational screening rule:

```python
from endogenous_model import EndogenousScreeningModel, EndogenousRationalDispatcher

# 1. Estimate structural parameters (b, c_l, c_h, p, alpha_H, alpha_L, eps, sigma) via MLE
endo_model = EndogenousScreeningModel.fit_mle(logs["disclosure_pilot"])
print("Estimated critical novice shift x_hat:", endo_model.params.critical_novice_shift_x_hat(cfg.easy_share_q))

# 2. Instantiate belief-consistent dispatchers
disp_endo_profit = EndogenousRationalDispatcher(cfg, endo_model, objective="platform_profit")
disp_endo_welfare = EndogenousRationalDispatcher(cfg, endo_model, objective="social_welfare")
disp_endo_protected = EndogenousRationalDispatcher(
    cfg, endo_model, objective="social_welfare_novice_protected"
)
```

**How `EndogenousScreeningModel` and `EndogenousRationalDispatcher` work:**
1. **Joint Round-1 & Round-2 Structural Likelihood (`fit_mle`):**
   - Models Round-1 acceptance on review orders as a mixture over latent risk states $k \in \{\ell, h\}$ and worker recognition probability $\alpha_i$:
     $$P_{1,i}(s_1 \mid c_k) = (1 - \varepsilon)\left[\alpha_i \Lambda\!\left(\frac{b + s_1 - c_k}{\sigma}\right) + (1 - \alpha_i)\Lambda\!\left(\frac{b + s_1 - m}{\sigma}\right)\right]$$
   - Conditions Round-2 likelihood on Round-1 refusal via Bayes' rule:
     $$\pi_{\text{post}}(r_h \mid A_1 = 0, i_1, s_1) = \frac{p\,[1 - P_{1,i_1}(s_1 \mid c_h)]}{p\,[1 - P_{1,i_1}(s_1 \mid c_h)] + (1-p)\,[1 - P_{1,i_1}(s_1 \mid c_\ell)]}$$
   - Maximizes log-likelihood via multi-start `L-BFGS-B` (`scipy.optimize.minimize`), recovering $c_\ell = c r_\ell$, $c_h = c r_h$, $b$, $p$, $\alpha_H$, $\alpha_L$, $\varepsilon$, $\sigma$, and the critical novice-reversal shift $\widehat{x} = \frac{(1-q) d_L z}{m - d_L z}$ (Eq. 13 of the paper).
2. **Bayesian Round-2 Bonus Pricing (`choose_round2_bonus`):**
   - Uses $\pi_{\text{post}}(r_h \mid A_1 = 0, i_1)$ and the rational Round-2 uninformed belief $m_{\text{reoffer}}$ to set market-clearing completion bonuses on rejected review orders.
3. **MILP Novice-Welfare Guardrail (`social_welfare_novice_protected`):**
   - Solves an exact Mixed-Integer Linear Program (`scipy.optimize.milp`) adding a single linear fairness floor to the bipartite matching constraints:
     $$\sum_{r:\,V_{E,r}=G} \;\sum_{d:\,i_d=L} x_{r,d} \;\ge\; \left\lceil N_L \max\{0,\; q_{\text{batch}} - \widehat{x}\} \right\rceil$$
     preventing dispatch reassignment from pushing novice welfare below baseline.

---

### Step 5: Run Out-of-Sample Evaluation & Welfare Accounting

To ensure sharp, low-variance comparisons across policies, `run_experiments.py` pre-generates 500 independent spatial batches (`20,000` trip requests) with **Common Random Numbers (CRN)**—meaning every policy faces the exact same spatial coordinates, latent risk realizations, worker signal draws, and rider patience draws.

```python
import numpy as np
from simulator import generate_batch
from run_experiments import evaluate_policy_on_batches

eval_rng = np.random.default_rng(20261226)
eval_batches = [generate_batch(cfg, eval_rng) for _ in range(500)]

metrics = evaluate_policy_on_batches(
    cfg=cfg,
    batches=eval_batches,
    disclosed=True,
    dispatch_r1_fn=disp_endo_protected.dispatch_round1,
    bonus_r2_fn=disp_endo_protected.choose_round2_bonus,
)
```

**Exact Welfare Accounting Identity (verified in `test_models.py`):**
For every completed or failed order across both rounds, realized payoffs satisfy:
- **Rider Consumer Surplus (`rider_cs_per_order`):** $(V_{\text{rider}} - P_{\text{fare}})$ if completed in Round 1; $(V_{\text{rider}} - P_{\text{fare}} - w)$ if completed in Round 2; $0$ if abandoned/uncompleted.
- **Driver Net Surplus (`driver_surplus_mean`, split into `expert_surplus` and `novice_surplus`):** $b + s_t - c\,\mathbf{1}\{V_E = B\} Y$ on completed jobs; $0$ if declined.
- **Platform Profit (`platform_profit_per_order`):** $(P_{\text{fare}} - P_{\text{base}} - s_t - c_{\text{route}})$ if completed; $-K$ if uncompleted.
- **Total Social Welfare (`total_welfare_per_order`):**
  $$\text{Total Welfare} \equiv \text{Rider CS} + \text{Platform Profit} + \text{Mean Driver Surplus}$$
  (where monetary transfers $P_{\text{fare}}$ and $s_t$ cancel out identically).

---

## 5. Reference Benchmark Results

Running `python3 run_experiments.py` reproduces the following out-of-sample evaluation across 20,000 trip requests ($\rho = 15\%$ rider abandonment after Round-1 rejection):

| Policy | Completion % | R2 Recovery % | Total Welfare (USD/order) | Platform Profit (USD/order) | Expert Surplus (USD/driver) | Novice Surplus (USD/driver) | Easy Share ($q_H$ / $q_L$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_nondisclosure_baseline` | 98.12% | 92.6% | 10.282 | 2.434 | 3.055 | **3.020** | 0.390 / 0.399 |
| `0b_disclosure_fixed_dispatch` | 95.04% | 95.0% | 9.470 | 1.348 | 3.840 | **3.519** | 0.390 / 0.399 |
| `1a_lyft_exogenous_static` | 76.56% | 9.8% | 7.439 | 0.269 | 3.538 | 3.212 | 0.390 / 0.398 |
| `1b_lyft_exogenous_retrained_het` | 86.84% | 51.3% | 8.687 | 1.133 | 4.481 | **2.252** | 0.616 / 0.173 |
| `1c_lyft_exogenous_retrained_hom` | 86.21% | 54.8% | 8.642 | 1.109 | 3.579 | 3.223 | 0.396 / 0.393 |
| `2a_endogenous_rational_profit` | 94.22% | 88.5% | 9.469 | **1.564** | 4.530 | 2.392 | 0.612 / 0.176 |
| `2b_endogenous_rational_welfare` | **95.48%** | **95.1%** | **9.568** | 1.459 | 4.619 | 2.625 | 0.597 / 0.192 |
| `2c_endogenous_novice_protected` | **95.08%** | **95.0%** | **9.511** | 1.393 | 3.983 | **3.355** | 0.430 / 0.358 |

**Structural MLE Recovery (`results.json`):**
- $b$: `5.962` (true `6.000`), $c_h$: `7.929` (true `8.000`), $c_\ell$: `1.713` (true `2.000`), $p$: `0.554` (true `0.500`), $\alpha_H$: `0.903` (true `0.950`), $\alpha_L$: `0.470` (true `0.500`), $\varepsilon$: `0.039` (true `0.040`), $\sigma$: `0.244` (true `0.250`), critical novice shift $\widehat{x}$: **`0.0662`** (true **`0.0667`**).

---

## 6. Customizing Experiments & Adapting to Real Platform Data

### Running Custom Parameter Sweeps
To sweep over spatial routing friction (`spatial_cost_scale`, analogous to $\kappa$ in Figure 1A of the paper) or novice local knowledge (`alpha_novice`, analogous to $\alpha_L$ in Figure 1B):

```python
for alpha_L in [0.10, 0.30, 0.50, 0.70, 0.90]:
    cfg_custom = MarketplaceConfig(alpha_novice=alpha_L)
    # Re-simulate logs or evaluate counterfactual policies with generate_batch(cfg_custom, rng)
```

### Plugging in Real Platform Offer Logs
Both `ExogenousAcceptanceModel.fit` and `EndogenousScreeningModel.fit_mle` accept a standard Python list of dictionaries (`List[dict]`), so real empirical offer logs can be passed directly after mapping columns to the following schema:

```python
offer_record = {
    "round": 1,                      # 1 for initial exclusive offer, 2 for re-offer after decline
    "disclosed": 1,                  # 1 if task contingency V_E was displayed on offer card, else 0
    "is_easy": 0,                    # 1 if easy instruction (G), 0 if review/complex instruction (B)
    "is_expert": 1,                  # 1 if experienced worker tier (H), 0 if novice tier (L)
    "routing_cost": 0.42,            # Estimated pickup travel/detour cost in dollars
    "bonus": 1.50,                   # Incremental promo/surge top-up offered in dollars (>= 0.0)
    "accepted": 0,                   # 1 if worker accepted the offer, 0 if declined/timed out
    "prev_rejected_by_expert": -1,   # On round==2: 1 if R1 worker was H, 0 if L; -1 on round==1
    "prev_bonus": 0.0,               # On round==2: bonus offered in Round 1; 0.0 on round==1
}
```

For clean empirical identification in a live field pilot (see Section 7.2 of the paper):
1. Stratify markets or time-split blocks into **(i) Baseline Nondisclosure**, **(ii) Disclosure with Frozen Dispatch** (logging pre-routing orders, first offers, refusals, and randomized promo bonuses), and **(iii) Disclosure with Adaptive Dispatch**.
2. Classify worker experience (`is_expert`) using pre-treatment store/zone tenure so group labels are exogenous to the treatment.
3. Fit `EndogenousScreeningModel.fit_mle` on Arm (ii) to estimate $\widehat{x} = \hat{g}_L / \hat{\ell}_L$ and forecast whether unconstrained dispatch retraining in Arm (iii) will reverse novice gains.
