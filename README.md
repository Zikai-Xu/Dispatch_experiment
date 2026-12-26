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
5. [Benchmark Definitions: What Each of the 8 Policies Means](#5-benchmark-definitions-what-each-of-the-8-policies-means)
   - [At-a-Glance Comparison Matrix](#at-a-glance-comparison-matrix)
   - [Group 0: Baseline & Fixed-Dispatch Counterfactual (`0`, `0b`)](#group-0-baseline--fixed-dispatch-counterfactual-0-0b)
   - [Group 1: Lyft-Style Exogenous-Acceptance Benchmarks (`1A`, `1B`, `1C`)](#group-1-lyft-style-exogenous-acceptance-benchmarks-1a-1b-1c)
   - [Group 2: Endogenous Rational-Screening Policies (`2A`, `2B`, `2C`)](#group-2-endogenous-rational-screening-policies-2a-2b-2c)
6. [Reference Benchmark Results & Figures](#6-reference-benchmark-results--figures)
   - [How to Read the Generated Figures](#how-to-read-the-generated-figures)
7. [Customizing Experiments & Adapting to Real Platform Data](#7-customizing-experiments--adapting-to-real-platform-data)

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
| `run_experiments.py` | End-to-end experiment runner: simulates training logs, fits both benchmarks, evaluates all 8 policies across 500 out-of-sample batches (20,000 orders), runs rider-abandonment sensitivity sweeps, writes `results.json`, and generates plots in `figures/`. |
| `plot_results.py` | Reads `results.json` and exports three publication-style PNG figures into `figures/`. Can be run standalone to regenerate charts without re-running the simulation. |
| `test_models.py` | Automated verification tests checking exact social-welfare accounting identities and batch-level MILP novice-protection constraints. |
| `results.json` | Saved JSON output containing true vs. MLE-estimated structural parameters, 20,000-order evaluation metrics with standard errors, and abandonment sensitivity sweeps. |
| `figures/` | Generated PNG summary charts (`1_main_comparison.png`, `2_easy_order_allocation.png`, `3_abandonment_sensitivity.png`). |
| `requirements.txt` | Python dependencies (`numpy`, `scipy`, `scikit-learn`, `matplotlib`). |

---

## 3. Quick Start (Installation & Reproduction)

Requires **Python 3.10+**. (On Windows, replace `python3` with `py` and `pip` with `py -m pip`.)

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

# 5. Reproduce the full 20,000-order experiment, results.json, and figures/
python3 run_experiments.py

# 6. (Optional) Regenerate only the figures from an existing results.json
python3 plot_results.py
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

## 5. Benchmark Definitions: What Each of the 8 Policies Means

The experiment evaluates **8 dispatch policies** on the exact same 20,000 out-of-sample trip requests (500 spatial batches with Common Random Numbers). They are organized into three groups:

- **Group 0 (`0`, `0b`):** Structural reference points—pre-disclosure operations and a fixed-dispatch disclosure pilot.
- **Group 1 (`1A`, `1B`, `1C`):** Industry-standard **Lyft-style exogenous-acceptance** dispatchers, where acceptance is predicted by a reduced-form logistic model that treats Round-2 acceptance as conditionally independent of Round-1 refusal.
- **Group 2 (`2A`, `2B`, `2C`):** **Endogenous rational-screening** dispatchers powered by structural MLE (`EndogenousScreeningModel`) and Bayesian belief updating across rounds.

### At-a-Glance Comparison Matrix

| Figure Label | JSON Key | Disclosure ($V_E$)? | Acceptance Model | Uses Driver-Tier Heterogeneity? | Bayesian Adverse Selection (R2)? | Dispatch Objective | Novice Fairness Guardrail? |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: |
| **0. Pre-Disclosure (N)** | `0_nondisclosure_baseline` | No | None (nearest-neighbor) | No | No (fixed R2 bonus) | Min pickup routing cost | — ($x = 0$) |
| **0b. Disclosure Fixed (x=0)** | `0b_disclosure_fixed_dispatch` | Yes | Structural (R2 only) | No (R1 frozen) | Yes (R2 bonus) | Min pickup routing cost | — ($x = 0$) |
| **1A. Lyft Exo. (Static Pre)** | `1a_lyft_exogenous_static` | Yes | Logistic (pre-disclosure logs) | Yes (pre-disclosure) | No | Platform profit | No |
| **1B. Lyft Exo. (Retrained Het.)** | `1b_lyft_exogenous_retrained_het` | Yes | Logistic (post-disclosure R1 logs) | Yes ($H$ vs. $L$) | No | Platform profit | No |
| **1C. Lyft Exo. (Retrained Hom.)** | `1c_lyft_exogenous_retrained_hom` | Yes | Logistic (post-disclosure R1 logs) | No (pooled) | No | Platform profit | No |
| **2A. Endogenous (Profit Opt.)** | `2a_endogenous_rational_profit` | Yes | Structural MLE (R1 + R2) | Yes ($\hat{\alpha}_H, \hat{\alpha}_L$) | Yes | Platform profit | No |
| **2B. Endogenous (Welfare Opt.)** | `2b_endogenous_rational_welfare` | Yes | Structural MLE (R1 + R2) | Yes ($\hat{\alpha}_H, \hat{\alpha}_L$) | Yes | Total social welfare | No |
| **2C. Endogenous + Guardrail** | `2c_endogenous_novice_protected` | Yes | Structural MLE (R1 + R2) | Yes ($\hat{\alpha}_H, \hat{\alpha}_L$) | Yes | Total social welfare | **Yes** ($q_L \ge q - \widehat{x}$) |

---

### Group 0: Baseline & Fixed-Dispatch Counterfactual (`0`, `0b`)

#### `0. Pre-Disclosure (N)` (`0_nondisclosure_baseline`)
- **Information regime:** **Nondisclosure ($N$).** The offer card hides the task-complexity instruction $V_E \in \{G, B\}$. Because prior expected exception cost is below the base payout ($m = 5.0 < b = 6.0$), every available driver accepts in Round 1; rejections occur only from exogenous unavailability ($\varepsilon = 4\%$).
- **Dispatch & Round-2 pricing:** Type-neutral spatial nearest-neighbor matching (`linear_sum_assignment` minimizing pickup routing cost), with a fixed Round-2 re-offer bonus (`0.0` for easy orders, `2.5` for review orders).
- **Economic role:** Establishes the **pre-disclosure welfare benchmark** against which disclosure policies are judged. In particular, novice net surplus here (**USD 3.020/driver**) is the red/gray dashed reference line in the figures—any policy below it causes a **novice welfare reversal** ($\Delta W_L < 0$).
- **Headline result:** 98.12% completion, USD 10.282/order total welfare, USD 2.434/order profit, easy-order shares $q_H = 0.390$, $q_L = 0.399$ (symmetric around $q = 0.40$).

#### `0b. Disclosure Fixed (x=0)` (`0b_disclosure_fixed_dispatch`)
- **Information regime:** **Full Disclosure ($F$).** The offer card displays $V_E \in \{G, B\}$, so drivers who recognize high latent risk ($V_R = r_h$) rationally decline review orders ($B$) at base pay.
- **Dispatch & Round-2 pricing:** Round-1 assignment is **frozen** to type-neutral spatial matching ($x = 0$, no easy-order reallocation toward experts). Round-2 re-offer bonuses use the belief-consistent endogenous welfare pricer so that the comparison isolates the pure Round-1 dispatch-reassignment effect.
- **Economic role:** Mimics a **short-run UI A/B test** that turns on upfront disclosure without retraining the dispatch algorithm. Demonstrates the paper's key partial-equilibrium result: when dispatch is held fixed, **both** driver groups strictly gain from disclosure ($g_H > g_L > 0$: experts rise from USD 3.055 to USD 3.840; novices rise from USD 3.020 to USD 3.519).
- **Headline result:** 95.04% completion, USD 9.470/order total welfare, USD 1.348/order profit, $q_H = 0.390$, $q_L = 0.399$.

---

### Group 1: Lyft-Style Exogenous-Acceptance Benchmarks (`1A`, `1B`, `1C`)

These three policies represent standard industry dispatchers ([Azagirre et al., 2024](https://arxiv.org/abs/2310.13810); [Ekbatani et al., 2026](https://arxiv.org/abs/2603.21531)) that plug a reduced-form acceptance classifier $\hat{p}^{\text{exo}}_{r,d}(s)$ into a maximum-weight bipartite matching solver and treat Round-2 acceptance as conditionally independent of Round-1 refusal.

#### `1A. Lyft Exo. (Static Pre)` (`1a_lyft_exogenous_static`)
- **Information regime & training data:** Disclosure is turned on, but the acceptance classifier is trained **only on pre-disclosure logs** (`logs["pre_disclosure"]`) using driver tier, bonus, and routing cost (without $V_E$).
- **Dispatch & Round-2 pricing:** Assumes worker acceptance behavior is invariant to the UI change (still ~96% at zero bonus). Consequently, it does not sort orders in Round 1 and sets **zero Round-2 bonuses**, expecting re-offered trips to be accepted automatically.
- **Economic role:** Illustrates the **Lucas critique / stale-model failure** when a platform launches upfront transparency without updating its dispatch or surge models.
- **Headline result:** Severe collapse—completion drops to **76.56%**, Round-2 recovery is only **9.8%**, total welfare falls to USD 7.439/order, and profit drops to USD 0.269/order.

#### `1B. Lyft Exo. (Retrained Het.)` (`1b_lyft_exogenous_retrained_het`)
- **Information regime & training data:** Disclosure is on, and the logistic acceptance model is **retrained on post-disclosure Round-1 logs** with driver-tier interactions (`is_expert`, `is_easy`, `is_expert * is_easy`, `bonus`, `routing_cost`).
- **Dispatch & Round-2 pricing:**
  - *Round 1:* Sees that experts reject review orders ($B$) at a higher rate than novices ($d_H > d_L$), so the bipartite optimizer systematically routes **easy orders ($G$) to experts** ($q_H = 0.616$) and **review orders ($B$) to novices** ($q_L = 0.173$).
  - *Round 2:* Uses the unconditional Round-1 acceptance curve to price Round-2 bonuses (averaging USD 1.68), **ignoring adverse selection**—that a declined Round-1 offer is overwhelmingly high risk ($V_R = r_h$).
- **Economic role:** The primary industry benchmark ("heterogeneity-aware matching"). It reproduces **both** main failures identified in the paper:
  1. *Efficiency loss:* Under-priced Round-2 bonuses yield only **51.3%** Round-2 recovery and **86.84%** overall completion.
  2. *Novice welfare reversal:* Reallocating easy orders away from novices pushes novice surplus down to **USD 2.252/driver** (**−25.4%** below the USD 3.020 pre-disclosure baseline), even though disclosure helped novices in the fixed-dispatch pilot (`0b`).

#### `1C. Lyft Exo. (Retrained Hom.)` (`1c_lyft_exogenous_retrained_hom`)
- **Information regime & training data:** Disclosure is on, and the logistic acceptance model is retrained on post-disclosure Round-1 logs, but **pools across driver tiers** (drops `is_expert` features, e.g., for algorithmic simplicity or demographic/tenure fairness).
- **Dispatch & Round-2 pricing:** Because predicted acceptance does not vary by driver tier, Round-1 matching stays nearly symmetric ($q_H = 0.396$, $q_L = 0.393$), avoiding the novice welfare reversal (novice surplus USD 3.223 > USD 3.020). However, it still ignores Bayesian adverse selection in Round 2.
- **Economic role:** Shows that **blindness to driver heterogeneity alone does not fix exogenous-acceptance dispatch**: while it protects novices from sorting, it still suffers the same Round-2 completion collapse (**86.21%** completion, **54.8%** Round-2 recovery, USD 8.642/order welfare).

---

### Group 2: Endogenous Rational-Screening Policies (`2A`, `2B`, `2C`)

These three policies estimate the structural screening primitives $(b, c_\ell, c_h, p, \alpha_H, \alpha_L, \varepsilon, \sigma)$ via joint Round-1/Round-2 Maximum Likelihood (`EndogenousScreeningModel.fit_mle`) and apply **Bayes' rule** in Round 2 to account for adverse selection on declined offers.

#### `2A. Endogenous (Profit Opt.)` (`2a_endogenous_rational_profit`)
- **Dispatch & Round-2 pricing:** Uses structural MLE beliefs and Bayesian Round-2 bonus pricing to maximize **expected platform profit** (ignoring driver exception costs and rider wait/abandonment disutility except through platform revenue and failure penalty $K$).
- **Economic role:** Measures how much of the gain comes purely from **correcting the belief model** (exogenous vs. Bayesian structural) while keeping the platform's commercial profit objective unchanged.
- **Headline result:** Achieves the **highest post-disclosure platform profit (USD 1.564/order)** and jumps completion from 86.84% (`1B`) to **94.22%** (88.5% Round-2 recovery). However, because profit maximization still strongly sorts easy orders to experts ($q_H = 0.612$, $q_L = 0.176$), novice surplus remains depressed at **USD 2.392/driver** (still below the USD 3.020 baseline).

#### `2B. Endogenous (Welfare Opt.)` (`2b_endogenous_rational_welfare`)
- **Dispatch & Round-2 pricing:** Uses the same structural MLE and Bayesian Round-2 updating, but maximizes **expected total social welfare** (internalizing driver exception costs, rider wait disutility $w$, and abandonment losses, with a small 0.05 transfer weight on Round-2 bonuses).
- **Economic role:** Serves as the **unconstrained utilitarian efficiency frontier** under disclosure.
- **Headline result:** Achieves the **highest post-disclosure completion rate (95.48%)**, **highest Round-2 recovery (95.1%)**, and **highest post-disclosure total welfare (USD 9.568/order)**. Yet even a utilitarian social planner sorts easy orders toward experts ($q_H = 0.597$, $q_L = 0.192$) because experts screen review orders more accurately, leaving novice surplus at **USD 2.625/driver**—still below the pre-disclosure baseline (USD 3.020).

#### `2C. Endogenous + Guardrail` (`2c_endogenous_novice_protected`)
- **Dispatch & Round-2 pricing:** Identical to `2B` (structural MLE + Bayesian Round-2 pricing + social welfare objective), except Round-1 matching is solved as an exact **Mixed-Integer Linear Program (MILP)** with the paper's theoretical novice-protection guardrail (Eq. 13):
  $$\sum_{r:\,V_{E,r}=G} \;\sum_{d:\,i_d=L} x_{r,d} \;\ge\; \left\lceil N_L \max\{0,\; q_{\text{batch}} - \widehat{x}\} \right\rceil$$
  where $\widehat{x} = 0.0662$ is estimated directly from the pilot logs (true theoretical cutoff $x^* = 1/15 \approx 0.0667$).
- **Economic role:** Operationalizes the paper's policy prescription: cap easy-order reallocation at the estimated critical shift $\widehat{x}$ so disclosure remains a **Pareto-improving gain for both worker groups** without sacrificing Bayesian Round-2 efficiency.
- **Headline result:** Captures **99.4% of unconstrained social welfare** (USD 9.511 vs. USD 9.568/order) and **95.08% completion** (95.0% Round-2 recovery), while lifting novice surplus to **USD 3.355/driver** (**+11.1%** above the USD 3.020 pre-disclosure baseline, with $q_H = 0.430$, $q_L = 0.358$).

---

## 6. Reference Benchmark Results & Figures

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

### How to Read the Generated Figures

Running `run_experiments.py` (or `plot_results.py`) exports three figures to `figures/`:

1. **Main 2×2 Benchmark Comparison (`figures/1_main_comparison.png`)**
   - Compares all 8 policies on **Completion Rate**, **Total Welfare**, **Platform Profit**, and **Driver Surplus (Expert vs. Novice)**.
   - In the bottom-right panel, the **vertical dashed red line** marks the Pre-Disclosure Novice Surplus (**USD 3.02**). Any light-blue novice bar falling to the left of that line (`1B`, `2A`, `2B`) exhibits a **novice welfare reversal**; `2C. Endogenous + Guardrail` stays strictly to the right (**USD 3.36**) while preserving ~95% completion.

   ![Main Benchmark Comparison](figures/1_main_comparison.png)

2. **Who Gets the Easy Orders? (`figures/2_easy_order_allocation.png`)**
   - Shows the fraction of Round-1 offers that are easy ($V_E = G$) routed to experts ($q_H$, dark blue) versus novices ($q_L$, green).
   - The **vertical dashed gray line** marks the population easy-order share ($q = 0.40$). Unconstrained heterogeneity-aware policies (`1B`, `2A`, `2B`) push $q_H \approx 0.60$ and $q_L \approx 0.17\text{--}0.19$, whereas `2C. Endogenous + Guardrail` bounds the gap to $q_H = 0.430$ vs. $q_L = 0.358$.

   ![Easy Order Allocation](figures/2_easy_order_allocation.png)

3. **Rider Abandonment Sensitivity (`figures/3_abandonment_sensitivity.png`)**
   - Sweeps the rider abandonment probability after a Round-1 decline across $\rho \in \{0\%, 8\%, 15\%, 25\%, 35\%\}$ for `1B`, `2B`, and `2C`.
   - Across the entire range, the endogenous policies (`2B`, `2C`) outperform `1B` by **7–10.6 percentage points** in completion rate (e.g., at $\rho = 0\%$, `2B` reaches 98.73% and `2C` 98.70% vs. 88.15% for `1B`), and `2C` keeps novice surplus above the dashed pre-disclosure baseline at every abandonment rate.

   ![Rider Abandonment Sensitivity](figures/3_abandonment_sensitivity.png)

---

## 7. Customizing Experiments & Adapting to Real Platform Data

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
