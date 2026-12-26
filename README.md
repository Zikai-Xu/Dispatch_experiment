# Dispatch Simulation: Exogenous Lyft Acceptance vs. Endogenous Rational Screening

Reproducible simulation and estimation suite comparing **Lyft-style exogenous-acceptance dispatch** ([Ekbatani et al., 2026](https://arxiv.org/abs/2603.21531)) against **structural endogenous rational-screening dispatch** grounded in *Who Gets the Easy Orders? Disclosure, Worker Expertise, and Platform Dispatch*.

## Structure

- `simulator.py`: 2D spatial marketplace generator (`MarketplaceConfig`, `generate_batch`), Bayes-consistent worker belief updating (`rational_posterior_risk_on_reoffer`), rational acceptance decisions (`evaluate_driver_decision`), and historical/pilot dataset generation (`simulate_historical_logs`).
- `exogenous_benchmark.py`: Reduced-form logistic acceptance model (`ExogenousAcceptanceModel`) and cycle-based bipartite dispatcher (`LyftExogenousDispatcher`) supporting `static_pre_disclosure`, `retrained_heterogeneous`, and `retrained_homogeneous` modes.
- `endogenous_model.py`: Structural Maximum Likelihood estimator (`EndogenousScreeningModel.fit_mle`) and belief-consistent dispatcher (`EndogenousRationalDispatcher`) supporting `platform_profit`, `social_welfare`, and MILP-constrained `social_welfare_novice_protected` ($q_L \ge q - \widehat{x}$).
- `run_experiments.py`: End-to-end estimation, 20,000-order Common Random Numbers (CRN) benchmark evaluation, and rider-abandonment sensitivity sweep; writes `results.json`.
- `test_models.py`: Unit tests verifying exact social-welfare accounting identities and batch-level MILP novice-protection constraints.

## Running

```bash
python3 test_models.py
python3 run_experiments.py
```
