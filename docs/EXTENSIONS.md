# Experiments beyond v0.4

Both assessment blocks in the [activity study](../reports/activity/findings.md) are now exposed. Reserve later observations or a new panel before designing another confirmation test. A useful next question is whether residual spread varies by series or lead enough to explain the very wide UK mixture bands. Estimate alternative scales on development data only. Compare tail misses and interval score on matched dates, retaining the current model and seasonal naive. More assessment origins are needed to distinguish drift from stable differences.

## Further store investigations

Start with a written hypothesis and a development-only run. Fix the forecast keys and score population before examining outcomes. The [walkthrough](../notebooks/README.md) covers the implemented studies.

1. **Horizon-specific calibration.** Compare one pooled adjustment with partial pooling across horizon weeks. Predeclare minimum sample sizes and fallbacks, and reserve new calibration and test dates.
2. **Transfer with short histories.** Hold out an entire store during fitting, then reveal exactly seven days of its sales at issue. Compare it with the no-history arm on matching stores. This asks what a week of observation buys after opening.
3. **Paired uncertainty for model differences.** Accumulate more nonoverlapping origins. Preserve every store on a shared date and work with contiguous date blocks. Vary the block length and discuss the stationarity assumptions before interpreting variation as a confidence statement.
4. **Optional search methods.** Compare an adaptive sampler with the seeded grid using the same inner windows, fit caps, trial count and untouched outer blocks. Record failed attempts. An alternative booster would also need common eligibility and explicit categorical handling.
5. **Delayed plans and metadata.** Acquire vintage snapshots. Replace assumptions about static data with as-of joins and tests for same-day changes.
6. **Decision costs.** With unit-level sales, margins, capacity and stockout data, evaluate an asymmetric loss and the associated policy against operational baselines.
7. **Promotion research.** Plan a randomized assignment or justify a quasi-experimental design with a well-defined treatment and counterfactual. Permuting the Promo field in a fitted forecast answers a different question.
