# Suggested next experiments

The release is deliberately one complete case study. These are exercises, not claims of implemented features.

1. **Feature ablation.** Use the same development folds to compare calendar-only, calendar-plus-store, and historical feature sets. Preserve the final evaluation period while choosing the design.
2. **Horizon-conditioned direct forecasts.** Build training examples keyed by origin, store and horizon. Use all history available at each origin rather than a uniformly stale 42-day lag. Group examples by origin during validation.
3. **Alternative objectives.** Compare log loss with an explicitly weighted squared loss for relative error. Inspect the influence of tiny-sales observations before choosing a weight cap on development only.
4. **Stronger forecasting candidates.** Add LightGBM or CatBoost as optional dependencies and preserve identical cutoffs, history availability, reporting and resource caps. Do not treat a faster library as proof of better accuracy.
5. **Grouped uncertainty.** Compare pooled, horizon-specific and store-type residual bands. Reserve calibration origins independently from model selection and investigate coverage under dependence and drift.
6. **Cold-start stores.** Create a separate leave-store-out protocol. The ordinary time split measures future performance primarily on known stores.
7. **Decision simulation.** With product-level quantity and cost data, compare operational policies under forecast errors. Report the assumptions connecting the statistical objective to the decision.
8. **Causal promotion study.** Add randomized assignment or a defensible quasi-experimental design with suitable confounder histories. Keep forecast feature importance separate from promotional lift.
9. **Second case study.** Add imbalanced classification, such as a suitably licensed fraud dataset, with temporal splitting, precision-recall tradeoffs, probability calibration and cost-sensitive thresholds. Reuse project patterns rather than pretending the forecasting model interface fits every task.
