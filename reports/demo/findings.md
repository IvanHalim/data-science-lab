# Retail forecasting findings for a 42-day horizon

**Data provenance: SYNTHETIC DEMO — generated data, not Rossmann observations**

- Selected recipe: **ridge**, using pooled development RMSPE only.
- Development RMSPE improvement over store_mean: 61.7%.
- Final holdout RMSPE: **0.0863**; MAE: **529.21**; bias (prediction − actual): **-44.51**.
- Nominal 90% exploratory residual bands covered **88.0%** of positive-sales holdout rows.
- The deployment model is subsequently refit on all labeled history; its forecast has no observed test labels here.

## Interpretation and limits

The development score compares complete future blocks from fixed forecast origins. The final holdout was reserved before model comparison and evaluated after selecting the recipe. Repeatedly changing the recipe after reading that score would turn it into development data.

Use development_error_slices.csv to inspect store, promotion and horizon patterns. The holdout slices describe final generalization; they are not additional selection criteria in this run. Low-volume days carry greater relative-error weight in RMSPE, while MAE reflects absolute sales error. Undefined slice RMSPE is left blank if every actual is zero.

These are software demonstration results on generated data, not evidence of real Rossmann accuracy. Promotion coefficients and feature importance are predictive associations. Estimating causal promotional lift requires an identification strategy and additional assumptions. These sales forecasts alone cannot determine optimal inventory quantities without product-level units, margins, stockouts and decision costs.

Residual bands pool the selected model's out-of-fold relative errors. Model selection, serial dependence, changing models and distribution shift invalidate a simple IID coverage claim. Check observed coverage and width before using them operationally. Closed stores have exactly zero bounds under the known-closure assumption.

## Next investigation

Inspect the weakest development slices, propose one feature or model change, and evaluate it on the same development protocol. Once the final holdout has informed that change, reserve a later untouched period for a new final claim. Record dataset hashes and dependencies with each run.
