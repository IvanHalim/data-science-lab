# Forecasting protocol and mathematical choices

## Define the information set first

Let c be the last observed date and H=42 the forecast horizon. Predictions for dates c+1 through c+H are issued together using observed labels through c, store metadata and the supplied future calendar/promotion plan. There is no update after each actual day within that block. A rolling daily operational forecast would be a different experiment.

The final H calendar dates of the labeled table are reserved before exploratory modelling. Development uses expanding history and K nonoverlapping H-day validation windows, ending just before that final holdout. Store rows on the same date remain on the same side of a split. A whole missing validation date is rejected; individual store/date gaps are retained as missing observations.

## Calendar-aligned history features

Choose L=7×ceil(H/7), the smallest whole-week lag at least as long as H. For H=42, L=42. For a target date t, the lag values are y(t−L), y(t−L−7), and y(t−L−14). The 28-day rolling mean is computed over observed labels in [t−L−27, t−L]. Its observation count exposes gaps. Standard deviation uses at least two observed values; missing statistics remain NaN.

For every forecast date t≤c+H, t−L≤c, proving that these features cannot reach into the unobserved forecast block. On supervised training rows they have the same historical definition, avoiding train/inference mismatch. The cost is stale information on early horizon days; this is a transparent first design. A richer origin/horizon-conditioned direct model could use all information available at c and is an extension.

For each fold, preprocessing is fitted solely on its training rows. One-hot encoding handles unknown categories. Numeric imputation and scaling for Ridge/forest use only fitted training statistics. Histogram boosting handles numeric NaNs and uses explicit categorical encodings for low-cardinality store metadata; its high-cardinality raw Store identifier is omitted. Row caps are applied to the learned model's supervised fit, after constructing features from that fold's full permitted history.

## Baselines

**Store mean:** mean positive sales for that store through c; unseen stores use the global positive-sales mean. Known closures are zero. This is a level baseline, not an optimal RMSPE predictor.

**Seasonal naive:** use the same weekday L days earlier. If that observation is missing or zero while the target day may be open, fall back to the store mean. This fallback prevents a past exceptional closure from forcing an open-day prediction to zero. Baseline definitions are fixed before comparing learned models.

## Learned models

The response is z=log(1+y) for positive-sales, possibly-open rows. Models predict z; inference uses max(0, exp(z_hat)−1). Known closures override the result. This stabilizes scale, but squared log error is not identical to RMSPE. Exponentiating a mean log prediction is not an unbiased arithmetic-mean estimate; no unvalidated smearing correction is applied.

- Ridge minimizes squared log errors plus alpha times squared coefficient norm. Numeric features are scaled and categorical values one-hot encoded. LSQR supports the sparse design.
- Random forest averages bootstrapped regression trees. Depth and leaf size constrain variance; random feature subsets diversify trees. Predictions on the log scale imply a geometric-style ensemble after inversion.
- Histogram gradient boosting fits successive trees to reduce log-scale squared error using binned features. Learning rate and number of trees control the additive fit. `early_stopping=False` deliberately avoids an automatic random validation subset. Temporal development folds select parameters instead.

The supplied configurations are starting points. Notebook 04 demonstrates a small hyperparameter search wholly inside development. It does not silently replace the parameters in the independent end-to-end notebook. To use a searched setting, explicitly save it in a new config and reserve a final period that has not informed the search.

## Scoring and selection

Primary definition: [Kaggle's Rossmann evaluation](https://www.kaggle.com/c/rossmann-store-sales). RMSPE is the square root of the mean squared relative error over rows with positive actual sales. Zero actuals are excluded from numerator and denominator; an all-zero slice is undefined. The implementation does not add an arbitrary epsilon to the actual target.

All development predictions are concatenated for each model and scored together. This pools squared relative errors with the correct observation counts; averaging fold RMSPE is generally different. Fold means and standard deviations are reported as stability diagnostics, not confidence intervals. Ties are resolved alphabetically for reproducibility.

MAE and RMSE use every observed row, including closures. Bias is prediction minus actual, so positive bias means overprediction. WAPE divides total absolute error by total actual sales and is undefined when that denominator is zero. The selected recipe is fitted on all development labels and assessed once on the holdout. A separate deployment model is then fitted on every labeled date; the final holdout's labels are now legitimate historical data for future test forecasts.

## Empirical bands

For the selected model, development out-of-fold residuals are scaled by max(prediction,100), using positive actuals. The empirical (1−alpha) quantile determines a relative half-width around a forecast, with nonnegative lower bounds. Known-closed rows receive [0,0]. Actual holdout coverage and mean width are reported.

This is an exploratory empirical band, not a split-conformal guarantee. Serial dependence, model selection on the same OOF data, refitting, heteroscedasticity and drift all complicate coverage. Pooled residuals mix regimes and stores; sparse groups need special care. The uncertainty notebook demonstrates an explicit drift stress test and distinguishes a useful diagnostic from a guarantee.

## Interpretation and decision limits

Prediction errors are sliced by store, type, promotion and horizon week. Tiny groups can have unstable metrics, so sample counts accompany scores. Permutation sensitivity asks how much a fitted predictor relies on a feature when it is shuffled. Correlated inputs and implausible shuffled combinations limit interpretation. It is not a causal effect, a p-value, or a business return estimate.

Daily turnover forecasts can support workload planning discussions. They do not identify product quantities, stockout-censored demand, promotional return on investment or optimal inventory without more data and explicit cost assumptions. The promotion analysis is intentionally descriptive. A causal extension belongs in a separately identified experiment or research design.

## Primary implementation references

- [scikit-learn: leakage and preprocessing pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [Ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [Random forest regression](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [Histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)
- [Permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)

The executable contracts and tests are the authority for this version's behavior; documentation on the latest upstream release may expose APIs newer than the tested environment.
