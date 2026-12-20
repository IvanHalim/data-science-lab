# Quantiles, calibration and drift

## v0.4 · a mass at zero and local calibration

Let p be the probability of activity. Let G be the CDF of a positive lognormal with log location μ and scale σ, or a point mass at exp(μ) for σ = 0. Below zero F is zero. For nonnegative y, F(y) = 1 − p + p G(y). The mean is p exp(μ + σ²/2). The unconditional inverse at q is zero through the mass 1 − p. Above it, use the positive inverse at (q − (1 − p)) / p. At p = 0 every quantile is zero. At p = 1 positive quantile levels use G directly. The lognormal upper endpoint is unbounded for positive scale.

For example, with p = 0.25 and a positive value fixed at £100, the mean is £25, the median is £0 and the 95th percentile is £100. See [the worked lesson](../notebooks/14_activity_and_value.ipynb). The combined median is scored on every day. Conditional value error is a separate positive-day diagnostic. Reliability bins are left-closed in steps of 0.2 with 1 included in the last bin.

For both direct quantile populations and the mixture, store the original 5th, 50th and 95th percentiles. Sort triples before interval scoring and count crossings. The point control keeps the originally fitted median. For each calibration row compute max(0, lower − observation, observation − upper). Widen by the one-based order statistic at ceil(0.90 × (n + 1)), clipping the new lower endpoint at zero. Pooled support needs a feasible rank. Local support also needs 30 distinct dates. Missing, undersized or rank-infeasible groups use the pool. If the pooled rank is infeasible, scoring stops. Every route depends only on information available at issuance.

The full calibration block yields rank 379 over 420 rows and rank 39 within a series over 42 dates. These rows are dependent. A 90% marginal target gives no exact subgroup, simultaneous trajectory or future guarantee. Evaluate inclusive coverage alongside mean width, tail misses, pinball losses and interval score. Widening cannot reduce overcoverage. [Chapter 15](../notebooks/15_country_calibration.ipynb) reconstructs the UK corrections, including a sparse fallback example.

## Why the training population matters

Take five equally likely outcomes, £0, £10, £20, £30 and £40. The 10th percentile is the smallest value whose cumulative probability reaches 0.10. The mass at £0 is 20%, so this quantile is £0. Remove zeros and the conditional 10th percentile is £10. Clipping the latter at zero still gives £10. A nonnegative output constraint cannot identify the probability of no recorded activity.

The [v0.3 comparison](../reports/retail/findings.md) repeats the same quantile recipe on positive and nonnegative keys. Each arm uses its own fixed fit and correction. All country-days enter calibration and assessment. There is no closure information. Use [chapter 13](../notebooks/13_zero_outcomes.ipynb) to reconstruct coverage and score by country, lead week and outcome, including the all-zero median forecasts. Below 25 observations only counts are reported for these subgroups. No residual alternative or artificial level shift enters the real comparison.

## Store experiments · v0.2

A point estimate cannot tell a planner how much room to leave for an unusually busy day. Use the [worked notebook](../notebooks/10_quantiles_and_drift.ipynb) to compare three intervals on the same issued forecasts. The [legacy experiment](METHODS.md) retains its exploratory development-residual calculation for reproducibility.

## What is fixed when

1. Reserve calibration and final blocks before searching development. Choose the point recipe on development RMSPE. Specify the nominal level, quantile model settings, repair, calibration scores and reporting groups in advance.
2. Fit the selected point pipeline and three independent histogram gradient boosting pipelines for quantiles at levels α/2, 1/2 and 1−α/2. The quantile models use sales units and the same positive-sales training sample. This estimates the distribution conditional on positive sales. Open days can still have zero sales, so these raw quantiles can miss the lower tail of realized demand.
3. Freeze preprocessing and parameters. At the calibration origin issue the whole horizon. After the labels arrive, use them to compute two pooled corrections. At the final origin update the historical features with observations then available, keeping all four fits unchanged. No actuals from inside a forecast block enter predictions in that block.
4. Evaluate each method once on the same final dates. The separate synthetic stress test scales evaluation labels by 1.5 while holding inputs, fitted models, calibration and issued bounds fixed. This counterfactual change to outcomes has no role in selection.

The training and evaluation populations answer different questions. Both **calibration and primary evaluation** include all possibly-open rows, including missing opening status and zero sales. Known closures receive [0, 0]. For a perfect closure schedule, adding closures to a headline rate can mask misses on trading days. If a fraction p of dates are known closures and coverage on other dates is c, coverage on all dates is p + (1−p)c.

## How to read the forecasts

Let y be sales, m the nonnegative point prediction and [L, U] the raw interval after repair. Independent quantiles can cross. Record a crossing before sorting each triple in ascending order, then use the smallest, middle and largest values throughout calibration and scoring. The output keeps the three original model predictions along with the crossing flag and repaired values. Sorting enforces order. It does not imply correct tail probabilities.

| Method | Calibration score for one possibly-open row | Issued interval |
| --- | --- | --- |
| `raw` | No calibration | [L, U] |
| `residual` | Absolute error divided by max(m, 100) | m ± r × max(m, 100) |
| `calibrated` | max(0, L−y, y−U) | [L−a, U+a] |

Clip lower endpoints to zero. The scalar r is dimensionless and a has sales units. The residual comparison adapts the v0.1 scale floor to the common calibration population and finite rank. The additive method uses a widening-only variant of [conformalized quantile regression](https://arxiv.org/abs/1905.03222). Flooring the score at zero avoids contraction of intervals that already cover many observations.

For each score separately, sort the n calibration values. Take the **one-based** order statistic at k = ⌈(n+1)(1−α)⌉. No interpolation is used. For α = 0.10 and n = 9 this is the maximum. At n = 8, rank 9 is unavailable. The study fails with an explicit error instead of reporting a finite interval at an unsupported rank. Reserve additional calibration observations or pre-specify a different level before seeing test labels.

## How to judge tradeoffs

- **Coverage** counts a hit whenever L ≤ y ≤ U, including endpoints. The target 1−α is nominal. Report the observed fraction and the row count together.
- **Width** is U−L. An enormous interval may cover every day while offering little guidance about staffing.
- **Interval score** is width + (2/α) × max(0, L−y, y−U). Lower is better. Both excessive width and the size of misses matter.
- **Pinball loss** at level τ is max(τe, (τ−1)e) for error e = y−q. Score the delivered endpoints at their nominal tail levels. Score the repaired median at 0.5 for the two quantile-based methods. The point model makes no median claim, so its median column is blank. The calibrated endpoints are scored as candidate tail estimates even though the correction targets joint coverage.

The `population` rows include `possibly_open`, `all`, `closed`, `open_zero` (including unknown status with zero sales) and `positive` among possible openings. Empty populations show zero observations and blank scores. Horizon weeks start with days 1–7, then 8–14 and so on, with the final week truncated at the configured horizon. Both week and store-type diagnostics use possibly-open rows. Below `min_group_size` the table retains the count, marks the group sparse and leaves its estimates blank. Consult the pooled possibly-open estimate for context. It cannot establish performance for a sparse subgroup. All intervals use the same pooled corrections regardless of group size.

The rank rule derives from exchangeability of calibration scores and a new score in a split procedure with the predictor fixed. Serial correlation, common store shocks, changing histories and shifts can break this condition. Even with exchangeability a marginal guarantee would not ensure coverage in every subgroup or simultaneous coverage of an entire forecast block. Reusing these adjustments after retraining or after tuning against calibration outcomes would require fresh evidence. The reported results are descriptive.

## Reusing the implementation

Pass chronological calibration and evaluation data frames to `data_science_lab.intervals.evaluate_intervals` with keyword arguments `alpha`, `min_group_size` and `horizon_days`. Use `Store`, `StoreType`, `Open`, `Sales`, `forecast_origin`, `horizon_day`, `target_date`, `prediction`, `q_low`, `q_median` and `q_high`. Inputs must contain finite nonnegative predictions from the same frozen fits at both origins. The function returns evaluation rows with bounds, a long diagnostics table and calibration metadata. The high-level study runner handles model provenance and temporal boundaries.
