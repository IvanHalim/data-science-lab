# Model card · Data Science Lab 0.4.0

## Activity and positive value · v0.4

**Use and scope.** Compare complete six-week forecasts from a single cutoff. The [UCI panel](RETAIL_DATA.md) measures daily gross positive invoiced GBP by customer country. The [external panel](EXTERNAL_DATA.md) measures anonymized, possibly transformed product quantities. Zeros represent absence of qualifying records. Availability of each date's data at close is assumed. Series membership and training populations use only authorized history.

**Distribution.** A histogram classifier minimizes log loss for positive activity on all eligible keys. A second histogram model minimizes squared error on log value for the positive subset, with a separately fitted encoder. The conditional law is lognormal with this log location and the training RMS log residual as a single scale. This assumes common dispersion and symmetric log residuals. The scale can be optimistic in sample, large for stable series or inadequate in the tails. There is no probability recalibration or feedback from assessment outcomes. Exact activity probabilities zero and one are allowed and evaluated by Brier loss.

**Exceptions.** One activity class returns its observed probability. With 1–19 positive keys, the conditional model uses their mean log and population log standard deviation. Zero spread gives a point mass. No positive support means a degenerate forecast at zero, with conditional diagnostics unavailable. The historical positive-only control still requires positive training data. Missing local calibration support triggers the documented [pooled fallback](INTERVALS.md).

**Comparison.** Judge the complete mixture median by all-day MAE against seasonal naive. The mean remains a distinct volume diagnostic. Activity rates, five reliability bins, conditional errors on observed positives and zero-day performance help separate the sources of error. The direct median estimates the same original-scale target as an absolute-error fit. Controlled variants change grouping, weighting or encoding separately. Only the two original tuned baselines use the earlier validation grid.

**Evidence.** The mixture median reduced MAE by 16.4% on the exposed UCI period and 30.4% on the separately reserved external period relative to seasonal naive. Absolute bias increased on both. On products, several other controls had lower MAE. Country-specific corrections improved the original UK quantile models, while local mixture calibration failed the joint coverage and score criterion. See the [findings](../reports/activity/findings.md) and [protocol](ACTIVITY_PROTOCOL.md). No claim of future UK accuracy, subgroup guarantees, causal effects, savings or stockout detection follows.

## UCI Online Retail II · historical v0.3

**Use.** Offline comparison of six-week forecasts of observed gross positive invoice value in GBP by customer country. A zero may reflect absent records. Read the [data card](RETAIL_DATA.md) and [protocol](RETAIL_PROTOCOL.md) before interpreting scores. No stock, margin, operating schedule or fulfillment data support a purchasing rule or an estimate of business value.

**Inputs and fitting.** The cohort was frozen from the first year. Known inputs are the country, deterministic calendar, lead, and history assumed available by the end of the issue date. The log1p Ridge and histogram models use squared loss on the transformed scale. Inverting a log prediction can understate large amounts. Original-scale gradient boosting estimates three quantiles with pinball loss. The training population and fit cutoff are recorded for each model. The last learned fits use labels through 15 September 2011. Calibration and final forecasts share fitted preprocessing and parameters.

**Evidence.** Seasonal naive had the lowest final all-day MAE, £2,458.46 on 420 country-days. The selected booster scored £3,537.35. Removing the largest market changes their ordering. Including zero outcomes hurt final fixed Ridge MAE. Nonnegative quantiles predicted a zero median on every final key. Their nominal 90% bands covered 88.8% overall and 35.7% in the UK. Positive-only calibrated bands covered 82.4% overall with a better interval score. [Results](../reports/retail/findings.md) apply to this particular selection of series, time span and observation process.

**Risks.** No live use is validated. Check data latency, missing batches, duplicate policies, geographic mix and shifts in high-value invoices. Inspect coverage and upper-tail misses on positive days separately. New recipes require new calibration evidence and a later assessment block. The workbook has no versioned operating metadata. Changes to aggregation or the selected cohort alter the target population.

## Historical store models · v0.2

## Intended use

This is a teaching and offline evaluation project for forecasting store turnover. Each issued forecast identifies a store, an origin and a lead of 1 through H calendar days. The default H is 42. Users can compare forecasting assumptions, audit a selection procedure and discuss staffing uncertainty. Deployment, ordering quantities, causal promotional lift, fairness certification and business returns require additional evidence.

## Inputs and fitting

Opening plans, calendar events, promotions and static store metadata are assumed known at issuance. Actual future customer counts, sales and row IDs are excluded. Missing historical observations have distinct calendar counts and freshness flags. A supplied closure forces exactly zero point and interval outputs. Missing opening status is treated as possibly open.

All learned estimators train on positive, possibly-open outcomes. Clipping enforces nonnegative predictions. The legacy path offers store-mean and seasonal baselines plus log Ridge, random forest and histogram boosting. The study uses a pooled direct model with lead time as an input. Ridge uses standardized numeric and one-hot categorical inputs. The histogram booster omits raw store IDs. The reference search compares full direct log recipes. The controlled feature, strategy and loss comparisons are diagnostics. A different controlled result cannot change the selected recipe automatically.

At the end of development the study freezes the selected point fit and three independent sales-scale quantile fits. Calibration and final issue use the same preprocessing and parameters but update observed history. Crossed quantiles are sorted before calibration and scoring. Approximating future uncertainty with pooled past errors assumes some stability in forecast behavior.

## Synthetic evidence

The [reference study](../reports/study/run_manifest.json) evaluated 12 generated stores using two outer blocks and capped fitting at 3,000 keys per model. On 504 final store-days, the 408 positive outcomes yielded RMSPE 0.0882. All-row MAE was 536.8 and signed bias was −71.4. **Real Rossmann performance is unmeasured.**

| Nominal 90% method | Coverage on 408 possibly-open rows | Mean width in sales units | Mean interval score |
| --- | ---: | ---: | ---: |
| Relative residual | 87.5% | 2,626 | 3,475 |
| Repaired raw quantiles | 82.8% | 4,596 | 7,395 |
| Chronologically calibrated quantiles | 83.8% | 4,794 | 7,264 |

In this run the additive correction increased coverage by about one percentage point and widened the interval. The residual method had a lower interval score. These observations describe one final block. Choosing a new method from this table would require another evaluation period. Adding closed days raised calibrated coverage to 86.9%. A 50% synthetic level shift reduced possibly-open coverage to 23.3%. See [the underlying rows](../reports/study/interval_metrics.csv).

## Limitations and monitoring

- Dependence across stores and dates, changing demand, selection and shifts preclude a blanket coverage guarantee. Calibration on possibly-open rows includes zeros even though quantile training omits them. Check subgroup counts and sparse-group flags.
- On two held-out synthetic stores, removing all their earlier sales from the fit and features increased MAE substantially. ID-based selection may not represent new openings. Unknown categories or incomplete metadata can weaken transfer.
- Incorrect opening schedules can inflate absolute errors without affecting positive-sales RMSPE. Monitor plan accuracy separately. Promotions correlate with calendar and store characteristics. Forecast sensitivity cannot identify a causal effect.
- If applied prospectively, review horizon errors, missingness, store mix, zero-sales frequency, bias, interval coverage and width as labels arrive. Changing fits or score definitions calls for fresh calibration evidence and a later evaluation.
- Check hashes, source labels, package versions and effective samples before comparing runs. Load only trusted joblib artifacts. The compatibility check follows deserialization. The legacy predictor rejects past dates and dates beyond its configured horizon.

See [verification](../VALIDATION.md), [data instructions](DATA.md) and [methods](METHODS.md) for scope and reproduction.
