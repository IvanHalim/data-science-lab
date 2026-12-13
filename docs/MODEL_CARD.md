# Model card · Data Science Lab 0.2.0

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
