# Forecasting six weeks of invoices when most country-days are quiet

**The simplest seasonal forecast had the lowest mean absolute error.** Copying the same weekday six weeks earlier missed by £2,458 per country-day in the final block. The best learned candidate selected before calibration missed by £3,537. That ordering depends on the UK, which accounted for nine tenths of the observed value.

**Training on zeros solved one problem and exposed another.** It brought nominal 90% coverage closer to the target, yet the resulting intervals missed 27 of 42 UK days. A single coverage percentage would hide those misses.

[Offline charts](report.html) · [Study design](../../docs/RETAIL_PROTOCOL.md) · [Data card](../../docs/RETAIL_DATA.md) · [Reproduction](../../README.md#read-replay-or-fit)

## What was issued

At the close of 27 October 2011, forecast 28 October through 8 December for ten customer countries of one UK online retailer. These are 420 forecasts made together. Every row has equal weight in the primary score, mean absolute error (MAE) in pounds. The outcome is the sum of positive invoice quantities times positive unit prices after the [line filters](data_audit.json). It includes positive charges. Returns and cancellations do not offset prior invoices.

Country selection ended on 30 November 2010. No new country replaced one that went quiet. We used the date as written and assumed transactions were available by the end of the invoice day. The source has no arrival history, opening plans, promotions or inventories. Unknown operating status never forces a forecast to zero.

Of 7,370 country-days, 4,860 had no lines and 225 had only excluded lines. Both contribute £0. There were 135 entire dates with no lines across the selected countries. A missing export could look like a quiet day. Counting the same day in overlapping sheets would create the opposite problem, so the later sheet owns the nine overlapping dates. Keeping repeated lines within a sheet assumes the absence of a unique line identifier leaves insufficient evidence to remove them.

## The seasonal benchmark was hard to beat

Each of four nonoverlapping development windows contains 420 forecasts per method. The final block was reserved for assessment. The learned models had access to observations through 15 September for fitting. At each subsequent issue only historical inputs advanced. Both simple rules operate directly on history available on the issue date.

| Forecast | Development MAE | Final MAE | Final bias | Final MAE excluding UK |
| --- | ---: | ---: | ---: | ---: |
| Seasonal naive | **£1,399.88** | **£2,458.46** | −£1,148 | £825.56 |
| Historical country mean | £1,559.85 | £3,332.36 | −£2,298 | £592.15 |
| Ridge, positive only | £1,960.70 | £3,017.04 | −£1,477 | £757.83 |
| Ridge, including zeros | £1,657.63 | £4,622.41 | −£4,599 | £526.27 |
| Ridge, including zeros, no history features | £1,796.79 | £4,554.90 | −£4,525 | £526.20 |
| Tuned Ridge | £1,562.23 | £4,640.09 | −£4,618 | £526.07 |
| Tuned histogram boosting | £1,452.82 | £3,537.35 | −£3,527 | **£517.15** |

[All pooled errors and denominators](pooled.csv) · [Per-origin results](scores.csv) · [Country, week and outcome slices](slices.csv)

The UK contributed £1.834 million of £2.034 million in the final period. It accounted for 69.8% of seasonal naive absolute error and 86.8% of boosting error. Removing those 42 keys **for diagnosis only** reverses the ranking of those two methods. This comparison holds the original fits fixed. It would take new data to validate a rule that switches methods by country.

Boosting beat seasonal naive on three of the four development origins. The 12 May issue outweighed those gains, with MAE of £2,201 against £1,518. The [paired difference](paired.csv) averaged +£52.94. Across 500 resamples of 14 contiguous days at a time, the 5th and 95th percentiles were −£167 and +£252. They were −£154 and +£215 for seven days, and −£159 and +£310 for 28 days. Each draw keeps all countries and recipes together. This spread describes sensitivity to which dates recur. Shared training periods, seasonal changes, long-range dependence and just four origins preclude a precise confidence claim.

The [last inner search](selections.csv) chose boosting with 31 leaves, learning rate 0.04 and 80 iterations among the learned candidates. Model complexity cost time too. The full run spent 5.97 seconds fitting the 30 boosting trial folds and 0.95 seconds on 30 Ridge trial folds. The five selected booster fits took a further 1.28 seconds. Both historical rules together took under 0.01 seconds across all issues. These are local measurements. For a single transparent benchmark on this panel, seasonal naive is sufficient. Its final WAPE of 50.75% and negative bias still warrant caution. The score measures forecasting error, with no established threshold for an operational decision.

## Quiet-day gains can disappear on busy days

The fixed Ridge comparison holds the penalty at 20, uses log1p squared error, and changes only training eligibility. Both arms use the same calendar, country, lead, origin-relative history, clipping and sampling budget. At the last fit the positive arm had 3,635 keys from 1,258 distinct labels. The full arm had 11,340 keys from 3,920 labels, including 7,705 zero keys. Neither hit the 12,000-key limit. Each key has weight one. Short strides cause labels to repeat across origins, so those keys are dependent. See the [training records](run_manifest.json) and [fit log](fits.csv).

Including zeros lowered development MAE by £303.08 and raised final MAE by £1,605.37. The sign of even the development result was sensitive to block length. The 7-day resampled range ran from −£592 to −£56, while the 28-day range reached +£88. Adding the history summaries and lags to the nonnegative Ridge also helped in development (−£139.17) and hurt in the final block (+£67.51).

| Final group | Rows | Positive-only Ridge MAE | Full Ridge MAE |
| --- | ---: | ---: | ---: |
| Zero observed value | 239 | £1,239.60 | £20.54 |
| Positive observed value | 181 | £5,364.05 | £10,698.92 |

The large reduction on quiet days contributed −£693.70 to pooled MAE. The larger positive-day errors added £2,299.07. Inverting a fitted mean on the log scale can substantially understate large values, particularly in a mixture with zeros. Neither squared error on that scale nor its inverse directly optimizes all-day MAE. Final observed value was 31.1% higher than the preceding calibration block. These facts are consistent with underprediction but cannot identify a cause.

## The missed upper tail

For a checkable example, take five equally likely values, £0, £10, £20, £30 and £40. Their 10th percentile is £0. After discarding zeros it is £10. Clipping that £10 at zero does nothing to recover the lost 20% probability mass.

We fitted separate original-scale 5th, 50th and 95th percentile boosters under each population. None of the triples crossed in either block. We sorted triples, then used the 379th smallest nonnegative miss on the same 420 calibration keys, including 263 zeros. The positive-only correction was £240.48. The full-population raw interval already covered 394 calibration rows, so its correction was £0. The same model IDs and preprocessing produced both issues.

| Training and interval | Coverage | Zero days | Positive days | Mean width | Interval score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positive only, raw | 35.2% | 0.0% | 81.8% | £10,325 | £23,058 |
| Positive only, calibrated | 82.4% | 78.7% | 87.3% | £10,733 | **£21,385** |
| Including zeros, raw | 88.8% | 100.0% | 74.0% | £6,170 | £27,082 |
| Including zeros, calibrated | 88.8% | 100.0% | 74.0% | £6,170 | £27,082 |

[Original predictions](quantiles.csv) · [Calibration ranks](corrections.csv) · [Issued bounds](bounds.csv) · [Scores and pinball losses](interval_metrics.csv)

Every lower endpoint **and every median** from the full-population fit was £0. It covered all zeros and 134 of 181 positive days. Every one of its 47 misses was above the upper bound, including 27 in the UK. It covered 15 UK days despite a mean UK width of £36,940. Weekly pooled coverage ranged from 84.3% to 92.9%. The pooled rate masks these differences across series.

At 90% nominal coverage the interval score adds £20 per pound outside the interval to its width. The narrower full-population bands paid a larger miss penalty. Relative to the calibrated positive-only fit, lower-tail pinball loss fell from £429 to £242, while upper-tail loss rose from £640 to £1,112. Including zeros helped represent the lower tail, but the fitted distribution missed much of the upper tail. Calibration itself improved coverage and interval score for the positive-only arm and left the other unchanged.

These data do not show stable 90% coverage. Country shocks, calendar dependence and drift weaken the exchangeability assumption. Pooled calibration cannot promise coverage by country or across all 42 days simultaneously. The evaluation block is now exposed. A redesigned forecast or calibration policy needs fresh later data. Observed invoices alone cannot establish latent demand, stockouts, profit, causal effects or savings. Rossmann performance remains unmeasured.

## Attribution

Adapted from Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study filters and aggregates the transactions, constructs a country calendar, and adds forecasts and diagnostics.
