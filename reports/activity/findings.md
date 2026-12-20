# Can separate forecasts of activity and value improve a six-week forecast?

**The mixture median beat seasonal naive on all-day and positive-day MAE in both panels. It underestimated total value more severely.** For the original UK interval failure, country-specific widening helped the existing quantile booster. It did little for the mixture. The external check also failed to establish a general advantage for local calibration.

[Retrospective UCI report](report.html) · [External product report](../external/report.html) · [Locked protocol](../../docs/ACTIVITY_PROTOCOL.md) · [Evidence guide](../README.md) · [Reproduction](../../VALIDATION.md)

## What was already known?

The [v0.3 findings](../retail/findings.md) motivated this work. The 28 October–8 December 2011 block was the final assessment for that release. **Every UCI comparison here is retrospective.** The ten countries are customer markets for one retailer. We reuse the cohort fixed through November 2010 and the same [daily GBP measure](../../docs/RETAIL_DATA.md). Zero means no qualifying records, assuming a complete feed. It says nothing definite about opening, stock availability or underlying demand.

No later complete 42-day UCI block was available. [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) overlaps the 2010–11 history. We reserved a separate [product panel](../../docs/EXTERNAL_DATA.md) before inspecting its evaluation outcomes. The protocol and full configuration remained unchanged. No model, success rule, cohort or calibration policy was revised after either assessment. The quick UCI run was a workflow check only.

## Why were all 420 original medians zero?

The original median had all-day MAE of **£4,843.92** and positive-day MAE of £11,240.03. Its [refit trace](diagnosis.csv) isolates where the zeros appeared.

- Through 15 September 2011 the nonnegative design had 11,340 unit-weight forecast keys, including 7,705 zeros. The keys represented 3,920 distinct country-date labels, each appearing up to three times through different historical origins. A zero pooled starting median was expected.
- The design retained 26 columns, including the series code, calendar, lead and origin-relative history. The fitted encoder retained all ten countries. On those training keys the UK was active 81.4% of the time with a median of £20,863.59. A single pooled median missed meaningful differences.
- The fitted original-scale 0.5 quantile model started at zero. All 80 trees repeated the same split on time (TimeYears). The estimator placed the category first internally, moving this feature to zero-based index 5. One leaf contained 7,687 zeros among 11,310 training keys. The other contained 18 zeros among 30 keys. Both leaf medians were zero, so every fitted update was zero. The model returned 420 exact zeros **before clipping** with no negative predictions and no inverse log transform. This establishes the immediate cause. The trace uses optional scikit-learn tree internals on the recorded version.
- A split rule that fails to isolate active groups amid many tied zeros is a plausible explanation. The trace alone cannot isolate why the optimizer chose those splits. An indicator encoding and a separate inverse-multiplicity intervention each left all 420 forecasts at zero. Separate fits by country did recover positive medians. Synthetic contrasting activity patterns are learnable with the same pipeline. No data loss or transformation defect was identified.

The reference predictions matched across all 14,700 shared point rows and 1,680 quantile triples, including calibration. Changes in model IDs record the revised experiment contract. The old score tables and source audit remain [unchanged](../retail/run_manifest.json).

## Which point forecasts helped on UCI?

Every row below uses GBP per country-day. Development includes 1,680 keys across four issues. Assessment includes the same 420 keys per recipe, 181 positive and 239 zero. Signed bias is prediction minus observation. The last column is diagnostic only. The UK supplied 90.14% of value.

| Recipe | Development MAE | Exposed MAE | Positive MAE | Zero MAE | Bias | MAE excluding UK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal naive | 1,399.88 | 2,458.46 | 5,081.11 | 472.27 | −1,148.39 | 825.56 |
| Historical mean | 1,559.85 | 3,332.36 | 6,601.70 | 856.42 | −2,297.82 | 592.15 |
| Positive-only Ridge | 1,960.70 | 3,017.04 | 5,364.05 | 1,239.60 | −1,477.41 | 757.83 |
| Nonnegative Ridge | 1,657.63 | 4,622.41 | 10,698.92 | 20.54 | −4,599.04 | 526.27 |
| Same Ridge without history | 1,796.79 | 4,554.90 | 10,535.12 | 25.95 | −4,525.37 | 526.20 |
| Tuned Ridge | 1,562.23 | 4,640.09 | 10,741.64 | 19.25 | −4,617.18 | 526.07 |
| Tuned log booster | 1,452.82 | 3,537.35 | 8,197.02 | 8.48 | −3,526.98 | 517.15 |
| Fixed log booster | 1,395.34 | 3,692.10 | 8,557.50 | 7.43 | −3,683.30 | 515.48 |
| Pooled median | 2,429.43 | 4,843.92 | 11,240.03 | 0.00 | −4,843.92 | 530.67 |
| Median with indicators | 2,429.43 | 4,843.92 | 11,240.03 | 0.00 | −4,843.92 | 530.67 |
| Median with equal label totals | 2,461.09 | 4,843.92 | 11,240.03 | 0.00 | −4,843.92 | 530.67 |
| Per-country median | 1,036.80 | 2,876.19 | 6,645.37 | 21.70 | −2,839.99 | 485.28 |
| **Mixture median** | **1,078.26** | **2,055.15** | **4,728.24** | **30.77** | **−1,970.21** | **469.59** |
| Mixture mean, diagnostic | 1,490.49 | 1,430.61 | 3,086.06 | 176.91 | −927.02 | 501.15 |

**Objective and features.** Holding histogram settings fixed, squared loss on log1p values avoided most of the median collapse but still missed large invoices. This changes both loss and scale. The separately tuned booster used 31 leaves and learning rate 0.04 on the last issue. Adding history to fixed Ridge helped in development and slightly hurt here. These results do not establish the effect of history on other families. The [selection log](selections.csv) uses only earlier blocks.

**Pooling.** Fitting per country beat seasonal naive at all four earlier origins, then lost by £417.73 on the exposed block. Its UK MAE was £24,394 versus £17,155 for seasonal naive. It reduced all-day error outside the UK. Giving the same observations different weights or changing the encoding alone did not address the failure.

**Two components.** On all eligible keys the classifier estimated an average 33.6% probability of activity against 43.1% observed. Brier loss was 0.1465. Even the 0.6–0.8 bin averaged 67.8% predicted versus 87.5% observed across 72 cases. The log-value fit used 3,635 positive training keys with residual log scale 0.741. Its conditional median MAE on the 181 observed positives was £4,458.02. That calculation assumes knowledge of which days were active and serves only to diagnose the value component. In the UK, activity predictions were strong (Brier 0.0008) while conditional value MAE was £18,514. The sizes of large invoices remained difficult.

**Combined forecast.** The mixture median issued 290 zeros including 65 on active days. It reduced all-day MAE by £403.31 (16.4%) and positive-day MAE by £352.87 against seasonal naive. RMSE fell from £8,006 to £7,096 and WAPE from 50.8% to 42.4%. Yet positive-day bias deteriorated from −£3,288 to −£4,612. Fewer large overpredictions and less error on quiet days can coexist with worse aggregate underprediction. The mean had lower exposed MAE but higher development MAE than seasonal naive. It remains a volume diagnostic under the locked rule.

**Stability.** Mixture minus seasonal MAE was −£311, −£408, −£461 and −£107 at the four earlier issues. The average was −£322. The 5th–95th percentile ranges for 500 paired draws were −£456 to −£196, −£430 to −£188 and −£416 to −£193 using 7, 14 and 28 adjacent dates. Each sampled date retained every series and recipe. Four origins and one retailer limit inference. See [per-issue scores](scores.csv), [paired sensitivity](paired.csv), [country, week and outcome slices](slices.csv) and [reliability](reliability.csv).

## Did country-specific calibration repair the UK failure?

The September fit was frozen while historical inputs advanced at the October issue. Each local correction used 42 dates, 16 September–27 October, with rank 39. The pool used 420 keys on the same 42 dates and rank 379. Every group qualified. No crossed triples needed repair on this assessment. Lower interval score is better. Improvement required **both** a score reduction and coverage closer to 90%.

| Panel and distribution | Pooled → local coverage | Mean width (£) | Interval score (£) | Decision |
| --- | ---: | ---: | ---: | --- |
| UK, nonnegative | 35.7% → 78.6% | 36,940 → 53,626 | 233,801 → 111,236 | Improved, still undercovered |
| UK, positive-only | 59.5% → 85.7% | 42,562 → 67,436 | 129,111 → 78,005 | Improved |
| UK, mixture | 100% → 100% | 87,936 → 87,936 | 87,936 → 87,936 | Unchanged and wide |
| All, nonnegative | 88.8% → 93.3% | 6,170 → 7,877 | 27,082 → 14,826 | Mixed |
| All, positive-only | 82.4% → 78.3% | 10,733 → 13,179 | 21,385 → 16,316 | Mixed |
| All, mixture | 92.9% → 93.8% | 9,968 → 10,358 | 13,087 → 12,879 | Mixed |

The pooled nonnegative adjustment was zero. A UK adjustment of £16,685.99 reduced upper misses from 27 to 9, with no lower misses. Across the four earlier issues, local calibration lowered this UK score four times and moved coverage closer to nominal three times. For the mixture the pooled and UK adjustments were both zero. Local adjustments elsewhere reduced overall upper misses from 30 to 26, moving coverage further above nominal. Local mixture coverage never moved closer to 90% in the four earlier comparisons. Widening alone cannot correct systematic overcoverage.

[Raw and corrected bounds](bounds.csv) · [Ranks, dates and identities](corrections.csv) · [Scores including pinball losses and miss direction](interval_metrics.csv) · [Rolling diagnostics](rolling_interval_metrics.csv)

## Did the direction transfer to previously untouched product observations?

**External check, 20 November–31 December 2017.** Brueggenolte et al., [A Sales Dataset – Retail](https://zenodo.org/records/19680571), Zenodo, CC0 1.0. Ten anonymized products were selected through November 2016. The model fit ended 8 October 2017 and calibration ran 9 October–19 November. Dates were shifted and quantities may be transformed. The numbers below use **reported PC-scale units per product-day**. They have no GBP interpretation.

| Locked comparison or diagnostic | All-day MAE | Positive MAE | Zero MAE | Bias |
| --- | ---: | ---: | ---: | ---: |
| Seasonal naive | 163,900 | 256,679 | 65,662 | −11,246 |
| Mixture median | 114,115 | 192,645 | 30,966 | −48,090 |
| Per-product median | 122,766 | 200,966 | 39,966 | −47,191 |
| Mixture mean, diagnostic | 147,054 | 215,346 | 74,744 | +19,640 |

The mixture median beat seasonal naive at all four earlier origins and reduced assessment MAE by **30.4%**. Positive-day MAE improved, while absolute bias again grew. Of 420 days, 216 were positive. Mean predicted activity was 57.3% versus 51.4% observed, Brier loss 0.1636. Conditional positive median MAE was 194,988. A pooled direct median (111,608) and the tuned log booster (110,078) both had lower all-day errors than the mixture. The booster had bias of −99,379. These diagnostics limit claims of superiority for the two-part approach.

For the mixture, raw and pooled coverage were 95.2%, with five lower and fifteen upper misses. Product calibration left coverage and miss counts unchanged, increased width from 480,234 to 484,711 and raised interval score from 1,139,556 to 1,141,911. No product needed fallback. **Neither calibration criterion passed.** The protocol remained frozen after this single assessment. [Point evidence](../external/pooled.csv) · [Intervals](../external/interval_metrics.csv) · [Source and limitations](../../docs/EXTERNAL_DATA.md)

## Decision

The point gain against seasonal naive transferred to a separate panel. The evidence supports that narrow comparison. Bias, the pooled median's stronger external performance and broad UK intervals all argue against treating the redesign as a universal improvement. Keep seasonal naive as a benchmark. Future UK accuracy, reliable subgroup coverage and simultaneous 42-day coverage remain unproven. A new development cycle needs a separately reserved block. These data cannot establish latent demand, stockouts, profit, savings or causal effects.

UCI derivatives adapt Daqing Chen's [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository (2012), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The lab filters transactions, aggregates daily values and adds forecasts and diagnostics. [Data card](../../docs/RETAIL_DATA.md)
