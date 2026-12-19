# Online Retail II · study protocol, v0.3.0

Fixed before examining model comparisons on 20 December 2026 (Jakarta). The primary run uses [retail_full.json](../configs/retail_full.json). The quick profile is a workflow check on overlapping dates. Neither the synthetic study nor another run on these dates is independent confirmation.

## Question and data

From a single end-of-day cutoff, what gross positive invoiced value in GBP will this UK online retailer record **per customer country per calendar day** over the next 42 days? Use [Chen, D. (2012), Online Retail II, UCI](https://doi.org/10.24432/C5CG6D), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep the local workbook date as written. Assume all records dated through issue arrive by issue, including corrections represented on those dates. There are no ingestion timestamps to check this.

Sum finite positive quantity times finite positive sterling unit price on rows with a valid timestamp, country, stock code and numeric invoice. Include positive fees, keep missing customer IDs and retain repeated line items within a sheet. Omit C cancellations, nonnumeric adjustment invoices, returns, zero prices and negative components without offsetting earlier invoices. Use sheet one through 30 November 2010 and sheet two thereafter to avoid overlapping exports. Keep 2 December 2009 through 8 December 2011, excluding both boundary dates. Represent no included lines as £0 of **observed** activity. A gap could be a missing feed. Nothing here measures closures, fulfillment constraints, net receipts, profit or latent demand.

From 2 December 2009 through **30 November 2010** only, require at least 30 distinct days with eligible transactions. Exclude non-country groupings (Unspecified, European Community, West Indies and Channel Islands). Rank by active days descending, break ties by country label ascending and keep up to ten. Freeze membership and retain all subsequent country-days, including silent periods. Audit all exclusions. No vintage metadata, holidays, promotions, opening plans, assortment or competitor inputs are available. Plan stresses, known-closure diagnostics and store cold starts are inapplicable. Country identifies the preselected series. No invoices, customers, prices, quantities or quality flags from the target day enter the model.

## Information boundaries

| Issue at end of day | Forecast period in 2011, inclusive | Role |
| --- | --- | --- |
| Jan 6 | Jan 7 – Feb 17 | A, inner |
| Feb 17 | Feb 18 – Mar 31 | B, inner |
| Mar 31 | Apr 1 – May 12 | C, outer after A+B |
| May 12 | May 13 – Jun 23 | D, outer after B+C |
| Jun 23 | Jun 24 – Aug 4 | E, outer after C+D |
| Aug 4 | Aug 5 – Sep 15 | F, outer after D+E |
| Sep 15 | Sep 16 – Oct 27 | calibration after selection on E+F |
| Oct 27 | Oct 28 – Dec 8 | final assessment only |

Initial training runs from 2 December 2009 through 6 January 2011. Expand at each assessment. No historical example can use labels after its fit cutoff, even with an earlier example origin. The [direct history](ORIGINS.md) for each key ends at its own origin. Use exact lags, age, missingness and 7/14/28-day summaries, country category, lead and deterministic date features. Fit all transformations on training keys alone. Do not refresh within a block. Freeze learned point and quantile pipelines before calibration. At final issuance refresh only the observed history, including baseline lookups. Use the final outcomes once for assessment. After inspection, any redesign needs a new test period.

## Controlled comparisons

* Primary score is pooled all-row MAE in GBP per country-day. Every key has equal weight, so a high-value series can dominate absolute errors. Also show MAE without the largest observed series, signed bias (prediction minus observation), RMSE, WAPE (sum absolute error over sum actual, undefined at zero) and positive-only RMSPE as a secondary diagnostic. Pair every recipe against seasonal naive. Keep every country and every horizon, even on £0 days.
* Historical mean uses all available calendar days per country. Seasonal naive takes the same weekday exactly 42 days before the target (smallest multiple of seven covering H for other horizons), including true zeros. Use historical mean only for missing lags.
* Fix log1p Ridge penalty at 20 for positive versus nonnegative training and for a nonnegative control removing all lag and summary columns. The corresponding histogram quantile arms use the same two populations with the same default tree settings, fixed iteration budget, original units and pinball loss. All rows are possibly open. Clip outputs at zero. No relative weighting. Each retained forecast key has unit weight. Overlapping origins can repeat a daily label.
* Compare two further nonnegative log1p models. Search Ridge and histogram boosting separately over the declared grid. Use pooled MAE over the two most recent complete inner blocks, then candidate ID, to choose within family and mark the best learned candidate across families. Do not retune the controls. Record failed candidates and exclude incomplete ones. Abort an incomplete comparison if a family has no valid candidate or a required forecast fails.
* Full settings use seed 42, one thread, stride 14, latest 28 origins, 12,000 training keys per fit, 80 boosting iterations, six candidates per search and no early stopping. Above the cap sample eligible keys uniformly without replacement. Quick uses the same cohort, final dates, level and seed with two outer and two inner blocks, 12 origins at stride 21, 3,000 keys, four candidates and 30 iterations.
* Report the spread of paired development MAE differences from 500 seeded moving-block resamples at 7, 14 and 28 days. Resample adjacent calendar dates with all countries and both methods together. The descriptive percentiles assume similar dependence across dates and limited dependence beyond each block. Few origins, shared training histories and drift make confidence claims unreliable.
* Nominal 90% intervals use sorted 5th, 50th and 95th percentiles and the [pooled widening-only finite-rank correction](INTERVALS.md) separately by fitting population on identical calibration rows. No refit. Score raw and calibrated intervals over every final key. Measure inclusive coverage, width, interval score and pinball losses. Show country, lead week and zero/positive slices. Suppress point and interval estimates for subgroups below 25 keys. Do not change any rule to rescue observed coverage.
