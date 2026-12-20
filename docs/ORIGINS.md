# What can the model know on the day a forecast is issued?

## v0.4 two-part and direct forecasts

Use the [locked schedule](ACTIVITY_PROTOCOL.md). The same origin-safe design works for customer countries and anonymized products. Series identity, deterministic calendar, lead and historical values through the example origin are allowed. Operational status remains unknown. No invoice counts, quality flags, realized activity or future quantities enter the design. A missing qualifying line gives zero observed value under the complete-feed assumption.

Each development point issue refits using labels through that issue. Its interval comparison freezes a different fit one horizon earlier, calibrates for 42 days, then updates history at issue. The last point comparison shares the frozen fit with the last interval comparison. The seasonal and mean references update their histories through issue. Refitting any learned component restarts calibration.

Training designs are cached by history through the cutoff, population, configuration, source revision, cohort, protocol, software and feature contract. Only the historical design is reused. The two-part model fits the classifier on all eligible keys then fits positive value on the positive subset of those same keys. A separate diagnostic divides each key weight by the number of sampled representations of its series-date label and renormalizes the mean weight to one.

## v0.3 country series

The [UCI study](RETAIL_PROTOCOL.md) shares the forecast keys, calendar features, pooled origins, exact history windows and fit cutoffs below. Internally Store equals the country label. `retail_design` uses country as a categorical input for both estimators. Only deterministic calendar fields, lead and historical summaries enter alongside it. The calendar control drops every history field. Replacing future invoice fields, quality flags or amounts cannot change this design. No known-closure rule applies to UCI.

`make_training` and `fit_model` take a `population` argument. The default `positive` retains the store convention. The `nonnegative` option adds every eligible zero, retaining the known-closure exclusion and the same sampling procedure. Both options allow log or original-scale fitting. Quantiles use the original scale. Inverse-square weighting is rejected for the nonnegative population even if a particular sample happens to have no zeros. Repeated training keys for one label have unit weight each. Compare fitted examples and distinct labels in the [manifest](../reports/retail/run_manifest.json).

## Store experiments

A store manager asks for every day in the next $H$ days at once. The sales observed on day one cannot help predict day two of this order. This restriction applies to the historical examples used to train the model as well as to the forecasts being assessed.

## Two clocks

For store $s$, a forecast key is `(Store, forecast_origin, horizon_day)` or $(s,o,h)$ with $1 \leq h \leq H$. Its `target_date` is $t=o+h$ calendar days, also stored as `Date` for compatibility. `make_future` preserves the supplied row order. It accepts unlabeled plans or labeled evaluation rows. Neither actual future `Sales`, `Customers` nor submission `Id` appears in the model matrix.

* **Information cutoff $o$** controls feature sources. All target-derived inputs for an example have source date at most $o$.
* **Model-fit cutoff $c$** controls training labels. A supervised example can enter the fit only when $t\leq c$. At inference a frozen fit can be issued again with $o\ge c$. It keeps its original preprocessing and fitted parameters while history can refresh up to $o$.

For example, with $H=5$, stride 2 and $c$ on March 3 of a leap year, the last four training windows for one fully observed, always-positive store are

| Historical origin | Eligible targets inclusive | Number of examples |
| --- | --- | ---: |
| February 25 | February 26 to March 1 | 5 |
| February 27 | February 28 to March 3 | 5 |
| February 29 | March 1 to March 3 | 3 |
| March 2 | March 3 only | 1 |

There are 14 forecast keys and seven distinct observed sales labels. Including March 4 merely because March 2 is earlier than the cutoff would leak. The implementation first restricts the source label table to $t\leq c$.

## How much training data?

`make_training` considers origins $c-H+j d$ for integer $j$ and stride $d$ days, from the first history date through $c-1$, retaining the latest `max_origins`. This anchors a complete window at $c-H$ when the study's origin budget is met. A larger stride than $H$ leaves gaps. A shorter stride adds overlapping windows, some only partially observable. Horizons and dates therefore need not have equal counts. With a stride of whole weeks, some horizon positions may always fall on closures. Inspect the recorded distribution before interpreting horizon effects.

The common supervised sample has observed, positive sales and `Open` equal to one or unknown. Zero-sales days remain in history and evaluation. Each valid forecast key has unit base weight. A target observed in more windows consequently contributes more total weight. These dependent cases represent different forecasting tasks, so a larger key count cannot be read as that many independent observations.

The generator sorts positive labels by date and store, locates each window with two binary searches and counts positions in their virtual concatenation. Above `max_training_rows`, it draws positions uniformly without replacement using the configured seed. Only the retained examples are expanded. Calendar history stays available independently of sampling. Memory for history scales with the requested date span times stores and 28 observations per selected key. For a lighter run, reduce store, origin and training-row limits together. Evaluation within the chosen store cohort keeps every observed row in each block.

Training summaries distinguish planned `origins` from represented `fitted_origins`, distinct `eligible_labels` from pre-cap `generated_examples`, and distinct `fitted_labels` from retained `fitted_examples`. `store_count` and `horizon_distribution` count the retained sample.

## Two history endpoints, one comparison

A pooled model shares parameters across horizons and takes `horizon_day` as an input. Both study strategies use the same sampled rows and column definitions. Only the endpoint $e$ changes.

| Strategy | Last eligible history date $e$ | Consequence |
| --- | --- | --- |
| `direct` | $o$ | The whole block can use the latest observation at issue time. |
| `fixed` | $t-L$ where $L=7\lceil H/7\rceil$ | Lags match the target weekday. Since $h\le H\le L$, $e\le o$. |

For $H=42$, the fixed strategy's three lags are 42, 49 and 56 days before the target. This reproduces the earlier timing rule while controlling the feature set. Use the original demo and run commands for the complete v0.1 recipe, which trains on one row per observed target and has fewer historical summaries.

* `sales_lag`, `sales_lag_plus_7`, `sales_lag_plus_14` refer exactly to $e$, $e-7$ and $e-14$.
* For each $w$ in 7, 14 and 28, the window spans $[e-w+1,e]$ inclusive. `sales_count_w` counts observed labels. `sales_mean_w` averages them, and `sales_std_w` is their sample standard deviation with divisor $n-1$. Missing dates are excluded. A zero counts as an observation. Means with no observations and standard deviations with fewer than two are missing.
* `sales_missing` flags a missing value at $e$. `sales_age` measures days from $e$ back to the freshest observation in the 28-day window, including a possible zero. It is missing if that window is empty. An older label never replaces a missing calendar lag.

For example, if the endpoint is Wednesday and Monday's zero is the most recent sale recorded, the latest lag is missing, age is two and Monday counts in every window. For a new store without history, counts are zero, `sales_missing` is one, and lags, age and summaries are missing.

## What a group removal means

| Group | Included inputs |
| --- | --- |
| `calendar` | Horizon day, weekday, month, day of month, ISO week, time in years since 2013-01-01, annual and weekly sine/cosine pairs, month-end, state and school holidays |
| `plans` | Open status and missing indicator, promotion, Promo2 participation, weeks since Promo2 start and active month flag |
| `store` | Store identifier, store type, assortment, log-one-plus competition distance, months since competitor opening, opened flag and missing-date flag |
| `history` | The three exact lags, age, missing flag and nine trailing statistics above |
| `interactions` | $h$ times target weekend indicator, $h$ times Promo, $h$ times the 28-day mean, and Promo times the 28-day mean |

`select_groups` removes every product that depends on an omitted parent. Removing calendar still leaves plan and competitor ages in their own groups. Other groups may carry correlated information. For every recipe, zero known opening status forces zero output even if plans are excluded. Missing opening status is treated as possibly open. The plan group exposes that uncertainty to the learner. Comparisons measure predictive usefulness under these rules and cannot identify the effect of changing a promotion.

## Changing the training loss

Write $y_i>0$ for retained sales and $f_i$ for a prediction on the fitted scale. Ridge adds a coefficient penalty $\lambda\lVert\beta\rVert_2^2$ to the following sums. Histogram boosting optimizes the corresponding loss through successive tree updates.

| Objective | Data term | Sales forecast before clipping |
| --- | --- | --- |
| `sales` | $\sum_i (y_i-f_i)^2$ | $f_i$ |
| `log` | $\sum_i (\log(1+y_i)-f_i)^2$ | $\exp(f_i)-1$ |
| `relative` | $\sum_i w_i(y_i-f_i)^2$ | $f_i$ |

For $n$ retained cases, squared RMSPE on this positive population is $n^{-1}\sum_i (y_i-f_i)^2/y_i^2$. Thus $a_i=1/y_i^2$ gives the corresponding least-squares weights. `relative_weights` returns $w_i=a_i/\bar a$ so their sum is $n$. The code first rescales by the squared minimum label for numerical stability. No target floor or weight cap is used. A sale half as large receives four times the weight, so tiny positive targets can dominate. At fixed $\lambda$, multiplying the normalized objective by $\bar a$ gives raw inverse-square loss plus $\bar a\lambda\lVert\beta\rVert_2^2$. Normalization therefore matters for regularization even though it preserves weight ratios.

For sales 1, 2, 4, the weights are 16/7, 4/7, 1/7. A constant fit gives 7/3 on the original scale, $\sqrt[3]{30}-1$ after log inversion and 4/3 with relative weighting. Jensen's inequality explains why inverting an average log can undershoot arithmetic-mean sales. No bias correction is fitted. Out-of-sample RMSPE still uses the original unmodified positive actuals. Other point metrics also account for zeros. A workload decision can have asymmetric costs that none of these scores captures.

The [Ridge pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) fits medians, missing indicators, numeric standardization and one-hot categories afresh on each training sample. Scaling makes the penalty less sensitive to measurement units. Regularization raises the small eigenvalues of the centered design's Gram matrix by $\lambda$, stabilizing correlated predictors. Only the estimator receives objective weights, keeping preprocessing fixed. Unknown categories produce an all-zero block.

[Histogram boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) keeps numeric missing values, uses explicit categorical features for small vocabularies with unknown levels encoded as missing, and omits the high-cardinality store ID. Automatic early stopping is disabled. Its quantile fits use original-scale pinball loss on the same positive sample. This conditioning matters when evaluating possibly-open zeros. See [interval diagnostics](INTERVALS.md). All outputs are checked for finiteness, clipped at zero and then subject to the known-closure override.
