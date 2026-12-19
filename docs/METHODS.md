# Two retail forecasting problems

The [v0.3 protocol](RETAIL_PROTOCOL.md) specifies all-day MAE, paired date-block resampling and frozen quantile comparisons for a country calendar. See the [case findings](../reports/retail/findings.md). The sections below describe the original **store** experiments and their separate scoring rules.

## How the store experiments work

The question is how well we can issue an entire block of daily sales forecasts at once. If the latest observation is on date $o$, the request covers $o+1$ through $o+H$. All stores use the same information cutoff. Tomorrow's realized sales cannot update the rest of this order. Static metadata and the supplied calendar, opening and promotion plans are assumed available on $o$. No same-day customer counts, IDs or future sales enter the design.

Two protocols share the loader, calendar features, estimators, closure policy, metrics and provenance utilities. Use the corresponding JSON type explicitly.

| Decision | Original `demo` / `run` | v0.2 `study` |
| --- | --- | --- |
| Configuration | `ExperimentConfig`, demo or rossmann | `StudyConfig`, study_quick or study_full |
| Training case | One store-day | Store, forecast origin and horizon day |
| Historical endpoint | Target minus the smallest whole-week lag at least H | Origin, with weekday-aligned comparison |
| Fit cap | Most recent eligible rows | Uniform over eligible forecast keys |
| Selection | Pool development predictions for each named model | Choose on earlier inner blocks, assess on later outer blocks |
| Calibration | Exploratory selected-model development residuals | One dedicated H-day block with frozen estimators |
| Last labeled block | Holdout, then refit for unlabeled future | Final test of the frozen models |
| Output | Report, forecasts, local model and submission file | Paired experiments, search log, interval evidence and diagnostics |

Both default to $H=42$. Selected settings and evidence from one protocol never become inputs to the other.

## Plan before fitting

Use the [time and feature contract](ORIGINS.md) to reconstruct the supervised rows. For a historical key $(s,o,h)$, target-derived features end no later than $o$ and the label date $t=o+h$ must be at most the current fit cutoff $c$. A later issuance can have $o>c$ when model parameters remain frozen. No lookup replaces a missing exact calendar lag by the previous row. Closed days supply observed zeros. Missing opening status is assumed possibly open and flagged.

Given $I$ inner folds and $K$ outer folds, start from the last labeled day $D$ and reserve $I+K+2$ contiguous, nonoverlapping blocks of length $H$. The first cutoff is $D-(I+K+2)H$. Before that boundary, inclusive, require at least `max(min_train_days, H+1)` calendar days. Reject whole missing evaluation dates. Missing individual store-days have no scored label. Each development issuance expands the available history through its own cutoff, while the fit sample uses the configured latest origins and example cap.

### Worked calendar for the bundled quick study

| Issue | Target dates, inclusive | Role in this experiment |
| --- | --- | --- |
| 2014-04-23 | Apr 24 – Jun 4 | A, inner |
| 2014-06-04 | Jun 5 – Jul 16 | B, inner |
| 2014-07-16 | Jul 17 – Aug 27 | C, first assessment after A and B |
| 2014-08-27 | Aug 28 – Oct 8 | D, second assessment after B and C |
| 2014-10-08 | Oct 9 – Nov 19 | Calibration after the last search on C and D |
| 2014-11-19 | Nov 20 – Dec 31 | Final evaluation with refreshed history |

An earlier outer block can inform later fits and searches once its outcomes become known. Outer results estimate the prespecified rolling selection and refit procedure at these origins. They need not describe future regimes or a single fixed estimator. After using an outer score to redesign the procedure, treat that score as development feedback. The last search uses the latest $I$ development blocks and never selects on calibration or final labels. Looking at final scores and then changing the recipe requires a new later evaluation.

The [nested CV example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) illustrates separation between selection and evaluation. Here every selection fold is earlier in calendar time than the block it informs. The [lagged forecasting example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) illustrates lag and quantile mechanics. The availability test here applies across the whole issuance.

## Controlled comparisons

The strategy, ablation and objective tasks use **prespecified Ridge with penalty 20**. They do not retune or pick a winner for calibration. Their comparisons use the same training keys, positive-sales population, unit base weights, budget, forecast keys and supplied closure override. Each comparison changes its named component. Ridge preprocessing is fitted afresh for the selected columns. The same design is reused across objective fits, where the target or estimator weights change by construction.

* `strategy` changes only the sales history endpoint. The reference is direct.
* `ablation` compares calendar alone, calendar with plans and stores, those inputs plus history (`without_interactions`), and full. Dropping each group also drops dependent products. Deltas subtract full.
* `objective` compares sales-scale squared error, squared error on `log1p` and sales-scale error weighted by normalized inverse squared sales. Deltas subtract the log result. The [derivation and worked values](ORIGINS.md#changing-the-training-loss) explain the strong influence of small positive targets and the effective regularization.
* `tuning` evaluates one procedure on a separate fixed search space of full direct log models. For this single procedure the reference is itself. The per-origin parameter choices appear in `scores.csv`.

The intervening recipe controls cannot identify a promotional effect. Correlated attributes can substitute for each other, and changing the representation can change how Ridge shrinks the remaining predictors. Increased error after adding a feature is a valid result.

## Selection rule, failures and costs

The ordered grid uses the first `trial_budget` entries from `candidates` for **each** search. The seed controls sampling and stochastic estimators. The quick grid varies Ridge penalty and the booster's learning rate and leaf count. Boosting iterations are shared within a configuration. Changing the grid order can change which candidates enter a reduced budget. The quick study performs $4 \times 2 \times (2+1)=24$ inner fits. The full study attempts $7 \times 3 \times (4+1)=105$.

Every trial creates a new pipeline. Fitted encoders, scalers, medians, missing indicators and coefficients stay inside that fit. [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) uses sparse one-hot identifiers and scaled numeric values. [Histogram boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) handles numeric missingness and small categorical vocabularies, omits the high-cardinality store identifier and disables automatic early stopping. Thus search compares complete recipes with different encodings. It cannot isolate the estimator alone. Neither random validation folds nor random early-stopping splits are used.

Each candidate must succeed on **every** required inner block. Invalid recipes, exceptions from invalid estimator settings and undefined RMSPE receive explicit failure records. The lowest pooled inner RMSPE wins. Exact ties use lexicographic candidate ID. When no candidate qualifies, the CLI exits with an error and retains the trial table and failed manifest. It never fills a missing error with zero. Unsupported overlapping blocks cannot be configured. Calendar spacing of outer assessments always equals the forecast horizon.

The in-memory cache holds at most three full training designs per analysis. Its key includes the package version, column types and fingerprint of rows through the cutoff, cutoff itself, feature groups, strategy and entire study configuration including seed, sampling policy and grid. No pipeline, transformed training matrix, validation design or future label is cached. A raw design can be subset by group before fitting. Temporary entries expire with the analysis. Per-file hashes independently document the source bytes and may change even when all admissible model inputs stay fixed.

`run_manifest.json` records training sample details and the clock boundaries. `design_id` links scores and trials to the relevant fit data. Elapsed time includes loading, analysis, CSV/report generation and hashing before the manifest is written. Feature time includes design lookup and construction. Search time includes its features and estimator work. Fit times include preprocessing. Summing these overlapping components would double count work. Reusing a frozen predictor or its predictions records zero extra fit or prediction time as applicable.

## Metrics and interpretation

Let $P$ be the keys with strictly positive turnover $y_i$, $n$ the count of all scored keys, and $e_i=p_i-y_i$ the nonnegative forecast minus actual. Following the [Rossmann task](https://www.kaggle.com/competitions/rossmann-store-sales), the project computes

$$
\mathrm{RMSPE} = \sqrt{\frac{1}{|P|}\sum_{i\in P}\frac{e_i^2}{y_i^2}}.
$$

There is no epsilon in the denominator. An empty $P$ yields undefined RMSPE. Pooling equals taking the square root of the positive-count-weighted mean of squared fold RMSPEs. The fold standard deviation uses divisor K over defined fold scores. It describes variation across origins. For all rows, MAE averages $|e_i|$, RMSE takes the square root of the mean of $e_i^2$, bias averages $e_i$, and WAPE divides total absolute error by total sales. WAPE is undefined at zero total sales. Blank CSV metrics and JSON nulls preserve undefined cases. Positive bias indicates overprediction.

Subtract reference RMSPE on matched keys to read `delta_rmspe`. A negative change means lower error. These comparisons account for repeated dates by retaining the joint forecast cohort. They make no confidence-interval claim. Store-days share shocks and adjacent windows may be dependent. A future uncertainty analysis would need paired errors and resampling of whole contiguous date blocks under explicit dependence assumptions.

## Frozen calibration and final evaluation

Before calibration fit the selected point model and three independent sales-scale quantile models on identical positive examples. The same fit IDs and preprocessing produce calibration and final forecasts. Observations from the completed calibration block can enter the next issuance's history. See [interval construction](INTERVALS.md) for crossing repair, finite calibration ranks, subgroup rules and pinball and interval scores. The primary evaluation includes open zeros. Final diagnostics stay separate from model selection.

## Stress tests

Each outer block gets a full direct Ridge fit with penalty 20 and the log objective fixed before any perturbation. No tuned parameters or calibration adjustments enter these scenarios. Scores subtract the ordinary observed-input reference except in the matched cold-start comparison.

| Scenario | Predictor information and target |
| --- | --- |
| `history_gap` | Remove the final seven calendar days at issue time after fitting. Rebuild lags, trailing counts, ages and interactions. Outcomes stay fixed. |
| `unknown_open` | Suppress all opening flags, including planned closures. The assumption of possible opening now applies to every row. |
| `wrong_promo` | Invert all Promo bits and remake products, without correcting them from sales. |
| `promo_permuted` | Seeded permutation across observed stores within each target date. Preserve each day's promotion count and recompute products. Store associations can break. |
| `level_shift` | Multiply evaluation outcomes by 1.5 after prediction. The original frozen predictions remain unchanged. |
| `cold` | Hold the highest floor(S/5) active store IDs out of every fit input and historical lookup, with at least one held out from S≥2. Refit on the remaining stores. Metadata and supplied plans remain available. |

For `with_history`, score the ordinary fit on exactly the held stores' keys. This contrast changes both training membership and available history. The ID choice may select unusual stores. The manifest records the IDs for each block. No sales aggregate or fitted transformation for the cold model sees a held store.

Slices cover store, store type, supplied promotion, seven-day horizon bucket, realized sales scale and incomplete history (fewer than 28 observations). Scale groups are zero, (0,2500], (2500,7500] and above 7500. They use outcomes only after prediction. The development table includes stress cases and the first requested reference in priority order of nested, direct, log and full. `final_slices.csv` describes only the frozen point model. Permutation sensitivity is descriptive. Turnover does not reveal units, stockouts, margins or the costs of understaffing.

## Original workflow in detail

For target $t$ choose $L=7\lceil H/7\rceil$. Exact calendar lags are $t-L$, $t-L-7$, $t-L-14$. Rolling means end at $t-L$, as do the 28-day count and sample deviation. This gives $t-L\le o$ even on the last lead. The original store mean uses positive sales by store with a global positive fallback. Seasonal naive uses the same-weekday lag, falling back to store mean for a missing or zero lag. Known closures override all methods.

Ridge, [random forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html) and histogram boosting learn on positive possibly-open rows. Forecasts are clipped to zero after inverting the log target with `expm1`. The forest averages bootstrapped tree predictions on the log scale. Correlated trees limit variance reduction. Inversion need not estimate arithmetic-mean sales. No bias correction is fitted.

This path ranks pooled development RMSPE with alphabetical tie-breaking. Its empirical bands calibrate positive absolute residuals divided by max(prediction,100) on selected-model development forecasts. Reusing the relative width after refits is an exploratory approximation. After evaluating the last block, a separate deployment fit uses all historical labels to forecast `test.csv`. The two protocols have different development boundaries and calibration rules. Avoid mixing their scores or using one run's holdout to redesign the other.
