# Data Science Lab · v0.4

**Does a zero forecast mean a quiet day or a model that stopped learning?** This lab revisits a six-week forecast that gave every country a zero median. It separates the probability of activity from the size of a positive observation and tests whether country-specific intervals help when pooled coverage hides large misses.

[Findings](reports/activity/findings.md) · [UCI report](reports/activity/report.html) · [External report](reports/external/report.html) · [Locked protocol](docs/ACTIVITY_PROTOCOL.md) · [16 executed notebooks](notebooks/README.md) · [Verification](VALIDATION.md)

## What changed?

| Question | Evidence |
| --- | --- |
| Why were all the medians zero? | The pooled 0.5 quantile booster started at zero and all 80 trees produced zero leaf updates. The country codes were present. Re-encoding or changing repeated-label weights alone left all 420 medians at zero. |
| Did the mixture beat seasonal naive? | On the **exposed** UCI period, MAE fell from £2,458.46 to £2,055.15 per country-day. Positive-day error fell too. Absolute bias grew. Separate country medians improved on the pooled median but scored £2,876.19. |
| Did local calibration help? | For the original nonnegative UK forecasts, coverage rose from 35.7% to 78.6% and interval score fell by more than half, with wider intervals. The already-wide UK mixture intervals covered every day under both policies. |
| Did the findings transfer? | A reserved **external** panel of ten retail products showed a 30.4% reduction in mixture median MAE versus seasonal naive. Bias worsened and several simpler controls did better. Per-product calibration increased width and interval score at unchanged coverage. |

All 2011 UCI experiments in v0.4 are retrospective. The October–December block informed this redesign. The separate [Zenodo panel](docs/EXTERNAL_DATA.md) uses anonymized, potentially transformed product quantities on shifted dates. It provides one transfer test. Future UK accuracy remains unconfirmed.

## Start offline

Open either HTML report locally or read [chapter 14](notebooks/14_activity_and_value.ipynb) and [chapter 15](notebooks/15_country_calibration.ipynb). To reconstruct all 14 score and interval tables per panel from saved forecasts, use Python 3.11 or 3.12 from the project root. The commands below use a Unix shell. Choose new or empty output directories.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ds-lab rescore --data reports/activity --output reports/replay-activity
ds-lab rescore --data reports/external --output reports/replay-external
ds-lab rescore --data reports/retail --output reports/replay-retail
```

No source downloads, model binaries or workbook reader are needed for replay. Input and output digests are checked. See the [report guide](reports/README.md) for keys, units, model identities and audit files.

## Refit the recorded studies

Source acquisition and fitting are optional. Skip acquisition and preparation where verified inputs are already present. The UCI workbook needs the retail extra. The [external archive](https://zenodo.org/records/19680571) uses the base dependencies. Both sources are publicly accessible.

```bash
python -m pip install -e '.[retail]'
ds-lab acquire-retail --output data/raw/uci
ds-lab prepare-retail --data data/raw/uci --output data/derived/uci
ds-lab study --source activity --data data/derived/uci --config configs/activity_quick.json --output reports/check-activity
ds-lab study --source activity --data data/derived/uci --config configs/activity_full.json --output reports/my-activity
ds-lab acquire-external --output data/raw/zenodo
ds-lab prepare-external --data data/raw/zenodo --output data/derived/zenodo
ds-lab study --source external --data data/derived/zenodo --config configs/activity_full.json --output reports/my-external
```

The [quick profile](configs/activity_quick.json) checks the workflow. The [full profile](configs/activity_full.json) uses one thread, seed 42, four development assessments, six candidates for the two tuned controls and at most 12,000 training keys per fit. A repeat of either period checks reproducibility. Both assessment periods are now known. Review the [origin rules](docs/ORIGINS.md), [intervals](docs/INTERVALS.md) and [model card](docs/MODEL_CARD.md) before extending the design.

The UCI study adapts [Daqing Chen's Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository (2012), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The external study adapts [Brueggenolte et al., A Sales Dataset – Retail](https://doi.org/10.5281/zenodo.19680571), Zenodo (2026), CC0 1.0. The lab filters and aggregates records and adds forecasts, scores and graphics. See the [UCI](docs/RETAIL_DATA.md) and [product](docs/EXTERNAL_DATA.md) data cards for attribution and limitations. Raw sources and complete daily panels remain local.

## Historical UCI study · v0.3

[Original findings](reports/retail/findings.md) · [Original report](reports/retail/report.html) · [Original protocol](docs/RETAIL_PROTOCOL.md)

The following figures describe the original evaluation before it informed v0.4. They retain their historical meaning.

The study chose ten countries using activity only through November 2010. The final issue on 27 October 2011 covered the next 42 days. Each forecast used the same information cutoff. Of 420 country-days, 239 had no qualifying transactions. Treating them as £0 measures recorded activity and assumes a complete feed.

| All-day assessment | Development | Final |
| --- | ---: | ---: |
| Seasonal naive MAE | £1,399.88 | **£2,458.46** |
| Tuned histogram boosting MAE | £1,452.82 | £3,537.35 |
| Positive-only Ridge MAE | £1,960.70 | £3,017.04 |
| Same Ridge including zeros | £1,657.63 | £4,622.41 |

Seasonal naive had the lowest pooled MAE. Removing the UK, which accounted for 90.1% of final value, reversed its ranking against boosting. Including zeros reduced fixed Ridge MAE in development and increased it in the final block.

For nominal 90% intervals, including zeros increased calibrated coverage from 82.4% to 88.8%. It also **worsened interval score**. All 239 zeros were covered, but only 134 of 181 positive outcomes and 15 of 42 UK days were covered. One final period cannot establish stable accuracy or coverage. [Notebook 13](notebooks/13_zero_outcomes.ipynb) explains why.

### Replay or refit v0.3

Open the bundled HTML locally with no installation. To recompute all seven scoring tables without a download or training, use Python 3.11 or 3.12 from the checkout or extracted ZIP. The following commands use a Unix shell. On Windows activate with `.venv\Scripts\Activate.ps1`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ds-lab rescore --data reports/retail --output reports/replay
```

Replay verifies the input hashes and compares the reconstructed CSVs with the reference. Library versions can affect byte comparisons. Use the [tested environment](requirements-tested.txt) to investigate differences. The equivalent module command is `python -m data_science_lab`.

For a fresh study, install the optional workbook reader. Acquisition downloads only the pinned [official UCI archive](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Use separate new or empty directories. Reuse verified inputs if already present.

```bash
python -m pip install -e '.[retail]'
ds-lab acquire-retail --output data/raw/uci
ds-lab prepare-retail --data data/raw/uci --output data/derived/uci
ds-lab audit --source retail --data data/derived/uci
ds-lab study --source retail --data data/derived/uci --config configs/retail_full.json --output reports/my-retail
```

The reference reads all 1,067,371 source rows, handles overlapping sheets, drops the two boundary days and freezes the cohort before assessment. The full configuration uses four outer blocks, six candidates, 28 historical origins and up to 12,000 examples per fit on one thread. For a workflow check use `configs/retail_quick.json` with a separate output folder. Both configurations use the same final dates. A redesign informed by these results needs new later data.

The [report guide](reports/README.md) maps forecast keys to selection logs, intervals and metrics. The raw and derived input directories stay local. The ZIP contains the credited evaluation aggregates, forecasts, code, diagnostics and walkthroughs.

## Historical synthetic study · v0.2

The original study uses simulated store turnover, supplied opening flags and positive-only supervised fits. The figures below describe the historical demonstration. They are separate from the real country-day study.

```bash
python -m pip install -e '.[notebooks,dev]'
ds-lab study --data data/demo --config configs/study_quick.json --output reports/my-study
```

Open `reports/my-study/report.html` locally. Use a new or empty output directory each time. [Historical findings](reports/study/findings.md) · [Historical report](reports/study/report.html) · [Store methodology](docs/METHODS.md)

### What happened in the reference study?

The [quick study](reports/study/run_manifest.json) issued 42 days at once for 12 artificial stores. The two development assessment blocks covered 1,008 store-days including 864 positive outcomes. These experiments expose different weaknesses.

| Question | Measured result on synthetic data |
| --- | --- |
| Does fresher history help? | With the same Ridge setup, weekday-aligned fixed lags scored 0.0913 RMSPE and origin-relative history scored 0.0990. |
| Do all inputs help? | Removing historical summaries and their products reduced direct-model RMSPE to 0.0913. Removing operational plans raised it to 0.1453. |
| Does optimizing relative error win? | The log, relative-weighted and sales-scale Ridge fits scored 0.0990, 0.1086 and 0.1328 RMSPE. |
| What does temporal search achieve? | The nested procedure scored 0.0882 pooled outer RMSPE. The last development search chose log Ridge with penalty 2. |
| Can an opening-feed failure go unnoticed? | Hiding opening status raised MAE from 622 to 1,406 while positive-only RMSPE stayed unchanged. |
| Can a new store borrow strength from the others? | For two held-out stores, the no-history fit had MAE 2,146 compared with 597 with their history. |

The controls are diagnostics. A separate prespecified search selects among full direct log-scale models. The selected pipeline and three quantile models were frozen on 2014-10-08, calibrated through 2014-11-19 and evaluated through 2014-12-31. On 408 positive final rows, RMSPE was 0.0882. **Nominal 90% calibrated quantile intervals covered 83.8%** of 408 possibly-open rows. A simulated 50% increase in realized sales reduced coverage to 23.3% at the same width. These figures describe one generated history. See [interval diagnostics](reports/study/interval_metrics.csv) for raw and residual alternatives, counts and scores.

### Run individual investigations

```bash
ds-lab study --tasks strategy ablation objective --output reports/controls
ds-lab study --tasks tuning --output reports/nested
ds-lab study --tasks intervals --output reports/calibrated
ds-lab study --tasks robustness --output reports/stresses
ds-lab study --config configs/study_full.json --output reports/full
```

Omitting `--data` uses `data/demo`. Omitting `--tasks` runs all six investigations. The intervals task runs the final development search even when nested assessment is omitted. Use development-only tasks while designing a recipe. Repeated redesign after reading a final score needs new later evaluation data.

| Settings | Quick | Full |
| --- | ---: | ---: |
| Horizon, calibration and final block length | 42 days each | 42 days each |
| Inner / outer blocks | 2 / 2 | 3 / 4 |
| Candidates per search / boosting iterations | 4 / 45 | 7 / 120 |
| Stride / maximum historical origins | 21 days / 12 | 14 days / 32 |
| Maximum fitted keys / CPU thread limit | 3,000 / 1 | 60,000 / 2 |
| Minimum calendar span | 432 days | 618 days |

Both configs keep every store by default. For large panels set `store_limit` to a positive count in a copy of the JSON. This selects the lowest store IDs before defining dates. Keep at least two active stores for cold start. Evaluation retains all observed keys for the chosen cohort. Smaller origin and example caps limit fit cost. Shorter strides can create more repeated labels. [Origin conventions](docs/ORIGINS.md) detail timing, missingness, weights and group dependencies.

## Forecast future rows with the original workflow

```bash
ds-lab demo --config configs/demo.json --output reports/my-demo
ds-lab predict --artifact reports/my-demo/model.joblib --data reports/my-demo/demo-data --output reports/reloaded.csv
```

The legacy `demo` and `run` commands retain their original configurations, calendar splits, lag timing, model populations, selection by pooled development RMSPE and exploratory residual bands. They compare store means, seasonal naive, Ridge, random forest and histogram boosting. A final refit on all observed history forecasts `test.csv` with the original ID order and zero known closures. The study uses different training examples and a separate calibration period. Its scores should be interpreted within its own protocol.

![Legacy development and holdout diagnostics on synthetic data](reports/demo/overview.png)

The [legacy report](reports/demo/findings.md) includes a submission example. Local model binaries are excluded from the release. Reload only trusted joblib artifacts. The loader checks package and scikit-learn versions after deserialization. Refit older artifacts. Legacy commands replace their standard output files when rerun in the same directory. Keep input directories separate. The generator refuses to overwrite unmarked datasets or a different synthetic scenario.

## Optional Rossmann files

Follow [acquisition and validation instructions](docs/DATA.md) to place the official files in `data/raw/rossmann/`, then run from the project root.

```bash
ds-lab audit --data data/raw/rossmann
ds-lab study --data data/raw/rossmann --config configs/study_quick.json --output reports/rossmann-study
ds-lab run --data data/raw/rossmann --config configs/rossmann.json --output reports/rossmann-forecast
```

The study evaluates historical labels. The original forecasting run also writes `submission.csv` for the unlabeled future. No command submits it. Full-panel runs can need several GB of memory and produce large prediction tables. Keep Rossmann observations and all outputs derived from them local.

## Find the synthetic study evidence

| Study artifact | What to inspect |
| --- | --- |
| `report.html`, `findings.md` | Offline tables, comparisons and interpretation |
| `config.json`, `data_audit.json`, `run_manifest.json` | Source, hashes, versions, effective stores, training origins, per-horizon counts, model IDs and timings |
| `splits.csv`, `trials.csv`, `selections.csv` | Calendar roles, candidate scores, failed fits and choices |
| `scores.csv`, `pooled.csv`, `predictions.csv` | Per-origin and pooled comparisons, deltas, costs and forecast keys |
| `calibration.csv`, `bounds.csv`, `interval_metrics.csv` | Frozen-model forecasts, repaired intervals, subgroup counts and stress results |
| `development_slices.csv`, `final_slices.csv` | Separate diagnostics for model investigation and final assessment |

Each study writes only the tables for the requested tasks. [Reports guide](reports/README.md) covers the legacy files too.

## Learn and verify

Start `python -m jupyterlab` and follow the [notebook guide](notebooks/README.md). Chapters 00–07 rehearse the original process on earlier dates. Chapters 08–11 cover paired comparisons, nested search, calibration and distribution shifts. Chapters 12–13 use the original Online Retail II evidence. Chapters 14–15 revisit the exposed period with activity, conditional value and country calibration. For external store data in chapters 00–11 set `DSLAB_DATA_DIR` explicitly. Notebook runs use at most 12 stores and overwrite saved outputs.

```bash
python -m pytest -q
python -m ruff check src tests scripts
python scripts/execute_notebooks.py --engine inprocess
python -m build
```

The in-process executor uses one fresh IPython kernel per worker without kernel sockets. Omit the engine option to use Jupyter kernels. [Verification](VALIDATION.md) records the tested environment, release checks and limits.

[Model card](docs/MODEL_CARD.md) · [Further exercises](docs/EXTENSIONS.md) · [Changes](CHANGELOG.md) · [MIT license](LICENSE)
