# Retail forecasting walkthrough

Each notebook starts independently. Run the cells from the top with the
project environment selected. Chapters 00–11 use **synthetic sales** by
default. Chapters 12–15 combine small, explicitly synthetic exercises with
**recorded real forecasts** from UCI Online Retail II. No chapter needs a
download or a competition account after installation.

## Activity and country-level uncertainty

The v0.4 case revisits the failures in [chapter 13](13_zero_outcomes.ipynb).
The block **28 October–8 December 2011 is exposed** because its outcomes
informed the redesign. The v0.3 record keeps its original interpretation.
All v0.4 comparisons on these UCI observations are retrospective. A repeat
fit on the same dates gives no independent confirmation.

| Notebook | Question |
| --- | --- |
| [14 · Activity and positive value](14_activity_and_value.ipynb) | Why did a pooled median model predict zero everywhere? When should a two-part model predict zero? |
| [15 · Country-level calibration](15_country_calibration.ipynb) | Can a country correction reduce the UK's upper misses without making every interval wider? |

Both notebooks read the [recorded forecasts](../reports/activity/) offline.
They check artifacts and run small synthetic examples. Chapter 14 also
fits models on a toy panel. For the complete measured comparison, read the
[protocol](../docs/ACTIVITY_PROTOCOL.md) and [findings](../reports/activity/findings.md).
To rescore the forecasts, run the first command. To refit on the same
observations, use the second after [preparing the source](#real-transactions).

```bash
ds-lab rescore --data reports/activity --output reports/replay-activity
ds-lab study --source activity --config configs/activity_full.json --data data/derived/uci --output reports/my-activity
```

## Real transactions

Start here for the v0.3 case study. Use [the protocol](../docs/RETAIL_PROTOCOL.md)
to identify the outcome, population and reserved dates before inspecting
the final assessment.

| Notebook | Question |
| --- | --- |
| [12 · From real transactions to a forecasting contract](12_retail_contract.ipynb) | Which lines count, which countries enter the forecast and how much does one large series shape the benchmark? |
| [13 · Zero outcomes and uncertainty](13_zero_outcomes.ipynb) | How does including zeros change point error, coverage and interval score on the same country-days? |

Both read the bundled [reference run](../reports/retail/). Chapter 12 audits
the source and rechecks development predictions. Chapter 13 reconstructs
the diagnostics from saved forecasts and calibration labels. Re-executing
the notebooks repeats these calculations. A fresh study requires the
optional workbook reader and a separate explicit run.

```bash
python -m pip install -e '.[retail]'
ds-lab acquire-retail --output data/raw/uci
ds-lab prepare-retail --data data/raw/uci --output data/derived/uci
ds-lab study --source retail --config configs/retail_full.json --data data/derived/uci --output reports/my-retail
```

Use new or empty destinations. If the verified source and derived panel are
already present, skip their creation. For offline rescoring from the shell,
run `ds-lab rescore --data reports/retail --output reports/replay`. See
[source attribution and preparation](../docs/RETAIL_DATA.md) and
[recorded findings](../reports/retail/findings.md).

## Original fixed-lag path

These exercises set aside the last two 42-day blocks of labeled history.
Inside the remaining dates, a separate practice holdout demonstrates the
legacy evaluation procedure. Notebook 07 uses teaching IDs and only the
upcoming calendar and plan inputs to rehearse a submission. Its practice
score is development evidence for the v0.2 study.

| Notebook | Question |
| --- | --- |
| [00 · Orientation](00_orientation.ipynb) | Which observations exist when a forecast is issued? |
| [01 · Data quality](01_data_quality_and_eda.ipynb) | Can a change in observed stores imitate a change in demand? |
| [02 · Validation](02_validation_and_baselines.ipynb) | What do seasonal and store-level baselines achieve on future blocks? |
| [03 · Features](03_feature_engineering.ipynb) | Can a missing date or future label silently change a lag? |
| [04 · Models](04_models_and_tuning.ipynb) | How do target scale, regularization, correlated trees and learning rate change predictions? |
| [05 · Error analysis](05_error_analysis.ipynb) | Which subgroups and within-store perturbations reveal weaknesses? |
| [06 · Decisions](06_uncertainty_and_decisions.ipynb) | How do empirical residual bands behave under a level shift? |
| [07 · End to end](07_end_to_end.ipynb) | Can we reproduce the forecasts, check row identity and communicate the result? |

## Study path

The [quick settings](../configs/study_quick.json) use the entire date span
with a separate calibration block and a later final evaluation. Studies use
two nonoverlapping outer blocks and two earlier inner blocks per search.
Each fit uses at most 3,000 examples from at most 12 historical origins.
Chapters 00–11 use the lowest 12 store IDs at most. External data therefore
produce a subset experiment even when the CLI can process every store.

| Notebook | Question |
| --- | --- |
| [08 · Origins and objectives](08_origins_and_objectives.ipynb) | How much do fresher observations, feature groups or alternative losses matter on matching forecast keys? |
| [09 · Nested selection](09_nested_selection.ipynb) | What happens after choosing parameters on earlier windows, including a deliberately failed search? |
| [10 · Quantiles and drift](10_quantiles_and_drift.ipynb) | How sharp are calibrated intervals on a later block, including open zero-sales days? |
| [11 · Robustness](11_robustness.ipynb) | What fails under missing history, plan errors, shifts and unseen stores? |

For an investigation of your own, study the development scenarios in 11
before opening the final outcomes in 10. Fix the recipe, interval policy and
evaluation population first. Any redesign prompted by a final score needs
fresh later data for another independent evaluation.

## Run locally

From the project root, install the notebook dependencies and start Jupyter.

```bash
python -m pip install -e '.[notebooks]'
python -m jupyterlab
```

To opt into [your downloaded CSVs](../docs/DATA.md) for chapters 00–11, launch Jupyter with
`DSLAB_DATA_DIR=data/raw/rossmann python -m jupyterlab`. Relative paths
resolve from the repository root. The notebooks never download competition
files. Keep private data and any derived notebook outputs local.

The executor **writes outputs back into each notebook**. To reproduce the
bundled walkthroughs, unset `DSLAB_DATA_DIR` before running it. Choose one
engine. The default launches a new Jupyter kernel per notebook. The
in-process option uses a new worker for each notebook without kernel sockets.

```bash
python scripts/execute_notebooks.py
python scripts/execute_notebooks.py --engine inprocess
```

Add `--only 09_nested` to execute a single investigation. See
[verification](../VALIDATION.md) for the recorded engine, scope and results.
