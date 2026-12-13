# Data Science Lab

**A complete applied data-science investigation, beginning with retail sales forecasting.**

Explore data, define an honest forecast experiment, build features, compare models, inspect mistakes, and produce a reproducible prediction file. This v0.1 focuses on a single substantial Rossmann-style case study. The notebooks explain the reasoning and mathematics; reusable Python modules run the same workflow from the terminal.

![Synthetic demonstration report](reports/demo/overview.png)

**Included CSVs and precomputed results are synthetic.** Official Rossmann observations are not redistributed. Download your own competition files to run the real case study. No real-data accuracy, leaderboard placement, or live submission is claimed.

## Start here

Use Python 3.11 or 3.12 in a virtual environment. From this project's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks,dev]'
python -m data_science_lab demo --output reports/my-demo
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`. If needed, use `py -3.12` to create the environment. The project needs no GPU, API key, external service or Docker for its synthetic demo. Dependencies must be installed once. Open `reports/my-demo/report.html` directly in a browser.

For core CLI use only: `python -m pip install -e .`. Start notebooks with `python -m jupyterlab`; select your virtual environment's Python kernel. The eight notebooks run independently, in numeric order for learning. Their included outputs were executed on synthetic data. [VALIDATION.md](VALIDATION.md) records verification and limitations.

## What you learn

| Notebook | Investigation |
| --- | --- |
| [00 — Orientation](notebooks/00_orientation.ipynb) | Problem framing, prediction contract, project structure and reproducibility |
| [01 — Data quality and EDA](notebooks/01_data_quality_and_eda.ipynb) | Missingness, closures, target distributions, seasonality and descriptive promotion analysis |
| [02 — Validation and baselines](notebooks/02_validation_and_baselines.ipynb) | RMSPE, calendar splits, fixed origins, store means and seasonal forecasts |
| [03 — Feature engineering](notebooks/03_feature_engineering.ipynb) | Calendar-aligned lags, rolling windows, information boundaries and executable leakage checks |
| [04 — Models and tuning](notebooks/04_models_and_tuning.ipynb) | Regularized linear regression, random forests, gradient boosting and development-only search |
| [05 — Error analysis](notebooks/05_error_analysis.ipynb) | Slice metrics, horizon effects, residuals and permutation sensitivity |
| [06 — Uncertainty and decisions](notebooks/06_uncertainty_and_decisions.ipynb) | Empirical error bands, coverage, drift and what forecasts can support |
| [07 — End to end](notebooks/07_end_to_end.ipynb) | One final holdout, artifact reload, input hashes and Kaggle-format submission |

Core workflow: audited CSVs → development rolling folds → model selection → final holdout → full-history refit → forecast and report.

## Run the real Rossmann case study

1. Visit the [official competition](https://www.kaggle.com/competitions/rossmann-store-sales), sign in and accept the applicable rules if required.
2. Download and extract `train.csv`, `test.csv`, and `store.csv` into `data/raw/rossmann/`. `sample_submission.csv` is optional.
3. Run:

```bash
python -m data_science_lab audit --data data/raw/rossmann
python -m data_science_lab run --data data/raw/rossmann --config configs/rossmann.json --output reports/rossmann-run
```

The real-data configuration uses two CPU threads and caps learned-model fitting at the most recent 300,000 positive-sales rows while retaining all earlier history for features. Every validation row is scored. Set `max_training_rows` to `null` to fit all eligible rows. This is a resource choice, not a claimed optimal configuration. Large real-data forests can take appreciably longer and require several GB of RAM. For a lighter first run, use `store_mean`, `seasonal_naive`, `ridge`, and `hist_boosting` in the config.

For notebooks, set `DSLAB_DATA_DIR` to your real data directory before starting Jupyter. Notebook comparisons use a clearly labeled, deterministic subset of at most 12 stores to keep interactive work manageable. CLI runs use every store. See [data instructions](docs/DATA.md).

## What is implemented

- Schema, key, date, target, closure and metadata checks; a machine-readable data-quality report.
- A reserved final horizon plus three nonoverlapping development horizons by default.
- Calendar and store metadata; 42/49/56-day sales lags and trailing summaries shifted 42 days for a six-week forecast.
- `store_mean`, `seasonal_naive`, `ridge`, `random_forest`, and `hist_boosting` models.
- Fold-local preprocessing, explicit missing-value handling, fixed seeds, CPU limits and optional fit-row caps.
- Pooled RMSPE selection, fold variation, MAE, RMSE, WAPE, signed bias, and error slices.
- Empirical rolling-error bands with explicit limits on coverage claims.
- A standalone HTML report, plots, findings, CSV predictions, input/output hashes and a reloadable local model.

The histogram booster excludes the raw Store ID, which exceeds its categorical cardinality limit on real Rossmann data. It retains store metadata and historical sales features. Ridge and random forest use sparse one-hot store identifiers. This is a documented modelling tradeoff, not identical feature representations across families.

## Output guide

| File in a run directory | Meaning |
| --- | --- |
| `report.html`, `overview.png`, `findings.md` | Human-readable results and limitations |
| `model_comparison.csv`, `fold_scores.csv` | Development-only ranking and fold variation |
| `oof_predictions.csv` | Every development prediction, model, origin and horizon day |
| `development_error_slices.csv` | Diagnostics available for model improvement |
| `holdout_metrics.json`, `holdout_predictions.csv`, `holdout_error_slices.csv` | Final evaluation after selecting a recipe |
| `submission.csv` | Exactly `Id,Sales`, preserving the input test row order |
| `forecast_with_bands.csv` | Forecast context and exploratory uncertainty bounds |
| `data_audit.json`, `config.json`, `run_manifest.json` | Data checks, settings, versions, SHA-256 hashes and cutoffs |
| `model.joblib` | Fitted deployment model and empirical error-band object |

The bundled `reports/demo/` contains a completed synthetic demonstration. Generated model binaries are omitted from the ZIP to keep it portable; running the command regenerates them. The original manifest identifies all generated outputs, including that omitted artifact. Standard output filenames are overwritten when rerunning into the same directory; use a new directory for each experiment you want to preserve.

```bash
python -m data_science_lab predict --artifact reports/my-demo/model.joblib --data reports/my-demo/demo-data --output reports/reloaded.csv
python -m pytest -q
python -m ruff check src tests scripts
python scripts/execute_notebooks.py
```

On a host that disallows local kernel sockets, use `python scripts/execute_notebooks.py --engine inprocess`.
That mode executes each notebook in a fresh subprocess with an IPython kernel and captures real cell outputs and figures. The ordinary Jupyter runner remains the default.

Only load joblib files you created or trust. Keep the same dependency versions when reloading serialized models. `requirements-tested.txt` records the release environment; broad compatible ranges are in `pyproject.toml`.

## Methodological boundaries

`Customers`, future sales, and target-derived full-data averages never enter the feature matrix. No labels inside a forecast block are used to predict later rows in that block. Known closures produce zero. Missing opening status is explicitly assumed open and gets a missingness flag. Static store metadata and supplied future calendar/promotion plans are assumed available at prediction time.

RMSPE excludes zero actual sales; it is undefined for an all-zero slice. The learned models train on positive sales with a log-transformed target. This objective is useful but does not exactly optimize RMSPE or guarantee a calibrated arithmetic mean. Prediction intervals are exploratory rolling residual bands, with no IID coverage guarantee. Promotion relationships are descriptive/predictive, not estimates of causal discount effectiveness.

See [METHODS.md](docs/METHODS.md), [DATA.md](docs/DATA.md), [MODEL_CARD.md](docs/MODEL_CARD.md), and [EXTENSIONS.md](docs/EXTENSIONS.md). The code is MIT licensed; external datasets retain their own terms.
