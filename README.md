# Data Science Lab · v0.2

**How far can a sales forecast reach from a single information cutoff?** This project follows daily store sales from raw CSVs to an audited forecast. It includes a five-model baseline, a study of model selection and uncertainty, and [12 executed notebooks](notebooks/README.md) with worked examples.

**All bundled data and results are synthetic. Real Rossmann performance has not been measured.** The project runs locally on CPU. The demo needs no account, GPU, downloads of competition data or external service.

[Study findings](reports/study/findings.md) · [Offline report](reports/study/report.html) · [Methodology](docs/METHODS.md) · [Verification](VALIDATION.md)

## Run the study

Use Python 3.11 or 3.12 from the checkout or extracted ZIP. The following commands use a Unix shell. On Windows activate with `.venv\Scripts\Activate.ps1`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks,dev]'
ds-lab study --data data/demo --config configs/study_quick.json --output reports/my-study
```

Open `reports/my-study/report.html` locally. Use a new or empty directory for each study. For the CLI alone install `python -m pip install -e .`. The equivalent module entry point is `python -m data_science_lab`. An [environment snapshot](requirements-tested.txt) records tested package versions.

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

## Use official data

Follow [acquisition and validation instructions](docs/DATA.md) to place the official files in `data/raw/rossmann/`, then run from the project root.

```bash
ds-lab audit --data data/raw/rossmann
ds-lab study --data data/raw/rossmann --config configs/study_quick.json --output reports/rossmann-study
ds-lab run --data data/raw/rossmann --config configs/rossmann.json --output reports/rossmann-forecast
```

The study evaluates historical labels. The original forecasting run also writes `submission.csv` for the unlabeled future. No command submits it. Full-panel runs can need several GB of memory and produce large prediction tables. Real observations and any outputs derived from them should stay local.

## Find the evidence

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

Start `python -m jupyterlab` and follow the [notebook guide](notebooks/README.md). Chapters 00–07 rehearse the original process on earlier dates. Chapters 08–11 cover paired comparisons, nested search, calibration and distribution shifts. For external data set `DSLAB_DATA_DIR` explicitly. Notebook runs use at most 12 stores and overwrite saved outputs.

```bash
python -m pytest -q
python -m ruff check src tests scripts
python scripts/execute_notebooks.py --engine inprocess
python -m build
```

The in-process executor uses one fresh IPython kernel per worker without kernel sockets. Omit the engine option to use Jupyter kernels. [Verification](VALIDATION.md) records the tested environment, release checks and limits.

[Model card](docs/MODEL_CARD.md) · [Further exercises](docs/EXTENSIONS.md) · [Changes](CHANGELOG.md) · [MIT license](LICENSE)
