# Verification · Data Science Lab 0.3.0

Verified locally on 20 December 2026 in Jakarta on macOS arm64, Python 3.12.16. The reviewed v0.2 merge `fec83b3fabf37c3f4c0cce39bea6872f39655c36` and its development parent `a7877a3` had identical trees. The [run manifest](reports/retail/run_manifest.json) records the checkout base, current source hashes, configuration and software versions for the real run. The [v0.2 verification record](docs/VALIDATION_0_2.md) refers only to that earlier release.

**Implementation verified. Real-data study executed. Predictive gains were mixed.** On 420 final country-days, seasonal naive had the lowest all-day MAE. Training on eligible zeros increased fixed Ridge MAE. It brought calibrated coverage closer to 90% but increased interval score. Read the [case findings](reports/retail/findings.md) for the UK concentration, weak upper tail and development variation. Real Rossmann performance remains unmeasured. There was no competition submission or publication.

## Checks

| Check | Observed result |
| --- | --- |
| Baseline before source edits | 65 tests passed. |
| Full suite | **82 passed** in 11.69 seconds, including the original 65 and 17 additional tests. A first pass exposed a hardcoded stress-generator version. Newly generated stress metadata now uses the installed version. |
| Ruff checks and format | Passed across 39 Python files. |
| Environment | Editable install and clean wheel install passed `pip check`. See the [direct dependency snapshot](requirements-tested.txt). |
| Source and wheel builds | Built sdist and wheel from that sdist using `python -m build --no-isolation`. Verified packaged Python files against the checkout. |
| Clean installation | Installed the wheel outside the checkout into a fresh environment with base dependencies only. No python-calamine or notebook packages. The installed CLI reproduced both UCI forecast CSVs byte for byte from the prepared panel. The installed CLI matched all seven replay tables. |
| Independent notebooks | `python scripts/execute_notebooks.py --engine inprocess` ran 14 fresh subprocess kernels in 44.5 seconds. All 98 code cells executed sequentially with outputs. 26 embedded PNGs, no errors or stderr outputs. All passed nbformat validation. Chapters 12–13 replay measured evidence and use separate synthetic examples. |
| Synthetic compatibility | The quick study reproduced all 20,496 development prediction rows and final interval metrics. Only the versioned model ID changed in the 504 calibration and 504 final records. Fresh wheel and editable runs agreed byte for byte on the new bounds. |
| Legacy commands | `demo` and `run` selected Ridge, with holdout RMSPE 0.086306. All 7,560 out-of-fold rows and 504 submission rows matched the old report. `predict` from a reloaded trusted artifact matched the saved submission. The clean wheel also ran the demo and module reload. |

The tests cover hand-summed lines, omitted days, overlap and duplicates, cohort changes under future mutations, pinned downloads, immutability, nondefault horizons, exact calendar gaps, unsupported features, population and objective compatibility, closure overrides, cache separation, temporal search, resource failures, frozen fit identity, crossing repair, finite ranks, suppressed subgroups, undefined ratios, calendar-block pairing, source and output hashes, and reload. Changing final outcomes left selection, forecasts, calibration and fixed-input bounds unchanged. Changing calibration labels could change the correction and the final history. Fixture outputs are test evidence only.

## Real-data evidence and costs

The [data card](docs/RETAIL_DATA.md) records source and license verification for Chen's [Online Retail II](https://doi.org/10.24432/C5CG6D). No official Rossmann files were supplied. The [acquisition and audit record](reports/retail/data_audit.json) includes the UTC retrieval time, both original SHA-256 values, sheet ranges and every country eligibility decision. Repeating preparation via the CLI yielded identical daily bytes and left raw hashes unchanged. The audit command reproduced the derived audit. All 14,700 saved point rows and 1,680 saved quantile rows joined to the prepared country-day labels exactly.

| Step | Elapsed | Process peak RSS | Scope |
| --- | ---: | ---: | --- |
| Official acquisition | 52.60 s | Unmeasured | 45,622,418 bytes, both digests checked |
| Full preparation | 12.39 s | 1,312 MiB | 1,067,371 lines, 7,370 selected country-days |
| Full reference | 10.86 s | 238 MiB | 60 search fits, 25 learned point fits and 6 quantile fits. 91 completed, zero failures |
| Quick workflow check | 1.70 s | 174 MiB | 45 fits, two outer origins, zero failures. Same final dates |

The full run used one numerical thread. Loading and audit took 0.044 seconds, feature work 0.491, estimator fitting including preprocessing 9.654, prediction 0.380 and scoring plus CSV and HTML generation 0.228. Bookkeeping and hashes account for remaining time. Elapsed time excludes interpreter startup and the final manifest write. Peak memory is the process lifetime high-water mark measured by `getrusage`, including imports. Acquisition was not memory-profiled. Machine load and versions affect timings.

The [protocol](docs/RETAIL_PROTOCOL.md) was fixed before model comparison. Repeating it after the stress metadata fix left forecasts, splits, selections and all scores identical. The trial and fit logs matched apart from runtime. Repeats and the quick profile are reproducibility checks on already exposed dates. No recipe or calibration rule was revised using final outcomes.

## Reproduction and delivery

In a fresh Python 3.12 environment, use these commands from the repository root. For a fresh download and measurement follow the [UCI procedure](docs/RETAIL_DATA.md#reproduce-from-the-project-root). Skip acquisition and preparation when reusing verified inputs.

```bash
python -m pip install -r requirements-tested.txt
python -m pip install --no-build-isolation -e .
python -m pip check
export OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
python -m pytest -q
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
ds-lab rescore --data reports/retail --output reports/replay
ds-lab study --data data/demo --config configs/study_quick.json --output reports/verify-study
ds-lab demo --config configs/demo.json --output reports/verify-demo
ds-lab run --config configs/demo.json --data data/demo --output reports/verify-run
ds-lab predict --artifact reports/verify-demo/model.joblib --data data/demo --output reports/reloaded.csv
unset DSLAB_DATA_DIR
python scripts/execute_notebooks.py --engine inprocess
python -m build --no-isolation
python scripts/package_release.py
```

Use new output directories. Notebook execution replaces saved outputs. Local verification used writable temporary Matplotlib, IPython and Jupyter directories. The optional interactive UI, socket kernels, other platforms and Python 3.11 were not tested locally.

The release packager verifies the pinned historical manifests and original evidence, the UCI source credit, configuration, source-file digests and run outputs. It checks all archive members against `PACKAGE_MANIFEST.json` and tests CRCs. The ZIP contains the report, case write-up, forecasts, evaluation labels and diagnostics. It excludes raw and derived input datasets, private data, model binaries, package distributions, caches, environments and Git metadata. MIT covers the code. The [data attribution and changes](docs/RETAIL_DATA.md#source-and-credit) accompany the permitted UCI derivatives.
