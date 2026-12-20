# Verification · Data Science Lab 0.4.0

20 December 2026, Jakarta. Python 3.12.16 on macOS arm64. The checkout began clean at v0.3.0, `9d4272decc2483865273b861a861f563c41faa08`. See the [dependency snapshot](requirements-tested.txt), [historical verification](docs/VALIDATION_0_3.md) and [locked protocol](docs/ACTIVITY_PROTOCOL.md).

## Evidence and decisions

- **Implementation complete.** The point, distribution, calibration and replay paths run locally. The fixtures test implementation behavior only.
- **Retrospective real-data study executed.** The UCI cohort and target were unchanged. The 28 October–8 December 2011 block informed this redesign. All v0.4 UCI findings are retrospective.
- **Fresh validation completed on an external panel.** No later complete UCI observations were available. The [Zenodo product case](docs/EXTERNAL_DATA.md) supplied a previously unused chronological assessment, 20 November–31 December 2017. The protocol was fixed before viewing assessment outcomes. One full external comparison ran after the UCI and synthetic checks. Subsequent replays reuse its saved predictions.
- **Predictive improvement demonstrated against seasonal naive on these two blocks.** Mixture median all-day and positive-day MAE fell. Absolute bias increased. Other controls did better on the external panel. **General calibration improvement unconfirmed.** Local corrections helped UK direct quantiles but failed the mixture criteria. Future UK performance remains unconfirmed. Read the [measured tradeoffs](reports/activity/findings.md).

## Reproduction

Use an empty destination for every new study and replay. The [README](README.md#refit-the-recorded-studies) contains the official acquisition and preparation commands. The raw UCI and Zenodo sources and the complete daily panels stay local. Reuse verified preparations when present.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,notebooks,retail]'
export OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
unset DSLAB_DATA_DIR
python -m pip check
python -m pytest -q
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
ds-lab rescore --data reports/retail --output reports/replay-retail
ds-lab rescore --data reports/activity --output reports/replay-activity
ds-lab rescore --data reports/external --output reports/replay-external
ds-lab study --source retail --data data/derived/uci --config configs/retail_full.json --output reports/verify-retail
ds-lab study --source activity --data data/derived/uci --config configs/activity_quick.json --output reports/check-activity
ds-lab study --source activity --data data/derived/uci --config configs/activity_full.json --output reports/verify-activity
ds-lab study --source external --data data/derived/zenodo --config configs/activity_full.json --output reports/verify-external
ds-lab study --data data/demo --config configs/study_quick.json --output reports/verify-study
ds-lab demo --config configs/demo.json --output reports/verify-demo
ds-lab run --config configs/demo.json --data data/demo --output reports/verify-run
ds-lab predict --artifact reports/verify-demo/model.joblib --data data/demo --output reports/reloaded.csv
python scripts/execute_notebooks.py --engine inprocess
python -m build
python scripts/package_release.py
```

The notebook command overwrites saved outputs. Use a copy to preserve the originals. The four study commands that use derived data are optional for offline replay. The reference outputs live in `reports/activity` and `reports/external`. The example commands write elsewhere to preserve the evidence.

## Baseline and boundaries

Before edits, 82 tests passed in 15.50 seconds and all seven v0.3 replay tables matched byte for byte. A new full v0.3 run on the verified UCI input took 10.6 seconds and reproduced the forecasts, scores, bounds and selections. The [historical manifest](reports/retail/run_manifest.json) retained SHA-256 `fdaed6ff7c63f6ce6274ed918d51073328801fec9b49323940410f80a634763f`. The daily UCI input retained SHA-256 `2f378fe14bd29e094e0325a789f4bfeea2bc0d51f793f7618cdbd7a69eea7626`.

All 14,700 common point predictions, 1,680 shared quantile triples and both pooled rank corrections matched exactly across the full v0.3 and v0.4 UCI runs after matching keys, outcomes and fit dates. Model IDs change with the experiment contract. The pre-clipping trace confirmed a learned zero median. A separate check of the original fitted booster found the same 80 zero-update trees. On the full UCI refit we matched internal split column 5 against the original design after the estimator reordered features. It matched TimeYears. Every tree used the same threshold and both resulting leaves had a majority of zero labels.

The protocol SHA-256 was `fbe35127455c9e3772759441f81d43c0e6316da9599ba0ffbfc347094e13b821` and the full config SHA-256 was `1c7c2bf6c03917d72751c429b9ed4f3abe1aa1484d2c3ae2a8384ebcc473898d`. Both were checked again before external evaluation. No changes to the locked experiment or comparison rules were needed. See the [UCI](reports/activity/run_manifest.json) and [product](reports/external/run_manifest.json) run manifests for per-file source hashes, software versions, training populations, identities, support and component fallbacks.

## Compute

One thread per estimator, seed 42. Full studies each used 28 historical origins at stride 14, at most 12,000 keys per fit, 80 boosting iterations and six nested search candidates. Each included 60 candidate-fold fits. Timing includes CSV and report generation, excluding the last manifest write. Fit time includes learned preprocessing. Peak RSS is the process high-water mark including imports.

| Study | Completed / attempted fits | Failures | Fit seconds | Prediction seconds | Elapsed seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrospective UCI full | 193 / 193 | 0 | 20.76 | 0.69 | 23.74 | 254.2 |
| External products full | 193 / 193 | 0 | 31.01 | 0.70 | 34.07 | 253.9 |

The quick UCI fit and scoring smoke run completed 105 fits in 4.4 seconds with peak RSS of 189.1 MiB. It used 30 iterations, a 3,000-key cap, two outer origins and four search candidates. Its results did not select the full configuration. The separate Zenodo acquisition took 22.26 seconds and preparation 0.88 seconds, with peak RSS 444.36 MiB. The existing UCI preparation was reused.

## Regression and learning checks

- **105 tests passed** in 16.42 seconds. The 23 new cases cover prefix selection and external aggregation, probability boundaries, point masses, continuous quantiles, class degeneracy and support counts, temporal mutations, frozen preprocessing, cache identity, matched denominators, calibration ranks, sparse fallbacks and replay integrity. A deliberately extreme synthetic calibration jump overflowed a legacy Ridge exponential. The mutation test uses a smaller jump that still forces correction changes and leaves fitted components fixed. No real run encountered that overflow.
- Ruff lint and formatting passed on 49 Python files. Editable installation passed dependency checks. Quick and full offline replay matched all 14 tables each. Historical replay matched all seven. Byte matches describe this environment. Refit comparisons on another platform should check keys, cutoffs and outcomes exactly before comparing numeric forecasts with explicit tolerances and investigating any ranking changes. Runtime fields vary between runs.
- Both new notebooks ran independently with fresh in-process kernels. The full set of 16 notebooks then ran in isolated workers on a copy in 49.1 seconds. All 118 code cells executed, with 30 PNG outputs and no errors or stderr. Notebook format validation passed. No source downloads or full study fits were required.

## Build, installation and release checks

Built a source distribution and wheel with `python -m build --no-isolation` using the installed build tools. Installed the wheel into a new Python 3.12 virtual environment with pre-provisioned runtime dependencies and no prior lab installation. The build, install and replay ran without fetching dependencies. No optional workbook reader was present in the clean environment.

```bash
python -m build --no-isolation
python3.12 -m venv /tmp/dslab-wheel
/tmp/dslab-wheel/bin/python -m pip install dist/data_science_lab-0.4.0-py3-none-any.whl
/tmp/dslab-wheel/bin/python -m pip check
/tmp/dslab-wheel/bin/ds-lab rescore --data reports/activity --output reports/verify-wheel
```

The wheel passed dependency checks and reconstructed all 35 tables across the original UCI study and the two current panels. The demo, explicit run and prediction reload matched the 504 historical synthetic predictions byte for byte. The quick synthetic study also reproduced its saved point predictions exactly. No competition submission was sent.

The ZIP contains 209 allowlisted files plus `PACKAGE_MANIFEST.json`. Verified CRCs, unique relative paths, manifest membership and file hashes, and checked 258 local link targets in Markdown, notebook and HTML files after extraction. All 35 replay tables also matched from the extracted source tree. It excludes raw and full derived inputs, credentials, environments, model binaries, caches, Git metadata and build outputs. Historical demo, store and UCI evidence is pinned by manifest digest. The [UCI](docs/RETAIL_DATA.md) and [Zenodo](docs/EXTERNAL_DATA.md) credits and transformations accompany the permitted assessment derivatives.

Python 3.11, other operating systems, interactive JupyterLab and socket-based kernels were outside this local verification. Training and inference times depend on the environment. The ZIP is intended for offline reading and replay after dependency installation.
