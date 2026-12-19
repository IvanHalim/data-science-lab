# Historical verification · Data Science Lab 0.2.0

This record describes the v0.2 release only. See [current verification](../VALIDATION.md) for v0.3.

Verified on 2026-12-14 in the existing checkout on macOS arm64, Python 3.12.16. The repository began at commit `1dd1aef` with no working-tree changes. The original three test modules produced **35 passing tests** before legacy source edits. The v0.2 suite retains those tests.

**All bundled measurements are synthetic. Real Rossmann performance was not measured.** The only supplied train/test/store CSV set was `data/demo`. No credentials, restricted data, network model training, external publishing or competition submissions were used. See [data instructions](DATA.md) for running on official files.

## Checks performed

| Check | Observed outcome |
| --- | --- |
| `python -m pytest -q` | **65 passed** including all legacy cases |
| `python -m ruff check src tests scripts` and `python -m ruff format --check src tests scripts` | Passed |
| `python -m pip check` | No broken requirements |
| `python -m build --no-isolation` | Built sdist and wheel from that sdist using installed build tools |
| Editable install and separate wheel installation | Passed. Imported 0.2.0 from a temporary target outside the checkout, using the verified environment's dependencies |
| Wheel entry points | A fresh quick study reproduced `bounds.csv` byte for byte. Module `predict` reproduced all 504 legacy submission rows byte for byte |
| `python scripts/execute_notebooks.py --engine inprocess` | 12 independent subprocess kernels in 44.4 s. **83 of 83** code cells executed with outputs, 22 embedded PNGs, zero errors, zero stderr and zero skipped cells |
| Synthetic release evidence | Both run manifests record source and output SHA-256 values. The release packager validates those digests and every archive member against the package manifest |

The project CI runs pytest and Ruff. No separate type checker is configured. Local checks used Python 3.12 only. The default socket-based Jupyter engine and interactive JupyterLab UI were not exercised. During development the runner dropped parentless stream messages and notebook 11 used an optional styling dependency. Both issues were fixed before the successful complete run. Every saved notebook passed nbformat validation, sequential execution-count and synthetic provenance checks. See [tested versions](../requirements-tested.txt). Timings describe one machine and vary with simultaneous work and numerical libraries.

### Correctness checks

- Calendar dates, partial overlapping **training** windows, exact horizon offsets, missing dates, unknown opening status, unseen categories, explicit closure policy and bounded deterministic sampling.
- Changing labels after an origin cannot change that origin's design. Editing inner validation labels leaves earlier training examples, transformed inputs, fitted statistics and forecasts intact. Editing the first outer block leaves its earlier search and selection intact. Later searches can learn from newly observed labels.
- Paired forecast keys, aligned eligibility, pooled metrics, zero conventions, normalized inverse-square weights, objective inverses, clipping, seeded grids, trial failures, tie-breaking, undefined metrics and all-failed records.
- Hand-calculated pinball and interval scores, crossing repair, finite-rank boundary cases, sparse groups, open zeros, frozen fit IDs and separate calibration. Final-label mutation changes evaluation only. Calibration-label mutation can change both interval corrections and the history available at the later issue date.
- Cold-store exclusion from supervision, feature histories and fitted preprocessing. Replayed frozen scenarios with deliberately damaged inputs, outcome-only shifts and within-date promotion permutations.
- Cache identity across cutoffs, configurations, seeds and input changes. Model serialization, incompatible package and scikit-learn versions, original ID ordering, immutability of source CSVs and dynamic report horizons.

## Runs and measurements

The [quick reference](../reports/study/run_manifest.json) used the 12-store demo, 8,745 labeled records and a 42-day forecast. It allowed 12 historical origins at stride 21, a 3,000-key fit cap, one thread and 45 boosting iterations. Source train SHA-256 was `87bbbcfdb805856ae5a425b70d41ff0cc28b605436025ca15abcfa24247244c7`. [Exact dates](../reports/study/splits.csv) and [candidate records](../reports/study/trials.csv) are bundled.

| Run | Verification evidence |
| --- | --- |
| Quick, all tasks | 5.45 s in the bundled manifest. 24 inner fits, 2 outer assessments, 1,008 matched development rows per ordinary recipe and 864 positive outcomes. Pooled nested RMSPE 0.088196 |
| Frozen final block | Selected Ridge with penalty 2. Fit through 2014-10-08. Calibrated on 432 possibly-open rows through 2014-11-19. Final block through 2014-12-31 had 504 rows, 408 positive. RMSPE 0.088199 and MAE 536.83 |
| Interval diagnostics | Nominal 90%, finite rank 390, one final crossing. Calibrated coverage 83.82% and mean width 4,794.4 on 408 possibly-open rows. Coverage 23.28% under the 1.5× outcome stress |
| Full synthetic configuration | Completed in 59.3 s with 105 inner fits, four outer blocks, seven candidates and a 60,000-key cap. The thread limit was two with local OpenMP constrained to one. Same final dates as quick. This is a resource and workflow check |
| Separate stress generator | Completed all quick tasks in 5.7 s. Three calibration and ten final possibly-open zero outcomes. Final coverage 28.2% on the generator's already shifted data |
| Legacy `demo`, `run`, `predict` | Regenerated the original input files byte for byte. All five models, three folds, 7,560 development predictions. Selected Ridge, holdout RMSPE 0.086306, 504 finite nonnegative predictions in original ID order. Saved and reloaded predictions were identical |

The quick and legacy reports are bundled. Full and stress runs were separate local checks. Their scores share dates with the reference and are not additional independent tests. The legacy and study runs train on different histories. Small numerical changes from the old archived Ridge and random-forest scores occurred on this machine. Comparing the original implementation with the refactored one on the same machine gave identical predictions for all 7,560 development rows.

## Reproduce locally

Use an activated Python 3.12 environment from the repository root. The snapshot includes build, test and headless execution requirements. To use interactive JupyterLab follow the [notebook setup](../notebooks/README.md).

```bash
python -m pip install -r requirements-tested.txt
python -m pip install --no-build-isolation -e .
python -m pip check
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python -m pytest -q
ds-lab demo --config configs/demo.json --output reports/verify-demo
ds-lab predict --artifact reports/verify-demo/model.joblib --data reports/verify-demo/demo-data --output reports/replay.csv
ds-lab study --data data/demo --config configs/study_quick.json --output reports/verify-quick
ds-lab study --data data/demo --config configs/study_full.json --output reports/verify-full
ds-lab generate-demo --scenario stress --output reports/verify-stress-input
ds-lab study --data reports/verify-stress-input --output reports/verify-stress
unset DSLAB_DATA_DIR
python scripts/execute_notebooks.py --engine inprocess
python -m build --no-isolation
```

The verification host used `LOKY_MAX_CPU_COUNT=1`, `OMP_NUM_THREADS=1` and writable temporary Matplotlib, IPython and Jupyter configuration directories. Notebook execution replaces saved outputs. Run studies in new directories. Reproduction does not require equal timings or a particular winning recipe.

## Release contents

`python scripts/package_release.py` checks evidence and creates `Data_Science_Lab_v0.2.zip` and `PACKAGE_MANIFEST.json`. Use it after reviewing synthetic outputs. It packages source, tests, configurations, synthetic CSVs, reference reports, executed notebooks, documentation, dependency snapshot and license. The manifest hashes the payload excluding itself. The generated local legacy model is omitted and its hash is separately labeled under `excluded_local_artifacts`. The ZIP excludes Git metadata, credential files, environments, caches, built distributions, user runs and restricted raw CSVs.
