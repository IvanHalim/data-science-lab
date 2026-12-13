# Release verification — v0.1.0

Verified on 2026-12-13 with Python 3.12.16 in a Linux environment. Direct package versions are recorded in `requirements-tested.txt`; each generated experiment also records its numerical dependencies.

| Check | Result |
| --- | --- |
| Automated test suite | **35 passed** |
| Ruff lint checks | Passed for package, tests and execution script |
| Python compilation | Passed |
| Wheel build | Passed |
| Installed-wheel smoke experiment | Passed in a separate import directory using the built wheel, not the editable source |
| Notebook execution | **8 of 8 passed; 44 code cells executed; 8 figure outputs captured; no error outputs** |
| Notebook format validation | Passed for every notebook |
| Complete synthetic CLI run | Passed with all five model families and three development folds |
| Model artifact round trip | Reloaded predictions match saved predictions |
| Submission contract | Unique input Ids and original row ordering preserved; finite nonnegative Sales; closures are zero |
| Report inspection | Generated overview plot visually inspected; report embeds its assets |

## Meaningful properties checked

- Zero actual sales are excluded entirely from RMSPE. An all-zero slice returns an undefined score, not a perfect one.
- Bad targets, duplicate daily or store keys, future test labels, and inconsistent weekdays are rejected.
- Training/validation boundaries and reserved holdout windows follow calendar dates.
- Changing prediction-row Sales or Customers cannot change engineered features or predictions.
- Changing history labels after a feature's permitted source date cannot change that feature.
- Removing a calendar source date creates a missing lag instead of substituting a neighboring row.
- The last day of a six-week block can use the origin's latest observed label, and never a later label.
- All five model families handle unseen store identifiers and produce finite nonnegative predictions.
- Past dates and dates beyond the configured horizon are rejected by the forecast API.
- Mutating final holdout targets cannot change the development ranking or chosen model.
- Serialized artifacts reload consistently, and run output hashes match their actual files.
- Empirical residual bands have ordered, nonnegative endpoints and collapse to zero for known closures.

## Synthetic reference result

The bundled `reports/demo/` run used 12 generated stores, 730 training calendar days, a 42-day horizon, three development folds and seed 42. Ridge was selected with pooled development RMSPE **0.08550**. Its final holdout RMSPE was **0.08631** and MAE **529.21**. The nominal 90% exploratory residual band covered **87.99%** of positive-sales holdout rows.

These figures describe the seeded artificial dataset only. The generator omits many real retail complexities. They do not establish real Rossmann accuracy or a Kaggle leaderboard position. Notebook experiments use their own explicitly stated lighter configuration and can produce different numbers.

## Notebook execution environment

This host blocks local socket binding. The release therefore executed each notebook in a fresh subprocess using `ipykernel.inprocess`, with real IPython execution, captured rich displays, inline figures and failure-on-error behavior:

```bash
python scripts/execute_notebooks.py --engine inprocess
```

The script also provides the usual nbclient/Jupyter execution route and optional IPC transport. Those socket-based routes could not start on this host. JupyterLab's browser interface was not exercised here. The notebook files are standard nbformat 4 documents.

## Scope limits

- Official Kaggle files were not acquired or used; the original CSV contract is supported, but a full real-data benchmark remains to be run by the user.
- Python 3.11 compatibility is declared and included in the provided CI matrix; this local verification used Python 3.12 only. CI was supplied, not run on GitHub.
- No live competition submission, external publication, Git push or production deployment was performed.
- Ordinary code/model timing depends on hardware and numerical-library versions. Exact cross-platform bitwise reproducibility is not guaranteed.
- The ZIP omits generated joblib binaries; running the documented command creates them. The bundled run manifest retains their hashes as part of the original run record.
