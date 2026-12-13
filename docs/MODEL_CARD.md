# Model card — version 0.1

**Purpose:** teach and reproduce a complete retail forecasting workflow. The release ships synthetic results; real Rossmann evaluation requires user-provided files.

**Prediction unit:** one store on one calendar date. The target is nonnegative sales turnover. Default horizon: 42 days from one fixed information cutoff. No personally identifying data are required by the schema.

**Inputs:** known store metadata, planned opening and promotion flags, calendar information, and historical sales available before the forecast origin. Actual future customer counts and future sales are excluded. Metadata are not versioned in the source format, so point-in-time availability is assumed and documented.

**Training:** two positive-sales baselines and three log-target supervised regressors; all known closures predict zero. Defaults are seeded, CPU-limited and configurable. A latest-row cap limits supervised fitting work without capping validation or historical lookup. Model choice is based exclusively on pooled development predictions.

**Evaluation:** expanding calendar folds plus a reserved last horizon. Reports include absolute and relative error, subgroup counts, signed bias and exploratory band coverage. The test CSV has no labels and receives no accuracy claim. Synthetic release scores are recorded in reports/demo, and the actual verification scope is in VALIDATION.md.

**Intended uses:** learning, portfolio demonstrations, reproducible offline experiments, and proposing forecasting improvements for review.

**Unsupported claims:** production readiness, real-data benchmark superiority, optimal business decisions, guaranteed temporal coverage, causal promotional effects, fairness certification, or generalization to stores with no history. This dataset has no demographic fields; absence of such fields does not itself establish equitable business outcomes.

**Operational assumptions:** supplied future promotion/opening plans are accurate; missing Open is treated as open; known closures override the model; history ends at the saved cutoff. The prediction API rejects past dates and forecasts beyond the configured horizon. Refit with newly observed labels to advance that cutoff.

**Drift:** monitor errors when labels arrive, opening-plan mismatches, missingness, unseen stores, feature ranges, slice bias and interval coverage. If production feedback drives a redesign, allocate a fresh future evaluation window. No automatic deployment or retraining service is included.

**Reproducibility:** configs, fixed seeds, input/output hashes and dependency versions are recorded per run. Results need not be bit-identical across operating systems or numerical-library builds. Serialized artifacts use joblib/pickle and must only be loaded from trusted sources with compatible versions.
