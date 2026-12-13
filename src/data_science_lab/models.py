"""Two baselines and three sklearn model families behind one forecast interface."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .config import MODEL_NAMES, ExperimentConfig
from .features import CATEGORICAL, make_features


class ForecastModel:
    def __init__(self, name="hist_boosting", config=None):
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        self.name = name
        self.config = config or ExperimentConfig()

    def fit(self, history, features=None):
        h = history.reset_index(drop=True)
        if h.empty or not {"Store", "Date", "Sales", "Open"}.issubset(h.columns):
            raise ValueError("fit requires nonempty labeled historical rows")
        if h.duplicated(["Store", "Date"]).any():
            raise ValueError("Duplicate Store/Date in training data")
        sales = h.Sales.to_numpy(dtype=float)
        if not np.isfinite(sales).all() or (sales < 0).any():
            raise ValueError("Training sales must be finite and nonnegative")
        self.cutoff_ = pd.Timestamp(h.Date.max())
        self.history_ = h[["Store", "Date", "Sales"]].copy()
        positive = (h.Sales > 0) & h.Open.fillna(1).ne(0)
        if not positive.any():
            raise ValueError("No positive, open-store sales to train on")
        self.store_means_ = h.loc[positive].groupby("Store").Sales.mean()
        self.global_mean_ = float(h.loc[positive, "Sales"].mean())
        self.available_rows_ = int(positive.sum())
        self.trained_rows_ = self.available_rows_
        if self.name in ("store_mean", "seasonal_naive"):
            return self
        x = (
            make_features(h, h, self.config.horizon_days)
            if features is None
            else features.reset_index(drop=True)
        )
        if len(x) != len(h):
            raise ValueError("Precomputed training features do not align with history")
        # Cap the supervised sample by most recent rows; retain ALL historical
        # labels for safe lag construction. Row caps never remove validation rows.
        indices = h.loc[positive].sort_values(["Date", "Store"]).index.to_numpy()
        if self.config.max_training_rows is not None:
            indices = indices[-self.config.max_training_rows :]
        self.trained_rows_ = len(indices)
        params = dict(self.config.model_params.get(self.name, {}))
        numeric = [c for c in x if c not in CATEGORICAL]
        if self.name == "hist_boosting":
            # Store has >255 levels in the real data. Omit its raw identifier
            # here; numeric historical sales carry store scale. Small categorical
            # metadata are encoded and explicitly treated as categorical.
            categorical = [c for c in CATEGORICAL if c != "Store"]
            prep = ColumnTransformer(
                [
                    ("numeric", "passthrough", numeric),
                    (
                        "categorical",
                        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
                        categorical,
                    ),
                ]
            )
            options = {
                "learning_rate": 0.07,
                "max_iter": 140,
                "max_leaf_nodes": 23,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
            }
            options.update(params)
            estimator = HistGradientBoostingRegressor(
                **options,
                early_stopping=False,
                categorical_features=[False] * len(numeric) + [True] * len(categorical),
                random_state=self.config.seed,
            )
        else:
            prep = ColumnTransformer(
                [
                    (
                        "numeric",
                        Pipeline(
                            [
                                (
                                    "impute",
                                    SimpleImputer(
                                        strategy="median",
                                        add_indicator=True,
                                        keep_empty_features=True,
                                    ),
                                ),
                                ("scale", StandardScaler()),
                            ]
                        ),
                        numeric,
                    ),
                    (
                        "categorical",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                        CATEGORICAL,
                    ),
                ],
                sparse_threshold=1.0,
            )
            if self.name == "ridge":
                estimator = Ridge(alpha=params.get("alpha", 20.0), solver="lsqr", tol=1e-5)
            else:
                options = {
                    "n_estimators": 70,
                    "max_depth": 14,
                    "min_samples_leaf": 8,
                    "max_features": 0.8,
                    "max_samples": 0.8,
                }
                options.update(params)
                estimator = RandomForestRegressor(
                    **options, random_state=self.config.seed, n_jobs=self.config.n_jobs
                )
        self.pipeline_ = Pipeline([("preprocess", prep), ("model", estimator)])
        with threadpool_limits(limits=self.config.n_jobs):
            self.pipeline_.fit(x.iloc[indices], np.log1p(h.Sales.iloc[indices].to_numpy()))
        self.feature_names_ = list(x.columns)
        return self

    def _validate_forecast(self, rows):
        if not hasattr(self, "cutoff_"):
            raise ValueError("Fit the model before predicting")
        if rows.empty:
            raise ValueError("Cannot predict an empty frame")
        dates = pd.to_datetime(rows.Date)
        if dates.min() <= self.cutoff_:
            raise ValueError("Forecast dates must be strictly after the fitted cutoff")
        if dates.max() > self.cutoff_ + pd.Timedelta(days=self.config.horizon_days):
            raise ValueError("Forecast exceeds the configured horizon; refit at a later origin")

    def predict_from_features(self, x):
        """Predict engineered rows; used for development-set diagnostics only.

        Call predict(raw_rows) in deployment, which checks dates and builds history.
        """
        if self.name in ("store_mean", "seasonal_naive"):
            raise ValueError("Feature-matrix diagnostics apply to the learned models")
        with threadpool_limits(limits=self.config.n_jobs):
            log_pred = self.pipeline_.predict(x)
        with np.errstate(over="raise", invalid="raise"):
            pred = np.maximum(0, np.expm1(log_pred))
        pred[np.asarray(x.Open == 0)] = 0
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite model predictions")
        return pred

    def predict(self, rows, features=None):
        self._validate_forecast(rows)
        if self.name == "store_mean":
            pred = rows.Store.map(self.store_means_).fillna(self.global_mean_).to_numpy(dtype=float)
        else:
            x = (
                make_features(rows, self.history_, self.config.horizon_days)
                if features is None
                else features
            )
            if len(x) != len(rows):
                raise ValueError("Precomputed prediction features do not align")
            if self.name == "seasonal_naive":
                fallback = (
                    rows.Store.map(self.store_means_)
                    .fillna(self.global_mean_)
                    .to_numpy(dtype=float)
                )
                lagged = x.sales_lag.to_numpy(dtype=float)
                pred = np.where(np.isfinite(lagged) & (lagged > 0), lagged, fallback)
            else:
                pred = self.predict_from_features(x)
        pred[np.asarray(rows.Open == 0)] = 0
        return np.maximum(0, pred)
