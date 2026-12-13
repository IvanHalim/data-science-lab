"""Small, serializable experiment configurations."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

MODEL_NAMES = ("store_mean", "seasonal_naive", "ridge", "random_forest", "hist_boosting")
PARAMETERS = {
    "store_mean": set(),
    "seasonal_naive": set(),
    "ridge": {"alpha"},
    "random_forest": {
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "max_features",
        "max_samples",
    },
    "hist_boosting": {
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
        "min_samples_leaf",
        "l2_regularization",
    },
}


@dataclass(frozen=True)
class ExperimentConfig:
    horizon_days: int = 42
    n_splits: int = 3
    min_train_days: int = 180
    models: tuple[str, ...] = MODEL_NAMES
    seed: int = 42
    n_jobs: int = 1
    max_training_rows: int | None = 300_000
    interval_alpha: float = 0.1
    model_params: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "models", tuple(self.models))
        for key in ("horizon_days", "n_splits", "min_train_days", "n_jobs"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.max_training_rows is not None and (
            not isinstance(self.max_training_rows, int)
            or isinstance(self.max_training_rows, bool)
            or self.max_training_rows < 1
        ):
            raise ValueError("max_training_rows must be positive or null")
        if not 0 < self.interval_alpha < 1:
            raise ValueError("interval_alpha must be between 0 and 1")
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError("models must contain unique model names")
        if set(self.models) - set(MODEL_NAMES):
            raise ValueError(f"Supported models: {MODEL_NAMES}")
        if set(self.model_params) - set(MODEL_NAMES):
            raise ValueError("Unknown model in model_params")
        for model, params in self.model_params.items():
            if set(params) - PARAMETERS[model]:
                raise ValueError(
                    f"Unsupported parameters for {model}: {set(params) - PARAMETERS[model]}"
                )

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path):
        return cls(**json.loads(Path(path).read_text()))
