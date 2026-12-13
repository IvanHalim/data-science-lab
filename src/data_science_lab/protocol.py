"""Study design. Plan the entire calendar before looking at any sales outcomes."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

TASKS = ("strategy", "ablation", "objective", "tuning", "intervals", "robustness")
DAY = pd.Timedelta(days=1)


def default_grid():
    return (
        {"family": "ridge", "params": {"alpha": 2.0}},
        {"family": "ridge", "params": {"alpha": 80.0}},
        {"family": "hist_boosting", "params": {"learning_rate": 0.12, "max_leaf_nodes": 9}},
        {"family": "hist_boosting", "params": {"learning_rate": 0.07, "max_leaf_nodes": 19}},
    )


@dataclass(frozen=True)
class StudyConfig:
    """Separate from ExperimentConfig so legacy JSON always keeps legacy semantics."""

    horizon_days: int = 42
    outer_folds: int = 2
    inner_folds: int = 2
    min_train_days: int = 180
    stride: int = 21
    max_origins: int = 12
    max_training_rows: int = 3000
    store_limit: int | None = None
    seed: int = 42
    n_jobs: int = 1
    alpha: float = 0.1
    min_group_size: int = 25
    boosting_iterations: int = 45
    trial_budget: int = 4
    candidates: tuple[dict, ...] = field(default_factory=default_grid)

    def __post_init__(self):
        for name, value in vars(self).items():
            if name in ("alpha", "candidates") or (name == "store_limit" and value is None):
                continue
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"Invalid {name} (integer required, positive except for seed)")
        if self.seed >= 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        if type(self.alpha) not in (int, float) or not 0 < self.alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        if self.max_origins < math.ceil(self.horizon_days / self.stride):
            raise ValueError("Increase max_origins to include at least one full horizon")
        if not isinstance(self.candidates, (list, tuple)) or not all(
            isinstance(c, dict) for c in self.candidates
        ):
            raise ValueError("candidates must be a list of recipe objects")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        if self.trial_budget > len(self.candidates):
            raise ValueError("trial_budget exceeds the supplied candidate grid")

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self):
        return asdict(self)


def schedule(frame, cfg):
    """The first inner blocks precede all outer blocks. Later searches roll forward."""
    count = cfg.inner_folds + cfg.outer_folds + 2
    h = cfg.horizon_days
    first = frame.Date.min()
    need = max(cfg.min_train_days, h + 1)
    if frame.empty or (frame.Date.max() - first).days + 1 < need + count * h:
        raise ValueError(
            f"Insufficient history: need {need} training days plus {count} blocks of {h} days"
        )
    first_cutoff = frame.Date.max() - count * h * DAY
    roles = ["inner"] * cfg.inner_folds + ["outer"] * cfg.outer_folds + ["calibration", "final"]
    dates = pd.Index(frame.Date.unique())
    records = []
    for i, role in enumerate(roles):
        origin = first_cutoff + i * h * DAY
        end = origin + h * DAY
        missing = pd.date_range(origin + DAY, end).difference(dates)
        if len(missing):
            raise ValueError(f"{role} block is missing whole calendar date {missing[0].date()}")
        records.append(
            dict(block=i, role=role, forecast_origin=origin, start=origin + DAY, end=end)
        )
    return pd.DataFrame(records)


def cohort(frame, cfg):
    if frame.empty or frame.duplicated(["Store", "Date"]).any():
        raise ValueError("Study requires nonempty data with unique Store/Date keys")
    if cfg.store_limit:
        ids = sorted(frame.Store.unique())[: cfg.store_limit]
        frame = frame.loc[frame.Store.isin(ids)]
    return frame.sort_values(["Date", "Store"]).reset_index(drop=True)
