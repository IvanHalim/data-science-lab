import pytest

from data_science_lab.config import ExperimentConfig
from data_science_lab.data import load_dataset
from data_science_lab.demo import generate_demo


@pytest.fixture
def dataset(tmp_path):
    generate_demo(tmp_path / "input", n_stores=4, train_days=390, horizon_days=14)
    return load_dataset(tmp_path / "input")


@pytest.fixture
def fast_config():
    return ExperimentConfig(
        horizon_days=14,
        n_splits=2,
        min_train_days=90,
        model_params={
            "random_forest": {"n_estimators": 8, "max_depth": 6},
            "hist_boosting": {"max_iter": 15},
        },
        n_jobs=1,
    )
