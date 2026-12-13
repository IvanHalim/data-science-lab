"""Calendar-based, fixed-origin splits with an isolated final holdout."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeFold:
    fold: int
    cutoff: pd.Timestamp
    end: pd.Timestamp
    train: pd.DataFrame
    validation: pd.DataFrame


def reserve_holdout(frame, horizon_days=42):
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    end = pd.Timestamp(frame.Date.max())
    cutoff = end - pd.Timedelta(days=horizon_days)
    development = frame[frame.Date <= cutoff].copy()
    holdout = frame[frame.Date > cutoff].copy()
    if development.empty or holdout.Date.nunique() != horizon_days:
        raise ValueError("Not enough complete calendar dates for the requested holdout")
    return development, holdout


def rolling_origin_splits(frame, horizon_days=42, n_splits=3, min_train_days=180):
    for value in (horizon_days, n_splits, min_train_days):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Split lengths and count must be positive integers")
    end = pd.Timestamp(frame.Date.max())
    for i in range(n_splits):
        fold_end = end - pd.Timedelta(days=(n_splits - 1 - i) * horizon_days)
        cutoff = fold_end - pd.Timedelta(days=horizon_days)
        train = frame[frame.Date <= cutoff].copy()
        valid = frame[(frame.Date > cutoff) & (frame.Date <= fold_end)].copy()
        if train.empty or (cutoff - train.Date.min()).days + 1 < min_train_days:
            raise ValueError("Insufficient history for the requested folds and min_train_days")
        if valid.Date.nunique() != horizon_days:
            raise ValueError("A validation fold is missing whole calendar dates")
        yield TimeFold(i + 1, cutoff, fold_end, train, valid)
