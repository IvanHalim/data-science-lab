"""Rossmann-compatible loading, schema checks and transparent quality reports."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DAILY_COLUMNS = {"Store", "Date", "DayOfWeek", "Open", "Promo", "StateHoliday", "SchoolHoliday"}
STORE_COLUMNS = {"Store", "StoreType", "Assortment", "CompetitionDistance", "Promo2"}
OPTIONAL_STORE = {
    "CompetitionOpenSinceMonth": np.nan,
    "CompetitionOpenSinceYear": np.nan,
    "Promo2SinceWeek": np.nan,
    "Promo2SinceYear": np.nan,
    "PromoInterval": "",
}


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
    stores: pd.DataFrame
    source: str
    audit: dict
    directory: Path


def _require(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: missing required columns {sorted(missing)}")


def _positive_integer(series, name):
    x = pd.to_numeric(series, errors="raise")
    if x.isna().any() or not np.isfinite(x).all() or (x < 1).any() or (x % 1 != 0).any():
        raise ValueError(f"{name} must contain positive integer identifiers")
    return x.astype("int64")


def _daily(frame, training):
    frame = frame.copy()
    name = "train.csv" if training else "test.csv"
    _require(frame, DAILY_COLUMNS | ({"Sales"} if training else {"Id"}), name)
    if frame.empty:
        raise ValueError(f"{name} is empty")
    if not training and "Sales" in frame:
        raise ValueError("test.csv must not contain Sales; keep future labels separate")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    if frame.Date.isna().any() or frame.Date.dt.tz is not None:
        raise ValueError(f"{name}: Date must be nonmissing and timezone-naive")
    if not frame.Date.eq(frame.Date.dt.normalize()).all():
        raise ValueError(f"{name}: Date must contain calendar dates, not times")
    frame["Store"] = _positive_integer(frame.Store, f"{name}.Store")
    if frame.duplicated(["Store", "Date"]).any():
        raise ValueError(f"{name}: duplicate Store/Date keys")
    dow = pd.to_numeric(frame.DayOfWeek, errors="raise")
    if not dow.eq(frame.Date.dt.dayofweek + 1).all():
        raise ValueError(f"{name}: DayOfWeek does not match Date")
    frame["DayOfWeek"] = dow.astype(int)
    for col in ("Open", "Promo", "SchoolHoliday"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if not frame[col].dropna().isin([0, 1]).all():
            raise ValueError(f"{name}: {col} must be 0 or 1")
        if col != "Open" and frame[col].isna().any():
            raise ValueError(f"{name}: {col} cannot be missing")
    frame["StateHoliday"] = frame.StateHoliday.astype("string").str.replace(
        r"^0\.0$", "0", regex=True
    )
    if not frame.StateHoliday.isin(["0", "a", "b", "c"]).all():
        raise ValueError(f"{name}: invalid StateHoliday value")
    if training:
        frame["Sales"] = pd.to_numeric(frame.Sales, errors="raise")
        if (
            frame.Sales.isna().any()
            or not np.isfinite(frame.Sales).all()
            or (frame.Sales < 0).any()
        ):
            raise ValueError("Sales must be finite, nonnegative and nonmissing")
        if ((frame.Open == 0) & (frame.Sales > 0)).any():
            raise ValueError("Positive Sales on a closed day contradict the closure policy")
        if not (frame.Sales > 0).any():
            raise ValueError("Training requires some positive sales")
    else:
        frame["Id"] = _positive_integer(frame.Id, "test.csv.Id")
        if frame.Id.duplicated().any():
            raise ValueError("test.csv: duplicate Id values")
    return frame


def load_dataset(directory: str | Path) -> Dataset:
    directory = Path(directory).resolve()
    missing = [
        name for name in ("train.csv", "test.csv", "store.csv") if not (directory / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {directory}. See docs/DATA.md or run ds-lab demo."
        )
    train = _daily(pd.read_csv(directory / "train.csv", dtype={"StateHoliday": "string"}), True)
    test = _daily(pd.read_csv(directory / "test.csv", dtype={"StateHoliday": "string"}), False)
    if test.Date.min() <= train.Date.max():
        raise ValueError("Test dates must be strictly after every training date")
    stores = pd.read_csv(directory / "store.csv")
    _require(stores, STORE_COLUMNS, "store.csv")
    stores["Store"] = _positive_integer(stores.Store, "store.csv.Store")
    if stores.Store.duplicated().any():
        raise ValueError("store.csv: duplicate Store keys")
    for col, default in OPTIONAL_STORE.items():
        if col not in stores:
            stores[col] = default
    for col in [
        "CompetitionDistance",
        "Promo2",
        "CompetitionOpenSinceMonth",
        "CompetitionOpenSinceYear",
        "Promo2SinceWeek",
        "Promo2SinceYear",
    ]:
        stores[col] = pd.to_numeric(stores[col], errors="raise")
        if not np.isfinite(stores[col].dropna()).all():
            raise ValueError(f"store.csv: {col} contains infinity")
    if (stores.CompetitionDistance.dropna() < 0).any():
        raise ValueError("CompetitionDistance must be nonnegative")
    if stores.Promo2.isna().any() or not stores.Promo2.isin([0, 1]).all():
        raise ValueError("store.csv: Promo2 must be 0 or 1")
    for col in ["StoreType", "Assortment"]:
        if stores[col].isna().any():
            raise ValueError(f"store.csv: {col} must be nonmissing")
    all_stores = set(train.Store) | set(test.Store)
    if all_stores - set(stores.Store):
        raise ValueError("Some daily rows have no corresponding store metadata")
    metadata_columns = set(stores.columns) - {"Store"}
    if metadata_columns & (set(train.columns) | set(test.columns)):
        raise ValueError("Daily CSVs must not duplicate store metadata columns")
    # A left join with explicit key validation preserves input test row order.
    train = train.merge(stores, on="Store", how="left", validate="many_to_one", sort=False)
    test = test.merge(stores, on="Store", how="left", validate="many_to_one", sort=False)
    source = "external Rossmann-compatible CSVs; provenance supplied by the user"
    if (directory / "dataset_info.json").exists():
        info = json.loads((directory / "dataset_info.json").read_text())
        if info.get("kind") == "synthetic":
            source = "SYNTHETIC DEMO — generated data, not Rossmann observations"
            if info.get("scenario") == "stress":
                source += " (stress generator, 1.5× final shift)"
    missing_dates = []
    for store, rows in train.groupby("Store"):
        span = (rows.Date.max() - rows.Date.min()).days + 1
        count = span - rows.Date.nunique()
        if count:
            missing_dates.append(
                {"Store": int(store), "missing_dates_within_observed_span": int(count)}
            )
    audit = {
        "source": source,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_stores": int(train.Store.nunique()),
        "train_start": str(train.Date.min().date()),
        "train_end": str(train.Date.max().date()),
        "test_start": str(test.Date.min().date()),
        "test_end": str(test.Date.max().date()),
        "zero_sales_rows": int(train.Sales.eq(0).sum()),
        "open_with_zero_sales": int(((train.Open == 1) & (train.Sales == 0)).sum()),
        "missing_open_train": int(train.Open.isna().sum()),
        "missing_open_test": int(test.Open.isna().sum()),
        "missing_by_column_train": {c: int(v) for c, v in train.isna().sum().items() if v},
        "stores_with_missing_dates": missing_dates,
        "unseen_test_stores": sorted(set(test.Store) - set(train.Store)),
        "policy": "Missing Open is assumed open with a missingness flag; known closures predict zero. Customers is never a feature.",
    }
    return Dataset(train, test, stores, source, audit, directory)
