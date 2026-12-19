"""Seeded synthetic data. This is a software demonstration, never a real benchmark."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__


def generate_demo(
    directory, n_stores=12, train_days=730, horizon_days=42, seed=42, *, scenario="legacy"
):
    if n_stores < 2 or train_days < 30 or horizon_days < 1:
        raise ValueError("Use at least 2 stores, 30 training days and a positive horizon")
    directory = Path(directory)
    if scenario not in ("legacy", "stress"):
        raise ValueError("Choose legacy or stress")
    info_path = directory / "dataset_info.json"
    if any(
        (directory / name).exists()
        for name in (
            "train.csv",
            "store.csv",
            "test.csv",
            "sample_submission.csv",
            "dataset_info.json",
        )
    ):
        info = json.loads(info_path.read_text()) if info_path.is_file() else {}
        if info.get("kind") != "synthetic" or info.get("scenario", "legacy") != scenario:
            raise ValueError(
                "Choose a fresh directory to avoid overwriting source data or another scenario"
            )
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", periods=train_days + horizon_days)
    store_rows, daily = [], []
    for store in range(1, n_stores + 1):
        base = rng.uniform(2600, 11000)
        promo_effect = rng.uniform(0.18, 0.45)
        promo2 = int(store % 2 == 0)
        store_rows.append(
            {
                "Store": store,
                "StoreType": ["a", "b", "c", "d"][(store - 1) % 4],
                "Assortment": ["a", "b", "c"][store % 3],
                "CompetitionDistance": np.nan if store % 5 == 0 else int(rng.uniform(80, 18000)),
                "CompetitionOpenSinceMonth": 4,
                "CompetitionOpenSinceYear": 2011,
                "Promo2": promo2,
                "Promo2SinceWeek": 10 if promo2 else np.nan,
                "Promo2SinceYear": 2012 if promo2 else np.nan,
                "PromoInterval": "Jan,Apr,Jul,Oct" if promo2 else "",
            }
        )
        for t, date in enumerate(dates):
            # Missing observations are distinct from genuine zero sales.
            if store == 3 and 270 <= t < 285:
                continue
            holiday = "c" if date.month == 12 and date.day in (25, 26) else "0"
            if date.month == 1 and date.day == 1:
                holiday = "a"
            open_ = int(date.dayofweek != 6 and holiday == "0")
            if store == 2 and 410 <= t < 424:
                open_ = 0
            promo = int((date.isocalendar().week + store % 3) % 3 == 0 and date.dayofweek < 5)
            school = int(date.month in (7, 8) or (date.month == 12 and date.day > 20))
            weekly = [1.12, 0.99, 0.96, 1.02, 1.14, 0.87, 0.7][date.dayofweek]
            annual = 1 + 0.12 * np.sin(2 * np.pi * date.dayofyear / 365.25)
            trend = 1 + t * 0.00013
            mean = (
                base * weekly * annual * trend * (1 + promo_effect * promo) * (1 + school * 0.025)
            )
            sales = max(0, round(mean * rng.lognormal(-0.5 * 0.075**2, 0.075), 2)) if open_ else 0.0
            customers = int(sales / rng.uniform(8.5, 10.5))
            daily.append(
                {
                    "Store": store,
                    "DayOfWeek": date.dayofweek + 1,
                    "Date": date,
                    "Sales": sales,
                    "Customers": customers,
                    "Open": open_,
                    "Promo": promo,
                    "StateHoliday": holiday,
                    "SchoolHoliday": school,
                }
            )
    all_rows = pd.DataFrame(daily).sort_values(["Date", "Store"])
    cutoff = dates[train_days - 1]
    train = all_rows[all_rows.Date <= cutoff].copy()
    if scenario == "stress":
        # Independent randomness keeps the original generator reproducible.
        rng_stress = np.random.default_rng(seed + 1)
        final_start = cutoff - pd.Timedelta(days=horizon_days - 1)
        gap = (train.Store % 3 == 0) & train.Date.between(
            final_start - pd.Timedelta(days=10), final_start - pd.Timedelta(days=1)
        )
        train = train.loc[~gap].copy()
        sigma = 0.025 + 0.035 * (train.Store % 4)
        train["Sales"] *= rng_stress.lognormal(-0.5 * sigma**2, sigma)
        train.loc[train.Date >= final_start, "Sales"] *= 1.5
        train.loc[(train.Open == 1) & (rng_stress.random(len(train)) < 0.015), "Sales"] = 0.0
        train["Sales"] = train.Sales.round(2)
        train["Customers"] = (train.Sales / rng_stress.uniform(8.5, 10.5, len(train))).astype(int)
    test = all_rows[all_rows.Date > cutoff].drop(columns=["Sales", "Customers"]).copy()
    test.insert(0, "Id", np.arange(1, len(test) + 1))
    unknown = test[(test.Store == 1) & (test.Open == 1)].head(3).index
    test.loc[unknown, "Open"] = np.nan
    # Deliberately unsorted input catches accidental submission row reordering.
    test = test.sample(frac=1, random_state=seed).reset_index(drop=True)
    train.to_csv(directory / "train.csv", index=False, date_format="%Y-%m-%d")
    test.to_csv(directory / "test.csv", index=False, date_format="%Y-%m-%d")
    pd.DataFrame(store_rows).to_csv(directory / "store.csv", index=False)
    test[["Id"]].assign(Sales=0.0).to_csv(directory / "sample_submission.csv", index=False)
    info = {
        "kind": "synthetic",
        "generator": "data_science_lab.demo.generate_demo",
        "version": "0.1.0",
        "seed": seed,
        "n_stores": n_stores,
        "train_days": train_days,
        "horizon_days": horizon_days,
        "description": "Artificial weekly/annual seasonality, trend, promotions, noise, closures and missing observations. No real Rossmann records.",
    }
    if scenario == "stress":
        info.update(
            version=__version__,
            scenario=scenario,
            shift_start=str(final_start.date()),
            description="Synthetic store-specific volatility, ten-day history gaps, open zeros and a 1.5x final level shift.",
        )
    (directory / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return directory
