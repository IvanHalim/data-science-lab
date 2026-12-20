"""External validation on anonymized retail product quantities from Zenodo."""

import hashlib
import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .experiments import sha256, write_json
from .retail_data import _empty, peak_rss_mib

SOURCE = "A Sales Dataset - Retail (Zenodo, anonymized product quantities)"
REVISION = "zenodo-19680571-pc-v1"
START, COHORT_CUTOFF, END = "2016-01-01", "2016-11-30", "2017-12-31"
TARGET = "Daily sum of positive finite SalesQuantity for SalesUnit PC by X7 product, in reported PC-scale units"
CAPABILITIES = {
    "calendar": True,
    "product": True,
    "history": True,
    "country": False,
    "opening_plan": False,
    "promotions": False,
    "holidays": False,
    "store_metadata": False,
    "competition": False,
    "assortment": False,
}
ARCHIVE = "sales-forecasting.zip"
MEMBER = "sales-forecasting/train/train.csv"
IDENTITY = {
    "landing_page": "https://zenodo.org/records/19680571",
    "download_url": f"https://zenodo.org/records/19680571/files/{ARCHIVE}?download=1",
    "doi": "https://doi.org/10.5281/zenodo.19680571",
    "attribution": "Brueggenolte, M., Kuhlmann, L., Meyer, A. & Henke, M. (2026). A Sales Dataset - Retail (v1). Zenodo.",
    "license": "CC0 1.0",
    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "archive_sha256": "a17b757916d90e547c36662103d22822d3b780eeb69315b2614467876913639c",
    "member": MEMBER,
    "member_sha256": "3a51492fe5a056e6414ebdc7e4b49ce5dbf4e88308188374a2a608703d5bf90a",
}


def _check_digest(blob, key):
    if hashlib.sha256(blob).hexdigest() != IDENTITY[key]:
        raise ValueError(f"Zenodo {key} mismatch. Review the dataset revision.")


def acquire_external(raw_dir):
    """Fetch the CC0 source separately. No parsing, fitting or study selection."""
    raw = Path(raw_dir)
    _empty(raw)
    start = perf_counter()
    with urlopen(IDENTITY["download_url"], timeout=180) as response:
        blob = response.read(12_000_000)
        resolved = response.geturl()
    _check_digest(blob, "archive_sha256")
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / ARCHIVE).open("xb") as handle:
        handle.write(blob)
    return write_json(
        raw / "retrieval.json",
        {
            **IDENTITY,
            "retrieved_utc": datetime.now(UTC).isoformat(),
            "resolved_url": resolved,
            "archive_bytes": len(blob),
            "acquisition_seconds": perf_counter() - start,
        },
    )


def aggregate_external(lines):
    """Sum eligible rows without deduplication. Only the fixed prefix determines membership."""
    dates = pd.to_datetime(lines.Date, format="%Y-%m-%d", errors="raise")
    keep = dates.between(START, END) & lines.SalesUnit.str.strip().eq("PC")
    products = lines.loc[keep, "X7"].astype("string").str.strip()
    values = pd.to_numeric(lines.loc[keep, "SalesQuantity"], errors="coerce")
    rows = pd.DataFrame({"Date": dates[keep], "Product": products, "Sales": values.astype(float)})
    included = rows.Product.fillna("").ne("") & rows.Sales.gt(0) & np.isfinite(rows.Sales)
    daily = rows[included].groupby(["Date", "Product"]).Sales.sum()
    # One grouped row is one active date regardless of quantity or repeated observations.
    prefix = daily.loc[:COHORT_CUTOFF]
    counts = prefix.groupby("Product").size()
    order = sorted(counts[counts >= 30].index, key=lambda code: (-counts[code], code))
    cohort = order[:10]
    if not cohort:
        raise ValueError("No PC product meets the prefix activity requirement")
    grid = pd.MultiIndex.from_product(
        [pd.date_range(START, END), cohort], names=["Date", "Product"]
    )
    panel = daily.reindex(grid, fill_value=0.0).reset_index()
    if not np.isfinite(panel.Sales).all():
        raise ValueError("Nonfinite product-day total")
    audit = {
        "source": SOURCE,
        "revision": REVISION,
        "capabilities": CAPABILITIES,
        "target": TARGET,
        "cohort": cohort,
        "cohort_cutoff": COHORT_CUTOFF,
        "selection": "At least 30 active dates through cutoff. Top 10 by active dates descending, then X7 text ascending.",
        "prefix_active_days": {code: int(counts[code]) for code in order},
        "prefix_products_below_minimum": int((counts < 30).sum()),
        "calendar": {
            "start": START,
            "end": END,
            "timestamp": "Reported shifted date, assumed available at close",
        },
        "handling": "Exclude blank products. Keep repeats. No included row means zero observed quantity and unknown operational status.",
        "series": "Product X7. Country and Store are internal aliases only.",
        "units": "Reported PC-scale units, potentially transformed. No currency conversion.",
    }
    return panel, audit


def _verify(retrieval):
    if not retrieval.get("retrieved_utc") or any(
        retrieval.get(k) != v for k, v in IDENTITY.items()
    ):
        raise ValueError("Inconsistent Zenodo acquisition metadata")


def prepare_external(raw_dir, derived_dir):
    """Read the single labeled CSV, excluding the publisher's unlabeled test partition."""
    start = perf_counter()
    raw, output = Path(raw_dir).resolve(), Path(derived_dir).resolve()
    if raw == output or output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("Use separate raw and derived directories")
    _empty(output)
    retrieval = json.loads((raw / "retrieval.json").read_text())
    _verify(retrieval)
    blob = (raw / ARCHIVE).read_bytes()
    _check_digest(blob, "archive_sha256")
    with ZipFile(BytesIO(blob)) as archive:
        csv = archive.read(MEMBER)
    _check_digest(csv, "member_sha256")
    lines = pd.read_csv(
        BytesIO(csv),
        usecols=["Date", "X7", "SalesQuantity", "SalesUnit"],
        dtype={"X7": str, "SalesUnit": str},
        keep_default_na=False,
    )
    frame, audit = aggregate_external(lines)
    output.mkdir(parents=True, exist_ok=True)
    daily = output / "daily.csv"
    frame.to_csv(daily, index=False, mode="x")
    audit.update(
        retrieval=retrieval,
        daily_sha256=sha256(daily),
        resources={
            "preparation_seconds": perf_counter() - start,
            "process_peak_rss_mib": peak_rss_mib(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )
    return write_json(output / "data_audit.json", audit)


def load_external(derived_dir):
    """Use the product as the shared internal series key without adding any operational inputs."""
    output = Path(derived_dir)
    audit = json.loads((output / "data_audit.json").read_text())
    _verify(audit.get("retrieval", {}))
    path = output / "daily.csv"
    if (
        audit.get("revision") != REVISION
        or audit.get("source") != SOURCE
        or audit.get("capabilities") != CAPABILITIES
        or audit.get("target") != TARGET
        or audit.get("cohort_cutoff") != COHORT_CUTOFF
        or audit.get("daily_sha256") != sha256(path)
    ):
        raise ValueError("Unexpected external data contract or daily SHA-256")
    frame = pd.read_csv(
        path,
        parse_dates=["Date"],
        dtype={"Product": str},
        float_precision="round_trip",
        keep_default_na=False,
    )
    expected = pd.MultiIndex.from_product(
        [pd.date_range(START, END), audit["cohort"]], names=["Date", "Product"]
    )
    if (
        frame.empty
        or not frame.set_index(["Date", "Product"]).index.equals(expected)
        or not expected.is_unique
        or not np.isfinite(frame.Sales).all()
        or frame.Sales.lt(0).any()
    ):
        raise ValueError("Invalid product-day calendar or outcomes")
    return frame.assign(Country=frame.Product, Store=frame.Product, Open=np.nan), audit
