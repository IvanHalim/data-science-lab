"""UCI Online Retail II. Keep acquisition, audit and country aggregation separate from fitting."""

import hashlib
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .experiments import sha256, write_json

SOURCE = "UCI Online Retail II — daily gross positive invoiced value by customer country (GBP)"
REVISION = "uci-502-v1"
CAPABILITIES = {
    "calendar": True,
    "country": True,
    "history": True,
    "opening_plan": False,
    "promotions": False,
    "holidays": False,
    "store_metadata": False,
    "competition": False,
    "assortment": False,
}
START, COHORT_CUTOFF, END = "2009-12-02", "2010-11-30", "2011-12-08"
SHEETS = ("Year 2009-2010", "Year 2010-2011")
ARCHIVE, WORKBOOK = "online+retail+ii.zip", "online_retail_II.xlsx"
IDENTITY = {
    "landing_page": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
    "download_url": f"https://archive.ics.uci.edu/static/public/502/{ARCHIVE}",
    "attribution": "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.",
    "doi": "https://doi.org/10.24432/C5CG6D",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "archive_sha256": "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
    "workbook": WORKBOOK,
    "workbook_sha256": "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980",
}


def _workbook(blob):
    # Check the pinned bytes before decompressing or interpreting an external file.
    if hashlib.sha256(blob).hexdigest() != IDENTITY["archive_sha256"]:
        raise ValueError("UCI archive SHA-256 mismatch. Recheck the source and revision.")
    with ZipFile(BytesIO(blob)) as archive:
        workbook = archive.read(WORKBOOK)
    if hashlib.sha256(workbook).hexdigest() != IDENTITY["workbook_sha256"]:
        raise ValueError("UCI workbook SHA-256 mismatch")
    return workbook


def _empty(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Choose a new or empty directory: {path}")


def acquire(raw_dir):
    """Download only the reviewed UCI release. A changed archive requires a new review."""
    raw = Path(raw_dir)
    _empty(raw)
    start = perf_counter()
    with urlopen(IDENTITY["download_url"], timeout=180) as response:
        blob = response.read(48_000_000)
        resolved = response.geturl()
    retrieved = datetime.now(UTC).isoformat()
    book = _workbook(blob)
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / ARCHIVE).open("xb") as dest:
        dest.write(blob)
    return write_json(
        raw / "retrieval.json",
        {
            **IDENTITY,
            "retrieved_utc": retrieved,
            "resolved_url": resolved,
            "archive_bytes": len(blob),
            "workbook_bytes": len(book),
            "acquisition_seconds": perf_counter() - start,
        },
    )


FIELDS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]
NON_COUNTRIES = {"unspecified", "european community", "west indies", "channel islands"}
KEYS = ["Date", "Country"]


def _text(values):
    return values.astype("string").fillna("").str.strip()


def _sheet(name, lines, start, end):
    """Audit the whole sheet. Attribute excluded rows once, in rule order."""
    if set(lines.columns) != set(FIELDS) or lines.columns.has_duplicates or lines.empty:
        raise ValueError(f"Expected nonempty sheet {name} with columns {FIELDS}")
    timestamp = pd.to_datetime(lines.InvoiceDate, errors="coerce", format="mixed")
    date = timestamp.dt.normalize()
    country = _text(lines.Country)
    invoice = _text(lines.Invoice).str.replace(r"\.0+$", "", regex=True)
    stock = _text(lines.StockCode)
    quantity = pd.to_numeric(lines.Quantity, errors="coerce")
    price = pd.to_numeric(lines.Price, errors="coerce")
    missing = {col: int(_text(lines[col]).eq("").sum()) for col in FIELDS}
    missing_customer = _text(lines["Customer ID"]).eq("")
    repeated = lines.duplicated()
    cancelled = invoice.str.upper().str.startswith("C")

    # Both sheets contain 2010-12-01 through 2010-12-09. The later sheet owns those days.
    overlap = date.between("2010-12-01", "2010-12-09")
    other_sheet = pd.Series(False, index=date.index)
    if name == SHEETS[0]:
        other_sheet = date.ge("2010-12-01")
    elif name == SHEETS[1]:
        other_sheet = date.lt("2010-12-01")
    rules = {
        "invalid_date": date.isna(),
        "other_sheet": other_sheet,
        "outside_calendar": ~date.between(start, end),
        "missing_country": country.eq(""),
        "missing_invoice": invoice.eq(""),
        "cancellation": cancelled,
        "other_nonnumeric_invoice": ~invoice.str.fullmatch("[0-9]+"),
        "missing_stock": stock.eq(""),
        "invalid_quantity": ~np.isfinite(quantity) | quantity.le(0),
        "invalid_price": ~np.isfinite(price) | price.le(0),
    }
    # Small integer codes avoid allocating a string for each line.
    reason = np.select(
        [flag.fillna(True).to_numpy(dtype=bool) for flag in rules.values()],
        np.arange(len(rules), dtype=np.int8),
        default=len(rules),
    )
    included = reason == len(rules)
    value = (quantity.where(included, 0) * price.where(included, 0)).astype(float)
    # Count observed lines even where every line fails the inclusion rule.
    daily = pd.DataFrame(
        {
            "Date": date,
            "Country": country,
            "Sales": value,
            "raw_lines": 1,
            "included_lines": included,
            "repeated_lines": repeated,
            "missing_customer_lines": missing_customer,
        }
    )
    owned = date.between(start, end) & ~other_sheet & country.ne("")
    grouped = daily[owned].groupby(KEYS, observed=True).sum()
    nonblank = country.ne("")
    countries = country[nonblank]
    invoice_countries = country[nonblank & invoice.ne("")].groupby(invoice).nunique()
    audit = {
        "name": name,
        "rows": len(lines),
        "start": str(timestamp.min()),
        "end": str(timestamp.max()),
        "overlap_lines": int(overlap.sum()),
        "missing": missing,
        "distinct_invoices": int(invoice[invoice.ne("")].nunique()),
        "repeated_invoice_lines": int(invoice[invoice.ne("")].duplicated().sum()),
        "distinct_stock_codes": int(stock[stock.ne("")].nunique()),
        "nondigit_stock_prefix": int((stock.ne("") & ~stock.str.match("[0-9]")).sum()),
        "invoices_with_multiple_countries": int(invoice_countries.gt(1).sum()),
        "trimmed_country_lines": int((country != lines.Country.astype("string").fillna("")).sum()),
        "countries": sorted(countries.unique().tolist()),
        "cancellations": int(cancelled.sum()),
        "adjustment_prefix_A": int(invoice.str.upper().str.startswith("A").sum()),
        "nonpositive_quantity": int(quantity.le(0).sum()),
        "nonpositive_price": int(price.le(0).sum()),
        "repeated_lines": int(repeated.sum()),
        "repeated_lines_included": int(repeated[included].sum()),
        "included_lines": int(included.sum()),
        "included_gbp": float(value.sum()),
        "disposition": dict(
            zip(
                [*rules, "included"],
                np.bincount(reason, minlength=len(rules) + 1).tolist(),
                strict=True,
            )
        ),
    }
    return grouped, audit


def _cohort(daily, countries, cutoff, min_days, limit):
    prefix = daily.loc[daily.Date.le(cutoff) & daily.included_lines.gt(0)]
    days = prefix.groupby("Country").Date.nunique()
    eligible = [c for c in days.index if days[c] >= min_days and c.casefold() not in NON_COUNTRIES]
    selected = sorted(eligible, key=lambda c: (-days[c], c))[:limit]
    if not selected:
        raise ValueError("No country meets the prefix eligibility rule")
    # The full list is only needed to audit exclusions, including labels first seen later.
    decisions = []
    for country in sorted(countries, key=lambda c: (-days.get(c, 0), c)):
        count = int(days.get(country, 0))
        if country.casefold() in NON_COUNTRIES:
            decision = "unspecified or regional bucket"
        elif count < min_days:
            decision = "too few prefix days"
        elif country not in selected:
            decision = "outside prefix rank cap"
        else:
            decision = "selected"
        decisions.append({"Country": country, "prefix_days": count, "decision": decision})
    return selected, decisions


def aggregate_retail(sheets, *, start=START, end=END, cutoff=COHORT_CUTOFF, min_days=30, limit=10):
    """Return a daily panel and audit. Pass a named DataFrame mapping for small offline fixtures."""
    if any(type(v) is not int or v < 1 for v in (min_days, limit)) or not pd.Timestamp(
        start
    ) <= pd.Timestamp(cutoff) <= pd.Timestamp(end):
        raise ValueError("Invalid eligibility rule or calendar")
    items = sheets.items() if isinstance(sheets, dict) else sheets
    tables, audits = [], []
    for name, lines in items:
        table, sheet_audit = _sheet(name, lines, start, end)
        tables.append(table)
        audits.append(sheet_audit)
        del lines  # Release the previous sheet before reading the next.
    # Disjoint date ownership must hold independently of each country's transaction frequency.
    daily = pd.concat(tables, verify_integrity=True).reset_index()
    names = {c for entry in audits for c in entry["countries"]}
    selected, countries = _cohort(daily, names, cutoff, min_days, limit)
    grid = pd.MultiIndex.from_product([pd.date_range(start, end), selected], names=KEYS)
    frame = daily.set_index(KEYS).reindex(grid, fill_value=0).reset_index()
    frame["no_included_lines"] = frame.included_lines.eq(0)
    frame["Open"] = np.nan
    frame["Store"] = frame.Country  # Shared origin machinery only, no synthetic store metadata.
    audit = {
        "sheets": audits,
        "revision": REVISION,
        "capabilities": CAPABILITIES,
        "calendar": {
            "start": start,
            "end": end,
            "timestamp": "InvoiceDate as written, no timezone conversion",
            "absence": "Zero observed gross value. Opening and feed completeness unknown.",
            "ownership": "First sheet through 2010-11-30. Second sheet from 2010-12-01.",
        },
        "target": "Sum Quantity × Price in GBP, positive finite values, numeric invoice, nonblank stock code and country. Retain within-sheet repeats and missing customer IDs.",
        "cohort": selected,
        "countries": countries,
        "cohort_cutoff": cutoff,
        "selection": {
            "minimum_active_days": min_days,
            "limit": limit,
            "order": "Prefix active days descending, then country ascending",
        },
        "country_case_variants": sorted(
            c for c in names if sum(n.casefold() == c.casefold() for n in names) > 1
        ),
        "selected_lines": int(frame.included_lines.sum()),
        "selected_gbp": float(frame.Sales.sum()),
        "daily_rows": len(frame),
        "no_included_days": int(frame.no_included_lines.sum()),
        "no_raw_days": int(frame.raw_lines.eq(0).sum()),
    }
    return frame, audit


def _read_workbook(blob):
    try:
        from python_calamine import CalamineWorkbook
    except ImportError as error:
        raise ValueError(
            "Workbook preparation requires python-calamine. Install the retail extra."
        ) from error
    with CalamineWorkbook.from_filelike(BytesIO(blob)) as workbook:
        if tuple(workbook.sheet_names) != SHEETS:
            raise ValueError("Unexpected UCI workbook sheets")
        for name in workbook.sheet_names:
            rows = workbook.get_sheet_by_name(name).iter_rows()
            yield name, pd.DataFrame.from_records(rows, columns=next(rows))


def peak_rss_mib():
    """Process lifetime high water mark. The resource module is Unix-only."""
    try:
        import resource
    except ImportError:
        return None
    divisor = 1024**2 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def _verify(record):
    if not record.get("retrieved_utc") or any(record.get(k) != v for k, v in IDENTITY.items()):
        raise ValueError("Missing or inconsistent UCI acquisition record")


def prepare(raw_dir, derived_dir):
    """Process every source row. Do not alter the original or overwrite previous output."""
    start = perf_counter()
    raw, output = Path(raw_dir).resolve(), Path(derived_dir).resolve()
    if raw == output or output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("Specify separate raw and derived directories")
    _empty(output)
    retrieval = json.loads((raw / "retrieval.json").read_text())
    _verify(retrieval)
    book = _workbook((raw / ARCHIVE).read_bytes())
    frame, audit = aggregate_retail(_read_workbook(book))
    if sum(sheet["rows"] for sheet in audit["sheets"]) != 1_067_371:
        raise ValueError("Unexpected row count for UCI 502")
    output.mkdir(parents=True, exist_ok=True)
    daily = output / "daily.csv"
    frame.to_csv(daily, index=False, mode="x")
    audit.update(
        source=SOURCE,
        retrieval=retrieval,
        daily_sha256=sha256(daily),
        resources={
            "preparation_seconds": perf_counter() - start,
            "process_peak_rss_mib": peak_rss_mib(),
            "python": platform.python_version(),
            "python-calamine": version("python-calamine"),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )
    return write_json(output / "data_audit.json", audit)


def load_retail(derived_dir):
    """Check attribution, data integrity and the full calendar without reading the workbook."""
    directory = Path(derived_dir)
    audit = json.loads((directory / "data_audit.json").read_text())
    _verify(audit.get("retrieval", {}))
    daily = directory / "daily.csv"
    if (
        audit.get("source") != SOURCE
        or audit.get("revision") != REVISION
        or audit.get("capabilities") != CAPABILITIES
        or audit.get("cohort_cutoff") != COHORT_CUTOFF
        or sha256(daily) != audit.get("daily_sha256")
    ):
        raise ValueError("Unexpected UCI revision, capabilities or daily SHA-256")
    frame = pd.read_csv(daily, parse_dates=["Date"], float_precision="round_trip")
    expected = pd.MultiIndex.from_product([pd.date_range(START, END), audit["cohort"]], names=KEYS)
    if (
        not frame.set_index(KEYS).index.equals(expected)
        or frame.duplicated(KEYS).any()
        or not frame.Store.eq(frame.Country).all()
        or not frame.Open.isna().all()
        or not np.isfinite(frame.Sales).all()
        or frame.Sales.lt(0).any()
        or not frame.no_included_lines.eq(frame.Sales.eq(0)).all()
    ):
        raise ValueError("Invalid country calendar, targets or opening status")
    return frame, audit
