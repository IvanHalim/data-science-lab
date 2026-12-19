"""Hand-checked, entirely offline transaction fixtures."""

import hashlib
import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from data_science_lab import retail_data as retail


def _line(day, qty=1, price=1, *, invoice=101, stock="A1", customer=7, country="France"):
    return [invoice, stock, "item", qty, day, price, customer, country]


def _lines(*rows):
    return pd.DataFrame(rows, columns=retail.FIELDS)


def _small(df, limit=1):
    return retail.aggregate_retail(
        {"fixture": df},
        start="2010-01-01",
        end="2010-01-04",
        cutoff="2010-01-02",
        min_days=1,
        limit=limit,
    )


def test_hand_totals_repeat_exclusions_and_absent_days():
    a, b, c = "2010-01-01 23:59", "2010-01-02 00:00", "2010-01-03"
    repeated = _line(a, 2, 3, customer=None)
    lines = _lines(
        repeated,
        repeated,
        _line(a, 1, 4, stock="POST"),
        _line(b, 5, 2, country=" France "),
        _line(b, 3, 1, invoice=102.0),
        _line(c, invoice="c101"),
        _line(c, -3, 1),
        _line(c, 2, 0),
        _line(c, 2, -1),
        _line(c, price=np.inf),
        _line(c, invoice="A101"),
        _line(c, invoice=None),
        _line(c, stock=" "),
        _line(c, country=""),
        _line(None),
        _line("2010-01-05"),
    )
    untouched = lines.copy(deep=True)
    frame, audit = _small(lines)
    pd.testing.assert_frame_equal(lines, untouched)
    assert frame.Sales.tolist() == [6 + 6 + 4, 10 + 3, 0, 0]
    assert frame.raw_lines.tolist() == [3, 2, 8, 0]
    assert frame.included_lines.tolist() == [3, 2, 0, 0]
    assert frame.repeated_lines.tolist() == [1, 0, 0, 0]
    assert frame.missing_customer_lines.tolist() == [2, 0, 0, 0]
    assert frame.no_included_lines.tolist() == [False, False, True, True]
    assert frame.Store.eq(frame.Country).all()
    assert frame.Open.isna().all()
    assert not {"Promo", "StoreType", "StateHoliday"} & set(frame)
    assert audit["capabilities"]["promotions"] is False
    assert audit["no_included_days"] == 2 and audit["no_raw_days"] == 1
    sheet = audit["sheets"][0]
    assert sheet["trimmed_country_lines"] == 1
    assert sheet["cancellations"] == 1 and sheet["adjustment_prefix_A"] == 1
    assert sheet["missing"]["Customer ID"] == 2
    assert sheet["repeated_lines_included"] == 1
    assert sheet["disposition"] == {
        "invalid_date": 1,
        "other_sheet": 0,
        "outside_calendar": 1,
        "missing_country": 1,
        "missing_invoice": 1,
        "cancellation": 1,
        "other_nonnumeric_invoice": 1,
        "missing_stock": 1,
        "invalid_quantity": 1,
        "invalid_price": 3,
        "included": 5,
    }


def test_prefix_selection_ignores_future_survival_volume_and_new_countries():
    a, b, c, d = [f"2010-01-0{i}" for i in range(1, 5)]
    past = _lines(
        _line(a, country="Portugal", qty=500),
        _line(a, country="Unspecified"),
        _line(b, country="Unspecified"),
        _line(b, country="Australia"),
    )
    later = _lines(
        _line(c, country="Portugal", qty=10000),
        _line(c, country="Argentina"),
        _line(d, country="Argentina"),
    )
    before, old = _small(past)
    after, new = _small(pd.concat([past, later], ignore_index=True))
    pd.testing.assert_frame_equal(before, after)
    assert new["cohort"] == old["cohort"] == ["Australia"]
    assert after.Sales.tolist() == [0, 1, 0, 0]
    assert new["countries"][-1]["prefix_days"] == 0
    assert new["sheets"][0]["invoices_with_multiple_countries"] == 1
    with pytest.raises(ValueError, match="No country"):
        _small(later)


def test_overlap_uses_second_sheet_and_excludes_incomplete_edges():
    shared = _line("2010-12-01", price=9)
    first = _lines(_line("2009-12-01", price=99), _line("2010-11-30", price=7), shared)
    second = _lines(shared, shared, _line("2011-12-09", price=999))
    frame, audit = retail.aggregate_retail(
        dict(zip(retail.SHEETS, (first, second), strict=True)), min_days=1
    )
    assert frame.Sales.sum() == 7 + 9 + 9
    assert frame.Date.min() == pd.Timestamp("2009-12-02")
    assert frame.Date.max() == pd.Timestamp("2011-12-08")
    assert audit["sheets"][0]["disposition"]["other_sheet"] == 1
    assert audit["sheets"][1]["repeated_lines_included"] == 1
    assert all(s["disposition"]["outside_calendar"] == 1 for s in audit["sheets"])


def test_local_acquisition_guards_and_immutability(monkeypatch, tmp_path):
    payload = b"synthetic parsing fixture"
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr(retail.WORKBOOK, payload)
    blob = buf.getvalue()

    class Reader(BytesIO):
        def geturl(self):
            return "fixture"

    monkeypatch.setattr(retail, "urlopen", lambda url, timeout: Reader(blob))
    root = tmp_path / "raw"
    with pytest.raises(ValueError, match="archive SHA-256"):
        retail.acquire(root)
    assert not root.exists()
    monkeypatch.setitem(retail.IDENTITY, "archive_sha256", hashlib.sha256(blob).hexdigest())
    with pytest.raises(ValueError, match="workbook SHA-256"):
        retail.acquire(root)
    monkeypatch.setitem(retail.IDENTITY, "workbook_sha256", hashlib.sha256(payload).hexdigest())
    record = retail.acquire(root)
    assert record["workbook_bytes"] == len(payload)
    with pytest.raises(ValueError, match="empty directory"):
        retail.acquire(root)
    with pytest.raises(ValueError, match="separate"):
        retail.prepare(root, root / "nested")
    monkeypatch.setattr(
        retail,
        "_read_workbook",
        lambda book: [
            ("tiny", _lines(*[_line(day) for day in pd.date_range("2010-01-01", periods=30)]))
        ],
    )
    with pytest.raises(ValueError, match="row count"):
        retail.prepare(root, tmp_path / "derived")
    assert not (tmp_path / "derived").exists()
    assert (root / retail.ARCHIVE).read_bytes() == blob
    assert json.loads((root / "retrieval.json").read_text()) == record


def test_reload_verifies_calendar_provenance_and_digest(tmp_path):
    lines = _lines(*[_line(day) for day in pd.date_range("2010-01-01", periods=30)])
    frame, audit = retail.aggregate_retail({"fixture": lines})
    audit.update(source=retail.SOURCE, retrieval={**retail.IDENTITY, "retrieved_utc": "fixture"})
    daily = tmp_path / "daily.csv"
    metadata = tmp_path / "data_audit.json"
    frame.to_csv(daily, index=False)
    audit["daily_sha256"] = retail.sha256(daily)
    retail.write_json(metadata, audit)
    loaded, _ = retail.load_retail(tmp_path)
    # CSV reload infers a plain integer for the nullable customer count.
    pd.testing.assert_frame_equal(loaded, frame.astype({"missing_customer_lines": "int64"}))
    frame.iloc[1:].to_csv(daily, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        retail.load_retail(tmp_path)
    audit["daily_sha256"] = retail.sha256(daily)
    retail.write_json(metadata, audit)
    with pytest.raises(ValueError, match="calendar"):
        retail.load_retail(tmp_path)
    audit["retrieval"]["archive_sha256"] = "unverified"
    retail.write_json(metadata, audit)
    with pytest.raises(ValueError, match="acquisition record"):
        retail.load_retail(tmp_path)
