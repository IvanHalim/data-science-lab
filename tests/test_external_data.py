"""Offline fixtures for the product panel. No validation labels or network calls."""

import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from data_science_lab import external_data as data


def _lines(products=("M1",), dates=30, end=data.COHORT_CUTOFF):
    return pd.DataFrame(
        [
            (day, product, "PC", 2.0)
            for day in pd.date_range(end=end, periods=dates)
            for product in products
        ],
        columns=["Date", "X7", "SalesUnit", "SalesQuantity"],
    )


def test_prefix_only_active_dates_and_tie_by_text():
    codes = [f"M{i}" for i in range(1, 12)]
    past = _lines(codes)
    past = pd.concat([past, _lines(["sporadic"], 29)], ignore_index=True)
    frame, audit = data.aggregate_external(past)
    assert audit["cohort"] == sorted(codes)[:10] and "M9" not in audit["cohort"]
    assert audit["prefix_products_below_minimum"] == 1
    later = _lines(["M9", "new", "sporadic"], 40, end="2017-03-01")
    after, updated = data.aggregate_external(pd.concat([past, later], ignore_index=True))
    assert updated == audit
    pd.testing.assert_frame_equal(frame, after)
    with pytest.raises(ValueError, match="prefix"):
        data.aggregate_external(later)


def test_one_unit_nonnegative_daily_sum_retains_repeats_and_quiet_days():
    past = _lines()
    later = pd.DataFrame(
        [
            (pd.Timestamp("2016-12-01"), "M1", "PC", 4),
            (pd.Timestamp("2016-12-01"), " M1 ", "PC", 1),
            (pd.Timestamp("2016-12-01"), "M1", "PC", 4),
            (pd.Timestamp("2016-12-01"), "M1", "KG", 3),
            (pd.Timestamp("2016-12-01"), "M1", "PC", -8),
            (pd.Timestamp("2016-12-01"), "M1", "PC", np.inf),
            (pd.Timestamp("2016-12-01"), "M1", "PC", np.nan),
            (pd.Timestamp("2018-01-01"), "M1", "PC", 10),
        ],
        columns=past.columns,
    )
    lines = pd.concat(
        [past, later, _lines([" "]), _lines(["M2"]).assign(SalesUnit="M")], ignore_index=True
    )
    original = lines.copy()
    frame, audit = data.aggregate_external(lines)
    pd.testing.assert_frame_equal(lines, original)
    assert audit["cohort"] == ["M1"]
    assert frame.set_index("Date").loc["2016-12-01", "Sales"] == 9
    assert frame.Sales.sum() == 30 * 2 + 9
    assert len(frame) == 731 and frame.Sales.iloc[-1] == 0


def test_separate_verified_inputs_and_outputs(tmp_path, monkeypatch):
    raw, derived = tmp_path / "raw", tmp_path / "derived"
    member = _lines(["001"]).to_csv(index=False).encode()
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr(data.MEMBER, member)
        archive.writestr("sales-forecasting/test/test.csv", b"ignored")
    blob = buf.getvalue()

    class Download(BytesIO):
        def geturl(self):
            return "offline fixture"

    monkeypatch.setattr(data, "urlopen", lambda url, timeout: Download(blob))
    with pytest.raises(ValueError, match="archive_sha256"):
        data.acquire_external(raw)
    assert not raw.exists()
    monkeypatch.setitem(data.IDENTITY, "archive_sha256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setitem(data.IDENTITY, "member_sha256", hashlib.sha256(member).hexdigest())
    receipt = data.acquire_external(raw)
    with pytest.raises(ValueError, match="empty"):
        data.acquire_external(raw)
    with pytest.raises(ValueError, match="separate"):
        data.prepare_external(raw, raw / "data")
    audit = data.prepare_external(raw, derived)
    assert audit["retrieval"] == receipt
    assert (raw / data.ARCHIVE).read_bytes() == blob
    frame, checked = data.load_external(derived)
    assert checked == audit
    assert frame.Open.isna().all() and frame.Product.eq("001").all()
    assert frame.Product.equals(frame.Country) and frame.Product.equals(frame.Store)
    with pytest.raises(ValueError, match="empty"):
        data.prepare_external(raw, derived)
    (derived / "daily.csv").write_text("edited")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_external(derived)
