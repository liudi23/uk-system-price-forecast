"""
Completeness tests for the MID fetcher (src/data/fetch_mid.py).

Regression test for the 2026-12-29 finding: Elexon reads bare `from` / `to` dates
as 00:00 UTC.  Each 7-day request therefore lost most of its last day (284 Sundays
in the backfill held 1-3 of 48 periods) and, in summer time, periods 1-2 of its
first day.  The live forecast asks for data up to yesterday, so yesterday was
always the day cut off.

FakeElexon copies that behaviour.  Its first test pins it to a real response.

Run with:  pytest tests/test_fetch_mid.py -v
"""

import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
import fetch_mid as fm


class FakeElexon:
    """MID endpoint: both providers, every half hour with from <= startTime <= to (UTC)."""

    def __init__(self, drop=()):
        self.requests, self.drop = [], set(drop)

    def __call__(self, url, params):
        lo, hi = (pd.Timestamp(params[k], tz="UTC") for k in ("from", "to"))
        self.requests.append((lo, hi))
        rows = []
        for ts in pd.date_range(lo, hi, freq="30min"):
            day = ts.tz_convert("Europe/London").normalize()
            sp = int((ts - day) / pd.Timedelta(minutes=30)) + 1      # elapsed time, so 1-50 works
            if str(day.date()) in self.drop:
                continue
            for provider, price, volume in [("APXMIDP", 100.0 + sp, 30.0), ("N2EXMIDP", 200.0 + sp, 10.0)]:
                rows.append({"dataset": "MID", "startTime": ts.isoformat(), "dataProvider": provider,
                             "settlementDate": str(day.date()), "settlementPeriod": sp,
                             "price": price, "volume": volume})
        return rows


@pytest.fixture
def api(monkeypatch):
    fake = FakeElexon()
    monkeypatch.setattr(fm, "_fetch_json", fake)
    monkeypatch.setattr(fm, "SLEEP_S", 0)
    return fake


def _counts(df):
    return df.groupby("settlement_date").size().to_dict()


def test_fake_matches_a_real_response():
    """Real API, 2026-12-29: from=2026-06-06&to=2026-06-07 → SP 3-48, then SP 1-3."""
    df = pd.DataFrame(FakeElexon()("", {"from": "2026-06-06", "to": "2026-06-07"}))
    got = df.groupby("settlementDate")["settlementPeriod"].agg(["min", "max"])
    assert got.loc["2026-06-06"].tolist() == [3, 48]
    assert got.loc["2026-06-07"].tolist() == [1, 3]


@pytest.mark.parametrize("start", [date(2026, 1, 5), date(2026, 6, 1)])     # winter, summer
@pytest.mark.parametrize("n_days", [1, 5, 6, 7, 9, 21])
def test_every_day_is_complete(api, start, n_days):
    end = start + timedelta(days=n_days - 1)
    got = _counts(fm.fetch_mid_range(start, end))
    assert got == {str(start + timedelta(days=i)): 48 for i in range(n_days)}


@pytest.mark.parametrize("day, periods", [(date(2026, 3, 29), 46), (date(2026, 10, 25), 50)])
def test_clock_change_days_are_complete(api, day, periods):
    got = _counts(fm.fetch_mid_range(day - timedelta(days=3), day + timedelta(days=3)))
    assert got.pop(str(day)) == periods == fm.expected_periods(day)
    assert set(got.values()) == {48} and len(got) == 6


def test_live_forecast_gets_all_of_yesterday(api):
    """Same call as forecast_phase3.py: target-9 → target-1."""
    target = date(2026, 12, 14)
    df = fm.fetch_mid_range(target - timedelta(days=9), target - timedelta(days=1))
    assert _counts(df)["2026-12-13"] == 48
    assert df["settlement_date"].max() == "2026-12-13"      # nothing from the target day


def test_overlapping_requests_do_not_double_the_volume(api):
    df = fm.fetch_mid_range(date(2026, 6, 1), date(2026, 6, 14))
    assert not df.duplicated(["settlement_date", "settlement_period"]).any()
    assert (df["mid_volume"] == 40.0).all()
    expected = (30 * (100 + df["settlement_period"]) + 10 * (200 + df["settlement_period"])) / 40
    pd.testing.assert_series_equal(df["mid_price"], expected, check_names=False, check_dtype=False)


def test_requests_stay_within_the_span_known_to_work(api):
    fm.fetch_mid_range(date(2026, 1, 1), date(2026, 2, 15))
    assert max(hi - lo for lo, hi in api.requests) <= pd.Timedelta(days=6)


def test_incomplete_days_are_logged(api, caplog):
    api.drop = {"2026-01-07"}
    with caplog.at_level(logging.WARNING):
        fm.fetch_mid_range(date(2026, 1, 5), date(2026, 1, 9))
    assert "2026-01-07 (0/48)" in caplog.text
    caplog.clear()
    api.drop = set()
    with caplog.at_level(logging.WARNING):
        fm.fetch_mid_range(date(2026, 1, 5), date(2026, 1, 9))
    assert not caplog.text


def test_append_repairs_the_tail_and_stops_at_yesterday(api, monkeypatch, tmp_path):
    class Today(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 15)

    out = tmp_path / "mid.csv"
    # What the old code left behind: the last stored day holds period 1 only
    old = [("2026-12-13", s) for s in range(1, 49)] + [("2026-12-14", 1)]
    pd.DataFrame(old, columns=["settlement_date", "settlement_period"]).assign(
        mid_price=1.0, mid_volume=1.0).to_csv(out, index=False)
    monkeypatch.setattr(fm, "date", Today)
    monkeypatch.setattr(fm, "OUTPUT_FILE", out)
    monkeypatch.setattr(sys, "argv", ["fetch_mid.py", "--append"])
    fm.main()
    assert _counts(pd.read_csv(out)) == {"2026-12-13": 48, "2026-12-14": 48}
