"""
Tests for the Chronos-3 shadow forecast (src/models/forecast_tsfm.py).

Run with:  pytest tests/test_forecast_tsfm.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tsfm_leakage import CTX, DAY, ProbePipeline, grid      # noqa: F401  (fixture)
import forecast_tsfm as f
import eval_tsfm as t

TODAY = DAY.date()


def _run(grid, path, days=(DAY,), today=TODAY, pipe=None):
    return f.run(list(days), today, grid, lambda: pipe or ProbePipeline(), CTX, path)


def test_writes_one_complete_live_day(grid, tmp_path):
    p = tmp_path / "h.csv"
    assert _run(grid, p) == 1
    df = pd.read_csv(p)
    assert list(df.columns) == f.COLUMNS and len(df) == 48
    assert set(df["source"]) == {"live"} and df["issued_at"].str.endswith("Z").all()
    assert (df["chronos_q10"] <= df["chronos_pred"]).all() and (df["chronos_pred"] <= df["chronos_q90"]).all()


def test_first_forecast_is_never_replaced(grid, tmp_path):
    p = tmp_path / "h.csv"
    _run(grid, p)
    before = p.read_text()
    changed = grid.copy()
    changed["price"] += 50
    assert _run(changed, p) == 0
    assert p.read_text() == before


def test_past_days_are_marked_backfill(grid, tmp_path):
    p = tmp_path / "h.csv"
    days = [DAY - pd.Timedelta(days=i) for i in (2, 1, 0)]
    assert _run(grid, p, days) == 3
    src = pd.read_csv(p).groupby("settlement_date")["source"].first()
    assert src.tolist() == ["backfill", "backfill", "live"]


def test_forecast_does_not_see_the_target_day(grid, tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _run(grid, a)
    _run(t.corrupt_from(grid, DAY), b)
    pd.testing.assert_series_equal(pd.read_csv(a)["chronos_pred"], pd.read_csv(b)["chronos_pred"])


@pytest.mark.parametrize("column", ["tsdf_fc_mw", "windfor_fc_mw"])
def test_missing_day_ahead_inputs_write_nothing(grid, tmp_path, column):
    grid.loc[DAY, column] = np.nan
    with pytest.raises(SystemExit, match="No forecast"):
        _run(grid, tmp_path / "h.csv")
    assert not (tmp_path / "h.csv").exists()


def test_missing_prices_for_yesterday_write_nothing(grid, tmp_path):
    grid.loc[DAY - pd.Timedelta(days=1), "price"] = np.nan
    with pytest.raises(SystemExit, match="No forecast"):
        _run(grid, tmp_path / "h.csv")


def test_future_days_are_refused(grid, tmp_path):
    with pytest.raises(ValueError, match="beyond today"):
        _run(grid, tmp_path / "h.csv", [DAY + pd.Timedelta(days=1)])


def test_recent_prices_come_from_elexon(monkeypatch):
    import fetch_elexon
    seen = {}

    def fake(start, end):
        seen["range"] = (str(start), str(end))
        return pd.DataFrame({"settlement_date": str(end), "settlement_period": range(1, 49), "ssp": 70.0})

    monkeypatch.setattr(fetch_elexon, "fetch_range", fake)
    df = f.recent_prices(pd.Timestamp("2025-11-10"), pd.Timestamp("2025-11-11"))
    assert seen["range"] == ("2025-11-10", "2025-11-11")
    assert (df["ssp_raw"] == 70.0).all() and len(df) == 48
    assert f.recent_prices(pd.Timestamp("2025-11-12"), pd.Timestamp("2025-11-11")).empty
