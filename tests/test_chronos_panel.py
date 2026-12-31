"""Tests for the data behind the Chronos-3 dashboard section.  Skipped without Streamlit."""

import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "dashboard"))
import chronos_panel as p


def _day(date, value, col, **extra):
    return pd.DataFrame({"settlement_date": date, "settlement_period": range(1, 49), col: value, **extra})


def _hist(date, value, source="live"):
    return _day(date, value, "chronos_pred", chronos_q10=value - 10, chronos_q90=value + 10, source=source)


def test_evidence_matches_the_written_results():
    ev = p.load_evidence(ROOT)
    text = (ROOT / "docs" / "phase5d-results.md").read_text()
    for k in ("back_chronos", "back_hgbr", "held_chronos", "held_hgbr"):
        assert f"{ev[k]:.2f}" in text, k
    assert ev["held_days"] == 44


def test_scoreboard_uses_only_days_both_models_have():
    d1, d2, d3, old = "2026-12-20", "2026-12-21", "2026-12-22", "2026-12-10"
    hist = pd.concat([_hist(d, 100.0) for d in (d1, d2, old)] + [_hist(d3, 100.0, "backfill")])
    hgbr = pd.concat([_day(d, 90.0, "hgbr") for d in (d1, d3, old)])          # d2 has no HGBR
    actual = pd.concat([_day(d, 105.0, "actual") for d in (d1, d2, d3, old)])
    s = p.scoreboard(hist, hgbr, actual)
    assert s["settlement_date"].tolist() == [d1, d3]                         # old is before FAIR_FROM
    assert s["source"].tolist() == ["live", "backfill"]
    assert (s["chronos"] == 5).all() and (s["hgbr"] == 15).all() and (s["coverage"] == 1).all()


def test_part_settled_days_are_not_scored():
    d = "2026-12-20"
    s = p.scoreboard(_hist(d, 1.0), _day(d, 1.0, "hgbr"), _day(d, 1.0, "actual").head(20))
    assert s.empty


def test_archives_containing_actuals_are_not_used(tmp_path):
    f = tmp_path / "model_assets" / "forecasts"
    f.mkdir(parents=True)
    _day("2026-12-20", 1.0, "ssp_q50", is_actual=[True] + [False] * 47).to_csv(
        f / "forecast_phase3_2026-12-20.csv", index=False)
    _day("2026-12-20", 2.0, "ssp_q50", is_actual=False).to_csv(
        f / "forecast_phase3_2026-12-20_shadow.csv", index=False)
    assert (p.load_hgbr(tmp_path, ["2026-12-20"])["hgbr"] == 2.0).all()


def test_two_day_ahead_archives_are_not_used(tmp_path):
    f = tmp_path / "model_assets" / "forecasts"
    f.mkdir(parents=True)
    _day("2026-12-20", 1.0, "ssp_q50", archive_source="H+2").to_csv(
        f / "forecast_phase3_2026-12-20.csv", index=False)
    assert p.load_hgbr(tmp_path, ["2026-12-20"]).empty
