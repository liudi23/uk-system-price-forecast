"""
Unit tests for src/models/correctors.py.
Run with:  pytest tests/test_correctors.py -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
from correctors import AlphaCorrector, load_state, save_state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_forecast(n: int = 48, base_q50: float = 80.0) -> pd.DataFrame:
    """48-row forecast DataFrame matching the schema produced by run_forecast()."""
    rows = []
    for sp in range(1, n + 1):
        rows.append({
            "settlement_period": sp,
            "ssp_predicted": base_q50,
            "ssp_q10":       base_q50 - 10.0,
            "ssp_q50":       base_q50,
            "ssp_q90":       base_q50 + 10.0,
            "is_actual":     False,
        })
    return pd.DataFrame(rows)


def make_actuals(sp_range, actual: float = 90.0) -> dict:
    """Build settled_actuals dict for settlement periods in sp_range."""
    return {sp: actual for sp in sp_range}


# ---------------------------------------------------------------------------
# AlphaCorrector — basic behaviour
# ---------------------------------------------------------------------------

class TestAlphaCorrectorBasic:
    def test_returns_copy_not_inplace(self):
        fc = make_forecast()
        corrector = AlphaCorrector()
        out, _ = corrector(fc, make_actuals(range(1, 10)), {})
        assert out is not fc

    def test_output_schema_unchanged(self):
        fc = make_forecast()
        corrector = AlphaCorrector()
        out, _ = corrector(fc, make_actuals(range(1, 10)), {})\

        assert list(out.columns) == list(fc.columns)
        assert len(out) == len(fc)

    def test_no_actuals_returns_unchanged(self):
        fc = make_forecast()
        corrector = AlphaCorrector()
        out, state = corrector(fc, {}, {})
        pd.testing.assert_frame_equal(out, fc)
        assert state == {}

    def test_stateless_returns_empty_state(self):
        corrector = AlphaCorrector()
        _, state = corrector(make_forecast(), make_actuals(range(1, 10)), {"x": 1.0})
        assert state == {}


# ---------------------------------------------------------------------------
# AlphaCorrector — correction logic
# ---------------------------------------------------------------------------

class TestAlphaCorrectorLogic:
    """Verify byte-identical behaviour with the original _SHAPE_ALPHA block."""

    def test_correction_applied_to_unsettled_sps(self):
        # SP 1–10 settled at 90, base forecast 80 → mean_err = 10 → correction = 4
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 11), actual=90.0)
        corrector = AlphaCorrector(alpha=0.4, dead_band=0.5)
        out, _ = corrector(fc, actuals, {})

        unsettled = out[~out["settlement_period"].isin(actuals)]
        assert np.allclose(unsettled["ssp_q50"].values, 84.0)
        assert np.allclose(unsettled["ssp_predicted"].values, 84.0)
        assert np.allclose(unsettled["ssp_q10"].values, 74.0)
        assert np.allclose(unsettled["ssp_q90"].values, 94.0)

    def test_settled_sps_not_modified_by_corrector(self):
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 11), actual=90.0)
        corrector = AlphaCorrector()
        out, _ = corrector(fc, actuals, {})

        settled = out[out["settlement_period"].isin(actuals)]
        # Corrector must NOT replace settled SPs with actuals — that's Option 1's job
        assert np.allclose(settled["ssp_q50"].values, 80.0)

    def test_dead_band_suppresses_small_correction(self):
        # mean_err = 1.0, alpha = 0.4 → correction = 0.4 < dead_band 0.5 → no change
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 11), actual=81.0)  # mean_err = 1.0
        corrector = AlphaCorrector(alpha=0.4, dead_band=0.5)
        out, _ = corrector(fc, actuals, {})

        unsettled = out[~out["settlement_period"].isin(actuals)]
        assert np.allclose(unsettled["ssp_q50"].values, 80.0)

    def test_dead_band_threshold_exact(self):
        # |correction| exactly == dead_band → no change (strictly greater required)
        fc = make_forecast(base_q50=80.0)
        # mean_err * alpha = dead_band exactly: mean_err = 0.5/0.4 = 1.25
        actuals = make_actuals(range(1, 11), actual=81.25)
        corrector = AlphaCorrector(alpha=0.4, dead_band=0.5)
        out, _ = corrector(fc, actuals, {})

        unsettled = out[~out["settlement_period"].isin(actuals)]
        assert np.allclose(unsettled["ssp_q50"].values, 80.0)

    def test_negative_correction(self):
        # actuals below forecast → correction shifts unsettled SPs down
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 11), actual=65.0)  # mean_err = -15 → correction = -6
        corrector = AlphaCorrector(alpha=0.4, dead_band=0.5)
        out, _ = corrector(fc, actuals, {})

        unsettled = out[~out["settlement_period"].isin(actuals)]
        assert np.allclose(unsettled["ssp_q50"].values, 74.0)

    def test_all_sps_settled_no_unsettled_to_correct(self):
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 49), actual=90.0)
        corrector = AlphaCorrector()
        out, _ = corrector(fc, actuals, {})
        # No unsettled SPs → all rows unchanged by corrector
        pd.testing.assert_frame_equal(out, fc)

    def test_output_rounded_to_2dp(self):
        fc = make_forecast(base_q50=80.0)
        # mean_err = 3.333..., correction = 1.333...
        actuals = make_actuals(range(1, 10), actual=83.333)
        corrector = AlphaCorrector(alpha=0.4, dead_band=0.5)
        out, _ = corrector(fc, actuals, {})

        unsettled = out[~out["settlement_period"].isin(actuals)]
        vals = unsettled["ssp_q50"].values
        assert all(round(float(v), 2) == float(v) for v in vals)

    def test_byte_identical_to_original_block(self):
        """
        Reproduce the original inline _SHAPE_ALPHA block exactly and confirm
        AlphaCorrector produces the same output on every column.
        """
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 20), actual=95.0)
        _SHAPE_ALPHA = 0.4

        # ── Original logic (verbatim copy) ────────────────────────────────
        ref = fc.copy()
        _settled = set(actuals)
        _unsettled_mask = ~ref["settlement_period"].isin(_settled)
        _settled_rows = ref[ref["settlement_period"].isin(_settled)]
        _actual_vals = [actuals[sp] for sp in _settled_rows["settlement_period"]]
        _fc_vals = _settled_rows["ssp_q50"].tolist()
        _mean_err = float(np.mean([a - f for a, f in zip(_actual_vals, _fc_vals)]))
        _correction = _SHAPE_ALPHA * _mean_err
        if _unsettled_mask.any() and abs(_correction) > 0.5:
            for _col in ("ssp_predicted", "ssp_q10", "ssp_q50", "ssp_q90"):
                ref.loc[_unsettled_mask, _col] = (
                    ref.loc[_unsettled_mask, _col] + _correction
                ).round(2)
        # ── ────────────────────────────────────────────────────────────────

        corrector = AlphaCorrector(alpha=0.4, dead_band=0.5)
        out, _ = corrector(fc, actuals, {})

        for col in ("ssp_predicted", "ssp_q10", "ssp_q50", "ssp_q90"):
            pd.testing.assert_series_equal(
                out[col].reset_index(drop=True),
                ref[col].reset_index(drop=True),
                check_names=False,
                obj=f"column {col}",
            )

    def test_custom_alpha(self):
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 11), actual=90.0)  # mean_err = 10
        corrector = AlphaCorrector(alpha=0.6, dead_band=0.5)
        out, _ = corrector(fc, actuals, {})

        unsettled = out[~out["settlement_period"].isin(actuals)]
        assert np.allclose(unsettled["ssp_q50"].values, 86.0)

    def test_incoming_state_ignored(self):
        fc = make_forecast(base_q50=80.0)
        actuals = make_actuals(range(1, 11), actual=90.0)
        corrector = AlphaCorrector()
        out_with, _ = corrector(fc, actuals, {"x_hat": 99.0, "P": 50.0})
        out_without, _ = corrector(fc, actuals, {})

        pd.testing.assert_frame_equal(out_with, out_without)


# ---------------------------------------------------------------------------
# State persistence: load_state / save_state
# ---------------------------------------------------------------------------

class TestStatePersistence:
    def test_load_missing_file_returns_empty(self, tmp_path):
        state = load_state(tmp_path / "nonexistent.json")
        assert state == {}

    def test_load_malformed_json_returns_empty(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("not valid json {{{")
        state = load_state(p)
        assert state == {}

    def test_load_non_dict_json_returns_empty(self, tmp_path):
        p = tmp_path / "list.json"
        p.write_text("[1, 2, 3]")
        state = load_state(p)
        assert state == {}

    def test_round_trip_simple(self, tmp_path):
        p = tmp_path / "state.json"
        original = {"x_hat": 3.14, "P": 21.0, "date": "2026-06-16"}
        save_state(original, p)
        loaded = load_state(p)
        assert loaded == original

    def test_round_trip_empty_dict(self, tmp_path):
        p = tmp_path / "state.json"
        save_state({}, p)
        assert load_state(p) == {}

    def test_save_creates_parent_directory(self, tmp_path):
        p = tmp_path / "deep" / "nested" / "state.json"
        save_state({"k": 1}, p)
        assert p.exists()
        assert load_state(p) == {"k": 1}

    def test_save_overwrites_existing(self, tmp_path):
        p = tmp_path / "state.json"
        save_state({"v": 1}, p)
        save_state({"v": 2}, p)
        assert load_state(p) == {"v": 2}

    def test_load_empty_dict_stateless_corrector(self, tmp_path):
        """AlphaCorrector always writes {} — load after save returns {}."""
        p = tmp_path / "state.json"
        corrector = AlphaCorrector()
        fc = make_forecast()
        _, new_state = corrector(fc, make_actuals(range(1, 5)), {})
        save_state(new_state, p)
        assert load_state(p) == {}
