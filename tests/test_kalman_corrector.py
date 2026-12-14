"""
Unit tests for KalmanCorrector in src/models/correctors.py.

Scenarios:
    (a) estimate tracks a drifting bias across sequential hourly updates
    (b) single spike SP is down-weighted (K < 1), not chased
    (c) daily reset fires correctly on a new forecast date
    (d) PI band widens with large P (early-day) and narrows with small P (late-day)
    (e) quantile monotonicity Q10 ≤ Q50 ≤ Q90 always holds

Run with:  pytest tests/test_kalman_corrector.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
from correctors import KalmanCorrector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_forecast(
    n: int = 48,
    base_q50: float = 80.0,
    date: str = "2026-06-16",
) -> pd.DataFrame:
    """48-row forecast DataFrame including settlement_date for daily-reset detection."""
    rows = []
    for sp in range(1, n + 1):
        rows.append({
            "settlement_date":   date,
            "settlement_period": sp,
            "ssp_predicted":     base_q50,
            "ssp_q10":           base_q50 - 10.0,
            "ssp_q50":           base_q50,
            "ssp_q90":           base_q50 + 10.0,
            "is_actual":         False,
        })
    return pd.DataFrame(rows)


def fresh_state(corrector: KalmanCorrector, date: str = "2026-06-16") -> dict:
    """State at the start of a new day (x̂=0, P=P₀)."""
    return {"x_hat": 0.0, "P": corrector.P0, "forecast_date": date, "last_update": ""}


# ---------------------------------------------------------------------------
# (a) Tracks a drifting bias across sequential hourly updates
# ---------------------------------------------------------------------------

class TestBiasTracking:
    def test_converges_to_constant_bias(self):
        """
        After 6 hourly calls with a consistent +£10 residual, x̂ should be
        within £2 of the true bias.
        """
        TRUE_BIAS = 10.0
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        state = {}

        for call in range(6):
            # Each call observes 5 more settled SPs (SP 1→5, 1→10, …, 1→30)
            n_settled = 5 * (call + 1)
            actuals = {sp: 80.0 + TRUE_BIAS for sp in range(1, n_settled + 1)}
            _, state = corrector(fc, actuals, state)

        assert abs(state["x_hat"] - TRUE_BIAS) < 2.0

    def test_estimate_increases_monotonically_toward_bias(self):
        """x̂ should increase each call when the residual is consistently positive."""
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        state = {}
        prev_x_hat = 0.0

        for call in range(5):
            actuals = {sp: 90.0 for sp in range(1, 6 * (call + 1) + 1)}
            _, state = corrector(fc, actuals, state)
            assert state["x_hat"] > prev_x_hat
            prev_x_hat = state["x_hat"]

    def test_state_carries_x_hat_and_P(self):
        """Returned state must contain x_hat, P, forecast_date, last_update."""
        corrector = KalmanCorrector()
        fc = make_forecast()
        _, state = corrector(fc, {1: 90.0, 2: 92.0}, {})

        assert "x_hat" in state
        assert "P" in state
        assert "forecast_date" in state
        assert "last_update" in state

    def test_P_decreases_as_more_sps_settle(self):
        """Each successive update with more settled SPs should reduce posterior P."""
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        state = {}
        prev_P = corrector.P0

        for call in range(5):
            actuals = {sp: 85.0 for sp in range(1, 5 * (call + 1) + 1)}
            _, state = corrector(fc, actuals, state)
            assert state["P"] < prev_P
            prev_P = state["P"]


# ---------------------------------------------------------------------------
# (b) Single spike SP is down-weighted (K < 1), not chased
# ---------------------------------------------------------------------------

class TestSpikeDownweighting:
    def test_single_spike_not_fully_chased(self):
        """
        With only 1 settled SP and z = +£200, K < 1 so x̂ < 200.
        Kalman gain: P_minus / (P_minus + R), where P_minus = P0 + Q ≈ 1246
        and R = σ²_SP / 1 = 1225.  K ≈ 0.504 → x̂ ≈ 100.8.
        """
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)

        actuals = {1: 280.0}  # z = 280 − 80 = 200
        _, state = corrector(fc, actuals, {})

        assert state["x_hat"] < 200.0   # not chased to the spike
        assert state["x_hat"] > 0.0     # but some update happened

    def test_kalman_gain_less_than_one(self):
        """
        K = P_minus / (P_minus + R) < 1 always (since R > 0).
        Verify numerically for n=1 from a fresh prior.
        """
        corrector = KalmanCorrector()
        P_minus = corrector.P0 + corrector.Q
        R = corrector.sigma_sp ** 2 / 1
        K = P_minus / (P_minus + R)
        assert 0 < K < 1

    def test_more_settled_sps_means_larger_K(self):
        """
        With n=1 vs n=20 settled SPs, K should be larger for n=20
        (more observations → more confident in z_t).
        """
        corrector = KalmanCorrector()
        P_minus = corrector.P0 + corrector.Q

        R_n1  = corrector.sigma_sp ** 2 / 1
        R_n20 = corrector.sigma_sp ** 2 / 20
        K_n1  = P_minus / (P_minus + R_n1)
        K_n20 = P_minus / (P_minus + R_n20)

        assert K_n20 > K_n1

    def test_x_hat_matches_expected_formula(self):
        """
        From a cold start (x̂=0, P=P₀), one settled SP with z=200:
        x̂_new = K * z, where K = (P₀+Q) / (P₀+Q+σ²_SP).
        """
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        actuals = {1: 280.0}  # z = 200

        _, state = corrector(fc, actuals, {})

        P_minus  = corrector.P0 + corrector.Q
        R        = corrector.sigma_sp ** 2 / 1
        K        = P_minus / (P_minus + R)
        expected = K * 200.0

        assert abs(state["x_hat"] - expected) < 0.01


# ---------------------------------------------------------------------------
# (c) Daily reset fires correctly on a new forecast date
# ---------------------------------------------------------------------------

class TestDailyReset:
    def test_stale_state_resets_to_zero(self):
        """A state carrying yesterday's date should reset to x̂=0, P=P₀."""
        corrector = KalmanCorrector()
        stale = {
            "x_hat":         50.0,
            "P":             100.0,
            "forecast_date": "2026-06-15",
            "last_update":   "2026-06-15T17:30",
        }

        fc = make_forecast(date="2026-06-16")
        # No actuals → early return after reset, so we see the reset state directly
        _, new_state = corrector(fc, {}, stale)

        assert new_state["forecast_date"] == "2026-06-16"
        assert new_state["x_hat"] == pytest.approx(0.0)
        assert new_state["P"] == pytest.approx(corrector.P0)

    def test_reset_then_update_starts_from_prior(self):
        """
        After a date change, the Kalman update should use P₀ as the prior,
        not the stale P from yesterday.
        """
        corrector = KalmanCorrector()
        stale = {"x_hat": 50.0, "P": 10.0, "forecast_date": "2026-06-15", "last_update": ""}

        fc = make_forecast(base_q50=80.0, date="2026-06-16")
        actuals = {sp: 85.0 for sp in range(1, 11)}  # n=10, z=5

        _, new_state = corrector(fc, actuals, stale)

        # Expected: fresh prior P₀=1225, P_minus=1246, R=122.5, K=0.910, x̂=4.55
        P_minus  = corrector.P0 + corrector.Q
        R        = corrector.sigma_sp ** 2 / 10
        K        = P_minus / (P_minus + R)
        expected_x_hat = K * 5.0

        assert new_state["forecast_date"] == "2026-06-16"
        assert abs(new_state["x_hat"] - expected_x_hat) < 0.5

    def test_same_date_no_reset(self):
        """A state with today's date should carry x̂ forward (no reset)."""
        corrector = KalmanCorrector()
        today_state = {"x_hat": 12.0, "P": 50.0, "forecast_date": "2026-06-16", "last_update": ""}

        fc = make_forecast(base_q50=80.0, date="2026-06-16")
        actuals = {sp: 80.0 for sp in range(1, 6)}  # z = 0

        _, new_state = corrector(fc, actuals, today_state)

        # z=0 so x̂ should move from 12.0 toward 0, not reset to 0
        assert new_state["forecast_date"] == "2026-06-16"
        assert new_state["x_hat"] < 12.0   # moved toward z=0 ...
        assert new_state["x_hat"] > 0.0    # ... but didn't fully reset

    def test_empty_state_treated_as_cold_start(self):
        """Empty state dict (first call of the day) acts the same as a reset."""
        corrector = KalmanCorrector()
        fc = make_forecast(date="2026-06-16")

        _, state = corrector(fc, {}, {})

        assert state["forecast_date"] == "2026-06-16"
        assert state["x_hat"] == pytest.approx(0.0)
        assert state["P"] == pytest.approx(corrector.P0)


# ---------------------------------------------------------------------------
# (d) PI band widens early-day (large P) and narrows late-day (small P)
# ---------------------------------------------------------------------------

class TestPIWidening:
    def _mean_spread(self, df: pd.DataFrame, settled: dict) -> float:
        unsettled = df[~df["settlement_period"].isin(settled)]
        return float((unsettled["ssp_q90"] - unsettled["ssp_q10"]).mean())

    def test_large_P_gives_wider_PI_than_small_P(self):
        """
        Directly inject states with large vs small P and confirm the PI spread
        scales with sqrt(P).
        """
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        actuals = {1: 90.0}  # z=10, n=1

        large_P_state = {"x_hat": 0.0, "P": 900.0, "forecast_date": "2026-06-16", "last_update": ""}
        small_P_state = {"x_hat": 0.0, "P": 25.0,  "forecast_date": "2026-06-16", "last_update": ""}

        out_large, _ = corrector(fc, actuals, large_P_state)
        out_small, _ = corrector(fc, actuals, small_P_state)

        spread_large = self._mean_spread(out_large, actuals)
        spread_small = self._mean_spread(out_small, actuals)
        base_spread  = (fc["ssp_q90"] - fc["ssp_q10"]).mean()

        assert spread_large > spread_small
        assert spread_large > base_spread

    def test_PI_widens_beyond_base(self):
        """With P=P₀ (early-day, zero prior knowledge), PI must be wider than base."""
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        actuals = {sp: 85.0 for sp in range(1, 4)}  # 3 SPs, z=5

        out, _ = corrector(fc, actuals, {})

        unsettled = out[~out["settlement_period"].isin(actuals)]
        spread_out  = float((unsettled["ssp_q90"] - unsettled["ssp_q10"]).mean())
        base_spread = float((fc["ssp_q90"] - fc["ssp_q10"]).mean())

        assert spread_out > base_spread

    def test_decay_narrows_PI_at_horizon(self):
        """PI uncertainty decays with γ^h, so the last SP should have a narrower
        band than the first unsettled SP."""
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        actuals = {1: 90.0}  # only SP 1 settled

        out, _ = corrector(fc, actuals, {})
        unsettled = out[out["settlement_period"] > 1].sort_values("settlement_period")

        spread_h0  = float(unsettled.iloc[0]["ssp_q90"] - unsettled.iloc[0]["ssp_q10"])
        spread_hN  = float(unsettled.iloc[-1]["ssp_q90"] - unsettled.iloc[-1]["ssp_q10"])

        assert spread_h0 > spread_hN


# ---------------------------------------------------------------------------
# (e) Quantile monotonicity: Q10 ≤ Q50 ≤ Q90 always
# ---------------------------------------------------------------------------

class TestQuantileMonotonicity:
    def _assert_monotone(self, df: pd.DataFrame) -> None:
        assert (df["ssp_q10"] <= df["ssp_q50"]).all(), "Q10 > Q50 violation"
        assert (df["ssp_q50"] <= df["ssp_q90"]).all(), "Q50 > Q90 violation"

    def test_large_positive_correction(self):
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        actuals = {sp: 200.0 for sp in range(1, 11)}  # z = +120, extreme
        out, _ = corrector(fc, actuals, {})
        self._assert_monotone(out)

    def test_large_negative_correction(self):
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        actuals = {sp: 20.0 for sp in range(1, 11)}  # z = -60, strong downward
        out, _ = corrector(fc, actuals, {})
        self._assert_monotone(out)

    def test_single_extreme_spike(self):
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        actuals = {1: 500.0}  # huge spike on SP 1
        out, _ = corrector(fc, actuals, {})
        self._assert_monotone(out)

    def test_large_P_with_prior_negative_x_hat(self):
        """Wide uncertainty band + negative prior bias: still monotone."""
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        state = {"x_hat": -30.0, "P": 900.0, "forecast_date": "2026-06-16", "last_update": ""}
        actuals = {sp: 75.0 for sp in range(1, 5)}  # z = -5
        out, _ = corrector(fc, actuals, state)
        self._assert_monotone(out)

    def test_no_settled_sps_monotone(self):
        """With no actuals, forecast is returned unchanged and must be monotone."""
        corrector = KalmanCorrector()
        fc = make_forecast(base_q50=80.0)
        out, _ = corrector(fc, {}, {})
        self._assert_monotone(out)
