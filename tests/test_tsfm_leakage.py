"""
Leakage tests for the Phase 5d foundation model harness (src/models/eval_tsfm.py).

The forecast for day D may use prices and MID up to the end of D-1, plus the
D-1 12:00Z vintages and calendar for day D.  These tests replace everything else
with absurd values and require that nothing changes.  Each has a control showing
that the same test does notice a change in data the model is allowed to use.

Synthetic data only: dataset_5yr.csv is not in git.  The last test runs the real
Chronos-3 code with random weights, and is skipped where chronos is not installed.

They cannot check that da_vintages.csv itself respects the 12:00Z cutoff: the
file has no publication time.  That is fetch_da_vintages.py's job.

Run with:  pytest tests/test_tsfm_leakage.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
import eval_tsfm as t

DAY = pd.Timestamp("2025-11-12")
CTX = 30


def _raw(start="2025-09-20", end="2025-11-20"):
    rng = np.random.default_rng(1)
    rows = [(d, s) for d in pd.date_range(start, end)
            for s in range(1, {"2025-10-26": 50}.get(str(d.date()), 48) + 1)]
    df = pd.DataFrame(rows, columns=t.KEYS)
    n = len(df)
    df["ssp"] = df["ssp_raw"] = 80 + 30 * np.sin(df["settlement_period"] / 8) + rng.normal(0, 10, n)
    df["windfor_fc_mw"] = rng.uniform(2_000, 15_000, n)
    df["tsdf_fc_mw"] = rng.uniform(20_000, 40_000, n)
    df["surplus_fc_mw"] = rng.uniform(1_000, 9_000, n)
    df["mid_price"] = df["ssp"] + rng.normal(0, 5, n)
    return df


@pytest.fixture
def grid():
    df = _raw()
    return t.build_grid(df[t.KEYS + ["ssp", "ssp_raw"]],
                        df[t.KEYS + ["windfor_fc_mw", "tsdf_fc_mw", "surplus_fc_mw"]],
                        df[t.KEYS + ["mid_price"]], holidays=set())


def _flat(item):
    parts = [item["target"]]
    for block in ("past_covariates", "future_covariates"):
        parts += [item[block][k] for k in sorted(item.get(block, {}))]
    return np.concatenate(parts)


class ProbePipeline:
    """Stand-in for Chronos-3 whose output depends on every number it is given."""

    def __init__(self):
        self.calls = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kw):
        self.calls.append((len(inputs), kw))
        flat = np.nan_to_num(np.concatenate([_flat(i) for i in inputs]).astype(float))
        total = float(flat @ np.arange(1, len(flat) + 1))
        base = np.full((1, prediction_length, len(quantile_levels)), total)
        return [base + np.asarray(quantile_levels)], None


@pytest.mark.parametrize("covariates", [False, True])
def test_input_ignores_everything_unknown(grid, covariates):
    a = _flat(t.build_input(grid, DAY, CTX, covariates))
    b = _flat(t.build_input(t.corrupt_from(grid, DAY), DAY, CTX, covariates))
    np.testing.assert_array_equal(a, b)


def test_corruption_reaches_every_unknown_value(grid):
    bad, d = t.corrupt_from(grid, DAY), grid.index.get_level_values(0)
    for c in ["price"] + t.PAST_ONLY:
        assert (bad.loc[d >= DAY, c] != grid.loc[d >= DAY, c]).all()
        pd.testing.assert_series_equal(bad.loc[d < DAY, c], grid.loc[d < DAY, c])
    for c in t.KNOWN_FUTURE:
        assert (bad.loc[d > DAY, c] != grid.loc[d > DAY, c]).all()
        pd.testing.assert_series_equal(bad.loc[d <= DAY, c], grid.loc[d <= DAY, c])


@pytest.mark.parametrize("column, offset", [("price", -1), ("mid_price", -1), ("windfor_fc_mw", 0)])
def test_control_allowed_data_does_change_the_input(grid, column, offset):
    changed = grid.copy()
    changed.loc[(DAY + pd.Timedelta(days=offset), 48), column] += 500
    a = _flat(t.build_input(grid, DAY, CTX, True))
    b = _flat(t.build_input(changed, DAY, CTX, True))
    assert not np.array_equal(a, b)


def test_future_covariates_are_only_the_known_ones(grid):
    item = t.build_input(grid, DAY, CTX, True)
    assert set(item["future_covariates"]) == set(t.KNOWN_FUTURE)
    assert not set(item["future_covariates"]) & {"price", "mid_price"}
    assert len(item["target"]) == CTX * 48
    np.testing.assert_allclose(item["target"][-48:],
                               grid.loc[[DAY - pd.Timedelta(days=1)], "price"], rtol=1e-6)


def test_later_days_in_the_same_run_do_not_leak(grid):
    """Day D+1's history contains day D's answer, so days must not share a call."""
    days = [(DAY + pd.Timedelta(days=i), "x") for i in range(4)]
    clean, dirty = ProbePipeline(), ProbePipeline()
    a = t.forecast_days(clean, grid, days, CTX, True)
    b = t.forecast_days(dirty, t.corrupt_from(grid, DAY), days, CTX, True)
    first = a["settlement_date"] == str(DAY.date())
    np.testing.assert_array_equal(a.loc[first, "pred"], b.loc[first, "pred"])
    assert (a.loc[~first, "pred"].to_numpy() != b.loc[~first, "pred"].to_numpy()).all()   # control
    for n_inputs, kw in clean.calls:
        assert n_inputs == 1
        assert kw["cross_learning"] is False      # Chronos-3 defaults to True


def test_days_before_the_training_cutoff_are_refused(grid):
    with pytest.raises(ValueError, match="training cutoff"):
        t.build_input(grid, t.TRAINING_CUTOFF, CTX, True)


def test_stale_price_history_is_refused(grid):
    grid.loc[(DAY - pd.Timedelta(days=1), slice(30, 48)), "price"] = np.nan
    with pytest.raises(ValueError, match="previous day"):
        t.build_input(grid, DAY, CTX, True)


def test_clock_changes_keep_48_periods():
    df = _raw("2026-03-20", "2026-04-05")
    df = df[~((df["settlement_date"] == "2026-03-29") & (df["settlement_period"] > 46))]
    spring = t.build_grid(df, df, df, set())
    assert (spring.groupby(level=0).size() == 48).all()
    assert spring["price"].isna().sum() == 2
    df = _raw()
    autumn = t.build_grid(df, df, df, set())
    assert len(autumn.loc[["2025-10-26"]]) == 48


@pytest.mark.parametrize("change, regime, cov, word", [
    (0.94, 1.00, 0.44, "CONFIRM"), (0.96, 1.00, 0.44, "HOLD"), (0.90, 1.05, 0.44, "HOLD"),
    (0.90, 1.00, 0.40, "HOLD"), (0.98, 0.90, 0.80, "CLOSE"), (1.05, 1.20, 0.80, "CLOSE")])
def test_gate_matches_the_plan(change, regime, cov, word):
    g = t.gate({"mae": 30 * change, "hgbr_mae": 30, "regime_mae": 48 * regime,
                "hgbr_regime_mae": 48, "cov": cov, "hgbr_cov": 0.438})
    assert g["action"].startswith(word)


def test_real_chronos3_code_does_not_leak(grid):
    """Real pipeline, random weights: also shows why cross_learning must be off."""
    pytest.importorskip("chronos")
    torch = pytest.importorskip("torch")
    from chronos import Chronos3Pipeline
    from chronos.chronos3.config import Chronos3Config
    from chronos.chronos3.model import Chronos3Model

    torch.manual_seed(0)
    cfg = Chronos3Config(d_model=32, d_kv=16, d_ff=64, num_layers=2, num_heads=2, chronos_config=dict(
        context_length=2048, input_patch_size=16, input_patch_stride=16, output_patch_size=16,
        quantiles=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], max_output_patches=4))
    model = Chronos3Model(cfg).eval()
    with torch.no_grad():                         # some layers start at zero
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    pipe = Chronos3Pipeline(model)

    bad = t.corrupt_from(grid, DAY)
    a = t.predict_one(pipe, t.build_input(grid, DAY, CTX, True))
    np.testing.assert_array_equal(a, t.predict_one(pipe, t.build_input(bad, DAY, CTX, True)))
    yesterday_changed = t.corrupt_from(grid, DAY - pd.Timedelta(days=1))
    assert not np.array_equal(a, t.predict_one(pipe, t.build_input(yesterday_changed, DAY, CTX, True)))

    # What the library default would do with two origins in one batch
    def batched(g):
        items = [t.build_input(g, DAY + pd.Timedelta(days=i), CTX, True) for i in range(2)]
        return np.asarray(pipe.predict_quantiles(items, prediction_length=48,
                                                 quantile_levels=t.QUANTILES)[0][0])
    assert not np.array_equal(batched(grid), batched(bad))
