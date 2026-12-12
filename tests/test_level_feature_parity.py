"""
Train/serve parity for the Phase 3 level model.

Regression test for the 2026-12-12 finding: at inference, level features that
the code never set were fed as 0.0 via lf.get(c, 0.0).  cpi_index / cpi_yoy
(~145 / ~3% in training) were always 0 live, plus the precipitation features.
Offline counterfactual (2026-10-31 → 2026-12-11, 40 days): daily-level MAE
£14.21 with training-style inputs vs £36.78 with CPI = 0.

  1. Every column in model_assets/level_feature_cols.json must be produced by
     build_daily_hist() + build_level_features() from a feature history that has
     the same columns as data/processed/features_recent.csv.  The only allowed
     exception is neg_price_risk_prob, which run_forecast() adds afterwards from
     the negative-price classifier.
  2. assemble_level_vector() never substitutes 0.0: missing → NaN, and a missing
     critical feature (CPI, yesterday's price) raises.

Run with:  pytest tests/test_level_feature_parity.py -v
"""

import ast
import json
import types
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FP3 = ROOT / "src" / "models" / "forecast_phase3.py"
LEVEL_COLS = json.loads((ROOT / "model_assets" / "level_feature_cols.json").read_text())

# Added by run_forecast() after build_level_features(), from the neg-day classifier.
SET_LATER = {"neg_price_risk_prob"}


def _load_stub():
    """Execute only the pure helpers from forecast_phase3.py (no joblib/requests/APIs)."""
    tree = ast.parse(FP3.read_text())
    want_funcs = {"build_level_features", "build_daily_hist", "assemble_level_vector"}
    want_consts = {"HISTORY_DAYS", "LEVEL_CRITICAL_FEATURES", "LEVEL_WINDFOR_SUBSTITUTION"}
    nodes = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in want_funcs:
            nodes.append(n)
        elif isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in want_consts for t in n.targets):
            nodes.append(n)
    found = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    assert found == want_funcs, f"missing helpers in forecast_phase3.py: {want_funcs - found}"
    mod = types.ModuleType("fp3_stub")
    exec("import numpy as np, pandas as pd, logging\n"
         "from datetime import date, datetime, timedelta, timezone\n"
         "log = logging.getLogger('fp3_stub')", mod.__dict__)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(FP3), "exec"), mod.__dict__)
    return mod


fp3 = _load_stub()


def _history(days: int = 45, end: date = date(2026, 12, 11)) -> pd.DataFrame:
    """Synthetic SP-level history with the columns of features_recent.csv used upstream."""
    rng = np.random.default_rng(0)
    idx = pd.date_range(end=pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=30),
                        periods=48 * days, freq="30min")
    n = len(idx)
    ssp = 150 + 40 * rng.standard_normal(n)
    return pd.DataFrame({
        "settlement_datetime": idx,
        "ssp": ssp, "ssp_raw": ssp,
        "net_imbalance_volume": 100 * rng.standard_normal(n),
        "is_spike": (ssp > 250).astype(float),
        "_raw_temp_c": 8 + rng.standard_normal(n),
        "_raw_wind_ms": 6 + rng.standard_normal(n),
        "_raw_solar_wm2": np.clip(50 * rng.standard_normal(n), 0, None),
        "_raw_precip_mm": np.clip(rng.standard_normal(n), 0, None),
        "wind_pct": 30 + 5 * rng.standard_normal(n),
        "gas_pct": 35 + 5 * rng.standard_normal(n),
        "cpi_index": 144.9, "cpi_yoy": 3.1,
    })


def _weather():
    return {"temp_c": np.full(48, 7.0), "wind_ms": np.full(48, 5.0),
            "solar_wm2": np.full(48, 20.0), "precip_mm": np.full(48, 0.2)}


def test_inference_produces_every_level_feature():
    target = date(2026, 12, 12)
    hist = fp3.build_daily_hist(_history(), target)
    assert hist["date"].max() < pd.Timestamp(target), "history must stop before target day"
    lf = fp3.build_level_features(hist, target, _weather())
    missing = sorted(set(LEVEL_COLS) - set(lf) - SET_LATER)
    assert not missing, f"level features never set at inference (would be NaN/0): {missing}"


def test_cpi_reaches_model_with_training_value():
    target = date(2026, 12, 12)
    lf = fp3.build_level_features(fp3.build_daily_hist(_history(), target), target, _weather())
    assert lf["cpi_index"] == pytest.approx(144.9)
    assert lf["cpi_yoy"] == pytest.approx(3.1)


def test_missing_feature_is_nan_not_zero():
    cols = ["cpi_index", "cpi_yoy", "ssp_daily_mean_lag1d", "precip_mm_daily_max"]
    x = fp3.assemble_level_vector(
        {"cpi_index": 144.9, "cpi_yoy": 3.1, "ssp_daily_mean_lag1d": 180.0}, cols, "test")
    assert np.isnan(x[0, 3]), "missing non-critical feature must be NaN, never 0.0"
    assert x[0, 0] == pytest.approx(144.9)


@pytest.mark.parametrize("critical", ["cpi_index", "cpi_yoy", "ssp_daily_mean_lag1d"])
def test_missing_critical_feature_raises(critical):
    lf = {"cpi_index": 144.9, "cpi_yoy": 3.1, "ssp_daily_mean_lag1d": 180.0}
    lf.pop(critical)
    with pytest.raises(RuntimeError, match=critical):
        fp3.assemble_level_vector(lf, list(LEVEL_COLS), "test")


def test_windfor_substitution_off_for_level_model():
    # Training meaning of wind_pct_daily_mean_lag1d is yesterday's ACTUAL wind share.
    assert fp3.LEVEL_WINDFOR_SUBSTITUTION is False
