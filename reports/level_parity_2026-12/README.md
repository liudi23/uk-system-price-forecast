# Live level-model degradation: diagnosis and fix (2026-12-12)

Branch: `fix/level-feature-parity`

## Summary

Live point accuracy (Oct–Dec 2026) was about twice the backtest error and worse than yesterday's prices. The cause was a **train/serve skew in the level model**, not the model design. At inference, every level feature that the code never set was silently fed as `0.0` (`lf.get(c, 0.0)`). That included **`cpi_index` and `cpi_yoy`** (about 145 and 3% in training), plus four precipitation features. CPI = 0 alone explains most of the live error. The fixed inference code brings the live daily-level error from **£43.44 to £14.28** on the same 40 days.

## Evidence

All figures were computed from this repo: the git history of the published forecast files, and settled prices in `data/processed/dataset_5yr.csv`.

**1. Live, the level stage fails but the shape stage works** (`02_live_level_vs_shape.py`, 64 days, same-day first forecast):

| | Model | Yesterday's prices |
|---|---|---|
| Daily-level MAE | £44.04 | **£26.95** |
| Shape MAE (demeaned) | **£37.26** | £48.96 |
| Shape correlation | **0.44** | 0.27 |

In the walk-forward backtest the level stage wins: £16.19 vs £19.68.

**2. Hypotheses ruled out:**
- *Stale lag features:* live, the level forecast moves with D−1 prices exactly as in the backtest (corr 0.55 vs 0.56).
- *Prices beyond the training range:* no live day was above the training maximum.

**3. Counterfactual** (`03_level_counterfactual.py`, 40 days, 2026-10-31 → 2026-12-11, current `level_q50.pkl`, training-style features):

| Variant | Daily-level MAE | MAE vs actual live forecasts |
|---|---|---|
| V0 training-style inputs | **£14.21** | £39.98 |
| V1 + CPI = 0 | £36.78 | £18.13 |
| V2 + precipitation = 0 | £15.23 | £38.34 |
| V3 + WINDFOR substitution | £14.69 | £39.93 |
| V4 all three (≈ old live code) | £39.25 | **£17.92** |
| Actual live forecasts | £43.44 | — |
| Yesterday's mean | £24.27 | — |

V4 reproduces the live forecasts far better than V0 does, which confirms the mechanism.

**4. The fixed code, end to end** (`04_fixed_code_end_to_end.py`): **£14.28** on the same 40 days, within £2.97 of V0 on every day, with no missing features.

## Changes

- `src/models/forecast_phase3.py`
  - Sets `cpi_index` / `cpi_yoy` from the latest history value, and adds the precipitation features (`precip_mm_daily_max` plus lags). `build_daily_hist()` is now a function, so it can be tested.
  - `assemble_level_vector()`: a missing feature becomes **NaN, never 0.0**, and is logged. A missing CPI or yesterday's price **raises**.
  - The WINDFOR → `wind_pct_daily_mean_lag1d` substitution is **off** for the level model (`LEVEL_WINDFOR_SUBSTITUTION = False`). Training means *yesterday's actual* wind share, and the substitution showed no gain (V3). WINDFOR is still used by the shape model.
  - H+2 now computes `neg_price_risk_prob`; it was previously fed 0.0.
  - Every run appends the exact level inputs and outputs to `model_assets/level_inputs_log.csv`.
- `tests/test_level_feature_parity.py` (7 tests): every column in `level_feature_cols.json` must be produced at inference. Run against the original code, this test lists exactly the six zeroed features.
- `.github/workflows/forecast_pipeline.yml`: the 01:00 publisher **keeps** the dated H+1 archive. It was being deleted, and nothing else wrote it after 2026-12-03, which is why monitoring had no data.
- `.github/workflows/daily_pipeline.yml`: a **weekly monitoring report** (Mondays, non-blocking). It also commits `level_inputs_log.csv` and `reports/monitoring/`.
- `src/monitoring/build_monitoring_report.py`: no longer crashes when `walk_forward_predictions.csv` has no `spike_risk_flag` column (the reason no report was written after 2026-W25), or when `features_5yr.csv` is absent.

## Caveats

- V0 and the end-to-end check use **actual weather for day D**, the same perfect-forecast approximation training uses. Live inputs are Open-Meteo forecasts, so expect somewhat more than £14. Measure it from `level_inputs_log.csv` after 2–3 weeks.
- The rebuild uses the **current** level model. Live forecasts came from the weekly-retrained versions in use at the time.
- 40 days is a short window. Re-check once a month of fixed live data exists.

## Not done here (next steps)

1. **Recalibrate the bands on live errors only after 2–3 weeks of fixed data.** Calibrating on errors from the broken level stage would be wrong.
2. **H+2 level lag meaning.** `build_level_features(daily_hist, h2_date, …)` puts D−1 data in the `*_lag1d` slots for target D+1, so the features are effectively lag-2 under lag-1 names. The same kind of skew affects the day-ahead forecast. Either train a dedicated H+2 level model or shift the features.
3. **Nowcast bands are 32 days old** (the monitoring threshold is 31).
4. **WINDFOR as a level input:** add it as a separate, correctly defined feature trained on historical vintages (`fetch_da_vintages.py`), rather than overwriting a lag.
5. The spike-widening path (off by default) still uses `lf.get(f, 0.0)`.
