# Phase 5d Results — Zero-Shot Chronos-3 Beats Production HGBR

*2026-12-31. Branch `phase-5d`. Plan and pre-registration: `docs/phase5d-plan.md`. **Verdict: all four checks PASS → add Chronos-3 to the shadow panel for at least 30 days.** Production is unchanged.*

## Headline

Chronos-3, with no training on our data, had a lower H+1 MAE than HGBR on both tests:

| Test | Days | HGBR | Chronos-3 | Change | Difference, £/MWh (95% interval) |
|---|---|---|---|---|---|
| Five seasonal folds | 147 | 30.05 | **26.40** | **−12.1%** | −3.65 (−4.94 to −1.98) |
| Confirmation, HGBR fitted once | 44 | 41.62 | **37.18** | **−10.7%** | −4.44 (−5.38 to −3.57) |
| Confirmation, HGBR refitted weekly | 44 | 41.49 | **37.18** | **−10.4%** | −4.30 (−5.31 to −2.62) |

The plan predicted that Chronos-3 would land near LEAR and miss the 5% bar. That prediction was wrong.

## Decision checks

| Check | Requirement | Result |
|---|---|---|
| 1. Overall MAE | below £28.55 | £26.40, PASS |
| 2. autumn-2026 MAE | at most £49.42 | £40.41, PASS |
| 3. Raw coverage | at least 0.399 | 0.827, PASS |
| 4. Confirmation window | beats both HGBR runs | −£4.44 and −£4.30, PASS |

## Five folds

| Fold | HGBR | LEAR | Yesterday | Chronos-3, prices only | Chronos-3 + inputs | vs HGBR |
|---|---|---|---|---|---|---|
| summer-2025 | 24.53 | 23.59 | 31.30 | 23.31 | **21.61** | −11.9% |
| autumn-2025 | 27.65 | 26.10 | 34.10 | 24.21 | **22.95** | −17.0% |
| winter-2025 | 19.26 | 18.39 | 24.00 | 18.22 | **18.03** | −6.4% |
| spring-2026 | 30.94 | 32.72 | 42.25 | 32.09 | **29.46** | −4.8% |
| autumn-2026 | 48.45 | 57.28 | 65.77 | 43.79 | **40.41** | −16.6% |
| **ALL** | **30.05** | **31.47** | **39.32** | **28.22** | **26.40** | **−12.1%** |

In spring-2026 the interval on the difference includes zero. The 50/50 blend with HGBR scored £27.42, worse than Chronos-3 alone.

## Where the gain comes from

| | HGBR, folds | Chronos-3, folds | HGBR weekly, confirmation | Chronos-3, confirmation |
|---|---|---|---|---|
| Daily-level MAE | 16.24 | **10.98** | 22.28 | **15.12** |
| Shape correlation | 0.441 | **0.461** | 0.453 | **0.528** |
| MAE, top 10% of prices | 60.6 | **46.8** | 84.0 | 82.2 |
| Raw pinball | 8.94 | **5.55** | 13.33 | **8.04** |
| Raw 80% coverage | 0.419 | **0.827** | 0.464 | **0.816** |

- **Mostly the daily level**, which is the weakness that the 5a autopsy found in HGBR.
- **The covariates help:** £1.82/MWh over prices alone on the folds (interval £0.75 to £2.85).
- **The bands need little or no calibration.** Production HGBR bands are calibrated, so do not compare 0.827 with live HGBR coverage.
- **Extreme prices remain hard.** In the confirmation window, Chronos-3 was barely better than weekly HGBR on the top 10% of prices.

## Checks that the result is real

- **Leakage:** replacing all data unknown at the forecast origin left the real model's forecast unchanged (`eval_tsfm.py smoke`, `tests/test_tsfm_leakage.py`).
- **Stale HGBR:** in the first week of each fold, Chronos-3 was still 9.7% better. Weekly refits changed HGBR's confirmation MAE by only £0.13.
- **HGBR bias:** removing each fold's mean error with hindsight brought HGBR only to £29.29.
- **A few lucky days:** without its ten best fold days, Chronos-3 still led by £2.27. It won on 73% of fold days, and on 31 (weekly) and 35 (single) of the 44 confirmation days.
- **Recomputed** with separate code, giving the same figures.

## Limits

1. The training cutoff of 2025-01-15 is Amazon's statement and cannot be checked here. Elexon is a listed training source.
2. This is a backtest. Live runs can differ through late data, failed fetches or train/serve differences, as the CPI = 0 bug showed.
3. The comparison covers H+1 only. H+2 was not tested.
4. All models used price data up to the end of D−1, so this is not an auction-time forecast.
5. The confirmation window is now used and cannot confirm another model.
6. Lower error does not by itself mean higher battery profit, which was not tested.

## Configuration

`amazon/chronos-3-small`, revision `970fce788f2d59b637d65c748afc6e6ee580a14c`, 680 days of context, one day per call, `cross_learning=False`. About 4 seconds per forecast on the Mac's CPU. It was chosen from 9 configurations on 60 separate days.

## Next

- Shadow for at least 30 live days. As with every adoption, live results decide. Built 2026-12-31: `.github/workflows/chronos_shadow.yml` runs `src/models/forecast_tsfm.py` after the 01:00 UTC publish and keeps the first forecast of each day; the dashboard section is `src/dashboard/chronos_panel.py`. The live comparison starts on 2026-12-15, the first HGBR forecast after the CPI = 0 fix. Backfilled days are labelled and do not count towards the 30.
- 5d-2 (TabPFN-3) would need a new pre-registration and a new confirmation window.

## Files

`reports/phase5d/`: tuning, fold and confirmation forecasts. HGBR confirmation: GitHub Actions run 52956517753 (`src/models/confirm_hgbr.py`).
