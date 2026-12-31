# Phase 5d Plan — Zero-Shot Foundation Model Test (Chronos-3)

*Drafted 2026-12-29 with Claude. Status: DRAFT, nothing run. Commit this file before the first scored run: it is the pre-registration that the adoption gate asks for.*

## 1. Question and expected answer

**Question:** does a pretrained time series model, with no training on our data, forecast H+1 SSP better than the production HGBR on the same information?

**Decision it informs:** whether a foundation model earns a place on the shadow panel. It cannot replace production in this phase.

**Expected result (written before any run):** Chronos-3 beats persistence and lands near LEAR, but does not clear the 5% bar against HGBR. The closest published study (Lipiecki & Weron, 2026: Germany, Poland, Spain) found that Chronos-2 significantly beat its neural benchmark in Poland only, and that the consistent gains came from the TabPFN family. A null result still answers the question.

## 2. Reference numbers

Recomputed 2026-12-30, after the MID repair, from `model_assets/walk_forward_predictions.csv` and `reports/phase5c/wf_lear_1092d.csv`, on the 147 days (7,056 periods) that both files cover.

| Fold | Days | HGBR MAE | LEAR MAE | Yesterday's price MAE | HGBR pinball | LEAR pinball | HGBR cov. | LEAR cov. |
|---|---|---|---|---|---|---|---|---|
| summer-2025 | 30 | 24.53 | 23.59 | 31.30 | 6.76 | 6.23 | 0.502 | 0.956 |
| autumn-2025 | 29 | 27.65 | 26.10 | 34.10 | 9.52 | 6.33 | 0.348 | 0.908 |
| winter-2025 | 30 | 19.26 | 18.39 | 24.00 | 5.91 | 5.07 | 0.355 | 0.965 |
| spring-2026 | 29 | 30.94 | 32.72 | 42.25 | 9.60 | 7.33 | 0.436 | 0.689 |
| autumn-2026 | 29 | 48.45 | 57.28 | 65.77 | 13.10 | 16.90 | 0.455 | 0.457 |
| **ALL** | **147** | **30.05** | **31.47** | **39.32** | **8.94** | **8.34** | **0.419** | **0.797** |

MAE and pinball are in £/MWh. Pinball is the mean of P10 and P90; coverage is the raw 80% band, before calibration. Before the repair, the same 147 days gave £29.93 for HGBR and £31.50 for LEAR. On their own full day counts, HGBR is now £30.22 (published: £30.11, 148 days) and LEAR £31.84 (published: £31.87, 149 days).

The HGBR change (+£0.11, 95% interval −£0.43 to +£0.46) is not all due to MID. Its daily-level forecasts moved too, and the level model does not use MID. The likely reason is that the rerun also fetched newer weather, generation and CPI data; this was not isolated.

**Two facts here shape the design:**

1. **Raw pinball is too easy a test.** LEAR already beats HGBR's raw pinball by 6.8%, enough for the general clause's 5%, while its MAE is 4.7% worse. HGBR's raw bands are far too narrow, so any model with sensible bands would "pass". Pinball is therefore compared after calibration and does not decide the outcome.
2. **147 days cannot resolve small gains.** The 95% interval on the LEAR–HGBR daily MAE gap (7-day block bootstrap) is about ±£1.72, or ±5.7% of HGBR's MAE. A real 5% gain could easily fail to reach significance, so section 6 adds a separate confirmation window.

## 3. Models

| Arm | Model | Role |
|---|---|---|
| A | HGBR, stored walk-forward | Reference |
| B | LEAR, 1092-day window | Reference |
| P | Same period yesterday | Floor |
| C1 | Chronos-3, price history only | Diagnostic: what price history alone gives |
| **C2** | **Chronos-3 with covariates** | **The only arm that can be promoted** |
| E | 50/50 average of C2 and HGBR | Diagnostic: reported, not eligible this phase |

**Why Chronos-3:** the weights are Apache 2.0, it accepts future covariates and outputs quantiles, and its three smaller sizes are suggested for CPU use.

**Why not the others yet:**

- **TimesFM-3** and **TabPFN-3** weights are licensed for non-commercial, non-production use, so check the terms before showing either on the live dashboard.
- **TabPFN-3** is still the best follow-up for research, because it led the published study. Run it as 5d-2 if this harness works.
- **MoE models** (Time-MoE, Moirai-MoE) are a learning project, not a forecasting candidate at this stage.

## 4. Leakage rules

**Pretraining.** Amazon states a Chronos-3 training cutoff of 2025-01-15. Every fold starts on or after 2025-07-01, so the test windows are clean on that statement. Elexon BMRS **is** a listed training source, so the model may have seen earlier GB data, possibly including prices. Two consequences:

- Never backtest it on dates before 2025-01-15.
- Describe it as "not trained by us", not as "has never seen GB data".

**Forecast origin.** Match A and B exactly:

- Prices: everything up to the end of day D−1.
- WINDFOR, TSDF and surplus: the D−1 12:00Z vintage from `data/vintages/da_vintages.csv`, for both history and target day.
- MID: history only, up to the end of D−1.
- No outturn weather, demand or generation for day D.

> **Wording to fix in the 5c docs.** They say all inputs are known by 12:00 UTC on D−1. The vintages are, but HGBR and LEAR also use the full D−1 price profile, which is complete only after midnight. The comparison is fair because every arm shares this origin, but it is not a day-ahead-auction-time forecast.

## 5. Setup

**Inputs for C2**

| Type | Columns |
|---|---|
| Target | `ssp_raw`, falling back to `ssp` (as LEAR does); no winsorising or CPI deflation |
| Known for day D | `windfor_fc_mw`, `tsdf_fc_mw`, `margin_fc_mw`, `wind_pen_fc`, `surplus_fc_mw`, day of week, bank holiday |
| History only | MID price |

**Clock changes.** Put every day on a regular 48-period grid with an artificial 30-minute timestamp. Drop periods 49–50 in autumn and leave the two missing periods in spring as NaN. Scored days are only those in the common 147.

**Missing values.** The `chronos-forecasting` 3.0 code accepts NaN, so gaps are passed through unfilled. `surplus_fc_mw` is missing for about 1.4% of scored periods.

> **MID history repaired 2026-12-29.** 284 Sundays in `mid_prices.csv` had held only 1–3 of 48 periods, because Elexon reads bare dates as 00:00 UTC. `fetch_mid.py` is fixed (`tests/test_fetch_mid.py`), the history was downloaded again, and both baselines were rerun (HGBR: GitHub Actions run 52647030085). Sections 2 and 6 use the new baselines. No Chronos-3 forecast had been scored when the thresholds changed.

**One day per call.** Chronos-3 defaults to `cross_learning=True`, which lets all series in a batch inform each other. With several forecast days in one batch, a later day's history would contain an earlier day's answer. The harness forecasts one day per call with `cross_learning=False`.

**Tuning, outside the five folds.** Choose one configuration by MAE on 2025-08-10 → 2025-09-08 and 2026-06-01 → 2026-06-30, then freeze it:

- Size: tiny (25M), mini (46M), small (156M)
- Context: 8,160, 16,320 or 32,640 periods (170, 340 or 680 days; the limit is 32,768)

That is 9 configurations × 60 days = 540 forecasts, with no training. C1 uses the configuration chosen for C2.

**Environment.** Use a separate virtual environment with `chronos-forecasting>=3.0`. Do not add PyTorch to `requirements-pipeline.txt`. Claude's sandbox on the Mac could not reach Hugging Face when tested on 2026-12-29, so run this from your own terminal, Colab or GitHub Actions. Pin the model revision hash and record it in the results.

## 6. Decision rule

The Phase 5 plan already sets the bar for neural models: more than 5% better walk-forward MAE to reach the shadow panel. This plan keeps that bar and applies it to C2 on the common 147 days.

| Check | Requirement | Threshold |
|---|---|---|
| 1. Overall MAE | More than 5% better than HGBR | below **£28.55** |
| 2. Current regime | autumn-2026 no more than 2% worse | at most **£49.42** |
| 3. Coverage | Raw coverage drops by no more than 0.02 | at least **0.399** |
| 4. Confirmation | C2 beats HGBR on MAE in the untouched window | difference below 0 |

Check 2 follows the 5c precedent, where the LEAR blend was held for being 5% worse in autumn-2026.

**Confirmation window:** 2026-10-31 → 2026-12-13, 44 complete days averaging about £200/MWh. Score it once, only after C2 is frozen, and only if checks 1–3 pass. The HGBR side needs a new walk-forward fold. **Do not use the live HGBR archive for it:** those forecasts carried the CPI = 0 bug diagnosed on 2026-12-12, which would flatter Chronos-3.

> **Amendment, 2026-12-31, before the window was scored.** Checks 1–3 passed on 2026-12-30: MAE £26.40 against £30.05 for HGBR (−12.1%), autumn-2026 £40.41, raw coverage 0.827. This plan had said one new HGBR fold, but a single fit would be up to six weeks old by the end of the window, while production retrains weekly. HGBR is therefore run twice, with one fit and with weekly refits. **Check 4 now requires C2 to beat both.** This makes the check harder to pass, not easier.

| Outcome | Action |
|---|---|
| All four checks pass | Add C2 to the shadow panel for at least 30 days |
| 3–5% better, or fails only check 4 | Hold; consider 5d-2 or the blend, under a new pre-registration |
| Less than 3% better | Close 5d for Chronos-3 and publish the null result |
| At least 3% better overall but fails check 2 or 3 | Hold, as with the LEAR blend |

Always report the 7-day block bootstrap interval on the MAE difference. If it includes zero, call the gain "not statistically established", even if the checks pass.

**Also report, not binding:** per-fold MAE, calibrated pinball and coverage (one band offset per model, fitted on the other four folds), daily-level MAE and shape correlation, signed bias, MAE on the top 10% of prices, and seconds per forecast.

## 7. Steps

1. **Freeze.** Create branch `phase-5d` from `streamlit-data` and commit this plan.
2. **Harness.** *Written 2026-12-29:* `src/models/eval_tsfm.py`, using the same `WALK_FOLDS`. Install `requirements-phase5d.txt` in its own environment.
3. **Leakage test.** *Written 2026-12-29:* `tests/test_tsfm_leakage.py`. It replaces everything unknown at the forecast origin and requires an identical forecast.
4. **Smoke run.** `python src/models/eval_tsfm.py smoke`: 3 tuning-window days on `tiny`, plus the leakage check on the real weights.
5. **Tune and freeze.** `tune` runs the 540 forecasts and writes `reports/phase5d/frozen_config.json`. Commit that file.
6. **Score the five folds once.** `score` runs C1 and C2, then applies checks 1–3.
7. **Confirm**, if earned: run `phase5_walkforward.yml` with `mode=confirm` (`src/models/confirm_hgbr.py`), then `confirm --hgbr` with both files.
8. **Write up** `docs/phase5d-results.md`, whatever the result.

**Stop early** if C2 does not beat same-period-yesterday on the tuning windows. That points to an alignment bug or an unsuitable model, so investigate before touching the folds.

## 8. Out of scope

- Fine-tuning: Amazon lists it as "coming soon" for Chronos-3.
- Text steering: it needs an external language model and adds a new leakage route.
- Battery profit: the repo has no dispatch simulator in `src/`. It is worth a separate phase, because the published study found that lower forecast error did not reliably mean higher profit.

## Sources

- [Chronos-3 repository](https://github.com/amazon-science/chronos-forecasting) and [Chronos-3 small model card](https://huggingface.co/amazon/chronos-3-small)
- [Chronos-3 training data and cutoff](https://huggingface.co/amazon/chronos-3-large/blob/712f5c0eb6bb6a182ae2a6e2c74a13f5e9698b66/TRAINING_DATA.md)
- [Lipiecki & Weron, foundation models for electricity prices and battery arbitrage](https://arxiv.org/pdf/2609.00089)
- [TimesFM-3 model card](https://huggingface.co/google/timesfm-3.0-pytorch) and [TabPFN-3 licence](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE)
- Internal: `docs/phase5-upgrade-plan.md`, `docs/phase5c-results.md`, `reports/level_parity_2026-12/README.md`
