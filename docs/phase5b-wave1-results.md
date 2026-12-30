# Phase 5b Wave 1 Results — MID + Day-Ahead Vintage Features

*2026-11-03. Branch: `phase-5`, merged to `streamlit-data` as `b0adf03`. Gate: PASS (general clause, both metrics).*

## Final validated comparison (clean run)

A = baseline features (full-history level window) · B = + wave-1 features. Level model identical in A and B by design (wave 1.1 excluded all new features from it — `LEVEL_EXCLUDE_5B`), so every delta below is pure **shape-head** contribution.

| Fold | MAE A | MAE B | ΔMAE% | PB A | PB B | ΔPB% | cov A | cov B |
|---|---|---|---|---|---|---|---|---|
| autumn-2025 | 29.60 | 27.49 | −7.1% | 10.96 | 9.80 | −10.6% | 0.290 | 0.339 |
| autumn-2026 | 48.03 | 47.69 | −0.7% | 13.11 | 12.56 | −4.1% | 0.478 | 0.496 |
| spring-2026 | 33.57 | 32.17 | −4.2% | 10.98 | 10.07 | −8.2% | 0.411 | 0.425 |
| summer-2025 | 25.81 | 24.63 | −4.5% | 7.27 | 6.80 | −6.4% | 0.415 | 0.485 |
| winter-2025 | 19.89 | 19.08 | −4.1% | 5.78 | 5.52 | −4.5% | 0.390 | 0.438 |
| **ALL** | **31.28** | **30.11** | **−3.7%** | **9.59** | **8.92** | **−6.9%** | **0.397** | **0.437** |

**Gate:** MAE −3.7% (≥3% ✓) and pinball −6.9% (≥5% ✓), coverage improved (✓✓). Every fold improves on both metrics; gains are quantile-strong, consistent with margin/scarcity features informing spread more than point.

## What shipped

- `fetch_mid.py` — Elexon MID market index (volume-weighted APX+N2EX), 100% day coverage 2021-05 → present; enters as **lags only** (outturn series).
- `fetch_da_vintages.py` — WINDFOR/TSDF/OCNMFD at the **D−1 12:00Z vintage** (what the 12:30 pipeline actually knows); latest-publication-wins per SP; committed under `data/vintages/`.
- Shape-head features (H+1): per-SP `windfor_fc_mw`, `tsdf_fc_mw`, `margin_fc_mw`, `wind_pen_fc`, `surplus_fc_mw`, `mid_price_lag_48/96/336`, `ssp_mid_spread_lag_48`. H+2 receives only lag≥96 MID lags (vintages not available at its origin).
- **Level model: none of the above** (wave 1.1). Wave-1 testing showed the daily MW aggregates *harm* the level head — raw MW is non-stationary across 5.5y of fleet growth. Normalised variants (penetration %, margin fraction) are the wave-1.2 candidate.
- Inference wiring in `forecast_phase3.py` (same vintage cutoff as training; every fetch failure → NaN, never 0.0).
- Daily pipeline: vintage/MID top-up (fail-soft) + `data/vintages/` commit-back.

## Defects found and fixed along the way (each would eventually have hit production)

1. **NaN row-dropping**: shape train/eval required every feature non-NaN per row; MID/vintage gaps silently dropped ~40% of training rows and emptied whole evaluation days. Fixed: completeness applies to core features only (`OPTIONAL_FEATURE_PREFIXES`); optional-source NaN is HGBR-native.
2. **Masked CI failure**: training piped through `tee` without `pipefail`; a crashed run reported success and stale predictions were compared (one run produced bit-identical A/B tables). Fixed: `set -o pipefail`.
3. **Invalidated first comparison**: the original wave-1 table (ALL −7.6%, level +24%) compared A on all rows vs B on the NaN-complete subset — not apples-to-apples. Its level-harm finding was directionally confirmed on clean reruns; its headline MAE gain was inflated. The adopted numbers are the clean table above.
4. Validation/daily data top-ups made fail-soft (Open-Meteo outage 2026-11-03 killed two runs); weather fetch retries hardened.

## Recheck on repaired MID data (2026-12-30): still PASS

The MID file behind the comparison above was damaged: 284 Sundays held only 1–3 of 48 periods, so "100% day coverage" was true by day but not by period. After the repair (`53aa8fa8e`, GitHub Actions run 52647030085):

| Fold | MAE A | MAE B | ΔMAE% | PB A | PB B | ΔPB% | cov A | cov B |
|---|---|---|---|---|---|---|---|---|
| autumn-2025 | 29.86 | 27.65 | −7.4% | 10.75 | 9.52 | −11.5% | 0.314 | 0.348 |
| autumn-2026 | 50.18 | 48.45 | −3.4% | 13.92 | 13.10 | −5.9% | 0.449 | 0.455 |
| spring-2026 | 33.86 | 31.72 | −6.3% | 11.15 | 9.98 | −10.4% | 0.398 | 0.429 |
| summer-2025 | 27.03 | 24.53 | −9.3% | 7.73 | 6.76 | −12.6% | 0.415 | 0.502 |
| winter-2025 | 20.53 | 19.26 | −6.2% | 6.78 | 5.91 | −12.8% | 0.287 | 0.355 |
| **ALL** | **32.19** | **30.22** | **−6.1%** | **10.03** | **9.02** | **−10.1%** | **0.372** | **0.418** |

**Do not credit the larger gain to the repair.** B's MAE hardly moved (30.11 → 30.22). The gap widened because A got worse (31.28 → 32.19), and A uses neither MID nor the vintages. So the other inputs, which each run fetches again, changed between November and December. The cause is not yet identified. Compare A and B only within the same run.

## Status after adoption

- 5a (full-history level window): **live** since 2026-11-03 10:43 UTC forced retrain. Monitoring through ~mid-Nov; expect rolling level bias → single digits.
- 5b wave 1 (this doc): **merged**; activates at the next retrain (Nov 10, or forced earlier).
- Pending: PI recalibration (δ refit on the clean B walk-forward predictions — both adoptions shift conformity scores); dashboard banner metrics update.
- Backlog: wave 1.2 (normalised level features + MID attribution), wave 2 (imports %, per-interconnector flows, SEM/continental DA prices), GB DA auction price source decision, LEAR baseline (5c).
