#!/usr/bin/env python3
"""
Phase 5a: Build static per-SP residual bias profile.

Learns offline per-SP bias correction from walk_forward_predictions.csv
using leave-one-fold-out (LOO) validation across 4 seasonal folds.

Primary statistic: median(actual - q50) per SP.  Mean is also reported.
Median is spike-robust: SSP's heavy right tail biases the mean upward,
pushing it off the MAE-optimal median.

Outputs: model_assets/sp_bias_profile_v1.json
  - bias_by_sp        : {str(sp): float}  median bias (default for production)
  - bias_by_sp_mean   : {str(sp): float}  mean bias (reference)
  - loo_bias_by_fold  : {fold: {str(sp): float}}  LOO bias for backtest
  - metadata fields   : version, method, diurnal swing, LOO MAE, n_training_days

Usage: python src/models/build_sp_bias.py
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT       = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "model_assets"
WF_PATH    = ASSETS_DIR / "walk_forward_predictions.csv"
OUT_PATH   = ASSETS_DIR / "sp_bias_profile_v1.json"

FOLD_ORDER = ["summer-2025", "autumn-2025", "winter-2025", "spring-2026"]


def load_data() -> pd.DataFrame:
    wf = pd.read_csv(WF_PATH)
    wf["settlement_date"] = pd.to_datetime(wf["settlement_date"]).dt.date.astype(str)
    wf["is_weekend"]      = pd.to_datetime(wf["settlement_date"]).dt.dayofweek >= 5
    wf["residual"]        = wf["ssp_actual"] - wf["ssp_q50"]
    wf["fold"]            = pd.Categorical(wf["fold"], categories=FOLD_ORDER, ordered=True)
    return wf


# ── Bias estimators ───────────────────────────────────────────────────────────

def sp_bias_median(df: pd.DataFrame) -> dict:
    """median(actual - q50) per SP — robust to spike tail."""
    return df.groupby("settlement_period")["residual"].median().to_dict()


def sp_bias_mean(df: pd.DataFrame) -> dict:
    """mean(actual - q50) per SP — for comparison only."""
    return df.groupby("settlement_period")["residual"].mean().to_dict()


def sp_bias_cond_median(df: pd.DataFrame) -> dict:
    """median(actual - q50) per (SP, is_weekend) — conditioned variant."""
    grouped = df.groupby(["settlement_period", "is_weekend"])["residual"].median()
    return {(int(sp), bool(wk)): float(v) for (sp, wk), v in grouped.items()}


# ── Correction application ────────────────────────────────────────────────────

def apply_global(df: pd.DataFrame, bias: dict) -> pd.Series:
    return df["ssp_q50"] + df["settlement_period"].map(bias).fillna(0.0)


def apply_conditioned(df: pd.DataFrame, bias: dict) -> pd.Series:
    sp_arr  = df["settlement_period"].astype(int).values
    wk_arr  = df["is_weekend"].values
    q50_arr = df["ssp_q50"].values
    corr    = np.array([bias.get((sp, bool(wk)), 0.0) for sp, wk in zip(sp_arr, wk_arr)])
    return pd.Series(q50_arr + corr, index=df.index)


# ── LOO evaluation ────────────────────────────────────────────────────────────

def loo_evaluate(wf: pd.DataFrame, method: str):
    """
    Leave-one-fold-out evaluation.
    Returns (mean_mae, fold_maes, fold_swings_after).
    method: "global" | "conditioned"
    """
    fold_maes   = []
    fold_swings = []

    for held_out in FOLD_ORDER:
        train = wf[wf["fold"] != held_out]
        test  = wf[wf["fold"] == held_out].copy()

        if method == "global":
            bias = sp_bias_median(train)
            pred = apply_global(test, bias)
        else:
            bias = sp_bias_cond_median(train)
            pred = apply_conditioned(test, bias)

        residual_after = test["ssp_actual"] - pred
        fold_maes.append(float(np.abs(residual_after).mean()))

        sp_mean = residual_after.groupby(test["settlement_period"]).mean()
        fold_swings.append(float(sp_mean.max() - sp_mean.min()))

    return float(np.mean(fold_maes)), fold_maes, fold_swings


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading walk_forward_predictions.csv …")
    wf = load_data()
    n_days = wf["settlement_date"].nunique()
    print(f"  {n_days} days · {len(wf)} rows · folds: {list(wf['fold'].cat.categories)}")

    # Base stats
    base_mae       = float(np.abs(wf["residual"]).mean())
    sp_means_before = wf.groupby("settlement_period")["residual"].mean()
    swing_before   = float(sp_means_before.max() - sp_means_before.min())
    print(f"\nBase MAE (no correction): £{base_mae:.2f}")
    print(f"Diurnal swing before:      £{swing_before:.1f}")

    # LOO comparison
    print("\nRunning LOO evaluation …")
    g_mae, g_fold_maes, g_fold_swings = loo_evaluate(wf, "global")
    c_mae, c_fold_maes, c_fold_swings = loo_evaluate(wf, "conditioned")

    print(f"  Global      LOO MAE: £{g_mae:.2f}  per fold: {[f'{v:.2f}' for v in g_fold_maes]}")
    print(f"  Conditioned LOO MAE: £{c_mae:.2f}  per fold: {[f'{v:.2f}' for v in c_fold_maes]}")

    method        = "global" if g_mae <= c_mae else "conditioned"
    chosen_mae    = g_mae if method == "global" else c_mae
    chosen_swings = g_fold_swings if method == "global" else c_fold_swings
    loo_swing_after = float(np.mean(chosen_swings))
    print(f"\n  → Selected method: {method}")
    print(f"  MAE improvement (LOO): {(base_mae - chosen_mae) / base_mae * 100:.1f}%")

    # Full-data bias for production artifact
    full_median = sp_bias_median(wf)
    full_mean   = sp_bias_mean(wf)

    # Report median vs mean for selected SPs
    print(f"\n{'SP':>4}  {'median':>8}  {'mean':>8}  {'diff (mean-med)':>16}")
    for sp in [1, 6, 12, 18, 24, 30, 36, 42, 48]:
        med = full_median.get(sp, 0.0)
        mn  = full_mean.get(sp, 0.0)
        print(f"  {sp:>2}  {med:>8.2f}  {mn:>8.2f}  {mn - med:>16.2f}")

    # LOO bias per fold for backtest
    loo_bias_by_fold = {}
    for held_out in FOLD_ORDER:
        train = wf[wf["fold"] != held_out]
        loo_bias_by_fold[held_out] = {
            str(int(sp)): float(v) for sp, v in sp_bias_median(train).items()
        }

    # Diurnal swing after applying full-data median
    wf_cp = wf.copy()
    wf_cp["res_after"] = wf_cp["residual"] - wf_cp["settlement_period"].map(full_median).fillna(0.0)
    sp_means_after     = wf_cp.groupby("settlement_period")["res_after"].mean()
    swing_after_full   = float(sp_means_after.max() - sp_means_after.min())

    print(f"\nDiurnal swing after (full-data correction): £{swing_after_full:.1f}")
    print(f"Diurnal swing after (LOO mean):             £{loo_swing_after:.1f}")

    # Save artifact
    artifact = {
        "version":   "v1",
        "method":    "median",
        "conditioned": method == "conditioned",
        "selected_method": method,
        "bias_by_sp": {
            str(int(sp)): float(v) for sp, v in sorted(full_median.items())
        },
        "bias_by_sp_mean": {
            str(int(sp)): float(v) for sp, v in sorted(full_mean.items())
        },
        "loo_bias_by_fold": loo_bias_by_fold,
        "diurnal_swing_before":       round(swing_before, 2),
        "diurnal_swing_after_fulldata": round(swing_after_full, 2),
        "diurnal_swing_after_loo":    round(loo_swing_after, 2),
        "base_mae":               round(base_mae, 4),
        "loo_mae_global":         round(g_mae, 4),
        "loo_mae_conditioned":    round(c_mae, 4),
        "loo_fold_maes_global":   {f: round(v, 4) for f, v in zip(FOLD_ORDER, g_fold_maes)},
        "loo_fold_maes_conditioned": {f: round(v, 4) for f, v in zip(FOLD_ORDER, c_fold_maes)},
        "n_training_days": n_days,
        "created": str(date.today()),
    }

    OUT_PATH.write_text(json.dumps(artifact, indent=2))
    print(f"\nSaved → {OUT_PATH}")


if __name__ == "__main__":
    main()
