"""
Phase 5d: HGBR forecasts for the confirmation window (2026-10-31 → 2026-12-13).

Check 4 of docs/phase5d-plan.md compares Chronos-3 with HGBR on this window.  The
live HGBR archive cannot be used: it carried the CPI = 0 bug.  This script reruns
the unchanged walk-forward code from train_phase3.py on other dates:

  single   one fit before the window, as in the five folds
  weekly   refitted every 7 days, as production does
  control  the autumn-2026 fold again, to compare with the stored baseline

It writes to reports/phase5d/ only.  Production models are not touched.

Runs in GitHub Actions, where the full feature set exists:
    gh workflow run phase5_walkforward.yml --ref phase-5d -f mode=confirm

Usage:
    python src/models/confirm_hgbr.py --features data/processed/features_5b.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "features"))
from eval_tsfm import CONFIRM_WINDOW, KEYS, N_SP, OUT, TARGET_REGIME, WF_HGBR, mae

RETRAIN_DAYS = 7          # production cadence in forecast_pipeline.yml

log = logging.getLogger(__name__)


def make_folds(start: str, end: str, step: int | None, label: str) -> list:
    """(start, end, label) tuples covering [start, end] once, `step` days each."""
    s, last, folds = pd.Timestamp(start), pd.Timestamp(end), []
    while s <= last:
        e = last if step is None else min(s + pd.Timedelta(days=step - 1), last)
        folds.append((str(s.date()), str(e.date()), label))
        s = e + pd.Timedelta(days=1)
    return folds


def require_complete(df: pd.DataFrame, start: str, end: str) -> None:
    """Every period of every day exactly once, with a forecast.  Otherwise stop."""
    want = pd.MultiIndex.from_product(
        [pd.date_range(start, end).strftime("%Y-%m-%d"), range(1, N_SP + 1)], names=KEYS)
    ok = df.dropna(subset=["ssp_predicted", "ssp_actual"]) if len(df) else df
    have = pd.MultiIndex.from_frame(ok[KEYS]) if len(ok) else want[:0]
    missing = want.difference(have)
    if len(missing) or have.duplicated().any() or len(have) != len(want):
        days = sorted(set(missing.get_level_values(0)))
        raise SystemExit(f"HGBR output is not complete: {len(have)} of {len(want)} periods. "
                         f"Days with gaps: {days[:10]}. Usually a gap in weather or generation data.")


def input_coverage(sp: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Share of filled values per input group, over all history and in the window."""
    groups = {"weather": "temp_c_lag_48", "generation": "wind_pct_lag_48", "CPI": "cpi_index",
              "MID": "mid_price_lag_48", "wind forecast": "windfor_fc_mw",
              "demand forecast": "tsdf_fc_mw"}
    absent = [g for g, c in groups.items() if c not in sp.columns]
    if absent:
        raise SystemExit(f"Inputs missing from the feature file: {absent}")
    w = sp["settlement_datetime"].between(pd.Timestamp(start),
                                          pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=30))
    return pd.DataFrame({"all history": {g: sp[c].notna().mean() for g, c in groups.items()},
                         "window": {g: sp.loc[w, c].notna().mean() for g, c in groups.items()}})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    import train_phase3 as t                        # needs scikit-learn
    from level_features import build_level_dataset

    (start, end, label), = CONFIRM_WINDOW
    sp = t.load_sp_data(Path(args.features))
    cov = input_coverage(sp, start, end)
    print("Share of filled values\n" + cov.round(3).to_string())
    if cov["window"].min() < 0.95:
        raise SystemExit("An input is missing for more than 5% of the window. HGBR would be handicapped.")
    daily = build_level_dataset(sp)
    args.out.mkdir(parents=True, exist_ok=True)

    control = [f for f in t.WALK_FOLDS if f[2] == TARGET_REGIME]
    for name, folds in [("control", control),
                        ("single", make_folds(start, end, None, label)),
                        ("weekly", make_folds(start, end, RETRAIN_DAYS, label))]:
        log.info("=== %s: %d fit(s)", name, len(folds))
        t.WALK_FOLDS = folds                        # same code, other dates
        df = t.walk_forward_eval(sp, daily, level_train_years=t.LEVEL_TRAIN_YEARS)
        if name == "control":
            old = pd.read_csv(WF_HGBR)
            old["settlement_date"] = old["settlement_date"].astype(str).str[:10]
            m = df.merge(old[KEYS + ["ssp_predicted"]], on=KEYS, suffixes=("", "_stored"))
            new, ref = mae(m.ssp_actual, m.ssp_predicted), mae(m.ssp_actual, m.ssp_predicted_stored)
            print(f"\nControl, {TARGET_REGIME}: MAE {new:.2f}, stored baseline {ref:.2f} ({100 * (new / ref - 1):+.1f}%)")
            if m["settlement_date"].nunique() < 29 or abs(new / ref - 1) > 0.05:
                raise SystemExit("Control differs from the stored baseline by more than 5%, or lacks "
                                 "days. Find out why before using the confirmation output.")
            continue
        require_complete(df, start, end)
        path = args.out / f"hgbr_confirm_{name}.csv"
        df.to_csv(path, index=False)
        print(f"{path.name}: {df.settlement_date.nunique()} days, {len(df)} periods, complete")


if __name__ == "__main__":
    main()
