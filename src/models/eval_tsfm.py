"""
Phase 5d: zero-shot test of Chronos-3 on H+1 SSP.  Plan: docs/phase5d-plan.md

Nothing is trained and no production file is written.  Everything goes to
reports/phase5d/.  Run the steps in order:

    python src/models/eval_tsfm.py smoke      # 3 tuning days on tiny + leakage check
    python src/models/eval_tsfm.py tune       # 9 configs x 60 tuning days, freezes the best
    python src/models/eval_tsfm.py score      # C1 and C2 on the five folds, once
    python src/models/eval_tsfm.py report     # tables and checks 1-3 (no model needed)
    python src/models/eval_tsfm.py confirm --hgbr <single.csv> <weekly.csv>   # untouched window, once

Leakage rules enforced here and in tests/test_tsfm_leakage.py:
  - The forecast for day D reads prices and MID up to the end of D-1 only.
  - From day D it reads only KNOWN_FUTURE: the D-1 12:00Z vintages and calendar.
  - Each day is forecast in its own call with cross_learning=False.  Chronos-3
    defaults to True, which lets series in a batch see each other.  With several
    origins in a batch, a later day's history would contain an earlier day's answer.
  - Forecast days must be after the model's training cutoff.

Needs its own environment: requirements-phase5d.txt.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "features"))

DATASET  = ROOT / "data" / "processed" / "dataset_5yr.csv"
VINTAGES = ROOT / "data" / "vintages" / "da_vintages.csv"
MID      = ROOT / "data" / "vintages" / "mid_prices.csv"
WF_HGBR  = ROOT / "model_assets" / "walk_forward_predictions.csv"
WF_LEAR  = ROOT / "reports" / "phase5c" / "wf_lear_1092d.csv"
OUT      = ROOT / "reports" / "phase5d"
FROZEN   = OUT / "frozen_config.json"

N_SP = 48
QUANTILES = [0.1, 0.5, 0.9]
KEYS = ["settlement_date", "settlement_period"]

# Stated in Amazon's TRAINING_DATA.md for Chronos-3
TRAINING_CUTOFF = pd.Timestamp("2025-01-15")

VINTAGE_COLS = ["windfor_fc_mw", "tsdf_fc_mw", "margin_fc_mw", "wind_pen_fc", "surplus_fc_mw"]
KNOWN_FUTURE = VINTAGE_COLS + ["day_of_week", "is_holiday"]   # allowed from day D
PAST_ONLY    = ["mid_price"]                                  # allowed up to D-1

SIZES        = ["tiny", "mini", "small"]
CONTEXT_DAYS = [170, 340, 680]                 # 680 x 48 = 32,640; the limit is 32,768
TUNING_WINDOWS = [("2025-08-10", "2025-09-08", "tune-2025"),
                  ("2026-06-01", "2026-06-30", "tune-2026")]
CONFIRM_WINDOW = [("2026-10-31", "2026-12-13", "confirm-2026")]
TARGET_REGIME  = "autumn-2026"
EXPECTED_COMMON_DAYS = 147

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ── Data ──────────────────────────────────────────────────────────────────────

def build_grid(prices: pd.DataFrame, vintages: pd.DataFrame, mid: pd.DataFrame,
               holidays: set) -> pd.DataFrame:
    """One row per (day, period 1-48), no gaps in the index.

    Clock changes: periods 49-50 are dropped in autumn, and the two missing
    periods in spring stay NaN, which Chronos-3 accepts.
    """
    def on_grid(df, cols):
        df = df.copy()
        df["settlement_date"] = pd.to_datetime(df["settlement_date"]).dt.normalize()
        df = df[df["settlement_period"].between(1, N_SP)]
        return df.drop_duplicates(KEYS, keep="first").set_index(KEYS)[cols]

    p = prices.copy()
    p["price"] = p["ssp_raw"].fillna(p["ssp"])            # same target as LEAR
    p = on_grid(p, ["price"])

    v = vintages.copy()
    v["margin_fc_mw"] = v["tsdf_fc_mw"] - v["windfor_fc_mw"]
    v["wind_pen_fc"]  = 100.0 * v["windfor_fc_mw"] / v["tsdf_fc_mw"]
    v = on_grid(v, VINTAGE_COLS)

    first = p.index.get_level_values(0).min()
    last  = max(p.index.get_level_values(0).max(), v.index.get_level_values(0).max())
    index = pd.MultiIndex.from_product(
        [pd.date_range(first, last, freq="D"), range(1, N_SP + 1)], names=KEYS)
    grid = pd.DataFrame(index=index).join(p).join(v).join(on_grid(mid, PAST_ONLY))

    days = grid.index.get_level_values(0)
    grid["day_of_week"] = days.day_of_week.astype(float)
    grid["is_holiday"]  = np.fromiter((d.date() in holidays for d in days), float, len(days))
    return grid


def load_grid(extra_prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """The repo's data as a grid.  `extra_prices` adds days the dataset lacks."""
    import calendar_features as cal
    if not cal._HOLIDAYS_AVAILABLE:
        raise SystemExit("Install 'holidays': the fallback list covers 2025-2026 only, "
                         "but the context reaches back to 2023.")
    prices = pd.read_csv(DATASET, usecols=KEYS + ["ssp", "ssp_raw"])
    if extra_prices is not None and len(extra_prices):
        prices = pd.concat([prices, extra_prices], ignore_index=True)   # dataset rows win
    years = range(2021, 2028)
    return build_grid(prices, pd.read_csv(VINTAGES), pd.read_csv(MID), cal._uk_holidays(years))


def build_input(grid: pd.DataFrame, day, context_days: int, covariates: bool) -> dict:
    """Model input for forecasting `day`.  The only place where data reaches the model."""
    day = pd.Timestamp(day).normalize()
    if day <= TRAINING_CUTOFF:
        raise ValueError(f"{day.date()} is not after the training cutoff {TRAINING_CUTOFF.date()}")
    start = day - pd.Timedelta(days=context_days)
    if start < grid.index[0][0]:
        raise ValueError(f"{day.date()}: not enough history for {context_days} days")

    past = grid.loc[start: day - pd.Timedelta(days=1)]
    if len(past) != context_days * N_SP:
        raise ValueError(f"{day.date()}: context has {len(past)} rows, not {context_days * N_SP}")
    if past["price"].iloc[-N_SP:].isna().any():
        # Never forecast from a silently stale price history
        if past["price"].iloc[-N_SP:].isna().sum() > 2:
            raise ValueError(f"{day.date()}: prices for the previous day are incomplete")

    item = {"target": past["price"].to_numpy(np.float32)}
    if covariates:
        future = grid.loc[[day], KNOWN_FUTURE]            # never price or MID
        if future[["windfor_fc_mw", "tsdf_fc_mw"]].isna().any(axis=None):
            log.warning("%s: day-ahead vintage has gaps", day.date())
        item["past_covariates"] = {c: past[c].to_numpy(np.float32)
                                   for c in KNOWN_FUTURE + PAST_ONLY}
        item["future_covariates"] = {c: future[c].to_numpy(np.float32) for c in KNOWN_FUTURE}
    return item


def window_days(grid: pd.DataFrame, windows) -> list:
    """(day, label) for every day with 48 actual prices."""
    out = []
    for start, end, label in windows:
        if pd.Timestamp(end) > grid["price"].last_valid_index()[0]:
            raise SystemExit(f"Prices end before {end}. Update dataset_5yr.csv first.")
        n = grid.loc[start:end, "price"].groupby(level=0).count()
        out += [(d, label) for d in n.index[n == N_SP]]
    return out


# ── Forecasting ───────────────────────────────────────────────────────────────

def predict_one(pipeline, item: dict) -> np.ndarray:
    """(48, 3) array of P10/P50/P90 for one day."""
    q, _ = pipeline.predict_quantiles([item], prediction_length=N_SP,
                                      quantile_levels=QUANTILES, cross_learning=False)
    a = np.asarray(q[0], dtype=float).reshape(N_SP, len(QUANTILES))
    if not np.isfinite(a).all():
        raise ValueError("the model returned non-finite values")
    return a


def forecast_days(pipeline, grid, days, context_days: int, covariates: bool,
                  partial: Path | None = None) -> pd.DataFrame:
    """Forecast each (day, label).  With `partial`, an interrupted run resumes."""
    done = pd.read_csv(partial) if partial and partial.exists() else pd.DataFrame()
    seen = set(done["settlement_date"]) if len(done) else set()
    if len(done) != len(seen) * N_SP:
        raise SystemExit(f"{partial} holds a half-written day. Remove its last rows and rerun.")
    frames = [done] if len(done) else []
    for i, (day, label) in enumerate(days, 1):
        key = str(day.date())
        if key in seen:
            continue
        t0 = time.perf_counter()
        a = predict_one(pipeline, build_input(grid, day, context_days, covariates))
        f = pd.DataFrame({"settlement_date": key, "settlement_period": range(1, N_SP + 1),
                          "ssp_actual": grid.loc[[day], "price"].to_numpy(),
                          "pred": a[:, 1], "q10": a[:, 0], "q90": a[:, 2],
                          "fold": label, "seconds": time.perf_counter() - t0})
        frames.append(f)
        if partial:
            f.to_csv(partial, mode="a", header=not partial.exists(), index=False)
        if i % 10 == 0:
            log.info("  %d/%d days", i, len(days))
    return pd.concat(frames, ignore_index=True)


def corrupt_from(grid: pd.DataFrame, day) -> pd.DataFrame:
    """Copy of `grid` with everything that is unknown when forecasting `day` replaced."""
    day = pd.Timestamp(day).normalize()
    g = grid.copy()
    d = g.index.get_level_values(0)
    rng = np.random.default_rng(0)
    for c in ["price"] + PAST_ONLY:
        g.loc[d >= day, c] = rng.uniform(5_000, 9_000, int((d >= day).sum()))
    for c in KNOWN_FUTURE:
        g.loc[d > day, c] = rng.uniform(5_000, 9_000, int((d > day).sum()))
    return g


def latest_revision(size: str) -> str:
    from huggingface_hub import HfApi
    return HfApi().model_info(f"amazon/chronos-3-{size}").sha


def load_pipeline(size: str, revision: str, device: str):
    from chronos import Chronos3Pipeline
    log.info("loading amazon/chronos-3-%s @ %s on %s", size, revision[:8], device)
    return Chronos3Pipeline.from_pretrained(f"amazon/chronos-3-{size}",
                                            revision=revision, device_map=device)


# ── Metrics ───────────────────────────────────────────────────────────────────

def mae(y, p) -> float:
    return float(np.abs(np.asarray(y) - np.asarray(p)).mean())


def pinball(y, lo, hi) -> float:
    """Mean of the P10 and P90 pinball losses (same definition as train_lear.py)."""
    a, b = y - lo, y - hi
    return float((np.maximum(0.1 * a, -0.9 * a).mean() + np.maximum(0.9 * b, -0.1 * b).mean()) / 2)


def coverage(y, lo, hi) -> float:
    return float(((y >= lo) & (y <= hi)).mean())


def calibrate(df: pd.DataFrame, lo: str, hi: str):
    """One additive band offset per fold, fitted on the other folds (80% target)."""
    y = df["ssp_actual"]
    score = np.maximum(df[lo] - y, y - df[hi])
    off = pd.Series(0.0, index=df.index)
    for f in df["fold"].unique():
        test = df["fold"] == f
        off[test] = np.quantile(score[~test], 0.80)
    return df[lo] - off, df[hi] + off


def block_bootstrap(diff: np.ndarray, block: int = 7, n_boot: int = 5000):
    """95% interval of the mean daily difference, resampling 7-day blocks."""
    rng, n = np.random.default_rng(0), len(diff)
    starts = rng.integers(0, n - block + 1, (n_boot, n // block + 1))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    return tuple(np.percentile(diff[idx].mean(axis=1), [2.5, 97.5]))


def daily_gap(df, a, b) -> np.ndarray:
    """Daily MAE of `a` minus daily MAE of `b`.  Negative means `a` is better."""
    e = (df[a] - df["ssp_actual"]).abs() - (df[b] - df["ssp_actual"]).abs()
    return e.groupby(df["settlement_date"]).mean().sort_index().to_numpy()


def level_shape(df, p):
    """Daily-level MAE and mean within-day correlation."""
    g = df.groupby("settlement_date")
    level = (g["ssp_actual"].mean() - g[p].mean()).abs().mean()
    corr = g[["ssp_actual", p]].apply(lambda x: x["ssp_actual"].corr(x[p])).mean()
    return float(level), float(corr)


def yesterday(grid: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    lag = pd.to_datetime(df["settlement_date"]) - pd.Timedelta(days=1)
    return grid["price"].reindex(pd.MultiIndex.from_arrays([lag, df["settlement_period"]])).to_numpy()


def gate(m: dict) -> dict:
    """Checks 1-3 and the action from section 6 of the plan."""
    change = m["mae"] / m["hgbr_mae"] - 1
    c1 = change < -0.05
    c2 = m["regime_mae"] <= 1.02 * m["hgbr_regime_mae"]
    c3 = m["cov"] >= m["hgbr_cov"] - 0.02
    if change > -0.03:
        action = "CLOSE: less than 3% better. Publish the null result."
    elif not (c2 and c3):
        action = "HOLD: better overall, but fails the regime or coverage check."
    elif not c1:
        action = "HOLD: 3-5% better. Any follow-up needs a new pre-registration."
    else:
        action = "CONFIRM: checks 1-3 pass. Score the confirmation window once."
    return {"mae_change": change, "check1": c1, "check2": c2, "check3": c3, "action": action}


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_smoke(args) -> None:
    grid = load_grid()
    pipe = load_pipeline("tiny", args.revision or latest_revision("tiny"), args.device)
    days = window_days(grid, TUNING_WINDOWS)[:3]
    df = forecast_days(pipe, grid, days, CONTEXT_DAYS[0], covariates=True)
    crossed = int(((df["q10"] > df["pred"]) | (df["pred"] > df["q90"])).sum())
    print(f"\n{len(df)} periods | MAE {mae(df.ssp_actual, df.pred):.2f} | "
          f"yesterday {mae(df.ssp_actual, yesterday(grid, df)):.2f} | "
          f"crossed quantiles {crossed} | {df.seconds.iloc[N_SP:].mean():.2f} s per forecast")

    for day, _ in days:
        args_ = (day, CONTEXT_DAYS[0], True)
        a = predict_one(pipe, build_input(grid, *args_))
        b = predict_one(pipe, build_input(corrupt_from(grid, day), *args_))
        if not np.array_equal(a, b):
            raise SystemExit(f"LEAKAGE: the forecast for {day.date()} moved when unknown data changed")
        # Control: the test must be able to fail
        c = predict_one(pipe, build_input(corrupt_from(grid, day - pd.Timedelta(days=1)), *args_))
        if np.array_equal(a, c):
            raise SystemExit("The leakage check is not sensitive: changing D-1 had no effect")
    print("Leakage check passed on the real model.")


def cmd_tune(args) -> None:
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN} exists: the configuration is already frozen.")
    OUT.mkdir(parents=True, exist_ok=True)
    grid = load_grid()
    days = window_days(grid, TUNING_WINDOWS)
    rows = []
    for size in SIZES:
        # Pin once per size, so a resumed run cannot mix model versions
        pin = OUT / f"revision_{size}.txt"
        if not pin.exists():
            pin.write_text(latest_revision(size))
        revision, pipe = pin.read_text().strip(), None
        for ctx in CONTEXT_DAYS:
            partial = OUT / f"tune_{size}_{ctx}d.csv"
            log.info("tune %s, %d days of context", size, ctx)
            pipe = pipe or load_pipeline(size, revision, args.device)
            df = forecast_days(pipe, grid, days, ctx, True, partial)
            rows.append({"size": size, "context_days": ctx, "revision": revision,
                         "days": df.settlement_date.nunique(), "mae": mae(df.ssp_actual, df.pred),
                         "yesterday_mae": mae(df.ssp_actual, yesterday(grid, df)),
                         "pinball": pinball(df.ssp_actual, df.q10, df.q90),
                         "coverage": coverage(df.ssp_actual, df.q10, df.q90),
                         "seconds": df.seconds.mean()})
    res = pd.DataFrame(rows).sort_values("mae")
    res.to_csv(OUT / "tuning_results.csv", index=False)
    print("\n" + res.drop(columns="revision").round(3).to_string(index=False))
    best = res.iloc[0]
    if best["mae"] >= best["yesterday_mae"]:
        raise SystemExit("STOP: no configuration beats yesterday's price. Look for an alignment "
                         "bug before touching the folds. Nothing was frozen.")
    cfg = {"size": best["size"], "context_days": int(best["context_days"]),
           "revision": best["revision"], "tuning_mae": round(float(best["mae"]), 3)}
    FROZEN.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"\nFrozen: {cfg}\nCommit {FROZEN.relative_to(ROOT)} before running 'score'.")


def _frozen() -> dict:
    if not FROZEN.exists():
        raise SystemExit("No frozen configuration. Run 'tune' first.")
    return json.loads(FROZEN.read_text())


def _score(arm: str, covariates: bool, windows, args, grid, cfg, pipe=None):
    """Forecast one arm once.  A finished file is never recomputed."""
    final = OUT / f"wf_chronos3_{arm}.csv"
    if final.exists():
        log.info("%s exists: not scored again", final.name)
        return pipe
    pipe = pipe or load_pipeline(cfg["size"], cfg["revision"], args.device)
    partial = final.with_suffix(".partial.csv")
    log.info("scoring %s", arm)
    df = forecast_days(pipe, grid, window_days(grid, windows), cfg["context_days"], covariates, partial)
    df.to_csv(final, index=False)
    return pipe


def cmd_score(args) -> None:
    from train_phase3 import WALK_FOLDS                   # same folds as HGBR and LEAR
    cfg, grid = _frozen(), load_grid()
    pipe = _score("C1", False, WALK_FOLDS, args, grid, cfg)
    _score("C2", True, WALK_FOLDS, args, grid, cfg, pipe)
    cmd_report(args)


def load_common(grid) -> pd.DataFrame:
    """All arms on the periods that HGBR and LEAR both cover."""
    def read(path, cols):
        d = pd.read_csv(path)
        d["settlement_date"] = d["settlement_date"].astype(str).str[:10]
        return d[KEYS + list(cols)].rename(columns=cols)

    df = read(WF_LEAR, {"ssp_actual": "ssp_actual", "fold": "fold", "lear_pred": "B",
                        "lear_q10": "B_q10", "lear_q90": "B_q90"})
    df = df.merge(read(WF_HGBR, {"ssp_predicted": "A", "ssp_q10": "A_q10", "ssp_q90": "A_q90"}),
                  on=KEYS, validate="1:1")
    n = df["settlement_date"].nunique()
    if n != EXPECTED_COMMON_DAYS:
        raise SystemExit(f"{n} common days, but the plan registered {EXPECTED_COMMON_DAYS}. "
                         "A reference file has changed.")
    for arm in ["C1", "C2"]:
        c = read(OUT / f"wf_chronos3_{arm}.csv",
                 {"pred": arm, "q10": f"{arm}_q10", "q90": f"{arm}_q90", "ssp_actual": "_y"})
        df = df.merge(c, on=KEYS, how="left", validate="1:1")
        if df[arm].isna().any():
            raise SystemExit(f"{arm} is missing some of the common periods")
        if (df["_y"] - df["ssp_actual"]).abs().max() > 0.01:
            raise SystemExit(f"{arm}: actual prices differ from the reference file (alignment bug?)")
        df = df.drop(columns="_y")
    df["P"] = yesterday(grid, df)
    for s in ["", "_q10", "_q90"]:
        df[f"E{s}"] = (df[f"C2{s}"] + df[f"A{s}"]) / 2
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    names = {"A": "HGBR", "B": "LEAR", "P": "Yesterday", "C1": "Chronos-3, prices only",
             "C2": "Chronos-3 + covariates", "E": "50/50 C2 + HGBR"}
    y, rows = df["ssp_actual"], []
    top = y >= y.quantile(0.90)
    for arm, name in names.items():
        level, corr = level_shape(df, arm)
        r = {"arm": arm, "model": name, "MAE": mae(y, df[arm]), "bias": float((y - df[arm]).mean()),
             "level MAE": level, "shape corr": corr, "MAE top 10%": mae(y[top], df.loc[top, arm])}
        if f"{arm}_q10" in df:
            lo, hi = df[f"{arm}_q10"], df[f"{arm}_q90"]
            clo, chi = calibrate(df, f"{arm}_q10", f"{arm}_q90")
            r |= {"pinball": pinball(y, lo, hi), "cov": coverage(y, lo, hi),
                  "cal. pinball": pinball(y, clo, chi), "cal. cov": coverage(y, clo, chi)}
        rows.append(r)
    return pd.DataFrame(rows).set_index("arm")


def checks(df: pd.DataFrame) -> dict:
    y, r = df["ssp_actual"], df[df["fold"] == TARGET_REGIME]
    return gate({"mae": mae(y, df["C2"]), "hgbr_mae": mae(y, df["A"]),
                 "regime_mae": mae(r.ssp_actual, r["C2"]), "hgbr_regime_mae": mae(r.ssp_actual, r["A"]),
                 "cov": coverage(y, df["C2_q10"], df["C2_q90"]),
                 "hgbr_cov": coverage(y, df["A_q10"], df["A_q90"])})


def cmd_report(args) -> None:
    df = load_common(load_grid())
    table = summarise(df)
    folds = pd.DataFrame({a: df.groupby("fold", sort=False).apply(
        lambda g, a=a: mae(g["ssp_actual"], g[a])) for a in table.index})
    table.to_csv(OUT / "summary.csv")
    folds.to_csv(OUT / "fold_mae.csv")
    print("\n" + table.round(3).to_string() + "\n\nMAE by fold\n" + folds.round(2).to_string())

    gap = daily_gap(df, "C2", "A")
    lo, hi = block_bootstrap(gap)
    g = checks(df)
    print(f"\nC2 vs HGBR: {100 * g['mae_change']:+.1f}% MAE, £{gap.mean():+.2f}/MWh, "
          f"95% interval [{lo:+.2f}, {hi:+.2f}]"
          + ("" if hi < 0 or lo > 0 else " (difference not statistically established)"))
    for i, text in enumerate(["MAE more than 5% better", f"{TARGET_REGIME} no more than 2% worse",
                              "raw coverage drops by no more than 0.02"], 1):
        print(f"  Check {i}: {'PASS' if g[f'check{i}'] else 'FAIL'}  {text}")
    print(f"  {g['action']}")


def cmd_confirm(args) -> None:
    grid, cfg = load_grid(), _frozen()
    g = checks(load_common(grid))
    if not (g["check1"] and g["check2"] and g["check3"]):
        raise SystemExit("Checks 1-3 did not all pass, so the confirmation window stays unused.")
    # Read the references first: a bad file must not use up the window
    days = {str(d.date()) for d, _ in window_days(grid, CONFIRM_WINDOW)}
    refs = {}
    for path in args.hgbr:
        h = pd.read_csv(path)
        h["settlement_date"] = h["settlement_date"].astype(str).str[:10]
        h = h[h["settlement_date"].isin(days)]
        if h.duplicated(KEYS).any() or len(h) != len(days) * N_SP or h["ssp_predicted"].isna().any():
            raise SystemExit(f"{path} must have each period of the {len(days)} confirmation days once. "
                             "Use the output of confirm_hgbr.py, not the live archive (CPI = 0 bug).")
        refs[Path(path).stem] = h[KEYS + ["ssp_predicted"]].rename(columns={"ssp_predicted": "A"})
    _score("C2_confirm", True, CONFIRM_WINDOW, args, grid, cfg)
    c2 = pd.read_csv(OUT / "wf_chronos3_C2_confirm.csv").rename(columns={"pred": "C2"})
    print(f"\nConfirmation, {len(days)} days\n  Chronos-3 MAE {mae(c2.ssp_actual, c2.C2):.2f} | "
          f"yesterday {mae(c2.ssp_actual, yesterday(grid, c2)):.2f} | "
          f"coverage {coverage(c2.ssp_actual, c2.q10, c2.q90):.3f}")
    wins = []
    for name, h in refs.items():
        df = c2.merge(h, on=KEYS, validate="1:1")
        gap = daily_gap(df, "C2", "A")
        lo, hi = block_bootstrap(gap)
        wins.append(gap.mean() < 0)
        print(f"  {name}: MAE {mae(df.ssp_actual, df.A):.2f}, C2 minus HGBR "
              f"£{gap.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("  Check 4: " + ("PASS. Add C2 to the shadow panel." if all(wins) else "FAIL. Hold."))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn in [("smoke", cmd_smoke), ("tune", cmd_tune), ("score", cmd_score),
                     ("report", cmd_report), ("confirm", cmd_confirm)]:
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        if name != "report":
            p.add_argument("--device", default="cpu", help="cpu (default), cuda or mps")
        if name == "smoke":
            p.add_argument("--revision", help="model commit hash (default: latest)")
        if name == "confirm":
            p.add_argument("--hgbr", required=True, nargs="+",
                           help="HGBR CSVs for the window; C2 must beat every one")
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
