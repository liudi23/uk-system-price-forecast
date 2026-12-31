"""
Phase 5d shadow: daily H+1 forecast from Chronos-3, with the frozen configuration
in reports/phase5d/frozen_config.json.  Results: docs/phase5d-results.md

SHADOW ONLY.  It writes model_assets/chronos_forecast_history.csv and nothing else.
The production forecast does not read that file.

    python src/models/forecast_tsfm.py                                # today (UK date)
    python src/models/forecast_tsfm.py --backfill 2026-12-15 2026-12-30

Rules that keep the live record honest:
  - The first forecast for a day is kept.  Later runs never replace it.
  - source = "live" only for today's date.  Past days are "backfill": the same
    inputs, but written down after the outcome was known.
  - issued_at records when each row was written (UTC).
  - A missing input means no forecast, never a silent guess.

Workflow: .github/workflows/chronos_shadow.yml
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "src/models", "src/data"):
    sys.path.insert(0, str(ROOT / _p))
import eval_tsfm as t
from timeutils import uk_today

HISTORY = ROOT / "model_assets" / "chronos_forecast_history.csv"
COLUMNS = t.KEYS + ["chronos_pred", "chronos_q10", "chronos_q90", "source", "issued_at"]

log = logging.getLogger(__name__)


def recent_prices(first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Settled prices straight from Elexon for days the committed dataset lacks.

    At 01:00 UTC the dataset still ends the day before yesterday.
    """
    if first > last:
        return pd.DataFrame(columns=t.KEYS + ["ssp", "ssp_raw"])
    from fetch_elexon import fetch_range
    df = fetch_range(first.date(), last.date())
    df = df[df["settlement_date"].astype(str).str[:10] <= str(last.date())]
    return df.assign(ssp_raw=df["ssp"])[t.KEYS + ["ssp", "ssp_raw"]]


def check_inputs(grid: pd.DataFrame, day: pd.Timestamp) -> None:
    """Raise if the day-ahead wind or demand forecast for `day` is mostly missing."""
    if day not in grid.index.get_level_values(0):
        raise ValueError(f"{day.date()}: no day-ahead inputs yet")
    share = grid.loc[[day], ["windfor_fc_mw", "tsdf_fc_mw"]].notna().mean().min()
    if share < 0.9:
        raise ValueError(f"{day.date()}: only {share:.0%} of the day-ahead inputs are available")


def load_history(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)


def run(days: list, today, grid: pd.DataFrame, get_pipeline, context_days: int, path: Path) -> int:
    """Forecast the days that have no row yet.  Returns the number written."""
    hist = load_history(path)
    todo = [d for d in days if str(d.date()) not in set(hist["settlement_date"].astype(str))]
    if not todo:
        log.info("Nothing to do: every requested day already has a forecast")
        return 0
    if max(todo).date() > today:
        raise ValueError("Forecasting beyond today is not supported")
    pipeline, new, failed = None, [], []
    for day in todo:
        try:
            check_inputs(grid, day)
            item = t.build_input(grid, day, context_days, covariates=True)
        except ValueError as exc:
            log.warning("No forecast: %s", exc)
            failed.append(day)
            continue
        pipeline = pipeline or get_pipeline()
        a = t.predict_one(pipeline, item)
        new.append(pd.DataFrame({
            "settlement_date": str(day.date()), "settlement_period": range(1, t.N_SP + 1),
            "chronos_pred": a[:, 1], "chronos_q10": a[:, 0], "chronos_q90": a[:, 2],
            "source": "live" if day.date() == today else "backfill",
            "issued_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}))
        log.info("%s: daily mean £%.1f/MWh", day.date(), a[:, 1].mean())
    if new:
        parts = ([hist] if len(hist) else []) + new
        out = pd.concat(parts, ignore_index=True).sort_values(t.KEYS)
        out[COLUMNS].round(3).to_csv(path, index=False)
    if failed and not new:
        raise SystemExit("No forecast was written")
    return len(new)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"),
                    help="past days, saved as source=backfill")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    today = uk_today()
    if args.backfill:
        days = list(pd.date_range(*args.backfill))
        if days and days[-1].date() >= today:
            raise SystemExit("--backfill is for past days only")
    else:
        days = [pd.Timestamp(today)]

    done = set(load_history(HISTORY)["settlement_date"].astype(str))
    if all(str(d.date()) in done for d in days):
        log.info("Nothing to do: every requested day already has a forecast")
        return
    last = pd.to_datetime(pd.read_csv(t.DATASET, usecols=["settlement_date"])["settlement_date"]).max()
    extra = recent_prices(last.normalize() + pd.Timedelta(days=1), max(days) - pd.Timedelta(days=1))
    cfg = json.loads(t.FROZEN.read_text())
    n = run(days, today, t.load_grid(extra),
            lambda: t.load_pipeline(cfg["size"], cfg["revision"], args.device),
            cfg["context_days"], HISTORY)
    log.info("%d day(s) written → %s", n, HISTORY.name)


if __name__ == "__main__":
    main()
