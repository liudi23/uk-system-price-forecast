"""
Fetch Elexon Market Index Data (MID) — the volume-weighted GB short-term
market price per settlement period (APX + N2EX providers combined).

MID is an OUTTURN series (published shortly after each SP trades), so it may
only enter the models as LAGGED features (mid_price_lag_48 etc.) — it is NOT
known day-ahead. It supplies the market-price information the feature set
lacked (Phase 5b wave 1): the spread between SSP and the market index is the
imbalance premium, whose dynamics lead the level regime.

API:    https://data.elexon.co.uk/bmrs/api/v1/datasets/MID?from=...&to=...
        `from` and `to` are read as 00:00 UTC, so a bare `to` date returns only
        the first periods of that day.  In summer time a settlement day starts
        at 23:00 UTC the evening before, so a bare `from` date also misses
        periods 1-2.  fetch_mid_range() therefore asks for one extra day on
        each side and trims the result by settlement date.
Fields: dataset, startTime, dataProvider (APXMIDP | N2EXMIDP),
        settlementDate, settlementPeriod, price, volume
Output: data/vintages/mid_prices.csv
        settlement_date, settlement_period, mid_price (volume-weighted),
        mid_volume (summed)

Usage:
    python src/data/fetch_mid.py --backfill 2021-05-17 2026-11-02
    python src/data/fetch_mid.py --append          # last stored date → yesterday
"""

import argparse
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_bmrs_forecasts import _fetch_json, BMRS_BASE  # shared retry helpers

OUTPUT_FILE = Path(__file__).resolve().parents[2] / "data" / "vintages" / "mid_prices.csv"
CHUNK_DAYS  = 5      # settlement days per request; +1 day each side = 7 dates in the URL
SLEEP_S     = 0.2    # politeness between requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def expected_periods(day: date) -> int:
    """Settlement periods in a UK day: 48, or 46 / 50 when the clocks change."""
    start = pd.Timestamp(day).tz_localize("Europe/London")
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize("Europe/London")
    return int((end - start) / pd.Timedelta(minutes=30))


def _warn_incomplete(out: pd.DataFrame, start: date, end: date) -> None:
    """Log every day in [start, end] with fewer periods than it should have."""
    have = out.groupby("settlement_date").size()
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    short = [f"{d} ({have.get(str(d), 0)}/{expected_periods(d)})"
             for d in days if have.get(str(d), 0) < expected_periods(d)]
    if short:
        log.warning("MID incomplete on %d of %d days: %s%s", len(short), len(days),
                    ", ".join(short[:10]), " …" if len(short) > 10 else "")


def fetch_mid_range(start: date, end: date) -> pd.DataFrame:
    """Fetch MID for [start, end] inclusive, volume-weighting across providers."""
    frames = []
    d = start
    while d <= end:
        chunk_end = min(d + timedelta(days=CHUNK_DAYS - 1), end)
        records = _fetch_json(f"{BMRS_BASE}/MID",
                              {"from": str(d - timedelta(days=1)),
                               "to": str(chunk_end + timedelta(days=1)), "format": "json"})
        if records:
            frames.append(pd.DataFrame(records))
        log.info("MID %s → %s: %d records", d, chunk_end, len(records))
        d = chunk_end + timedelta(days=1)
        time.sleep(SLEEP_S)
    if not frames:
        log.warning("MID: no data for %s → %s", start, end)
        return pd.DataFrame(columns=["settlement_date", "settlement_period",
                                     "mid_price", "mid_volume"])
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"settlementDate": "settlement_date",
                            "settlementPeriod": "settlement_period"})
    df["settlement_date"] = df["settlement_date"].astype(str).str[:10]
    df = df[df["settlement_date"].between(str(start), str(end))]
    # Requests overlap by a day: keep one row per provider so volumes are not doubled
    df = df.drop_duplicates(["settlement_date", "settlement_period", "dataProvider"], keep="last")
    df["price"]  = pd.to_numeric(df["price"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["price"])
    # Volume-weighted price across providers; zero-volume rows carry no weight.
    df["_pv"] = df["price"] * df["volume"]
    g = df.groupby(["settlement_date", "settlement_period"]).agg(
        _pv=("_pv", "sum"), mid_volume=("volume", "sum"),
        _p_mean=("price", "mean"))
    g["mid_price"] = (g["_pv"] / g["mid_volume"]).where(g["mid_volume"] > 0, g["_p_mean"])
    out = g.reset_index()[["settlement_date", "settlement_period", "mid_price", "mid_volume"]]
    out["settlement_period"] = out["settlement_period"].astype(int)
    _warn_incomplete(out, start, end)
    return out.sort_values(["settlement_date", "settlement_period"]).reset_index(drop=True)


def _merge_save(new: pd.DataFrame) -> None:
    if OUTPUT_FILE.exists():
        old = pd.read_csv(OUTPUT_FILE)
        combined = (pd.concat([old, new], ignore_index=True)
                    .drop_duplicates(subset=["settlement_date", "settlement_period"],
                                     keep="last")
                    .sort_values(["settlement_date", "settlement_period"]))
    else:
        combined = new
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_FILE, index=False)
    log.info("Saved %d rows → %s (through %s)", len(combined), OUTPUT_FILE,
             combined["settlement_date"].max() if len(combined) else "—")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"),
                    help="Fetch full range START END (YYYY-MM-DD); END is capped at yesterday")
    ap.add_argument("--append", action="store_true",
                    help="Fetch from last stored date through yesterday")
    args = ap.parse_args()

    if args.backfill:
        start, end = date.fromisoformat(args.backfill[0]), date.fromisoformat(args.backfill[1])
    elif args.append:
        if OUTPUT_FILE.exists():
            last = pd.read_csv(OUTPUT_FILE)["settlement_date"].max()
            start = date.fromisoformat(str(last)[:10]) - timedelta(days=1)  # re-fetch last day (late MID postings)
        else:
            start = date.today() - timedelta(days=30)
        end = date.today() - timedelta(days=1)
    else:
        ap.error("one of --backfill / --append is required")

    end = min(end, date.today() - timedelta(days=1))   # never store a part-finished day
    log.info("Fetching MID %s → %s", start, end)
    _merge_save(fetch_mid_range(start, end))


if __name__ == "__main__":
    main()
