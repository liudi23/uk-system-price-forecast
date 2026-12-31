"""
Tests for the Phase 5d confirmation run (src/models/confirm_hgbr.py).

Run with:  pytest tests/test_confirm_hgbr.py -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
import confirm_hgbr as c

START, END, LABEL = c.CONFIRM_WINDOW[0]


def _output():
    idx = pd.MultiIndex.from_product(
        [pd.date_range(START, END).strftime("%Y-%m-%d"), range(1, 49)], names=c.KEYS)
    return pd.DataFrame({"ssp_predicted": 1.0, "ssp_actual": 2.0}, index=idx).reset_index()


@pytest.mark.parametrize("step, n", [(None, 1), (7, 7)])
def test_folds_cover_each_day_once(step, n):
    folds = c.make_folds(START, END, step, LABEL)
    days = [d for s, e, _ in folds for d in pd.date_range(s, e)]
    assert len(folds) == n
    assert days == list(pd.date_range(START, END)) and len(days) == 44


def test_complete_output_is_accepted():
    c.require_complete(_output(), START, END)


@pytest.mark.parametrize("damage", [
    lambda d: d[d.settlement_date != "2026-11-15"],                 # a skipped day
    lambda d: d.iloc[1:],                                           # a missing period
    lambda d: pd.concat([d, d.iloc[:1]]),                           # a duplicate
    lambda d: d.assign(ssp_predicted=d.ssp_predicted.where(d.index != 5)),
    lambda d: d.iloc[:0]])
def test_incomplete_output_is_refused(damage):
    with pytest.raises(SystemExit, match="not complete"):
        c.require_complete(damage(_output()), START, END)
