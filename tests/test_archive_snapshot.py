"""
Dated archive = clean ex-ante forecast, independent of settled actuals.

Regression test for 2026-12-15: the 00:01 UTC intraday run promoted yesterday's
H+2 forecast (outage fallback) and spliced in the first settled SP. The 01:00
early run restored that is_actual row before archiving, the old guard
("archive only if no actuals") skipped the archive, and forecast_pipeline.yml
failed at the shadow-copy step.

Run with:  pytest tests/test_archive_snapshot.py -v
"""
import ast
import logging
import types
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FP3 = ROOT / "src" / "models" / "forecast_phase3.py"
SRC = FP3.read_text()


def _load(name):
    fn = [n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert fn, f"{name} missing from forecast_phase3.py"
    mod = types.ModuleType("fp3_stub")
    exec("import pandas as pd\nfrom pathlib import Path\nfrom datetime import date\nimport logging\n"
         "log = logging.getLogger('fp3_stub')", mod.__dict__)
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(FP3), "exec"), mod.__dict__)
    return getattr(mod, name)


write_archive_snapshot = _load("write_archive_snapshot")


def _forecast(value, actual_sps=()):
    df = pd.DataFrame({"settlement_date": "2026-12-15", "settlement_period": range(1, 49),
                       "ssp_q50": float(value), "is_actual": False})
    df.loc[df.settlement_period.isin(actual_sps), "is_actual"] = True
    return df


def test_archive_written_even_when_published_file_has_actuals(tmp_path):
    # The clean model output is archived even though the published result will
    # later carry a settled SP (the 2026-12-15 sequence).
    clean = _forecast(124.0)
    path = write_archive_snapshot(clean, date(2026, 12, 15), tmp_path)
    saved = pd.read_csv(path)
    assert len(saved) == 48 and not saved.is_actual.any()
    assert (saved.ssp_q50 == 124.0).all()


def test_first_snapshot_of_the_day_is_kept(tmp_path):
    d = date(2026, 12, 15)
    write_archive_snapshot(_forecast(124.0), d, tmp_path)
    assert write_archive_snapshot(_forecast(999.0), d, tmp_path) is None
    assert (pd.read_csv(tmp_path / "forecast_phase3_2026-12-15.csv").ssp_q50 == 124.0).all()


def test_snapshot_never_marks_actuals(tmp_path):
    path = write_archive_snapshot(_forecast(124.0, actual_sps=(1, 2)), date(2026, 12, 15), tmp_path)
    assert not pd.read_csv(path).is_actual.any()


def test_archive_taken_before_actuals_are_restored_or_spliced():
    # In run_forecast the clean copy must be captured before the block that
    # restores is_actual rows from the committed CSV and before the splice,
    # and the archive must be written from that copy.
    i_clean = SRC.index("_clean_result = result.copy()")
    i_restore = SRC.index("if _id_today_all.empty and OUTPUT_FILE.exists():")
    i_splice = SRC.index("result, _ = _splice_actuals_and_correct(")
    i_write = SRC.index('write_archive_snapshot(_clean_result, target_date')
    assert i_clean < i_restore < i_splice < i_write


def test_workflow_shadow_copy_cannot_fail_on_missing_archive():
    wf = (ROOT / ".github" / "workflows" / "forecast_pipeline.yml").read_text()
    step = wf.split("name: Copy forecast outputs to shadow names", 1)[1].split("- name:", 1)[0]
    assert 'if [ -f "$DATED" ]; then' in step
    assert '[ -f "$DATED" ] && cp' not in step


def test_h1_replaces_yesterdays_h2_snapshot(tmp_path):
    d = date(2026, 12, 15)
    write_archive_snapshot(_forecast(90.0), d, tmp_path, source="H+2")     # written on 14 Dec
    assert write_archive_snapshot(_forecast(124.0), d, tmp_path, source="H+1") is not None
    saved = pd.read_csv(tmp_path / "forecast_phase3_2026-12-15.csv")
    assert (saved.ssp_q50 == 124.0).all() and (saved.archive_source == "H+1").all()


def test_h2_never_overwrites_an_existing_snapshot(tmp_path):
    d = date(2026, 12, 16)
    write_archive_snapshot(_forecast(124.0), d, tmp_path, source="H+1")
    assert write_archive_snapshot(_forecast(90.0), d, tmp_path, source="H+2") is None
    assert (pd.read_csv(tmp_path / "forecast_phase3_2026-12-16.csv").ssp_q50 == 124.0).all()


def test_h1_replaces_legacy_file_without_source_column(tmp_path):
    d = date(2026, 12, 15)
    _forecast(50.0).to_csv(tmp_path / "forecast_phase3_2026-12-15.csv", index=False)
    assert write_archive_snapshot(_forecast(124.0), d, tmp_path, source="H+1") is not None


def test_no_leftover_names_from_old_guard():
    assert "_has_actuals" not in SRC
    assert 'source="H+2"' in SRC and 'source="H+1"' in SRC
