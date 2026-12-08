"""Tests for the Git contribution report (parses a saved log, no git needed)."""

import csv
import json
from pathlib import Path

from src.analysis.contribution_report import (
    LOG_COMMAND,
    aggregate,
    classify_path,
    main_files,
    parse_git_log,
    weekly_counts,
    write_csv,
)

# One commit per author, separated by the 0x1e record marker used by LOG_COMMAND.
FAKE_LOG = (
    "\x1eaaa\x1fRana Abdelaziz\x1frana@example.com\x1f2026-12-01\n"
    "10\t2\tsrc/data/dataset.py\n"
    "5\t0\ttests/test_dataset.py\n"
    "\x1e"
    "bbb\x1fReem Aboulmagd\x1freem@example.com\x1f2026-12-02\n"
    "-\t-\tresults/figures/fig2.png\n"
    "40\t0\tnotebooks/runs.ipynb\n"
    "\x1e"
    "ccc\x1fRana Abdelaziz\x1frana@example.com\x1f2026-12-08\n"
    "3\t1\tREADME.md\n"
)


def test_parse_and_classify():
    commits = parse_git_log(FAKE_LOG)
    assert [c.hash for c in commits] == ["aaa", "bbb", "ccc"]
    assert commits[0].files[0].added == 10
    assert commits[1].files[0].binary
    assert classify_path("x.py") == "code"
    assert classify_path("x.ipynb") == "notebook"
    assert classify_path("x.png") == "other"


def test_aggregate_counts_author_and_file_kinds():
    stats = aggregate(parse_git_log(FAKE_LOG))
    rana = stats[("Rana Abdelaziz", "rana@example.com")]
    assert rana.commits == 2
    assert len(rana.days) == 2
    assert (rana.code_added, rana.code_removed) == (15, 2)
    assert rana.other_files == 1
    assert rana.notebook_files == 0
    reem = stats[("Reem Aboulmagd", "reem@example.com")]
    assert reem.notebook_files == 1
    assert reem.binary_files == 1


def test_weekly_iso_counts():
    weekly = weekly_counts(parse_git_log(FAKE_LOG))
    assert weekly["Rana Abdelaziz"] == {"2026-W49": 1, "2026-W50": 1}
    assert weekly["Reem Aboulmagd"] == {"2026-W49": 1}


def test_csv_and_main_files(tmp_path):
    stats = aggregate(parse_git_log(FAKE_LOG))
    out = tmp_path / "contribution.csv"
    write_csv(stats, str(out))
    with open(out, newline="") as f:
        rows = {r["Author"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"Rana Abdelaziz", "Reem Aboulmagd"}
    assert rows["Rana Abdelaziz"]["Code_lines_added"] == "15"
    assert "README.md" in rows["Rana Abdelaziz"]["Main_files"]
    assert "src/data/dataset.py" in main_files(stats[("Rana Abdelaziz", "rana@example.com")])


def test_saved_log_file_is_accepted(tmp_path, monkeypatch):
    log = tmp_path / "git.log"
    log.write_text(FAKE_LOG, encoding="utf-8")
    from src.analysis import contribution_report as cr
    monkeypatch.setattr("sys.argv", ["contribution_report", "--out-dir", str(tmp_path / "out"),
                                     "--log-file", str(log)])
    cr.main()
    assert (tmp_path / "out" / "contribution_table.csv").exists()
    assert (tmp_path / "out" / "contribution_summary.md").exists()
    assert (tmp_path / "out" / "fig_contribution_weekly.png").stat().st_size > 0
    assert "--all" in " ".join(LOG_COMMAND)
