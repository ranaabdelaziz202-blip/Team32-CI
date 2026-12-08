"""Contribution report from the Git history (Milestone 1 submission requirement).

The brief asks for a table with every member's commits, active days, code lines added
and removed (.py, .sh, .yaml, .yml, .toml, .cfg, .ini), with notebooks and other files
listed separately, plus each member's main files, and a weekly commits chart.

Usage (from the repo root, after all merges):
    python -m src.analysis.contribution_report

Outputs:
    report/contribution_table.csv
    report/contribution_summary.md
    report/fig_contribution_weekly.png

The script uses ``%aN``/``%aE``, so the identities in .mailmap are already merged.
It reads all branches (``--all``) so work on unmerged feature branches is counted.
The exact command that produced the raw data is printed and stored in the summary.
"""

import argparse
import csv
import subprocess
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

CODE_EXTENSIONS = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
NOTEBOOK_EXTENSIONS = {".ipynb"}
LOG_COMMAND = [
    "git", "log", "--all", "--no-merges", "--numstat", "--date=short",
    "--format=%x1e%H%x1f%aN%x1f%aE%x1f%ad",
]


@dataclass
class FileChange:
    path: str
    added: int
    removed: int
    binary: bool


@dataclass
class Commit:
    hash: str
    author: str
    email: str
    day: str
    files: List[FileChange] = field(default_factory=list)


@dataclass
class AuthorStats:
    author: str
    email: str
    commits: int = 0
    days: set = field(default_factory=set)
    code_added: int = 0
    code_removed: int = 0
    code_files: int = 0
    notebook_files: int = 0
    other_files: int = 0
    other_added: int = 0
    other_removed: int = 0
    binary_files: int = 0
    file_churn: Dict[str, int] = field(default_factory=dict)


def classify_path(path: str) -> str:
    """'code', 'notebook' or 'other' (the brief's three categories)."""
    suffix = Path(path).suffix.lower()
    if suffix in CODE_EXTENSIONS:
        return "code"
    if suffix in NOTEBOOK_EXTENSIONS:
        return "notebook"
    return "other"


def parse_git_log(text: str) -> List[Commit]:
    """Parse the output of LOG_COMMAND into commits with their file changes."""
    commits: List[Commit] = []
    for block in text.split("\x1e"):
        block = block.strip("\n")
        if not block:
            continue
        lines = block.splitlines()
        header = lines[0].split("\x1f")
        if len(header) != 4:
            continue
        commit = Commit(hash=header[0], author=header[1], email=header[2], day=header[3])
        for line in lines[1:]:
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            added, removed, path = parts
            commit.files.append(FileChange(
                path=path,
                added=0 if added == "-" else int(added),
                removed=0 if removed == "-" else int(removed),
                binary=(added == "-" or removed == "-"),
            ))
        commits.append(commit)
    return commits


def aggregate(commits: List[Commit]) -> Dict[Tuple[str, str], AuthorStats]:
    """Per (author, email) totals, with code/notebook/other kept separate."""
    stats: Dict[Tuple[str, str], AuthorStats] = {}
    for c in commits:
        key = (c.author, c.email)
        s = stats.setdefault(key, AuthorStats(c.author, c.email))
        s.commits += 1
        s.days.add(c.day)
        for f in c.files:
            kind = classify_path(f.path)
            s.file_churn[f.path] = s.file_churn.get(f.path, 0) + f.added + f.removed
            if f.binary:
                s.binary_files += 1
            if kind == "code":
                s.code_files += 1
                s.code_added += f.added
                s.code_removed += f.removed
            elif kind == "notebook":
                s.notebook_files += 1
            else:
                s.other_files += 1
                s.other_added += f.added
                s.other_removed += f.removed
    return stats


def weekly_counts(commits: List[Commit]) -> Dict[str, Dict[str, int]]:
    """{author: {'YYYY-Www': commits}} using ISO weeks of the author date."""
    out: Dict[str, Dict[str, int]] = {}
    for c in commits:
        iso = date.fromisoformat(c.day).isocalendar()
        week = f"{iso.year}-W{iso.week:02d}"
        out.setdefault(c.author, {}).setdefault(week, 0)
        out[c.author][week] += 1
    return out


def main_files(s: AuthorStats, n: int = 5) -> str:
    top = sorted(s.file_churn.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return "; ".join(f"{path} ({churn})" for path, churn in top)


def write_csv(stats: Dict[Tuple[str, str], AuthorStats], path: str) -> None:
    rows = []
    for (author, email), s in sorted(stats.items(), key=lambda kv: (-kv[1].commits, kv[0][0])):
        rows.append({
            "Author": author,
            "Email": email,
            "Commits": s.commits,
            "Active_days": len(s.days),
            "Code_files_changed": s.code_files,
            "Code_lines_added": s.code_added,
            "Code_lines_removed": s.code_removed,
            "Notebook_files_changed": s.notebook_files,
            "Other_files_changed": s.other_files,
            "Other_lines_added": s.other_added,
            "Other_lines_removed": s.other_removed,
            "Binary_files_changed": s.binary_files,
            "Main_files": main_files(s),
        })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_summary(stats: Dict[Tuple[str, str], AuthorStats], path: str, command: str) -> None:
    lines = [
        "# Contribution report (generated from the Git history)",
        "",
        "The table below counts all branches (`git log --all`), merges excluded.",
        "Code = `.py`, `.sh`, `.yaml`, `.yml`, `.toml`, `.cfg`, `.ini`; notebooks and",
        "other files (JSON run records, CSV tables, split indices, figures) are listed",
        "separately, as the brief requires.",
        "",
        "```bash",
        command,
        "```",
        "",
        "| Author | Commits | Active days | Code + | Code - | Notebook files | Other files | Main files |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for (author, email), s in sorted(stats.items(), key=lambda kv: (-kv[1].commits, kv[0][0])):
        lines.append(f"| {author} <{email}> | {s.commits} | {len(s.days)} | {s.code_added} | "
                     f"{s.code_removed} | {s.notebook_files} | {s.other_files} | {main_files(s, 3)} |")
    lines += ["", "The weekly commits chart is `report/fig_contribution_weekly.png`.", ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def plot_weekly(commits: List[Commit], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    weekly = weekly_counts(commits)
    weeks = sorted({w for per in weekly.values() for w in per})
    authors = sorted(weekly, key=lambda a: -sum(weekly[a].values()))
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(weeks) + 3), 4.2))
    bottom = [0] * len(weeks)
    for author in authors:
        values = [weekly[author].get(w, 0) for w in weeks]
        ax.bar(weeks, values, bottom=bottom, label=author)
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_ylabel("commits in the week")
    ax.set_title("Weekly commits per member (all branches, merges excluded)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Git contribution report.")
    parser.add_argument("--out-dir", default="report")
    parser.add_argument("--log-file", default=None,
                        help="optional saved `git log` output (for tests/offline reuse)")
    args = parser.parse_args()

    if args.log_file:
        text = Path(args.log_file).read_text(encoding="utf-8")
    else:
        text = subprocess.check_output(LOG_COMMAND, stderr=subprocess.DEVNULL).decode("utf-8")

    commits = parse_git_log(text)
    stats = aggregate(commits)
    if not stats:
        raise SystemExit("no commits parsed; check that you are inside the repository")
    write_csv(stats, f"{args.out_dir}/contribution_table.csv")
    write_summary(stats, f"{args.out_dir}/contribution_summary.md", " ".join(LOG_COMMAND))
    plot_weekly(commits, f"{args.out_dir}/fig_contribution_weekly.png")

    print(f"parsed {len(commits)} commits from {len(stats)} identities")
    for (author, email), s in sorted(stats.items(), key=lambda kv: -kv[1].commits):
        print(f"  {author:<22} {s.commits:>3} commits  {len(s.days):>2} active days  "
              f"code +{s.code_added}/-{s.code_removed}  notebooks {s.notebook_files}  other {s.other_files}")
    print(f"wrote {args.out_dir}/contribution_table.csv, contribution_summary.md and fig_contribution_weekly.png")


if __name__ == "__main__":
    main()
