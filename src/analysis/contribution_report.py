"""Contribution report from the git history (brief: "Version Control and Contribution").

    python -m src.analysis.contribution_report            # run from the repo root, on main

Per member (identities merged by .mailmap): commits, active days, lines added/removed in code files
(.py .sh .yaml .yml .toml .cfg .ini), notebooks and other files (JSON, CSV, split index files, figures, ...)
listed separately, and the main files. Also a chart of weekly commits per member.
Merge commits are counted as commits but add no lines (git log --numstat shows no files for them).
Writes results/tables/contribution_report.csv and results/figures/contribution_weekly_commits.png.
"""

import csv
import subprocess
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CODE_EXT = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
CMD = ["git", "log", "--use-mailmap", "--numstat", "--date=short", "--format=@@@%H|%aN|%aE|%ad"]


def parse_log(text: str):
    commits = []
    cur = None
    for line in text.splitlines():
        if line.startswith("@@@"):
            h, name, email, d = line[3:].split("|")
            cur = {"hash": h, "name": name, "email": email, "date": d, "files": []}
            commits.append(cur)
        elif line.strip() and cur is not None:
            added, removed, path = line.split("\t", 2)
            a = int(added) if added.isdigit() else 0      # "-" for binary files
            r = int(removed) if removed.isdigit() else 0
            cur["files"].append((path, a, r))
    return commits


def category(path: str) -> str:
    suffix = Path(path.split(" => ")[-1].rstrip("}")).suffix.lower()
    if suffix in CODE_EXT:
        return "code"
    if suffix == ".ipynb":
        return "notebook"
    return "other"


def summarise(commits):
    per = defaultdict(lambda: {"email": "", "commits": 0, "days": set(), "code_add": 0, "code_del": 0,
                               "nb_add": 0, "nb_del": 0, "other_add": 0, "other_del": 0, "files": Counter()})
    for c in commits:
        p = per[c["name"]]
        p["email"] = c["email"]
        p["commits"] += 1
        p["days"].add(c["date"])
        for path, a, r in c["files"]:
            k = {"code": "code", "notebook": "nb", "other": "other"}[category(path)]
            p[f"{k}_add"] += a
            p[f"{k}_del"] += r
            p["files"][path] += a + r
    return per


def weekly(commits):
    weeks = defaultdict(Counter)
    for c in commits:
        y, w, _ = datetime.strptime(c["date"], "%Y-%m-%d").isocalendar()
        weeks[c["name"]][date.fromisocalendar(y, w, 1).isoformat()] += 1
    return weeks


def main(out_csv: str = "results/tables/contribution_report.csv",
         out_png: str = "results/figures/contribution_weekly_commits.png") -> None:
    commits = parse_log(subprocess.run(CMD, capture_output=True, text=True, check=True).stdout)
    per = summarise(commits)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["member", "email", "commits", "active_days", "code_lines_added", "code_lines_removed",
                    "notebook_lines_added", "notebook_lines_removed", "other_lines_added", "other_lines_removed",
                    "main_files"])
        for name, p in sorted(per.items(), key=lambda kv: -kv[1]["commits"]):
            main_files = "; ".join(path for path, _ in p["files"].most_common(5))
            w.writerow([name, p["email"], p["commits"], len(p["days"]), p["code_add"], p["code_del"],
                        p["nb_add"], p["nb_del"], p["other_add"], p["other_del"], main_files])
            print(f"{name:<22} commits {p['commits']:>3}  days {len(p['days']):>2}  code +{p['code_add']}/-{p['code_del']}"
                  f"  notebooks +{p['nb_add']}/-{p['nb_del']}  other +{p['other_add']}/-{p['other_del']}")

    weeks = weekly(commits)
    all_weeks = sorted({wk for c in weeks.values() for wk in c})
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(all_weeks) + 3), 4))
    width = 0.8 / max(1, len(weeks))
    for i, (name, c) in enumerate(sorted(weeks.items())):
        ax.bar([j + i * width for j in range(len(all_weeks))], [c.get(wk, 0) for wk in all_weeks], width, label=name)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(all_weeks))])
    ax.set_xticklabels([f"week of {wk}" for wk in all_weeks], rotation=20, ha="right")
    ax.set_ylabel("commits")
    ax.set_title("Weekly commits per member (git log --use-mailmap)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print(f"Wrote {out_csv} and {out_png}")
    print("Command:", " ".join(CMD))


if __name__ == "__main__":
    main()
