# Contribution Report (Milestone 1)

## How the numbers were produced

The contribution table is generated from the Git history, not typed by hand:

```bash
python -m src.analysis.contribution_report
```

This writes:

* `report/contribution_table.csv` — commits, active days, code lines added/removed
  (`.py`, `.sh`, `.yaml`, `.yml`, `.toml`, `.cfg`, `.ini`), notebook files and other
  files counted separately, binary files, and each member's main files;
* `report/contribution_summary.md` — the same table in Markdown plus the exact command;
* `report/fig_contribution_weekly.png` — weekly commits per member.

The script uses `git log --all --no-merges --numstat`, so work on feature branches is
counted even before merge, and `.mailmap` merges duplicate identities. It must be run
after the final merge and before tagging, so the table reflects the submitted history.

## Roles and owned files

| Member | Stage | Main artefacts |
| :--- | :--- | :--- |
| Member 1 — Rana Abdelaziz | Dataset and splits | `src/data/build_subset.py`, `src/data/make_10pct_split.py`, `src/data/reproduce_table_1_1.py`, `results/splits/*.csv`, `results/tables/table_1_1_dataset.csv`, `report/section_data_and_splits.md` |
| Member 2 — Reem Aboulmagd | Autoencoder (four runs) | `src/models/autoencoder.py`, `src/training/train_ae.py`, `configs/ae_run*.json`, `src/analysis/ae_results.py`, Table 1.2, Figs. 2–3 |
| Member 3 — Sara Shaker | Latent-space analysis | `src/analysis/latent_map.py`, traversal/interpolation scripts, Fig. 4, Table 4.x, Stage 3 report and hand-off |
| Member 4 — Rana Abdelaziz | AE-based classifiers | `src/models/classifiers.py`, `src/data/augment.py`, `src/data/classifier_data.py`, `src/analysis/encode_features.py`, `src/training/train_classifier.py`, `src/training/run_classifier_study.py`, `configs/clf_*.json`, Tables 1.3/1.4 rows, Methods/Protocol sections, Stage 4 notebook |
| Member 5 — Rana Abdelaziz | Baselines, TEST and hand-in | Supervised baseline and ResNet-18 reference runs, `src/evaluation/evaluate_final_models.py`, Fig. 5, final tables, contribution report, PDF report and tag `m1-final` |
| All members | Integration, review, report | PR reviews, run verification, PDF compilation, tag `m1-final` |

## What the counts mean

* A member's **code lines** count only the extensions named in the brief; JSON run
  records, CSV tables, split files and figures are reported as **other** files, and
  notebooks are kept in their own column. A large binary figure therefore does not
  inflate a member's code contribution.
* **Active days** is the number of distinct author dates, not the number of commits.
* **Main files** ranks files by total churn (added + removed lines) and lists the top
  five, which makes ownership visible without hiding small contributions.
* Merge commits are excluded so nobody is credited twice for work already counted on
  the merged branch.

The weekly chart shows the distribution of commits across the project weeks; a flat
bar for a member means work was spread out, while a single tall bar usually means a
large integration or report commit.
