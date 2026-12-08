"""Build Tables 1.3 and 1.4 and Fig. 5 from the Stage 4/5 run records.

Everything here is derived from committed files, so the teaching team can regenerate
the tables without retraining:

  * results/runs/*.json                      per-run records (RunLogger)
  * results/tables/classifier_final_selection.json  chosen trial per model (written by
                                              run_classifier_study.py --phase final)
  * results/test_evals/<run>_test.json       single final TEST evaluation
  * results/tables/table_1_1_dataset.csv     class names in label order

Outputs:
  results/tables/table_1_3_classifiers.csv
  results/tables/table_1_3_trials.csv
  results/tables/table_1_4_label_efficiency.csv
  results/tables/table_1_4_label_efficiency_seeds.csv
  results/figures/fig5_test_confusion.png
  results/figures/fig5_classifier_training_curves.png
  results/tables/fig5_meta.json

Usage (after the final TEST evaluation):
    python -m src.analysis.classifier_results --require-test
"""

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MODEL_ORDER = [
    ("linear_probe", "Linear probe (frozen AE)", "AE encoder, frozen"),
    ("mlp_probe", "MLP probe (frozen AE)", "AE encoder, frozen"),
    ("finetune", "Fine-tuned AE encoder", "AE encoder, fine-tuned"),
    ("supervised", "Supervised baseline", "random init"),
    ("pretrained_resnet18", "Pretrained reference", "ImageNet-1k ResNet-18"),
]
LABEL_EFFICIENCY_MODELS = ("linear_probe", "finetune", "supervised")
NON_PRETRAINED = tuple(m for m, _, _ in MODEL_ORDER if m != "pretrained_resnet18")


def load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_class_names(table_1_1: str = "results/tables/table_1_1_dataset.csv") -> List[str]:
    with open(table_1_1, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Label"].isdigit()]
    return [r["Class"] for r in sorted(rows, key=lambda r: int(r["Label"]))]


def find_run(run_id: str, runs_dir: str) -> Dict[str, Any]:
    path = Path(runs_dir) / f"{run_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing run record {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("status") != "completed":
        raise ValueError(f"{run_id} is not completed (status {rec.get('status')!r})")
    return rec


def load_selection(path: str, runs_dir: str) -> Dict[str, Any]:
    """The chosen trial per model; if the file is missing, apply the rule to all trials."""
    p = Path(path)
    if p.exists():
        return load_json(str(p))
    selection = {}
    for model, _, _ in MODEL_ORDER:
        trials = sorted(Path(runs_dir).glob(f"clf_{model}_100_trial*.json"))
        records = [load_json(str(t)) for t in trials]
        records = [r for r in records if r.get("status") == "completed"]
        if records:
            best = max(records, key=lambda r: (r["metrics"]["val_macro_f1_best"],
                                               r["metrics"]["val_top1_best"],
                                               -r["metrics"]["val_loss_best"]))
            selection[model] = {"chosen_trial_run_id": best["run_id"],
                                "final_100_run_id": best["run_id"]}
    return selection


def load_test_eval(run_id: str, test_evals_dir: str, split: str = "test") -> Optional[Dict[str, Any]]:
    path = Path(test_evals_dir) / f"{run_id}_{split}.json"
    return load_json(str(path)) if path.exists() else None


def mean_std(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Mean and sample standard deviation (ddof=1); empty/one value gives (None, None)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(statistics.mean(vals)), float(statistics.stdev(vals))


def round_or_blank(value: Optional[float], digits: int = 4) -> Any:
    return "" if value is None else round(float(value), digits)


def most_confused_pair(cm: List[List[int]]) -> Tuple[int, int, int]:
    """Off-diagonal cell with the largest count: (true class, predicted class, count)."""
    best = (-1, -1, -1)
    for t, row in enumerate(cm):
        for p, count in enumerate(row):
            if t != p and count > best[2]:
                best = (t, p, int(count))
    return best


def choose_best_nonpretrained(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Highest VAL macro-F1 among the four non-pretrained final models (Fig. 5 rule)."""
    candidates = [r for r in rows if r["Model_ID"] in NON_PRETRAINED]
    return max(candidates, key=lambda r: r["VAL_macro_F1"]) if candidates else None


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------

def table_1_3(selection: Dict[str, Any], runs_dir: str, test_evals_dir: str,
              require_test: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """One row per final 100%-label model. Returns rows and the raw records by model."""
    rows, records = [], {}
    for model, display, init in MODEL_ORDER:
        if model not in selection:
            print(f"warning: no selection entry for {model}; skipped in Table 1.3")
            continue
        run_id = selection[model].get("final_100_run_id") or selection[model]["chosen_trial_run_id"]
        rec = find_run(run_id, runs_dir)
        records[model] = rec
        m = rec["metrics"]
        test = load_test_eval(run_id, test_evals_dir)
        if test is None and require_test:
            raise FileNotFoundError(f"no TEST evaluation for {run_id} in {test_evals_dir}")
        rows.append({
            "Model_ID": model,
            "Model": display,
            "Encoder_init": init,
            "Labels": "100%",
            "Run_ID": run_id,
            "VAL_top1": round(float(m["val_top1_best"]), 4),
            "VAL_macro_F1": round(float(m["val_macro_f1_best"]), 4),
            "TEST_top1": round_or_blank(test["top1"] if test else None),
            "TEST_macro_F1": round_or_blank(test["macro_f1"] if test else None),
            "Params": int(m["num_params"]),
            "Train_time_s": round(float(rec["training_time_sec"]), 1),
            "Peak_GPU_MB": rec["peak_gpu_memory_mb"],
            "Inference_ms_per_image": round_or_blank(m.get("inference_ms_per_image"), 3),
            "Steps": m.get("steps_done"),
            "Early_stopped": bool(m.get("early_stopped")),
            "Val_loss": round_or_blank(m.get("val_loss_best"), 4),
            "Checkpoint_sha256": next((r["sha256"] for r in
                                       _read_registry() if r["run_id"] == run_id
                                       and r["checkpoint_filename"] == "model_best.pt"), ""),
        })
    return rows, records


def _read_registry(path: str = "results/checkpoints.csv") -> List[Dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_table(rows: List[Dict[str, Any]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def table_1_3_trials(runs_dir: str, selection: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every hyper-parameter trial at 100% labels, with the chosen one marked."""
    chosen_ids = {v.get("chosen_trial_run_id") for v in selection.values()}
    rows = []
    for model, display, _ in MODEL_ORDER:
        for path in sorted(Path(runs_dir).glob(f"clf_{model}_100_trial*.json")):
            rec = load_json(str(path))
            if rec.get("status") != "completed":
                continue
            m, c = rec["metrics"], rec["config"]
            rows.append({
                "Model_ID": model,
                "Model": display,
                "Run_ID": rec["run_id"],
                "Trial": int(rec["run_id"].rsplit("trial", 1)[-1]),
                "LR": c["lr"],
                "Weight_decay": c["weight_decay"],
                "Hidden_dim": c.get("hidden_dim", ""),
                "VAL_top1": round(float(m["val_top1_best"]), 4),
                "VAL_macro_F1": round(float(m["val_macro_f1_best"]), 4),
                "VAL_loss": round(float(m["val_loss_best"]), 4),
                "Steps": m.get("steps_done"),
                "Early_stopped": bool(m.get("early_stopped")),
                "Params": int(m["num_params"]),
                "Train_time_s": round(float(rec["training_time_sec"]), 1),
                "Peak_GPU_MB": rec["peak_gpu_memory_mb"],
                "Chosen": "yes" if rec["run_id"] in chosen_ids else "",
            })
    return rows


def table_1_4(selection: Dict[str, Any], runs_dir: str, test_evals_dir: str,
              require_test: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Label-efficiency rows: 100% value and 10% mean +/- std over the three seeds."""
    rows, raw = [], []
    for model in LABEL_EFFICIENCY_MODELS:
        if model not in selection:
            continue
        display = dict((m, d) for m, d, _ in MODEL_ORDER)[model]
        run_100 = selection[model].get("final_100_run_id") or selection[model]["chosen_trial_run_id"]
        rec100 = find_run(run_100, runs_dir)
        m100 = rec100["metrics"]
        t100 = load_test_eval(run_100, test_evals_dir)
        rows.append({
            "Model_ID": model, "Model": display, "Labels": "100%", "Seeds": 1,
            "VAL_top1_mean": round(float(m100["val_top1_best"]), 4), "VAL_top1_std": "",
            "VAL_macro_F1_mean": round(float(m100["val_macro_f1_best"]), 4), "VAL_macro_F1_std": "",
            "TEST_top1_mean": round_or_blank(t100["top1"] if t100 else None), "TEST_top1_std": "",
            "TEST_macro_F1_mean": round_or_blank(t100["macro_f1"] if t100 else None), "TEST_macro_F1_std": "",
            "Run_IDs": run_100,
        })

        records = []
        for path in sorted(Path(runs_dir).glob(f"clf_{model}_10_seed*.json")):
            rec = load_json(str(path))
            if rec.get("status") == "completed":
                records.append(rec)
        if not records:
            continue
        test_values = []
        for rec in records:
            test = load_test_eval(rec["run_id"], test_evals_dir)
            if test is None and require_test:
                raise FileNotFoundError(f"no TEST evaluation for {rec['run_id']}")
            test_values.append(test)
            raw.append({
                "Model_ID": model, "Model": display, "Seed": rec["config"]["seed"],
                "Run_ID": rec["run_id"],
                "VAL_top1": round(float(rec["metrics"]["val_top1_best"]), 4),
                "VAL_macro_F1": round(float(rec["metrics"]["val_macro_f1_best"]), 4),
                "TEST_top1": round_or_blank(test["top1"] if test else None),
                "TEST_macro_F1": round_or_blank(test["macro_f1"] if test else None),
            })
        v_top1 = [r["metrics"]["val_top1_best"] for r in records]
        v_f1 = [r["metrics"]["val_macro_f1_best"] for r in records]
        t_top1 = [t["top1"] for t in test_values if t]
        t_f1 = [t["macro_f1"] for t in test_values if t]
        v_top1_m, v_top1_s = mean_std(v_top1)
        v_f1_m, v_f1_s = mean_std(v_f1)
        t_top1_m, t_top1_s = mean_std(t_top1)
        t_f1_m, t_f1_s = mean_std(t_f1)
        rows.append({
            "Model_ID": model, "Model": display, "Labels": "10%", "Seeds": len(records),
            "VAL_top1_mean": round(v_top1_m, 4), "VAL_top1_std": round(v_top1_s, 4),
            "VAL_macro_F1_mean": round(v_f1_m, 4), "VAL_macro_F1_std": round(v_f1_s, 4),
            "TEST_top1_mean": round_or_blank(t_top1_m), "TEST_top1_std": round_or_blank(t_top1_s),
            "TEST_macro_F1_mean": round_or_blank(t_f1_m), "TEST_macro_F1_std": round_or_blank(t_f1_s),
            "Run_IDs": ";".join(r["run_id"] for r in records),
        })
    return rows, raw


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

def plot_confusion(cm: List[List[int]], names: List[str], title: str, path: str) -> Tuple[int, int, int]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm)
    t, p, count = most_confused_pair(cm)
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("predicted class"), ax.set_ylabel("true class")
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            value = int(cm_arr[i, j])
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7,
                        color="white" if value > cm_arr.max() * 0.55 else "black")
    if t >= 0:
        ax.add_patch(plt.Rectangle((p - 0.5, t - 0.5), 1, 1, fill=False, edgecolor="#C44E52", lw=2))
        ax.set_title(f"{title}\nmost confused: true {names[t]} -> predicted {names[p]} ({count} images)",
                     fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="images")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return t, p, count


def plot_training_curves(records: Dict[str, Dict[str, Any]], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for model, display, _ in MODEL_ORDER:
        rec = records.get(model)
        if not rec:
            continue
        h = rec["metrics"]["history"]
        steps = [e["step"] for e in h]
        axes[0].plot(steps, [e["val_macro_f1"] for e in h], label=display)
        axes[1].plot(steps, [e["val_top1"] for e in h], label=display)
    axes[0].set_ylabel("VAL macro-F1"), axes[0].set_xlabel("optimiser step")
    axes[1].set_ylabel("VAL top-1 accuracy"), axes[1].set_xlabel("optimiser step")
    axes[0].set_title("VAL macro-F1 during the 100% runs", fontsize=9)
    axes[1].set_title("VAL top-1 during the 100% runs", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make Tables 1.3/1.4 and Fig. 5.")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--selection", default="results/tables/classifier_final_selection.json")
    parser.add_argument("--test-evals-dir", default="results/test_evals")
    parser.add_argument("--tables-dir", default="results/tables")
    parser.add_argument("--figures-dir", default="results/figures")
    parser.add_argument("--require-test", action="store_true",
                        help="fail instead of leaving TEST columns blank")
    args = parser.parse_args()

    names = read_class_names()
    selection = load_selection(args.selection, args.runs_dir)

    rows13, records = table_1_3(selection, args.runs_dir, args.test_evals_dir, args.require_test)
    if not rows13:
        raise SystemExit("nothing to write: run the study and --phase final first")
    write_table(rows13, f"{args.tables_dir}/table_1_3_classifiers.csv")

    trials = table_1_3_trials(args.runs_dir, selection)
    if trials:
        write_table(trials, f"{args.tables_dir}/table_1_3_trials.csv")

    rows14, raw14 = table_1_4(selection, args.runs_dir, args.test_evals_dir, args.require_test)
    write_table(rows14, f"{args.tables_dir}/table_1_4_label_efficiency.csv")
    if raw14:
        write_table(raw14, f"{args.tables_dir}/table_1_4_label_efficiency_seeds.csv")

    best = choose_best_nonpretrained(rows13)
    fig5_meta: Dict[str, Any] = {"rule": "highest VAL macro-F1 among the four non-pretrained models"}
    if best:
        test = load_test_eval(best["Run_ID"], args.test_evals_dir)
        fig5_meta.update({"run_id": best["Run_ID"], "model": best["Model"],
                          "val_macro_f1": best["VAL_macro_F1"],
                          "test_macro_f1": best["TEST_macro_F1"]})
        if test:
            t, p, count = plot_confusion(test["confusion"], names,
                                         f"Fig. 5: TEST confusion matrix - {best['Model']} "
                                         f"(best non-pretrained by VAL macro-F1)",
                                         f"{args.figures_dir}/fig5_test_confusion.png")
            fig5_meta["most_confused_true"] = names[t]
            fig5_meta["most_confused_predicted"] = names[p]
            fig5_meta["most_confused_count"] = count
            print(f"Fig. 5: {best['Model']} ({best['Run_ID']}); most confused "
                  f"{names[t]} -> {names[p]} ({count})")
        else:
            print("warning: no TEST evaluation for the best model; Fig. 5 not drawn")
    plot_training_curves(records, f"{args.figures_dir}/fig5_classifier_training_curves.png")
    Path(args.tables_dir).mkdir(parents=True, exist_ok=True)
    Path(f"{args.tables_dir}/fig5_meta.json").write_text(json.dumps(fig5_meta, indent=2), encoding="utf-8")

    print(f"wrote Table 1.3 ({len(rows13)} rows), Table 1.3 trials ({len(trials)}), "
          f"Table 1.4 ({len(rows14)} rows) and Figs. 5 in {args.figures_dir}/")


if __name__ == "__main__":
    main()
