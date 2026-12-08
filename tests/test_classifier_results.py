"""Tests for Tables 1.3/1.4 and Fig. 5, on synthetic run records (no training)."""

import csv
import json

import pytest

from src.analysis import classifier_results as cr


MODELS = ["linear_probe", "mlp_probe", "finetune", "supervised", "pretrained_resnet18"]


def write_run(runs_dir, run_id, model, val_f1, top1=0.5, seed=42, fraction=100,
              lr=1e-3, wd=1e-4, hidden=256, n_params=1000):
    rec = {
        "run_id": run_id,
        "status": "completed",
        "training_time_sec": 12.5,
        "peak_gpu_memory_mb": 123.4,
        "config": {
            "model_kind": model, "label_fraction": fraction, "seed": seed,
            "lr": lr, "weight_decay": wd, "hidden_dim": hidden,
            "input_kind": "features" if "probe" in model else "images",
        },
        "metrics": {
            "val_macro_f1_best": val_f1,
            "val_top1_best": top1,
            "val_loss_best": 1.5,
            "num_params": n_params,
            "steps_done": 2000,
            "early_stopped": False,
            "inference_ms_per_image": 0.5,
            "history": [
                {"step": 100, "train_loss": 2.0, "val_loss": 2.0, "val_top1": top1 - 0.1,
                 "val_macro_f1": val_f1 - 0.1},
                {"step": 2000, "train_loss": 1.0, "val_loss": 1.5, "val_top1": top1,
                 "val_macro_f1": val_f1},
            ],
        },
    }
    (runs_dir / f"{run_id}.json").write_text(json.dumps(rec))
    return rec


def write_test_eval(evals_dir, run_id, top1, f1, cm=None):
    cm = cm or [[50, 0] + [0] * 8] * 10
    out = {"run_id": run_id, "top1": top1, "macro_f1": f1, "confusion": cm}
    (evals_dir / f"{run_id}_test.json").write_text(json.dumps(out))


@pytest.fixture
def project(tmp_path):
    runs, evals = tmp_path / "runs", tmp_path / "evals"
    runs.mkdir(); evals.mkdir()
    selection = {}
    f1s = {"linear_probe": 0.30, "mlp_probe": 0.34, "finetune": 0.50,
           "supervised": 0.58, "pretrained_resnet18": 0.80}
    for model in MODELS:
        run_id = f"clf_{model}_100_trial1"
        write_run(runs, run_id, model, f1s[model], top1=f1s[model] + 0.08)
        write_test_eval(evals, run_id, f1s[model] + 0.05, f1s[model])
        selection[model] = {"chosen_trial_run_id": run_id, "final_100_run_id": run_id}
    # a second (loser) trial for the linear probe, to check the trials table
    write_run(runs, "clf_linear_probe_100_trial2", "linear_probe", 0.22, lr=1e-2)
    selection["linear_probe"]["chosen_trial_run_id"] = "clf_linear_probe_100_trial1"
    # three 10% seeds for the three label-efficiency models
    for model in ("linear_probe", "finetune", "supervised"):
        for seed, f1 in zip((42, 43, 44), (0.20, 0.24, 0.22)):
            run_id = f"clf_{model}_10_seed{seed}"
            write_run(runs, run_id, model, f1, seed=seed, fraction=10)
            write_test_eval(evals, run_id, f1, f1)
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    table = tmp_path / "table_1_1.csv"
    with open(table, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Label", "Class"])
        for i in range(10):
            w.writerow([str(i), f"class{i}"])
    return tmp_path


def test_mean_std_and_confused_pair():
    assert cr.mean_std([]) == (None, None)
    assert cr.mean_std([5.0]) == (5.0, 0.0)
    mean, std = cr.mean_std([1.0, 2.0, 3.0])
    assert mean == 2.0 and abs(std - 1.0) < 1e-12
    cm = [[0] * 3 for _ in range(3)]
    cm[2][1] = 7
    cm[0][0] = 9
    assert cr.most_confused_pair(cm) == (2, 1, 7)


def test_end_to_end_tables_and_figure(project, monkeypatch):
    monkeypatch.setattr(cr, "read_class_names", lambda *a, **k: [f"class{i}" for i in range(10)])
    monkeypatch.setattr(cr, "_read_registry", lambda *a, **k: [])
    args = ["--runs-dir", str(project / "runs"),
            "--selection", str(project / "selection.json"),
            "--test-evals-dir", str(project / "evals"),
            "--tables-dir", str(project / "tables"),
            "--figures-dir", str(project / "figures"),
            "--require-test"]
    monkeypatch.setattr("sys.argv", ["classifier_results"] + args)
    cr.main()

    with open(project / "tables" / "table_1_3_classifiers.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["Model_ID"] for r in rows] == MODELS
    assert float(rows[3]["VAL_macro_F1"]) == 0.58
    assert all(float(r["TEST_top1"]) > 0 for r in rows)

    with open(project / "tables" / "table_1_4_label_efficiency.csv") as f:
        rows14 = list(csv.DictReader(f))
    ten = [r for r in rows14 if r["Labels"] == "10%"]
    assert {r["Model_ID"] for r in ten} == {"linear_probe", "finetune", "supervised"}
    linear10 = next(r for r in ten if r["Model_ID"] == "linear_probe")
    assert linear10["Seeds"] == "3"
    assert abs(float(linear10["VAL_macro_F1_mean"]) - 0.22) < 1e-9
    assert abs(float(linear10["VAL_macro_F1_std"]) - 0.02) < 1e-9

    meta = json.loads((project / "tables" / "fig5_meta.json").read_text())
    assert meta["model"] == "Supervised baseline"  # highest VAL among the non-pretrained
    assert (project / "figures" / "fig5_test_confusion.png").stat().st_size > 0
    assert (project / "figures" / "fig5_classifier_training_curves.png").stat().st_size > 0

    with open(project / "tables" / "table_1_3_trials.csv") as f:
        trials = list(csv.DictReader(f))
    assert len(trials) == len(MODELS) + 1  # five winners + one extra linear trial


def test_missing_selection_falls_back_to_all_trials(project):
    sel = cr.load_selection(str(project / "does_not_exist.json"), str(project / "runs"))
    assert set(sel) == set(MODELS)
    assert sel["linear_probe"]["chosen_trial_run_id"] == "clf_linear_probe_100_trial1"


def test_require_test_raises_when_missing(project, monkeypatch):
    monkeypatch.setattr(cr, "read_class_names", lambda *a, **k: [f"class{i}" for i in range(10)])
    (project / "evals" / "clf_finetune_100_trial1_test.json").unlink()
    monkeypatch.setattr("sys.argv", ["classifier_results",
                                     "--runs-dir", str(project / "runs"),
                                     "--selection", str(project / "selection.json"),
                                     "--test-evals-dir", str(project / "evals"),
                                     "--tables-dir", str(project / "tables2"),
                                     "--figures-dir", str(project / "figures2"),
                                     "--require-test"])
    with pytest.raises(FileNotFoundError):
        cr.main()
