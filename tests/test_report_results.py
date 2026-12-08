"""Tests for the generated Results section and the final TEST preflight."""

import csv
import json
import sys

import pytest

from src.analysis import report_results as rr
from src.evaluation import evaluate_final_models as efm


def write_run(path, run_id, model, f1, fraction=100, seed=42):
    rec = {"run_id": run_id, "status": "completed",
           "config": {"seed": seed, "label_fraction": fraction},
           "metrics": {"val_macro_f1_best": f1}}
    path.write_text(json.dumps(rec))


@pytest.fixture
def artifacts(tmp_path):
    tables = tmp_path / "tables"; tables.mkdir()
    runs = tmp_path / "runs"; runs.mkdir()
    models = [("linear_probe", "Linear probe (frozen AE)", "AE encoder, frozen"),
              ("mlp_probe", "MLP probe (frozen AE)", "AE encoder, frozen"),
              ("finetune", "Fine-tuned AE encoder", "AE encoder, fine-tuned"),
              ("supervised", "Supervised baseline", "random init"),
              ("pretrained_resnet18", "Pretrained reference", "ImageNet-1k ResNet-18")]
    f1s = {"linear_probe": 0.30, "mlp_probe": 0.34, "finetune": 0.50,
           "supervised": 0.60, "pretrained_resnet18": 0.80}
    with open(tables / "table_1_3_classifiers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model_ID", "Model", "Encoder_init", "Labels", "Run_ID", "VAL_top1",
                    "VAL_macro_F1", "TEST_top1", "TEST_macro_F1", "Params",
                    "Train_time_s", "Peak_GPU_MB", "Inference_ms_per_image", "Steps",
                    "Early_stopped", "Val_loss", "Checkpoint_sha256"])
        for model, display, init in models:
            w.writerow([model, display, init, "100%", f"clf_{model}_100_trial1",
                        0.5, f1s[model], 0.45, f1s[model] - 0.05, 1000, 10.0, 100.0,
                        0.5, 2000, "False", 1.2, ""])
    with open(tables / "table_1_4_label_efficiency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model_ID", "Model", "Labels", "Seeds", "VAL_top1_mean", "VAL_top1_std",
                    "VAL_macro_F1_mean", "VAL_macro_F1_std", "TEST_top1_mean",
                    "TEST_top1_std", "TEST_macro_F1_mean", "TEST_macro_F1_std", "Run_IDs"])
        for model, _, _ in models:
            w.writerow([model, "", "100%", 1, 0.5, "", f1s[model], "", 0.45, "",
                        f1s[model], "", ""])
        for model, mean, std in (("linear_probe", 0.20, 0.03),
                                 ("finetune", 0.40, 0.02),
                                 ("supervised", 0.30, 0.25)):
            w.writerow([model, "", "10%", 3, 0.3, std, mean, std, 0.28, std,
                        mean, std, ""])
            for seed, val in zip((42, 43, 44), (mean - 0.01, mean, mean + 0.01)):
                write_run(runs / f"clf_{model}_10_seed{seed}.json",
                          f"clf_{model}_10_seed{seed}", model, val, fraction=10, seed=seed)
    with open(tables / "table_1_3_trials.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model_ID", "Model", "Run_ID", "Trial", "LR", "Weight_decay",
                    "Hidden_dim", "VAL_top1", "VAL_macro_F1", "VAL_loss",
                    "Steps", "Early_stopped", "Params", "Train_time_s",
                    "Peak_GPU_MB", "Chosen"])
        w.writerow(["linear_probe", "Linear probe", "clf_linear_probe_100_trial1", 1,
                    0.01, 0.0001, "", 0.5, 0.30, 1.2, 2000, "False", 1000, 10.0,
                    100.0, "yes"])
    (tables / "fig5_meta.json").write_text(json.dumps(
        {"run_id": "clf_supervised_100_trial1", "model": "Supervised baseline"}))
    evals = tmp_path / "evals"; evals.mkdir()
    cm = [[50, 0] + [0] * 8 for _ in range(10)]
    evals.joinpath("clf_supervised_100_trial1_test.json").write_text(json.dumps(
        {"confusion": cm}))
    return tmp_path


def test_report_results_writes_real_numbers(artifacts):
    out = artifacts / "out.md"
    sys.argv = ["report_results", "--tables-dir", str(artifacts / "tables"),
                "--runs-dir", str(artifacts / "runs"), "--out", str(out)]
    rr.main()
    text = out.read_text()
    assert "Table 1.3" in text and "Table 1.4" in text
    assert "Supervised baseline" in text
    assert "| Supervised baseline |" in text
    assert "0.6000" in text  # the supervised VAL value from the fake Table 1.3, after formatting
    assert "seed" in text.lower()


def test_preflight_rejects_unregistered_checkpoint(tmp_path):
    runs = tmp_path / "runs"; runs.mkdir()
    (runs / "x.json").write_text(json.dumps({"run_id": "x", "status": "completed"}))
    ckpt = tmp_path / "ckpt"; (ckpt / "x").mkdir(parents=True)
    (ckpt / "x" / "model_best.pt").write_bytes(b"not a real checkpoint")
    with pytest.raises(SystemExit):
        efm.preflight(["x"], str(ckpt), str(runs), str(tmp_path / "registry.csv"))


def test_preflight_accepts_a_registered_file(tmp_path):
    from src.utils.checkpoint import register_checkpoint
    ckpt = tmp_path / "ckpt" / "x"; ckpt.mkdir(parents=True)
    (ckpt / "model_best.pt").write_bytes(b"weights")
    registry = tmp_path / "registry.csv"
    register_checkpoint("x", "M1", "1.3", "model", 42, "VAL",
                        str(ckpt / "model_best.pt"), "url", str(registry))
    efm.preflight(["x"], str(tmp_path / "ckpt"), str(tmp_path / "runs"), str(registry))
