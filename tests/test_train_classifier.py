"""Tests for the unified classifier trainer: metrics, subset handling and a CPU smoke run."""

import csv
import json

import numpy as np
import pytest
import torch

from src.training import train_classifier as tc


@pytest.fixture
def fake_npz(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "fake.npz"
    np.savez(
        path,
        X_train=rng.integers(0, 256, (24, 64, 64, 3), dtype=np.uint8),
        y_train=np.arange(24) % 10,
        X_val=rng.integers(0, 256, (10, 64, 64, 3), dtype=np.uint8),
        y_val=np.arange(10) % 10,
        X_test=rng.integers(0, 256, (4, 64, 64, 3), dtype=np.uint8),
        y_test=np.arange(4) % 10,
    )
    return str(path)


def supervised_config(run_id="smoke_supervised", max_steps=40):
    return {
        "run_id": run_id,
        "model_kind": "supervised",
        "label_fraction": 100,
        "input_kind": "images",
        "max_steps": max_steps,
        "batch_size": 8,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "seed": 42,
        "feature_dim": 16,
        "latent_dim": 16,
        "hidden_dim": 16,
        "n_classes": 10,
        "eval_every": 20,
        "patience_evals": 4,
        "eval_batch_size": 8,
        "pretrained_input_size": 224,
        "augment": {"pad": 2, "flip_p": 0.5},
        "features_run_id": "fake",
        "subset_index": "unused.csv",
        "role": "trial",
        "study": "test",
    }


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def test_confusion_matrix_direction():
    # true class 0 predicted as 0,0,1; true class 1 predicted as 1
    logits = torch.tensor([[2.0, 0.0], [1.0, 0.0], [0.0, 3.0], [0.0, 2.0]])
    labels = torch.tensor([0, 0, 0, 1])
    cm = tc.confusion_matrix(logits, labels, 2)
    assert cm.tolist() == [[2, 1], [0, 1]]  # rows = true, columns = predicted


def test_metrics_from_confusion_exact_values():
    cm = torch.tensor([[5, 1, 0], [0, 4, 0], [0, 0, 3]])
    m = tc.metrics_from_confusion(cm)
    assert abs(m["top1"] - 12 / 13) < 1e-9
    # class 0: precision 1.0, recall 5/6, F1 = 10/11;
    # class 1: precision 0.8, recall 1.0, F1 = 8/9; class 2: F1 = 1.0
    expected = (10 / 11 + 8 / 9 + 1.0) / 3
    assert abs(m["macro_f1"] - expected) < 1e-6
    assert m["per_class"]["0"]["support"] == 6
    assert m["confusion"] == cm.tolist()


def test_macro_f1_skips_absent_classes():
    cm = torch.tensor([[0, 0], [0, 0]])
    assert tc.macro_f1_from_confusion(cm) == 0.0


# --------------------------------------------------------------------------------------
# Data + smoke training
# --------------------------------------------------------------------------------------

def test_load_training_data_uses_fixed_10pct_index(fake_npz, tmp_path):
    index = tmp_path / "ten.csv"
    with open(index, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train_split_idx"])
        w.writerows([[1], [5], [9]])
    cfg = supervised_config()
    cfg.update({"label_fraction": 10, "subset_index": str(index)})
    x_train, y_train, x_val, y_val = tc.load_training_data(cfg, fake_npz, str(tmp_path))
    assert len(x_train) == 3 and len(x_val) == 10
    assert y_train.tolist() == [1, 5, 9]


def test_smoke_train_and_resume(fake_npz, tmp_path):
    ckpt_dir, runs_dir = tmp_path / "ckpt", tmp_path / "runs"
    cfg1 = supervised_config(max_steps=20)
    tc.train(cfg1, fake_npz, str(tmp_path), str(ckpt_dir), "tester", str(runs_dir))
    last = torch.load(ckpt_dir / cfg1["run_id"] / "last.pt", weights_only=False)
    assert last["step"] == 20
    assert "rng_state" in last["extra"]

    # Continue the same run to 40 steps: it must resume, not restart.
    rec = tc.train(supervised_config(max_steps=40), fake_npz, str(tmp_path),
                   str(ckpt_dir), "tester", str(runs_dir))
    saved = json.loads((runs_dir / f"{cfg1['run_id']}.json").read_text())
    assert rec["status"] == "completed"
    assert saved["sessions"] == 2
    assert [h["step"] for h in saved["metrics"]["history"]] == [20, 40]
    assert saved["metrics"]["steps_done"] == 40

    run_dir = ckpt_dir / cfg1["run_id"]
    assert (run_dir / "model_best.pt").exists()
    assert (run_dir / "model_final.pt").exists()


def test_best_history_entry_and_selection_key():
    history = [
        {"step": 10, "val_macro_f1": 0.20, "val_top1": 0.30, "val_loss": 2.0},
        {"step": 20, "val_macro_f1": 0.25, "val_top1": 0.31, "val_loss": 1.9},
        {"step": 30, "val_macro_f1": 0.25, "val_top1": 0.29, "val_loss": 1.8},
    ]
    assert tc.best_history_entry(history)["step"] == 20
    assert tc.evals_since_best(history) == 1
    assert tc.selection_key(history[1]) == (0.25, 0.31, -1.9)


def test_finetune_requires_registered_checkpoint_hash(fake_npz, tmp_path):
    cfg = supervised_config(run_id="bad_hash")
    cfg.update({"model_kind": "finetune", "ae_checkpoint": str(tmp_path / "missing.pt"),
                "ae_sha256": "0" * 64})
    with pytest.raises(FileNotFoundError):
        tc.train(cfg, fake_npz, str(tmp_path), str(tmp_path / "ckpt"), "tester")


def test_probe_trains_on_cached_features(tmp_path):
    z = np.random.default_rng(0).normal(size=(30, 8)).astype(np.float32)
    y = np.arange(30) % 10
    feats = tmp_path / "features"
    feats.mkdir()
    np.savez(feats / "val_latents_fake.npz", z=z[:10], y=y[:10], run_id="fake")
    np.savez(feats / "train_latents_fake.npz", z=z[10:], y=y[10:], run_id="fake")
    cfg = {
        "run_id": "smoke_probe", "model_kind": "linear_probe", "label_fraction": 100,
        "input_kind": "features", "max_steps": 20, "batch_size": 8, "lr": 1e-2,
        "weight_decay": 0.0, "seed": 42, "feature_dim": 8, "latent_dim": 8,
        "n_classes": 10, "eval_every": 10, "patience_evals": 2, "eval_batch_size": 8,
        "features_run_id": "fake", "hidden_dim": 16, "pretrained_input_size": 224,
        "augment": {"pad": 0, "flip_p": 0.0}, "role": "trial", "study": "test",
    }
    rec = tc.train(cfg, str(tmp_path / "unused.npz"), str(feats),
                   str(tmp_path / "ckpt"), "tester", str(tmp_path / "runs"))
    assert rec["status"] == "completed"
    assert rec["config"]["model_kind"] == "linear_probe"
    assert rec["metrics"]["num_params"] == 8 * 10 + 10
