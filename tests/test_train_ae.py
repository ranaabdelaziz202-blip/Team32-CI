"""Smoke tests for src/training/train_ae.py on a tiny fake dataset (CPU, a few seconds)."""

import json

import numpy as np
import pytest
import torch

from src.training.train_ae import add_noise, train


@pytest.fixture
def fake_npz(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "fake.npz"
    np.savez(
        path,
        X_train=rng.integers(0, 256, (16, 64, 64, 3), dtype=np.uint8),
        y_train=np.arange(16) % 10,
        X_val=rng.integers(0, 256, (8, 64, 64, 3), dtype=np.uint8),
        y_val=np.arange(8) % 10,
        X_test=rng.integers(0, 256, (8, 64, 64, 3), dtype=np.uint8),
        y_test=np.arange(8) % 10,
    )
    return str(path)


def make_config(epochs, noise_std=0.0):
    return {"run_id": "smoke", "latent_dim": 16, "epochs": epochs, "batch_size": 8,
            "lr": 1e-3, "seed": 42, "noise_std": noise_std}


def test_noise_only_when_asked_and_stays_in_range():
    x = torch.rand(2, 3, 64, 64)
    assert torch.equal(add_noise(x, 0.0), x)
    noisy = add_noise(x, 0.1)
    assert not torch.equal(noisy, x)
    assert noisy.min() >= 0.0 and noisy.max() <= 1.0


def test_train_then_resume(fake_npz, tmp_path):
    ckpt_dir, runs_dir = tmp_path / "ckpt", tmp_path / "runs"

    # session 1: stop after 1 epoch (as if Colab disconnected)
    train(make_config(epochs=1), fake_npz, str(ckpt_dir), "tester", str(runs_dir), num_workers=0)
    assert (ckpt_dir / "smoke" / "last.pt").exists()

    # session 2: same run, budget 2 epochs -> must continue from epoch 1, not restart
    record = train(make_config(epochs=2), fake_npz, str(ckpt_dir), "tester", str(runs_dir), num_workers=0)
    saved = json.loads((runs_dir / "smoke.json").read_text())

    assert record["status"] == "completed"
    assert saved["sessions"] == 2
    assert [h["epoch"] for h in saved["metrics"]["history"]] == [1, 2]
    m = saved["metrics"]
    assert m["epochs_done"] == 2
    # the best epoch is the one with the lowest VAL error in the history
    assert m["val_recon_mse_best"] == min(h["val_mse"] for h in m["history"])
    assert m["best_epoch"] in (1, 2)
    assert m["val_recon_mse_best"] <= m["val_recon_mse_final"]
    assert (ckpt_dir / "smoke" / "model_best.pt").exists()
    assert (ckpt_dir / "smoke" / "model_final.pt").exists()


def test_denoising_run_works(fake_npz, tmp_path):
    record = train(make_config(epochs=1, noise_std=0.1), fake_npz,
                   str(tmp_path / "ckpt"), "tester", str(tmp_path / "runs"), num_workers=0)
    assert record["status"] == "completed"