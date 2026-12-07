"""End-to-end check of Table 1.2 / Fig. 2 / Fig. 3 on a tiny fake dataset (CPU, a few seconds)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.analysis.ae_results import RUNS, choose_run, first_val_index_per_class, load_runs, main
from src.training.train_ae import train


@pytest.fixture
def fake_project(tmp_path):
    rng = np.random.default_rng(0)
    npz = tmp_path / "fake.npz"
    np.savez(
        npz,
        X_train=rng.integers(0, 256, (20, 64, 64, 3), dtype=np.uint8), y_train=np.arange(20) % 10,
        X_val=rng.integers(0, 256, (20, 64, 64, 3), dtype=np.uint8), y_val=np.arange(20) % 10,
        X_test=rng.integers(0, 256, (10, 64, 64, 3), dtype=np.uint8), y_test=np.arange(10) % 10,
    )
    ckpt, runs = tmp_path / "ckpt", tmp_path / "runs"
    for run_id, _ in RUNS:
        cfg = json.loads(Path(f"configs/{run_id}.json").read_text())
        cfg.update({"epochs": 2, "batch_size": 10})
        train(cfg, str(npz), str(ckpt), "tester", str(runs), num_workers=0)
    return npz, ckpt, runs, tmp_path / "out"


def test_table_and_figures(fake_project):
    npz, ckpt, runs, out = fake_project
    main(["--npz", str(npz), "--ckpt-dir", str(ckpt), "--runs-dir", str(runs), "--out-dir", str(out)])

    with open(out / "tables" / "table_1_2_ae_runs.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["Run_ID"] for r in rows] == [r for r, _ in RUNS]
    assert sum(r["Chosen"] == "yes" for r in rows) == 1
    chosen = next(r for r in rows if r["Chosen"] == "yes")
    assert float(chosen["VAL_recon_MSE_best"]) == min(float(r["VAL_recon_MSE_best"]) for r in rows)

    assert (out / "figures" / "fig2_ae_training_curves.png").stat().st_size > 0
    assert (out / "figures" / "fig3_ae_reconstructions.png").stat().st_size > 0


def test_choose_run_picks_lowest_best_val(fake_project):
    _, _, runs, _ = fake_project
    records = load_runs(str(runs), [r for r, _ in RUNS])
    chosen = choose_run(records)
    best = {r: rec["metrics"]["val_recon_mse_best"] for r, rec in records.items()}
    assert best[chosen] == min(best.values())


def test_first_val_index_per_class():
    import torch
    labels = torch.tensor([3, 0, 1, 0, 2, 1, 3, 2])
    assert first_val_index_per_class(labels, 4) == [1, 2, 4, 0]


def test_unfinished_run_is_rejected(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"status": "interrupted"}))
    with pytest.raises(ValueError):
        load_runs(str(tmp_path), ["x"])