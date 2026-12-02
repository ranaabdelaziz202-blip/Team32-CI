import csv
import time
from pathlib import Path
import torch
from src.utils.seed import set_seed
from src.utils.run_logger import RunLogger
from src.utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    compute_sha256,
    register_checkpoint,
)


def test_checkpoint_and_run_logger(tmp_path):
    set_seed(42)
    model = torch.nn.Linear(10, 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt_file = tmp_path / "test.pt"
    csv_file = tmp_path / "checkpoints.csv"

    save_checkpoint(str(ckpt_file), model, opt, None, epoch=3, step=150, best_val_metric=0.12)
    sha = register_checkpoint(
        run_id="unit_test_run",
        milestone="M1",
        table_ref="1.2",
        model_name="ConvAE",
        seed=42,
        split_evaluated="VAL",
        ckpt_path=str(ckpt_file),
        drive_url="https://drive.google.com/example",
        csv_path=str(csv_file),
    )
    assert len(sha) == 64
    assert sha == compute_sha256(str(ckpt_file))

    with open(csv_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["sha256"] == sha

    model_reloaded = torch.nn.Linear(10, 2)
    state = load_checkpoint(str(ckpt_file), model_reloaded)
    assert state["resumed"] is True
    assert state["epoch"] == 3
    assert state["step"] == 150

    logger1 = RunLogger("unit_test_run", "Rana Abdelaziz", {"lr": 1e-3}, seed=42, runs_dir=str(tmp_path))
    time.sleep(0.05)
    logger1.update({"val_loss": 0.25}, status="interrupted")

    logger2 = RunLogger("unit_test_run", "Rana Abdelaziz", {"lr": 1e-3}, seed=42, runs_dir=str(tmp_path))
    time.sleep(0.05)
    logger2.update({"val_loss": 0.12}, status="completed")

    assert logger2.record["sessions"] == 2
    assert logger2.record["training_time_sec"] >= 0.09
    assert logger2.record["metrics"]["val_loss"] == 0.12


def test_split_files_integrity():
    splits_dir = Path("results/splits")
    with open(splits_dir / "train_index.csv", "r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with open(splits_dir / "val_index.csv", "r", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    with open(splits_dir / "test_index.csv", "r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    with open(splits_dir / "train_10pct_index.csv", "r", encoding="utf-8") as f:
        sub_rows = list(csv.DictReader(f))

    train_files = {r["filename"] for r in train_rows}
    val_files = {r["filename"] for r in val_rows}
    sub_files = {r["filename"] for r in sub_rows}

    assert len(train_files & val_files) == 0, "Data leakage between TRAIN and VAL!"
    assert sub_files.issubset(train_files), "10% subset must be a strict subset of TRAIN!"
    assert len(test_rows) == 500, f"Expected 500 TEST images, got {len(test_rows)}"
    assert len({int(r["label"]) for r in train_rows}) == 10
    assert len({int(r["label"]) for r in sub_rows}) == 10
