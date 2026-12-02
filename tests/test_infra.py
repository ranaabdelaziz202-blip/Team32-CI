import time
import torch
from src.utils.seed import set_seed
from src.utils.run_logger import RunLogger
from src.utils.checkpoint import save_checkpoint, load_checkpoint, compute_sha256


def test_checkpoint_and_run_logger(tmp_path):
    set_seed(42)
    model = torch.nn.Linear(10, 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt_file = tmp_path / "test.pt"

    save_checkpoint(str(ckpt_file), model, opt, None, epoch=3, step=150, best_val_metric=0.12)
    assert len(compute_sha256(str(ckpt_file))) == 64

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
