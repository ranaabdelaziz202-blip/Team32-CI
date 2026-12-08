import csv
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch


CHECKPOINT_FIELDS = [
    "run_id",
    "milestone",
    "table_ref",
    "model_name",
    "seed",
    "split_evaluated",
    "checkpoint_filename",
    "drive_url",
    "sha256",
]


def save_checkpoint(
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    step: int,
    best_val_metric: float,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(ckpt_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    payload = {
        "epoch": epoch,
        "step": step,
        "best_val_metric": best_val_metric,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        # Stage 4 uses this for the random-number-generator states, so a resumed
        # step-based run continues with exactly the same batch/augmentation stream.
        "extra": extra or {},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    path = Path(ckpt_path)
    if not path.exists():
        return {"epoch": 0, "step": 0, "best_val_metric": None, "resumed": False}

    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    return {
        "epoch": int(ckpt["epoch"]),
        "step": int(ckpt["step"]),
        "best_val_metric": ckpt.get("best_val_metric"),
        "extra": ckpt.get("extra", {}),
        "resumed": True,
    }


def compute_sha256(file_path: str) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def register_checkpoint(
    run_id: str,
    milestone: str,
    table_ref: str,
    model_name: str,
    seed: int,
    split_evaluated: str,
    ckpt_path: str,
    drive_url: str,
    csv_path: str = "results/checkpoints.csv",
) -> str:
    """Compute SHA-256 for ckpt_path and upsert its row in results/checkpoints.csv."""
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    sha256 = compute_sha256(str(ckpt_file))
    registry = Path(csv_path)
    registry.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    if registry.exists():
        with open(registry, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    new_row = {
        "run_id": str(run_id),
        "milestone": str(milestone),
        "table_ref": str(table_ref),
        "model_name": str(model_name),
        "seed": str(seed),
        "split_evaluated": str(split_evaluated),
        "checkpoint_filename": ckpt_file.name,
        "drive_url": str(drive_url),
        "sha256": sha256,
    }

    updated = False
    for idx, row in enumerate(rows):
        if row["run_id"] == new_row["run_id"] and row["checkpoint_filename"] == new_row["checkpoint_filename"]:
            rows[idx] = new_row
            updated = True
            break
    if not updated:
        rows.append(new_row)

    with open(registry, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return sha256
