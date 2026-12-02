import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional
import torch


def get_git_commit_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "uncommitted"


def get_gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


class RunLogger:
    def __init__(
        self,
        run_id: str,
        member: str,
        config: Dict[str, Any],
        seed: int,
        runs_dir: str = "results/runs",
    ) -> None:
        self.path = Path(runs_dir) / f"{run_id}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_start = time.time()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                self.record = json.load(f)
            self.prior_time_sec = float(self.record.get("training_time_sec", 0.0))
            self.record["sessions"] = int(self.record.get("sessions", 1)) + 1
            self.record["commit_hash"] = get_git_commit_hash()
            self.record["gpu"] = get_gpu_name()
            self.record["status"] = "running"
        else:
            self.prior_time_sec = 0.0
            self.record = {
                "run_id": run_id,
                "member": member,
                "commit_hash": get_git_commit_hash(),
                "config": config,
                "seed": seed,
                "gpu": get_gpu_name(),
                "sessions": 1,
                "training_time_sec": 0.0,
                "peak_gpu_memory_mb": 0.0,
                "status": "running",
                "metrics": {},
            }
        self._flush()

    def _current_peak_mem_mb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        session_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        return max(float(self.record.get("peak_gpu_memory_mb", 0.0)), round(session_peak, 2))

    def update(self, metrics: Optional[Dict[str, Any]] = None, status: str = "running") -> None:
        elapsed = time.time() - self.session_start
        self.record["training_time_sec"] = round(self.prior_time_sec + elapsed, 2)
        self.record["peak_gpu_memory_mb"] = self._current_peak_mem_mb()
        self.record["status"] = status
        if metrics:
            self.record["metrics"].update(metrics)
        self._flush()

    def _flush(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.record, f, indent=2)
