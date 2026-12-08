"""Register the Stage 4/5 final checkpoints in results/checkpoints.csv with SHA-256.

The brief requires every model reported in the tables to have its weights in cloud
storage and its SHA-256 in ``results/checkpoints.csv``.  This script does that for:

  * each final 100% model (the chosen trial), one row in Table 1.3;
  * each 10% seed run of the linear probe, fine-tuned encoder and supervised baseline,
    rows behind Table 1.4.

Usage (from the repo root on Colab, after the runs):
    python -m src.analysis.register_classifier_checkpoints \
        --ckpt-dir /content/drive/MyDrive/CSE473_T32/checkpoints \
        --drive-folder-url https://drive.google.com/drive/folders/16PRU35NKoRPvkSQbihJiMRFkzd2JjIZJ

The registry stores the Drive *folder* URL and the checkpoint filename, so every row
points at the same shared folder and names the exact file inside it.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from src.utils.checkpoint import register_checkpoint

MODEL_NAMES = {
    "linear_probe": "Linear probe on frozen AE encoder",
    "mlp_probe": "MLP probe on frozen AE encoder",
    "finetune": "Fine-tuned AE encoder + linear head",
    "supervised": "Supervised baseline: Encoder(256) from random init + linear head",
    "pretrained_resnet18": "ImageNet-1k ResNet-18 reference with 10-class head",
}
LABEL_EFFICIENCY_MODELS = ("linear_probe", "finetune", "supervised")


def load_json(path: str) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def register_file(run_id: str, table_ref: str, model_kind: str, seed: int,
                  ckpt_path: Path, drive_url: str, registry: str) -> str:
    return register_checkpoint(
        run_id=run_id,
        milestone="M1",
        table_ref=table_ref,
        model_name=MODEL_NAMES.get(model_kind, model_kind),
        seed=seed,
        split_evaluated="VAL",
        ckpt_path=str(ckpt_path),
        drive_url=drive_url,
        csv_path=registry,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Register final classifier checkpoints with SHA-256.")
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--drive-folder-url", required=True)
    parser.add_argument("--selection", default="results/tables/classifier_final_selection.json")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--registry", default="results/checkpoints.csv")
    args = parser.parse_args()

    selection = load_json(args.selection)
    ckpt_root = Path(args.ckpt_dir)
    rows: List[str] = []

    for model, sel in selection.items():
        run_id = sel.get("final_100_run_id") or sel["chosen_trial_run_id"]
        rec = load_json(str(Path(args.runs_dir) / f"{run_id}.json"))
        path = ckpt_root / run_id / "model_best.pt"
        if not path.exists():
            print(f"skip {run_id}: {path} not found")
            continue
        sha = register_file(run_id, "1.3", model, int(rec["config"]["seed"]), path,
                            args.drive_folder_url, args.registry)
        rows.append(f"1.3  {run_id:<40} {sha[:12]}")
        print(f"registered 1.3 {run_id}  sha256 {sha}")

    for model in LABEL_EFFICIENCY_MODELS:
        for path in sorted(Path(args.runs_dir).glob(f"clf_{model}_10_seed*.json")):
            rec = load_json(str(path))
            run_id = rec["run_id"]
            ckpt = ckpt_root / run_id / "model_best.pt"
            if not ckpt.exists():
                print(f"skip {run_id}: {ckpt} not found")
                continue
            sha = register_file(run_id, "1.4", model, int(rec["config"]["seed"]), ckpt,
                                args.drive_folder_url, args.registry)
            rows.append(f"1.4  {run_id:<40} {sha[:12]}")
            print(f"registered 1.4 {run_id}  sha256 {sha}")

    print(f"\n{len(rows)} checkpoints registered in {args.registry}")


if __name__ == "__main__":
    main()
