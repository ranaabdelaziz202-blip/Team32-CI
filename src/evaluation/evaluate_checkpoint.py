"""Evaluate one registered checkpoint on VAL or TEST (Milestone 1 final deliverable).

The brief asks for one script that evaluates a listed checkpoint on VAL or TEST.
This is it.  It rebuilds the exact model from the run record, verifies the
checkpoint's SHA-256 against ``results/checkpoints.csv``, evaluates once, and writes
a JSON with top-1, macro-F1, per-class precision/recall/F1, the confusion matrix and
inference time per image.

Usage:
    # VAL (safe, used for checking a checkpoint)
    python -m src.evaluation.evaluate_checkpoint --run-id clf_linear_probe_100_trial2 \
        --ckpt /content/drive/.../clf_linear_probe_100_trial2/model_best.pt \
        --split val --npz /content/t32_imagenet64.npz \
        --features-dir /content/drive/.../features

    # TEST (the single final evaluation; explicit --allow-test is required)
    python -m src.evaluation.evaluate_checkpoint --run-id clf_linear_probe_100_trial2 \
        --ckpt .../model_best.pt --split test --npz /content/t32_imagenet64.npz \
        --features-dir .../features --allow-test

For the end-of-milestone pass over all five final models (and the 10% seeds) use
``python -m src.evaluation.evaluate_final_models --allow-test`` instead; it refuses
to overwrite an existing TEST result unless ``--force`` is given.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.data.classifier_data import load_features, load_images
from src.training.train_classifier import (
    build_model_from_config,
    evaluate,
    inference_ms_per_image,
)
from src.utils.checkpoint import compute_sha256
from src.utils.run_logger import get_git_commit_hash, get_gpu_name


def registered_hash(run_id: str, filename: str, registry: str = "results/checkpoints.csv") -> Optional[str]:
    """SHA-256 that the registry lists for this run_id + checkpoint filename."""
    path = Path(registry)
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id and row["checkpoint_filename"] == filename:
                return row["sha256"]
    return None


def load_run_record(run_id: str, runs_dir: str = "results/runs") -> Dict[str, Any]:
    path = Path(runs_dir) / f"{run_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"run record not found: {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("status") != "completed":
        raise ValueError(f"{run_id} is not completed (status {rec.get('status')!r})")
    return rec


def load_state_dict(path: str, device: torch.device) -> Dict[str, Any]:
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    return state


def load_eval_data(config: Dict[str, Any], split: str, npz_path: str, features_dir: str,
                   allow_test: bool):
    if config["input_kind"] == "features":
        rid = config["features_run_id"]
        path = Path(features_dir) / f"{split}_latents_{rid}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. For TEST, generate it with "
                f"`python -m src.analysis.encode_features --splits test --allow-test ...`."
            )
        return load_features(str(path), None, rid)
    if config["input_kind"] == "images":
        return load_images(npz_path, split, allow_test=(split == "test" and allow_test))
    raise ValueError(f"unknown input_kind {config['input_kind']!r}")


def evaluate_one(run_id: str, ckpt: str, split: str, npz_path: str, features_dir: str,
                 runs_dir: str = "results/runs", registry: str = "results/checkpoints.csv",
                 allow_test: bool = False, skip_sha_check: bool = False) -> Dict[str, Any]:
    """Evaluate one checkpoint once and return the result dict (nothing written)."""
    if split == "test" and not allow_test:
        raise SystemExit("TEST is evaluated once, at the end. Re-run with --allow-test to confirm.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    record = load_run_record(run_id, runs_dir)
    config = record["config"]

    sha = compute_sha256(ckpt)
    expected = registered_hash(run_id, Path(ckpt).name, registry)
    if not skip_sha_check:
        if expected is None:
            raise SystemExit(f"{run_id}/{Path(ckpt).name} is not in {registry}")
        if sha != expected:
            raise SystemExit(f"SHA-256 mismatch: registry lists {expected}, file is {sha}")
        print(f"SHA-256 matches the registry: {sha}")

    model = build_model_from_config(config, device, pretrained=False)
    model.load_state_dict(load_state_dict(ckpt, device))
    model.eval()

    x, y = load_eval_data(config, split, npz_path, features_dir, allow_test)
    metrics = evaluate(model, x, y, config, device)
    inference_ms = inference_ms_per_image(model, x, config, device)

    return {
        "run_id": run_id,
        "model_kind": config["model_kind"],
        "label_fraction": config["label_fraction"],
        "split": split,
        "n": int(len(y)),
        "checkpoint": str(ckpt),
        "sha256": sha,
        "git_commit": get_git_commit_hash(),
        "hardware": get_gpu_name(),
        "top1": round(metrics["top1"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "loss": round(metrics["loss"], 6),
        "inference_ms_per_image": round(inference_ms, 3),
        "per_class": metrics["per_class"],
        "confusion": metrics["confusion"],
    }


def write_confusion_csv(cm: list, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + [str(i) for i in range(len(cm))])
        for i, row in enumerate(cm):
            w.writerow([i] + row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one registered T32 checkpoint on VAL or TEST.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--features-dir", default="features")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--registry", default="results/checkpoints.csv")
    parser.add_argument("--out", default=None, help="default results/test_evals/<run_id>_<split>.json")
    parser.add_argument("--confusion-csv", default=None)
    parser.add_argument("--allow-test", action="store_true",
                        help="required for --split test: this is the single final evaluation")
    parser.add_argument("--skip-sha-check", action="store_true", help="only for debugging")
    args = parser.parse_args()

    out = evaluate_one(args.run_id, args.ckpt, args.split, args.npz, args.features_dir,
                       args.runs_dir, args.registry, args.allow_test, args.skip_sha_check)
    out_path = Path(args.out or f"results/test_evals/{args.run_id}_{args.split}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.confusion_csv:
        write_confusion_csv(out["confusion"], args.confusion_csv)

    print(f"{args.run_id} on {args.split.upper()}: top-1 {out['top1']:.4f}  macro-F1 {out['macro_f1']:.4f}  "
          f"loss {out['loss']:.4f}  {out['inference_ms_per_image']:.2f} ms/image")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
