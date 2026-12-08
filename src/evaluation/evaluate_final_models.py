"""The single end-of-milestone TEST pass over every final model (Milestone 1, Stage 5).

This is the only script that reads TEST.  It evaluates:

  * the five final 100%-label models from
    ``results/tables/classifier_final_selection.json`` (Table 1.3);
  * the three 10%-label models x three seeds (Table 1.4), which also need TEST
    numbers for their mean and standard deviation.

Each checkpoint is evaluated exactly once.  An existing
``results/test_evals/<run_id>_test.json`` is never overwritten unless ``--force`` is
given, so running the cell twice by accident does not turn TEST into a tuning set.

Before anything is evaluated, all checkpoint hashes are checked against
``results/checkpoints.csv``; if one row is missing the script stops.

Usage (from the repo root on Colab, after every model is registered):
    python -m src.evaluation.evaluate_final_models \
        --npz /content/t32_imagenet64.npz \
        --features-dir /content/drive/MyDrive/CSE473_T32/features \
        --ckpt-dir /content/drive/MyDrive/CSE473_T32/checkpoints \
        --allow-test
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from src.analysis.classifier_results import MODEL_ORDER
from src.evaluation.evaluate_checkpoint import evaluate_one, registered_hash

LABEL_EFFICIENCY_MODELS = ("linear_probe", "finetune", "supervised")


def final_runs(selection: Dict[str, Dict]) -> List[str]:
    """Run ids for the five final 100% models, in Table 1.3 order."""
    run_ids = []
    for model, _, _ in MODEL_ORDER:
        if model not in selection:
            continue
        run_ids.append(selection[model].get("final_100_run_id")
                       or selection[model]["chosen_trial_run_id"])
    return run_ids


def seed_runs(runs_dir: str) -> List[str]:
    """Run ids of the three-seed 10% repeats, in label-efficiency order."""
    run_ids = []
    for model in LABEL_EFFICIENCY_MODELS:
        for path in sorted(Path(runs_dir).glob(f"clf_{model}_10_seed*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec.get("status") == "completed":
                run_ids.append(rec["run_id"])
    return run_ids


def preflight(run_ids: List[str], ckpt_dir: str, runs_dir: str, registry: str) -> None:
    """Stop before touching TEST if any checkpoint or registry row is missing."""
    problems = []
    for run_id in run_ids:
        ckpt = Path(ckpt_dir) / run_id / "model_best.pt"
        if not ckpt.exists():
            problems.append(f"missing checkpoint {ckpt}")
        elif registered_hash(run_id, "model_best.pt", registry) is None:
            problems.append(f"{run_id} is not registered in {registry}")
    if problems:
        raise SystemExit("refusing to evaluate TEST:\n  " + "\n  ".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description="Single final TEST evaluation for every T32 model.")
    parser.add_argument("--npz", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--selection", default="results/tables/classifier_final_selection.json")
    parser.add_argument("--registry", default="results/checkpoints.csv")
    parser.add_argument("--out-dir", default="results/test_evals")
    parser.add_argument("--allow-test", action="store_true", required=True,
                        help="the single final TEST pass")
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing TEST results (should stay unused)")
    parser.add_argument("--skip-sha-check", action="store_true", help="only for debugging")
    args = parser.parse_args()

    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    run_ids = final_runs(selection) + seed_runs(args.runs_dir)
    if len(run_ids) != len(set(run_ids)):
        raise SystemExit("duplicate run ids in the final TEST list; check the selection file")

    print(f"{len(run_ids)} final checkpoints will be evaluated on TEST exactly once.")
    if not args.skip_sha_check:
        preflight(run_ids, args.ckpt_dir, args.runs_dir, args.registry)

    done, skipped = 0, 0
    for run_id in run_ids:
        out_path = Path(args.out_dir) / f"{run_id}_test.json"
        if out_path.exists() and not args.force:
            print(f"skip {run_id}: {out_path} already exists")
            skipped += 1
            continue
        ckpt = str(Path(args.ckpt_dir) / run_id / "model_best.pt")
        out = evaluate_one(run_id, ckpt, "test", args.npz, args.features_dir,
                           args.runs_dir, args.registry, allow_test=True,
                           skip_sha_check=args.skip_sha_check)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"TEST {run_id}: top-1 {out['top1']:.4f}  macro-F1 {out['macro_f1']:.4f}")
        done += 1

    print(f"\n{done} checkpoints evaluated, {skipped} skipped (already present).")
    print("Regenerate the tables and Fig. 5 with:")
    print("  python -m src.analysis.classifier_results --require-test")


if __name__ == "__main__":
    main()
