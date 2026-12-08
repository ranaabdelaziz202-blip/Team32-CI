"""Run the Stage 4/5 classifier study: trials at 100% labels, then final runs.

Usage on Colab (from the repo root):

  # Stage 4, trials for the three AE-based classifiers
  python -m src.training.run_classifier_study --phase trials \
      --models linear_probe,mlp_probe,finetune \
      --npz /content/t32_imagenet64.npz \
      --features-dir /content/drive/MyDrive/CSE473_T32/features \
      --ckpt-dir /content/drive/MyDrive/CSE473_T32/checkpoints \
      --ae-ckpt /content/drive/MyDrive/CSE473_T32/checkpoints/ae_run3_latent256/model_best.pt \
      --member "Member 4"

  # After the trials: pick the best trial per model, keep it as the 100% model,
  # and repeat the chosen settings at 10% labels with three seeds
  python -m src.training.run_classifier_study --phase final --models linear_probe,finetune \
      ...same paths... --member "Member 4"

  # Stage 5: supervised baseline trials, then its 10% seeds, plus the ResNet reference
  python -m src.training.run_classifier_study --phase trials --models supervised,pretrained_resnet18 ...
  python -m src.training.run_classifier_study --phase final  --models supervised ...

The selection rule is pre-registered in configs/clf_shared.json: highest VAL
macro-F1 across the model's trials, ties broken by VAL top-1 then lower VAL loss.
The chosen settings are reused unchanged at 10% labels.

Every run is appended to results/runs/<run_id>.json; re-running the same command
resumes an interrupted run instead of starting it again.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.training.train_classifier import selection_key, train

CONFIG_DIR = Path("configs")


def load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def selected_models(all_specs: Dict[str, Any], text: Optional[str]) -> List[str]:
    if not text:
        return list(all_specs)
    names = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [n for n in names if n not in all_specs]
    if unknown:
        raise ValueError(f"unknown models {unknown}; choose from {list(all_specs)}")
    return names


def make_run_config(model: str, spec: Dict[str, Any], shared: Dict[str, Any],
                    overrides: Dict[str, Any], run_id: str, role: str,
                    label_fraction: int, seed: int, ae_ckpt: Optional[str],
                    ae_sha256: Optional[str]) -> Dict[str, Any]:
    """Assemble the complete, self-contained config written into the run record."""
    cfg = {
        "run_id": run_id,
        "model_kind": model,
        "study": spec["study"],
        "role": role,
        "input_kind": spec["input_kind"],
        "label_fraction": int(label_fraction),
        "seed": int(seed),
        "max_steps": shared["max_steps"],
        "batch_size": shared["batch_size"],
        "eval_every": shared["eval_every"],
        "patience_evals": shared["patience_evals"],
        "n_classes": shared["n_classes"],
        "feature_dim": shared["feature_dim"],
        "latent_dim": shared["latent_dim"],
        "hidden_dim": shared.get("hidden_dim", 256),
        "weight_decay": shared["weight_decay"],
        "eval_batch_size": shared["eval_batch_size"],
        "pretrained_input_size": shared["pretrained_input_size"],
        "augment": shared["augmentation"],
        "features_run_id": shared["features_run_id"],
        "subset_index": shared["subset_index"],
        "ae_checkpoint": ae_ckpt if model == "finetune" else None,
        "ae_sha256": ae_sha256 if model == "finetune" else None,
        "description": spec.get("description", ""),
    }
    cfg.update(overrides)
    return cfg


def find_trial_records(model: str, runs_dir: str) -> List[Dict[str, Any]]:
    """All completed 100%-label trial records of one model."""
    records = []
    for path in sorted(Path(runs_dir).glob(f"clf_{model}_100_trial*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("status") != "completed":
            continue
        if int(rec.get("config", {}).get("label_fraction", 0)) != 100:
            continue
        records.append(rec)
    return records


def choose_best_trial(records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The pre-registered selection rule applied to the trial run records."""
    if not records:
        return None
    def key(rec: Dict[str, Any]):
        m = rec["metrics"]
        return (m["val_macro_f1_best"], m["val_top1_best"], -m["val_loss_best"])
    return max(records, key=key)


def write_selection(selection: Dict[str, Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(selection, indent=2), encoding="utf-8")


def run_trials(models: List[str], specs: Dict[str, Any], shared: Dict[str, Any],
               args: argparse.Namespace) -> None:
    if args.dry_run:
        print("Dry run: the following trial configs would be trained")
    for model in models:
        spec = specs[model]
        trials = spec["trials"]
        if len(trials) > int(shared["max_trials_per_model"]):
            raise ValueError(f"{model} has {len(trials)} trials, more than the allowed "
                             f"{shared['max_trials_per_model']}")
        for i, overrides in enumerate(trials, 1):
            run_id = f"clf_{model}_100_trial{i}"
            cfg = make_run_config(model, spec, shared, overrides, run_id, "trial", 100,
                                  seed=42, ae_ckpt=args.ae_ckpt, ae_sha256=args.ae_sha256)
            if args.dry_run:
                print(f"  {run_id}: {json.dumps(overrides)}")
                continue
            print(f"\n=== {run_id} ({model}, 100% labels, trial {i}/{len(trials)}) ===")
            train(cfg, args.npz, args.features_dir, args.ckpt_dir, args.member, args.runs_dir)


def run_final(models: List[str], specs: Dict[str, Any], shared: Dict[str, Any],
              args: argparse.Namespace) -> None:
    # Stage 4 and Stage 5 may run in different Colab sessions; keep the entries
    # that a previous --phase final wrote for the other models.
    selection: Dict[str, Any] = {}
    if Path(args.selection_out).exists():
        selection = load_json(args.selection_out)
    for model in models:
        spec = specs[model]
        records = find_trial_records(model, args.runs_dir)
        best = choose_best_trial(records)
        if best is None:
            raise SystemExit(f"no completed trials for {model}; run --phase trials first")
        cfg_trial = dict(best["config"])
        selection[model] = {
            "chosen_trial_run_id": best["run_id"],
            "chosen_settings": {k: cfg_trial[k] for k in
                                ("lr", "weight_decay", "hidden_dim") if k in cfg_trial},
            "val_macro_f1": best["metrics"]["val_macro_f1_best"],
            "val_top1": best["metrics"]["val_top1_best"],
            "val_loss": best["metrics"]["val_loss_best"],
            "n_trials": len(records),
            "selection_rule": shared["selection_rule"],
            "final_100_run_id": best["run_id"],   # the chosen trial is reused as the 100% model
        }
        print(f"{model}: best trial {best['run_id']}  VAL macro-F1 "
              f"{best['metrics']['val_macro_f1_best']:.4f}  ({len(records)} trials)")

        if int(spec["label_fractions"][-1]) == 10:
            chosen = {k: cfg_trial[k] for k in cfg_trial
                      if k in ("lr", "weight_decay", "hidden_dim")}
            for seed in shared["seeds_10pct"]:
                run_id = f"clf_{model}_10_seed{seed}"
                cfg = make_run_config(model, spec, shared, chosen, run_id, "final", 10,
                                      seed=int(seed), ae_ckpt=args.ae_ckpt, ae_sha256=args.ae_sha256)
                if args.dry_run:
                    print(f"  would train {run_id} with {json.dumps(chosen)}")
                    continue
                print(f"\n=== {run_id} ({model}, 10% labels, seed {seed}) ===")
                train(cfg, args.npz, args.features_dir, args.ckpt_dir, args.member, args.runs_dir)
        elif args.dry_run:
            print(f"  {model} is a 100%-only model; no 10% runs")

    if not args.dry_run:
        path = args.selection_out
        write_selection(selection, path)
        print(f"\nwrote {path}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Stage 4/5 classifier study.")
    parser.add_argument("--phase", choices=("trials", "final"), required=True)
    parser.add_argument("--models", default=None, help="comma-separated model names (default: all)")
    parser.add_argument("--npz", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--ae-ckpt", default=None, help="chosen AE model_best.pt (finetune only)")
    parser.add_argument("--ae-sha256", default=None, help="expected SHA-256 of the AE checkpoint")
    parser.add_argument("--member", required=True)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--shared", default="configs/clf_shared.json")
    parser.add_argument("--trials", default="configs/clf_trials.json")
    parser.add_argument("--selection-out", default="results/tables/classifier_final_selection.json")
    parser.add_argument("--dry-run", action="store_true", help="print the configs, train nothing")
    args = parser.parse_args(argv)

    shared = load_json(args.shared)
    specs = load_json(args.trials)["models"]
    models = selected_models(specs, args.models)

    if args.phase == "trials":
        run_trials(models, specs, shared, args)
    else:
        run_final(models, specs, shared, args)


if __name__ == "__main__":
    main()
