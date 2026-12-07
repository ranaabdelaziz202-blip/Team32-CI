"""Checks that the four autoencoder configs follow the 'one change at a time' rule."""

import json
from pathlib import Path

RUN1 = "ae_run1_default"
OTHERS = {
    "ae_run2_latent32": "latent_dim",
    "ae_run3_latent256": "latent_dim",
    "ae_run4_denoising": "noise_std",
}
IGNORED = {"run_id", "description"}  # labels, not settings


def load(run_id):
    return json.loads(Path(f"configs/{run_id}.json").read_text(encoding="utf-8"))


def test_each_run_changes_exactly_one_setting():
    base = load(RUN1)
    for run_id, allowed_change in OTHERS.items():
        cfg = load(run_id)
        assert cfg["run_id"] == run_id
        changed = {k for k in base if k not in IGNORED and cfg[k] != base[k]}
        assert changed == {allowed_change}, f"{run_id} changes {changed}"


def test_same_epoch_budget_everywhere():
    epochs = {load(r)["epochs"] for r in [RUN1, *OTHERS]}
    assert len(epochs) == 1