"""Reviewer-requested control experiments for the DP-SGD decomposition study.

Two controls that the original study lacked:

1. **Matched-sampling unclipped baseline** (``poisson_unclipped``): identical to
   the non-private baseline except that it runs through Opacus's ``make_private``
   with ``noise_multiplier=0.0`` and a no-op clipping bound (C = 1e9). This
   matches Poisson sampling (DPDataLoader), the per-sample gradient path, the
   DPOptimizer gradient normalization (division by the constant
   ``expected_batch_size``), the SGD optimizer, steps per epoch, and the seeds of
   the DP runs, so the shuffled-minibatch vs Poisson-sampling confound in the
   original baseline-vs-DP contrast is isolated.

2. **Noise at relaxed clipping bounds** (``dp_nm_{sigma}_C_{C}``): full DP-SGD
   with sigma in {0.3, 1.1} at C in {5, 10, 50}. The original noise sweep only
   evaluated sigma at the tight bound C = 1.0.

Mechanics logged per run (Poisson sampling randomizes *batch size*, not the
number of steps per epoch — ``UniformWithReplacementSampler`` yields
``int(1/sample_rate)`` batches per epoch):

  * actual ``sample_rate`` and steps per epoch of the wrapped DPDataLoader
  * total optimizer steps and number of skipped (empty) batches
  * the accountant history (noise multiplier, sample rate, step count)
  * realized batch-size statistics (mean/std/min/max)
  * per-sample gradient-norm diagnostics and clipped fraction at epochs 1 and 50

The original 45 checkpoints are never modified; new checkpoints are written
alongside them with distinct names. Results manifest:
``experiments/cifar10/results/controls_sweep.json``.

Usage:
    python -m src.sweep_controls
    python -m src.sweep_controls --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from opacus import PrivacyEngine

import config
from src.data_split import get_data_loaders
from src.model import get_model
from src.evaluate import evaluate
from src.utils import set_seed, get_device

# ── Control configuration ────────────────────────────────────────────────────
SEEDS = [42, 43, 44]
LARGE_CLIP_NORMS = [5.0, 10.0, 50.0]
NOISE_MULTIPLIERS = [0.3, 1.1]
NOOP_CLIP_NORM = 1e9  # no-op clipping bound for the matched unclipped baseline

CHECKPOINT_DIR = getattr(config, "CHECKPOINT_DIR", "experiments/cifar10/checkpoints")
RESULTS_DIR = getattr(config, "RESULTS_DIR", "experiments/cifar10/results")
SPLITS_DIR = getattr(config, "SPLITS_DIR", "experiments/cifar10/splits")
MANIFEST_PATH = os.path.join(RESULTS_DIR, "controls_sweep.json")


def control_configs() -> list[dict]:
    """Canonical list of the 21 control configurations."""
    items = []
    for seed in SEEDS:
        items.append({
            "config_key": "poisson_unclipped",
            "config_label": "Poisson unclipped (no DP)",
            "noise_multiplier": 0.0,
            "clip_norm": None,
            "max_grad_norm": NOOP_CLIP_NORM,
            "unclipped": True,
            "seed": seed,
            "checkpoint_name": f"poisson_unclipped_seed{seed}.pt",
        })
    for clip_norm in LARGE_CLIP_NORMS:
        for noise_multiplier in NOISE_MULTIPLIERS:
            for seed in SEEDS:
                items.append({
                    "config_key": f"nm_{noise_multiplier:.2f}_C_{clip_norm:.2f}",
                    "config_label": f"nm={noise_multiplier:.2f}, C={clip_norm:.2f}",
                    "noise_multiplier": noise_multiplier,
                    "clip_norm": clip_norm,
                    "max_grad_norm": clip_norm,
                    "unclipped": False,
                    "seed": seed,
                    "checkpoint_name": (
                        f"dp_nm_{noise_multiplier:.2f}_C_{clip_norm:.2f}_seed{seed}.pt"
                    ),
                })
    return items


def save_checkpoint(model, metadata: dict, path: str):
    """Save unwrapped model weights plus experimental metadata."""
    if hasattr(model, "_module"):
        state_dict = model._module.state_dict()
    else:
        state_dict = model.state_dict()
    torch.save({"model_state_dict": state_dict, **metadata}, path)


def train_control_run(item: dict, device: torch.device) -> tuple[nn.Module, dict]:
    """Train one control run, mirroring src.sweep_epsilon.train_dp exactly."""
    seed = item["seed"]
    noise_multiplier = item["noise_multiplier"]
    max_grad_norm = item["max_grad_norm"]

    set_seed(seed)
    splits_dir = getattr(config, "SPLITS_DIR", SPLITS_DIR)
    n_train = getattr(config, "N_TRAIN", 5000)

    # 1. Same per-seed member split as the original sweeps (assert identity)
    train_loader, test_loader, member_indices = get_data_loaders(
        seed=seed, save_indices=True
    )
    seed_json = os.path.join(splits_dir, f"member_indices_n{n_train}_seed{seed}.json")
    seed_npy = os.path.join(splits_dir, f"member_indices_n{n_train}_seed{seed}.npy")
    if os.path.exists(seed_json):
        saved = np.array(json.loads(Path(seed_json).read_text()))
        assert np.array_equal(member_indices, saved), f"split mismatch for seed {seed}"
    elif os.path.exists(seed_npy):
        saved = np.load(seed_npy)
        assert np.array_equal(member_indices, saved), f"split mismatch for seed {seed}"

    # 2. Clean evaluation loader for exact train metrics
    train_eval_loader = DataLoader(
        train_loader.dataset,
        batch_size=getattr(config, "TEST_BATCH_SIZE", 1000),
        shuffle=False,
    )

    # 3. Model / optimizer / criterion — identical to the original sweeps
    model = get_model(config.DATASET).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=getattr(config, "MOMENTUM", 0.0),
    )
    criterion = nn.CrossEntropyLoss()

    # 4. Opacus make_private — default (PRV) accountant, exactly like the originals
    privacy_engine = PrivacyEngine()
    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )

    # 5. Log the actual sampling mechanics of the wrapped loader
    sample_rate = float(train_loader.sample_rate)
    steps_per_epoch = len(train_loader)
    expected_batch_size = getattr(optimizer, "expected_batch_size", None)

    diagnostics: dict = {}
    batch_sizes: list[int] = []
    total_steps = 0
    skipped_empty = 0
    start_time = time.time()

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        record_diag = (epoch == 1 or epoch == config.EPOCHS)
        epoch_norms = [] if record_diag else None

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            batch_sizes.append(int(data.size(0)))

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            if record_diag:
                # Per-sample gradient norms BEFORE clipping (same as sweep_clipping)
                bsz = data.size(0)
                if bsz > 0:
                    total_norm_sq = torch.zeros(bsz, device=device)
                    for p in model.parameters():
                        if p.requires_grad and hasattr(p, "grad_sample") and p.grad_sample is not None:
                            flat = p.grad_sample.view(bsz, -1)
                            total_norm_sq += (flat ** 2).sum(dim=-1)
                    norms = torch.sqrt(total_norm_sq).detach().cpu().numpy()
                    epoch_norms.extend(norms.tolist())

            if data.size(0) == 0:
                skipped_empty += 1  # DPOptimizer skips empty batches
            else:
                total_steps += 1
            optimizer.step()

        if record_diag and epoch_norms:
            arr = np.array(epoch_norms, dtype=np.float64)
            diagnostics[f"epoch_{epoch}"] = {
                "mean_norm": float(np.mean(arr)),
                "median_norm": float(np.median(arr)),
                "p95_norm": float(np.percentile(arr, 95)),
                "clipped_fraction": float(np.mean(arr > max_grad_norm)),
                "max_grad_norm": max_grad_norm,
                "total_samples": len(arr),
            }

    wall_clock = time.time() - start_time

    # 6. Privacy accounting (nm=0 has no finite epsilon)
    accountant_history = [
        [float(nm), float(sr), int(steps)]
        for (nm, sr, steps) in privacy_engine.accountant.history
    ]
    try:
        epsilon = privacy_engine.get_epsilon(delta=config.DELTA)
        epsilon_value = round(float(epsilon), 6)
        epsilon_note = None
    except Exception as exc:  # nm = 0 -> no finite epsilon
        epsilon_value = None
        epsilon_note = f"no finite epsilon (noise_multiplier=0): {type(exc).__name__}"

    # 7. Final evaluation
    test_loss, test_acc = evaluate(model, test_loader, device, criterion)
    train_loss, train_acc = evaluate(model, train_eval_loader, device, criterion)
    generalization_gap = round((train_acc - test_acc) / 100.0, 6)

    bs = np.array(batch_sizes, dtype=np.float64)
    meta = {
        "dataset": config.DATASET,
        "model_type": "poisson-baseline" if item["unclipped"] else "dp-sgd",
        "config_key": item["config_key"],
        "config_label": item["config_label"],
        "noise_multiplier": noise_multiplier,
        "max_grad_norm": max_grad_norm,
        "clip_norm": item["clip_norm"],
        "unclipped": item["unclipped"],
        "epsilon": epsilon_value,
        "epsilon_note": epsilon_note,
        "delta": config.DELTA if not item["unclipped"] else None,
        "epochs": config.EPOCHS,
        "batch_size": config.BATCH_SIZE,
        "learning_rate": config.LEARNING_RATE,
        "seed": seed,
        "test_accuracy": round(test_acc, 2),
        "test_loss": round(test_loss, 4),
        "train_accuracy": round(train_acc, 2),
        "train_loss": round(train_loss, 4),
        "generalization_gap": generalization_gap,
        "training_time_sec": round(wall_clock, 2),
        # ── Sampling / accounting mechanics (reviewer safeguard) ──
        "sample_rate": sample_rate,
        "steps_per_epoch": steps_per_epoch,
        "expected_batch_size": expected_batch_size,
        "total_optimizer_steps": total_steps,
        "skipped_empty_batches": skipped_empty,
        "accountant_history": accountant_history,
        "batch_size_stats": {
            "mean": float(bs.mean()),
            "std": float(bs.std()),
            "min": int(bs.min()),
            "max": int(bs.max()),
            "n_batches": int(bs.size),
        },
        "clipping_diagnostics": diagnostics,
        "accountant": "prv (Opacus PrivacyEngine default)",
    }
    return model, meta


def run_controls(seeds: list[int]) -> list[dict]:
    device = get_device()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    items = [it for it in control_configs() if it["seed"] in seeds]
    total = len(items)

    print("=" * 78)
    print(f"CONTROL EXPERIMENTS [{config.DATASET.upper()}] on {device}")
    print(f"  1. Matched Poisson-sampling unclipped baseline (C=1e9 no-op, nm=0): {len(seeds)} runs")
    print(f"  2. DP-SGD noise at relaxed clipping bounds: nm in {NOISE_MULTIPLIERS} x C in {LARGE_CLIP_NORMS} x seeds {seeds}")
    print(f"  Total runs: {total}   (original 45 checkpoints are never touched)")
    print("=" * 78)

    for idx, item in enumerate(items, 1):
        ckpt_path = os.path.join(CHECKPOINT_DIR, item["checkpoint_name"])
        if os.path.exists(ckpt_path):
            print(f"[{idx}/{total}] SKIP (exists): {item['checkpoint_name']}")
            continue

        print(
            f"[{idx}/{total}] Training {item['config_label']} | seed={item['seed']} ..."
        )
        t0 = time.time()
        model, meta = train_control_run(item, device)
        save_checkpoint(model, meta, ckpt_path)
        elapsed = time.time() - t0

        # Release GPU memory between runs: a long-lived process otherwise
        # accumulates CUDA cache/fragmentation on 4 GB GPUs, progressively
        # slowing later runs from ~2.4 min to ~18 min.
        del model
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        bs = meta["batch_size_stats"]
        print(
            f"  done in {elapsed:.0f}s | acc={meta['test_accuracy']:.2f}% | "
            f"gap={meta['generalization_gap']:+.4f} | eps={meta['epsilon']} | "
            f"q={meta['sample_rate']:.6f} | steps/epoch={meta['steps_per_epoch']} | "
            f"total_steps={meta['total_optimizer_steps']} | "
            f"batch mean/std={bs['mean']:.1f}/{bs['std']:.1f}"
        )

    # Write/refresh the manifest from all checkpoints on disk
    entries = []
    for item in control_configs():
        if item["seed"] not in seeds:
            continue
        ckpt_path = os.path.join(CHECKPOINT_DIR, item["checkpoint_name"])
        if os.path.exists(ckpt_path):
            data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            entry = {k: v for k, v in data.items() if k != "model_state_dict"}
            entry["checkpoint"] = ckpt_path
            entry["checkpoint_path"] = ckpt_path
            entries.append(entry)

    payload = {
        "config": {
            "dataset": config.DATASET,
            "seeds": seeds,
            "noise_multipliers": NOISE_MULTIPLIERS,
            "large_clip_norms": LARGE_CLIP_NORMS,
            "noop_clip_norm": NOOP_CLIP_NORM,
            "epochs": config.EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "delta": config.DELTA,
            "accountant": "prv (Opacus PrivacyEngine default)",
            "note": (
                "Matched-sampling unclipped baseline (Poisson sampling, no-op "
                "clipping at C=1e9, zero noise) and DP-SGD noise at relaxed "
                "clipping bounds. Original 45 checkpoints untouched."
            ),
        },
        "results": entries,
    }
    with open(MANIFEST_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nAll control runs complete. Manifest written to {MANIFEST_PATH}")
    return entries


def main():
    parser = argparse.ArgumentParser(description="Reviewer-requested control experiments")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run_controls(args.seeds)


if __name__ == "__main__":
    main()
