"""MIA evaluation for the reviewer-requested control experiments.

Evaluates the 21 control checkpoints produced by ``src/sweep_controls.py``
(matched Poisson-sampling unclipped baseline, and DP-SGD noise at relaxed
clipping bounds) using the same three-signal threshold-attack methodology as
``src/evaluate_multisignal.py``.

Statistical protocol:
  * 1,000-resample bootstrap 95% CIs per configuration and signal
    (identical procedure and RNG seeding as the original analysis).
  * Benjamini-Hochberg FDR at q = 0.05 over non-duplicate tests
    (loss + mentr; confidence is a rank-equivalent duplicate of loss and
    inherits the loss verdict):
      - ``fdr_families.controls_42``   : the 42 new non-duplicate tests
      - ``fdr_families.expanded_132``  : original 90 + new 42 non-duplicate tests
      - ``fdr_families.original_90``   : the original family, retained verbatim
        from multisignal_attack.json (that file is never modified).
  * Paired per-seed comparisons (overlapping CIs alone do not establish
    equivalence, so paired differences are reported explicitly):
      - matched Poisson baseline vs the original shuffled-minibatch baseline
      - DP-SGD (sigma in {0.3, 1.1}) vs pure clipping at the same C, for
        C in {1.0, 5.0, 10.0, 50.0}

Outputs:
  experiments/cifar10/results/mia_scores/<stem>.npz       (per-sample scores)
  experiments/cifar10/results/controls_attack.json

Usage:
    python -m src.evaluate_controls
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from src.utils import get_device
from src.sweep_controls import control_configs, CHECKPOINT_DIR, RESULTS_DIR, SPLITS_DIR
from src.sweep_clipping import compute_bootstrap_auc_ci
from src.evaluate_multisignal import benjamini_hochberg, derive_auc_pvalue
from src.threshold_attack import (
    load_model,
    build_loaders,
    score_dataset,
    attack_metrics,
    _load_config,
)

SEEDS = [42, 43, 44]
SIGNALS = ["loss", "confidence", "mentr"]
FAMILY_SIGNALS = ("loss", "mentr")
SCORES_DIR = Path(RESULTS_DIR) / "mia_scores"
OUT_JSON = Path(RESULTS_DIR) / "controls_attack.json"
ORIG_JSON = Path(RESULTS_DIR) / "multisignal_attack.json"


# ── Original-analysis accessors (read-only) ──────────────────────────────────

def load_original() -> dict:
    data = json.loads(ORIG_JSON.read_text(encoding="utf-8"))
    by_key = {}
    for row in data["checkpoints"]:
        by_key[(row["config_key"], int(row["seed"]))] = row
    return data, by_key


# ── Control evaluation ───────────────────────────────────────────────────────

def evaluate_controls(device: torch.device | None = None, n_bootstraps: int = 1000) -> dict:
    if device is None:
        device = get_device()

    cfg = _load_config()
    dataset = cfg.get("DATASET", "cifar10")
    checkpoints_dir = Path(CHECKPOINT_DIR)
    splits_dir = Path(SPLITS_DIR)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    n_train = getattr(config, "N_TRAIN", 5000)
    batch_size = getattr(config, "TEST_BATCH_SIZE", 1000)

    original, orig_by_key = load_original()

    # 1. Loaders per seed with strict split assertions (as in evaluate_multisignal)
    loaders_by_seed = {}
    for seed in SEEDS:
        seed_npy = splits_dir / f"member_indices_n{n_train}_seed{seed}.npy"
        seed_json = splits_dir / f"member_indices_n{n_train}_seed{seed}.json"
        if seed_npy.exists():
            member_file = str(seed_npy)
        elif seed_json.exists():
            member_file = str(seed_json)
        else:
            raise FileNotFoundError(f"Missing member index file for seed {seed}")
        assert f"seed{seed}" in Path(member_file).name

        args_seed = SimpleNamespace(
            data_root=cfg["DATA_ROOT"],
            member_index_file=member_file,
            n_samples=n_train,
            batch_size=batch_size,
            num_workers=0,
            seed=seed,
        )
        mem_ldr, non_ldr, n_actual = build_loaders(args_seed, cfg)
        loaders_by_seed[seed] = (mem_ldr, non_ldr, n_actual, member_file)

    items = control_configs()
    assert len(items) == 21, f"expected 21 control runs, found {len(items)}"

    print("=" * 78)
    print(f"EVALUATING CONTROL EXPERIMENTS [{dataset.upper()}] on {device}")
    print(f"Signals: {SIGNALS} | Bootstrap resamples: {n_bootstraps}")
    print("=" * 78)

    runs = []              # per (checkpoint, signal) test records
    checkpoints = []       # per-checkpoint records
    scores_cache = {}

    t0 = time.time()
    for idx, item in enumerate(items, 1):
        ckpt_path = checkpoints_dir / item["checkpoint_name"]
        assert ckpt_path.exists(), f"missing control checkpoint: {ckpt_path}"
        seed = item["seed"]
        stem = ckpt_path.stem

        mem_ldr, non_ldr, _, split_file = loaders_by_seed[seed]
        assert f"seed{seed}" in Path(split_file).name

        model = load_model(ckpt_path, device)
        mem_scores = score_dataset(model, mem_ldr, device)
        non_scores = score_dataset(model, non_ldr, device, log_probs=mem_scores["_log_probs"])

        np.savez_compressed(
            SCORES_DIR / f"{stem}.npz",
            member_loss=mem_scores["loss"],
            nonmember_loss=non_scores["loss"],
            member_confidence=mem_scores["confidence"],
            nonmember_confidence=non_scores["confidence"],
            member_mentr=mem_scores["mentr"],
            nonmember_mentr=non_scores["mentr"],
        )
        scores_cache[stem] = {
            "member_loss": mem_scores["loss"],
            "nonmember_loss": non_scores["loss"],
            "member_confidence": mem_scores["confidence"],
            "nonmember_confidence": non_scores["confidence"],
            "member_mentr": mem_scores["mentr"],
            "nonmember_mentr": non_scores["mentr"],
        }

        ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        ckpt_row = {
            "config_key": item["config_key"],
            "config_label": item["config_label"],
            "noise_multiplier": item["noise_multiplier"],
            "clip_norm": item["clip_norm"],
            "unclipped": item["unclipped"],
            "seed": seed,
            "stem": stem,
            "epsilon": ckpt_data.get("epsilon"),
            "test_accuracy": ckpt_data.get("test_accuracy"),
            "test_loss": ckpt_data.get("test_loss"),
            "train_accuracy": ckpt_data.get("train_accuracy"),
            "train_loss": ckpt_data.get("train_loss"),
            "member_accuracy": float(mem_scores["accuracy"]),
            "nonmember_accuracy": float(non_scores["accuracy"]),
            "generalization_gap": float(mem_scores["accuracy"] - non_scores["accuracy"]),
            "sample_rate": ckpt_data.get("sample_rate"),
            "steps_per_epoch": ckpt_data.get("steps_per_epoch"),
            "total_optimizer_steps": ckpt_data.get("total_optimizer_steps"),
            "signals": {},
        }

        for sig in SIGNALS:
            m_s, nm_s = mem_scores[sig], non_scores[sig]
            assert np.all(np.isfinite(m_s)) and np.all(np.isfinite(nm_s))
            atk = attack_metrics(m_s, nm_s)
            z, p_two, p_grt = derive_auc_pvalue(m_s, nm_s)

            ckpt_row["signals"][sig] = {
                "attack_auc": float(atk["auc"]),
                "attack_accuracy": float(atk["attack_accuracy"]),
                "tpr_at_1pct_fpr": float(atk["tpr_at_fpr_0.01"]),
                "tpr_at_0.1pct_fpr": float(atk["tpr_at_fpr_0.001"]),
                "z_score": z,
                "uncorrected_p": p_two,
                "p_value_greater": p_grt,
                "significant_uncorrected": bool(p_two < 0.05),
            }
            runs.append({
                "config_key": item["config_key"],
                "config_label": item["config_label"],
                "noise_multiplier": item["noise_multiplier"],
                "clip_norm": item["clip_norm"],
                "unclipped": item["unclipped"],
                "seed": seed,
                "signal": sig,
                "stem": stem,
                "attack_auc": float(atk["auc"]),
                "attack_accuracy": float(atk["attack_accuracy"]),
                "tpr_at_1pct_fpr": float(atk["tpr_at_fpr_0.01"]),
                "tpr_at_0.1pct_fpr": float(atk["tpr_at_fpr_0.001"]),
                "z_score": z,
                "uncorrected_p": p_two,
                "p_value_greater": p_grt,
                "significant_uncorrected": bool(p_two < 0.05),
            })

        checkpoints.append(ckpt_row)
        l = ckpt_row["signals"]["loss"]["attack_auc"]
        c = ckpt_row["signals"]["confidence"]["attack_auc"]
        m = ckpt_row["signals"]["mentr"]["attack_auc"]
        print(
            f"[{idx:02d}/21] {item['config_label']:28} | seed={seed} | "
            f"Loss AUC={l:.4f} | Conf AUC={c:.4f} | Mentr AUC={m:.4f}"
        )

    scoring_time = time.time() - t0
    print(f"\nCompleted control scoring in {scoring_time:.2f}s")

    # 2. BH families ──────────────────────────────────────────────────────
    # Original 90 non-duplicate tests (p-values reused verbatim from the
    # archived analysis; multisignal_attack.json is never modified).
    orig_family = [t for t in original["runs"] if t["signal"] in FAMILY_SIGNALS]
    assert len(orig_family) == 90
    orig_p2 = np.array([t["uncorrected_p"] for t in orig_family])
    orig_pg = np.array([t["p_value_greater"] for t in orig_family])

    ctrl_family = [t for t in runs if t["signal"] in FAMILY_SIGNALS]
    assert len(ctrl_family) == 42
    ctrl_p2 = np.array([t["uncorrected_p"] for t in ctrl_family])
    ctrl_pg = np.array([t["p_value_greater"] for t in ctrl_family])

    # Controls-only family (42 tests)
    crej2, cq2 = benjamini_hochberg(ctrl_p2, q=0.05)
    crejg, cqg = benjamini_hochberg(ctrl_pg, q=0.05)

    # Expanded family (132 tests): original 90 + new 42
    exp_p2 = np.concatenate([orig_p2, ctrl_p2])
    exp_pg = np.concatenate([orig_pg, ctrl_pg])
    erej2, eq2 = benjamini_hochberg(exp_p2, q=0.05)
    erejg, eqg = benjamini_hochberg(exp_pg, q=0.05)
    # Map expanded verdicts back onto the control tests (last 42 of the
    # 132-test expanded family = original 90 + control 42)
    for k, t in enumerate(ctrl_family):
        j = 90 + k  # offset into the expanded-family arrays
        t["family_member"] = True
        t["bh_q_value"] = float(eq2[j])
        t["bh_significant"] = bool(erej2[j])
        t["bh_q_value_greater"] = float(eqg[j])
        t["bh_significant_greater"] = bool(erejg[j])
    loss_verdict = {}
    for k, t in enumerate(ctrl_family):
        if t["signal"] == "loss":
            loss_verdict[t["stem"]] = (
                t["bh_q_value"], t["bh_significant"],
                t["bh_q_value_greater"], t["bh_significant_greater"],
            )
    for t in runs:
        if t["signal"] == "confidence":
            q2v, r2v, qgv, rgv = loss_verdict[t["stem"]]
            t["family_member"] = False
            t["duplicate_of"] = "loss"
            t["bh_q_value"] = q2v
            t["bh_significant"] = r2v
            t["bh_q_value_greater"] = qgv
            t["bh_significant_greater"] = rgv

    # Controls-only family flags (secondary reference)
    for k, t in enumerate(ctrl_family):
        t["bh_q_value_controls_42"] = float(cq2[k])
        t["bh_significant_controls_42"] = bool(crej2[k])
        t["bh_q_value_greater_controls_42"] = float(cqg[k])
        t["bh_significant_greater_controls_42"] = bool(crejg[k])

    # Mirror verdicts into checkpoint rows
    by_stem = {}
    for t in runs:
        by_stem.setdefault(t["stem"], {})[t["signal"]] = t
    for cr in checkpoints:
        for sig, t in by_stem[cr["stem"]].items():
            cr["signals"][sig]["bh_q_value"] = t["bh_q_value"]
            cr["signals"][sig]["bh_significant"] = t["bh_significant"]
            cr["signals"][sig]["bh_q_value_greater"] = t["bh_q_value_greater"]
            cr["signals"][sig]["bh_significant_greater"] = t["bh_significant_greater"]

    fdr_families = {
        "original_90": {
            "description": "original 45-checkpoint analysis, retained verbatim from multisignal_attack.json",
            "n_uncorrected_significant_two_sided": int((orig_p2 < 0.05).sum()),
            "n_bh_significant_two_sided": int(original["summary"]["n_bh_significant_two_sided"]),
            "n_uncorrected_significant_greater": int((orig_pg < 0.05).sum()),
            "n_bh_significant_greater": int(original["summary"]["n_bh_significant_greater"]),
        },
        "controls_42": {
            "description": "control experiments only (21 checkpoints x 2 non-duplicate signals)",
            "n_uncorrected_significant_two_sided": int((ctrl_p2 < 0.05).sum()),
            "n_bh_significant_two_sided": int(crej2.sum()),
            "n_uncorrected_significant_greater": int((ctrl_pg < 0.05).sum()),
            "n_bh_significant_greater": int(crejg.sum()),
        },
        "expanded_132": {
            "description": "all 66 checkpoints (45 original + 21 controls) x 2 non-duplicate signals; primary family for the expanded experiment",
            "n_uncorrected_significant_two_sided": int((exp_p2 < 0.05).sum()),
            "n_bh_significant_two_sided": int(erej2.sum()),
            "n_uncorrected_significant_greater": int((exp_pg < 0.05).sum()),
            "n_bh_significant_greater": int(erejg.sum()),
        },
    }
    print("BH-FDR families (q = 0.05):")
    for name, fam in fdr_families.items():
        print(
            f"  {name:12} two-sided {fam['n_bh_significant_two_sided']}/{fam.get('n_tests', 90 if name=='original_90' else 42 if name=='controls_42' else 132)}"
            f" (uncorrected {fam['n_uncorrected_significant_two_sided']}), "
            f"one-sided {fam['n_bh_significant_greater']}"
        )

    # 3. Per-configuration aggregates ─────────────────────────────────────
    config_keys = []
    for it in items:
        if it["config_key"] not in config_keys:
            config_keys.append(it["config_key"])

    aggregates = {}
    for key in config_keys:
        rows = [cr for cr in checkpoints if cr["config_key"] == key]
        assert len(rows) == 3
        eps_vals = [r["epsilon"] for r in rows if r["epsilon"] is not None]
        accs = [r["test_accuracy"] for r in rows if r["test_accuracy"] is not None]
        gaps = [r["generalization_gap"] for r in rows]

        agg = {
            "config_key": key,
            "config_label": rows[0]["config_label"],
            "noise_multiplier": rows[0]["noise_multiplier"],
            "clip_norm": rows[0]["clip_norm"],
            "unclipped": rows[0]["unclipped"],
            "epsilon": float(np.mean(eps_vals)) if eps_vals else None,
            "n_seeds": len(rows),
            "test_accuracy_mean": float(np.mean(accs)) if accs else None,
            "test_accuracy_std": float(np.std(accs)) if accs else None,
            "generalization_gap_mean": float(np.mean(gaps)),
            "generalization_gap_std": float(np.std(gaps)),
            "sampling": {
                "sample_rate": rows[0]["sample_rate"],
                "steps_per_epoch": rows[0]["steps_per_epoch"],
                "total_optimizer_steps": [r["total_optimizer_steps"] for r in rows],
            },
            "signals": {},
        }

        for sig in SIGNALS:
            aucs = [r["signals"][sig]["attack_auc"] for r in rows]
            tprs = [r["signals"][sig]["tpr_at_1pct_fpr"] for r in rows]
            bh_sigs = [r["signals"][sig]["bh_significant"] for r in rows]

            seed_scores = []
            for r in rows:
                d = scores_cache[r["stem"]]
                seed_scores.append({
                    "mem_loss": d[f"member_{sig}"],
                    "non_loss": d[f"nonmember_{sig}"],
                })
            rng = np.random.default_rng(42)
            ci_lower, ci_upper = compute_bootstrap_auc_ci(
                seed_scores, n_bootstraps=n_bootstraps, rng=rng
            )

            agg["signals"][sig] = {
                "mean_auc": float(np.mean(aucs)),
                "std_auc": float(np.std(aucs)),
                "seed_aucs": aucs,
                "bootstrap_ci": [float(ci_lower), float(ci_upper)],
                "ci_lower": float(ci_lower),
                "ci_upper": float(ci_upper),
                "distinguishable_from_random": bool(ci_lower > 0.50),
                "mean_tpr_at_1pct_fpr": float(np.mean(tprs)),
                "std_tpr_at_1pct_fpr": float(np.std(tprs)),
                "seed_tpr_at_1pct_fpr": tprs,
                "all_seeds_bh_significant": bool(all(bh_sigs)),
                "any_seed_bh_significant": bool(any(bh_sigs)),
                "bh_verdict": (
                    "Significant" if all(bh_sigs)
                    else ("Partial" if any(bh_sigs) else "Not Significant")
                ),
            }
        aggregates[key] = agg

    # 4. Paired per-seed analyses ─────────────────────────────────────────
    def paired(new_rows, ref_rows, field_fn):
        per_seed = {}
        for s in SEEDS:
            n = field_fn(new_rows[s])
            r = field_fn(ref_rows[s])
            per_seed[s] = None if (n is None or r is None) else n - r
        vals = [v for v in per_seed.values() if v is not None]
        return {
            "per_seed": {str(k): v for k, v in per_seed.items()},
            "mean_delta": float(np.mean(vals)) if vals else None,
            "std_delta": float(np.std(vals)) if vals else None,
            "n_seeds": len(vals),
            "n_negative": sum(1 for v in vals if v < 0),
            "n_positive": sum(1 for v in vals if v > 0),
        }

    ctrl_by_key = {}
    for cr in checkpoints:
        ctrl_by_key[(cr["config_key"], cr["seed"])] = cr

    paired_analyses = {"sampling_control": {}, "noise_at_clipping_bound": {}}

    # 4a. Matched Poisson baseline vs original shuffled baseline
    poisson_rows = {s: ctrl_by_key[("poisson_unclipped", s)] for s in SEEDS}
    baseline_rows = {s: orig_by_key[("baseline", s)] for s in SEEDS}
    paired_analyses["sampling_control"] = {
        "description": (
            "matched Poisson-sampling unclipped baseline minus original "
            "shuffled-minibatch baseline, per seed"
        ),
        "loss_auc_delta": paired(
            poisson_rows, baseline_rows,
            lambda r: r["signals"]["loss"]["attack_auc"],
        ),
        "tpr_at_1pct_fpr_delta": paired(
            poisson_rows, baseline_rows,
            lambda r: r["signals"]["loss"]["tpr_at_1pct_fpr"],
        ),
        "test_accuracy_delta": paired(
            poisson_rows, baseline_rows, lambda r: r["test_accuracy"]
        ),
        "generalization_gap_delta": paired(
            poisson_rows, baseline_rows, lambda r: r["generalization_gap"]
        ),
    }

    # 4b. DP-SGD (sigma in {0.3, 1.1}) vs pure clipping at the same C
    for C in [1.0, 5.0, 10.0, 50.0]:
        clip_key = f"clip_{C:.2f}"
        clip_rows = {s: orig_by_key[(clip_key, s)] for s in SEEDS}
        for nm in [0.3, 1.1]:
            if C == 1.0:
                dp_key = f"nm_{nm:.2f}"           # original epsilon-sweep runs
            else:
                dp_key = f"nm_{nm:.2f}_C_{C:.2f}"  # new control runs
            dp_rows = {s: ctrl_by_key[(dp_key, s)] for s in SEEDS} if C > 1.0 else \
                      {s: orig_by_key[(dp_key, s)] for s in SEEDS}
            paired_analyses["noise_at_clipping_bound"][f"C={C:.2f}_nm={nm:.2f}"] = {
                "description": (
                    f"DP-SGD (sigma={nm}, C={C}) minus pure clipping (C={C}), "
                    "per seed; negative delta = noise lowers attack AUC"
                ),
                "loss_auc_delta": paired(
                    dp_rows, clip_rows,
                    lambda r: r["signals"]["loss"]["attack_auc"],
                ),
                "tpr_at_1pct_fpr_delta": paired(
                    dp_rows, clip_rows,
                    lambda r: r["signals"]["loss"]["tpr_at_1pct_fpr"],
                ),
            }

    # 5. Write output ─────────────────────────────────────────────────────
    payload = {
        "metadata": {
            "dataset": dataset,
            "n_control_checkpoints": 21,
            "n_original_checkpoints": 45,
            "n_bootstraps": n_bootstraps,
            "fdr_q": 0.05,
            "family_signals": list(FAMILY_SIGNALS),
            "accountant": "prv (Opacus PrivacyEngine default)",
            "scoring_wall_clock_seconds": round(scoring_time, 2),
            "note": (
                "Controls: matched Poisson-sampling unclipped baseline and "
                "DP-SGD noise at relaxed clipping bounds. The original "
                "45-checkpoint analysis is retained unchanged in "
                "multisignal_attack.json."
            ),
        },
        "fdr_families": fdr_families,
        "aggregates": aggregates,
        "paired_analyses": paired_analyses,
        "runs": runs,
        "checkpoints": checkpoints,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote control evaluation to {OUT_JSON}")

    # Compact console summary
    print("\nCONTROL SUMMARY (loss signal, mean across seeds)")
    print("-" * 100)
    print(
        f"  {'config':30} {'acc%':>7} {'gap':>7} {'AUC':>7} {'95% CI':>17} "
        f"{'TPR@1%':>7} {'eps':>8}"
    )
    for key in config_keys:
        a = aggregates[key]
        s = a["signals"]["loss"]
        eps = f"{a['epsilon']:.2f}" if a["epsilon"] is not None else "-"
        print(
            f"  {a['config_label']:30} "
            f"{(a['test_accuracy_mean'] or 0):7.2f} "
            f"{a['generalization_gap_mean']:+7.4f} "
            f"{s['mean_auc']:7.4f} "
            f"[{s['ci_lower']:.4f}, {s['ci_upper']:.4f}] "
            f"{s['mean_tpr_at_1pct_fpr']:7.4f} {eps:>8}"
        )
    print("-" * 100)
    sc = paired_analyses["sampling_control"]
    print(
        "Sampling control (Poisson - shuffled baseline): "
        f"dAUC={sc['loss_auc_delta']['mean_delta']:+.4f} "
        f"(per-seed {sc['loss_auc_delta']['per_seed']}), "
        f"dTPR@1%={sc['tpr_at_1pct_fpr_delta']['mean_delta']:+.4f}, "
        f"dAcc={sc['test_accuracy_delta']['mean_delta']:+.2f}pp, "
        f"dGap={sc['generalization_gap_delta']['mean_delta']:+.4f}"
    )
    for key, pa in paired_analyses["noise_at_clipping_bound"].items():
        d = pa["loss_auc_delta"]
        dt = pa["tpr_at_1pct_fpr_delta"]
        print(
            f"Noise effect {key:16} dAUC={d['mean_delta']:+.4f} "
            f"(neg {d['n_negative']}/{d['n_seeds']}) "
            f"dTPR@1%={dt['mean_delta']:+.4f} (neg {dt['n_negative']}/{dt['n_seeds']})"
        )

    return payload


if __name__ == "__main__":
    evaluate_controls()
