"""Recompute the Benjamini-Hochberg FDR family on the ARCHIVED multisignal results.

The archived ``experiments/cifar10/results/multisignal_attack.json`` was produced
by an evaluator that applied BH over the full 135-test family (45 checkpoints x 3
signals), including the 45 confidence tests that are exact rank-equivalent
duplicates of the loss tests. The manuscript (Section III-C) establishes the
multiple-testing family over the 90 NON-DUPLICATE tests (loss + mentr).

This script re-derives the BH correction from the per-test p-values already
stored in the archived JSON -- it does NOT re-score any model -- and rewrites
the correction fields in place:

  * ``summary``                       -> 90-test family counts (primary)
  * ``summary_full_family_135``       -> legacy 135-test family (reference only)
  * per-test / per-checkpoint BH fields -> 90-test family values; confidence
    tests mirror their loss counterpart and are flagged ``family_member: false``

All scores, AUCs, bootstrap CIs, p-values, and aggregate values are preserved
bit-for-bit. Expected result (verified independently): 77/90 uncorrected and
75/90 BH-significant two-sided; 81/90 uncorrected and 79/90 BH-significant
one-sided; zero per-test verdict changes versus the legacy 135-test family.

Usage:
    python -m src.recompute_fdr_family
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate_multisignal import benjamini_hochberg  # noqa: E402

RESULTS = REPO_ROOT / "experiments" / "cifar10" / "results" / "multisignal_attack.json"
FAMILY_SIGNALS = ("loss", "mentr")


def main() -> None:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    runs = payload["runs"]

    assert len(runs) == 135, f"expected 135 archived tests, found {len(runs)}"

    # ── 90-test non-duplicate family (loss + mentr) ────────────────────────
    family_idx = [i for i, t in enumerate(runs) if t["signal"] in FAMILY_SIGNALS]
    assert len(family_idx) == 90, f"expected 90 family tests, found {len(family_idx)}"

    p2 = np.array([runs[i]["uncorrected_p"] for i in family_idx])
    rej2, q2 = benjamini_hochberg(p2, q=0.05)
    pg = np.array([runs[i]["p_value_greater"] for i in family_idx])
    rejg, qg = benjamini_hochberg(pg, q=0.05)

    # ── Legacy 135-test family (reference only) ────────────────────────────
    p_all2 = np.array([t["uncorrected_p"] for t in runs])
    rej_all2, q_all2 = benjamini_hochberg(p_all2, q=0.05)
    p_allg = np.array([t["p_value_greater"] for t in runs])
    rej_allg, q_allg = benjamini_hochberg(p_allg, q=0.05)

    # ── Assign 90-family verdicts; confidence mirrors loss ─────────────────
    loss_verdict = {}
    for k, i in enumerate(family_idx):
        t = runs[i]
        t["family_member"] = True
        t["bh_q_value"] = float(q2[k])
        t["bh_significant"] = bool(rej2[k])
        t["bh_verdict"] = "Significant" if rej2[k] else "Not Significant"
        t["bh_q_value_greater"] = float(qg[k])
        t["bh_significant_greater"] = bool(rejg[k])
        t["bh_verdict_greater"] = "Significant" if rejg[k] else "Not Significant"
        if t["signal"] == "loss":
            loss_verdict[t["stem"]] = (float(q2[k]), bool(rej2[k]), float(qg[k]), bool(rejg[k]))

    for i, t in enumerate(runs):
        if t["signal"] == "confidence":
            q2v, r2v, qgv, rgv = loss_verdict[t["stem"]]
            t["family_member"] = False
            t["duplicate_of"] = "loss"
            t["bh_q_value"] = q2v
            t["bh_significant"] = r2v
            t["bh_verdict"] = "Significant" if r2v else "Not Significant"
            t["bh_q_value_greater"] = qgv
            t["bh_significant_greater"] = rgv
            t["bh_verdict_greater"] = "Significant" if rgv else "Not Significant"
        t["bh_q_value_full_family_135"] = float(q_all2[i])
        t["bh_significant_full_family_135"] = bool(rej_all2[i])
        t["bh_q_value_greater_full_family_135"] = float(q_allg[i])
        t["bh_significant_greater_full_family_135"] = bool(rej_allg[i])

    # ── Mirror the same fields into the per-checkpoint records ─────────────
    by_ckpt = {}
    for t in runs:
        by_ckpt.setdefault(t["checkpoint"], {})[t["signal"]] = t
    for cr in payload["checkpoints"]:
        for sig, t in by_ckpt.get(cr["checkpoint_path"], {}).items():
            cr["signals"][sig]["family_member"] = t["family_member"]
            cr["signals"][sig]["bh_q_value"] = t["bh_q_value"]
            cr["signals"][sig]["bh_significant"] = t["bh_significant"]
            cr["signals"][sig]["bh_verdict"] = t["bh_verdict"]
            cr["signals"][sig]["bh_q_value_greater"] = t["bh_q_value_greater"]
            cr["signals"][sig]["bh_significant_greater"] = t["bh_significant_greater"]
            cr["signals"][sig]["bh_verdict_greater"] = t["bh_verdict_greater"]

    # ── Summaries ──────────────────────────────────────────────────────────
    n_uncorr_2 = int((p2 < 0.05).sum())
    n_bh_2 = int(rej2.sum())
    n_uncorr_g = int((pg < 0.05).sum())
    n_bh_g = int(rejg.sum())
    n_all_uncorr_2 = int((p_all2 < 0.05).sum())
    n_all_bh_2 = int(rej_all2.sum())
    n_all_uncorr_g = int((p_allg < 0.05).sum())
    n_all_bh_g = int(rej_allg.sum())
    verdict_changes = sum(
        1 for t in runs if t["bh_significant"] != t["bh_significant_full_family_135"]
    )

    payload["metadata"].update(
        {
            "fdr_family": "non-duplicate tests (loss + mentr)",
            "n_family_tests": 90,
            "family_signals": list(FAMILY_SIGNALS),
            "duplicate_signal": (
                "confidence (rank-equivalent to loss under a global threshold; "
                "inherits the loss verdict)"
            ),
        }
    )
    payload["summary"] = {
        "family": "90 non-duplicate tests (loss + mentr)",
        "n_uncorrected_significant_two_sided": n_uncorr_2,
        "n_bh_significant_two_sided": n_bh_2,
        "n_uncorrected_significant_greater": n_uncorr_g,
        "n_bh_significant_greater": n_bh_g,
    }
    payload["summary_full_family_135"] = {
        "family": "legacy full family (135 tests, includes duplicate confidence tests); reference only",
        "n_uncorrected_significant_two_sided": n_all_uncorr_2,
        "n_bh_significant_two_sided": n_all_bh_2,
        "n_uncorrected_significant_greater": n_all_uncorr_g,
        "n_bh_significant_greater": n_all_bh_g,
        "n_per_test_verdict_changes_vs_90_family": verdict_changes,
    }

    RESULTS.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"90-test family:  two-sided {n_uncorr_2}/90 uncorrected -> {n_bh_2}/90 BH-significant")
    print(f"                 one-sided  {n_uncorr_g}/90 uncorrected -> {n_bh_g}/90 BH-significant")
    print(f"Legacy 135 family: two-sided {n_all_bh_2}/135, one-sided {n_all_bh_g}/135")
    print(f"Per-test verdict changes (90 vs 135 family): {verdict_changes}")
    print(f"Rewrote correction fields in {RESULTS}")


if __name__ == "__main__":
    main()
