"""Verification script for the reviewer's findings (does not modify anything)."""

import json
from pathlib import Path

import numpy as np
from opacus.accountants import RDPAccountant, PRVAccountant

# ── 1. Which accountant produced the recorded epsilons? ────────────────────
print("=" * 70)
print("1. Accountant identification")
for name, noise, sample_rate, steps, target in [
    ("CIFAR-10 nm=1.1", 1.1, 64 / 5000, 3906, 4.091074),
    ("CIFAR-10 nm=0.3", 0.3, 64 / 5000, 3906, 193.497362),
    ("MNIST   nm=1.1", 1.1, 64 / 60000, 4687, 0.299963),
    ("MNIST   nm=0.3", 0.3, 64 / 60000, 4687, 31.380612),
]:
    rdp = RDPAccountant()
    prv = PRVAccountant()
    for _ in range(steps):
        rdp.step(noise_multiplier=noise, sample_rate=sample_rate)
        prv.step(noise_multiplier=noise, sample_rate=sample_rate)
    e_rdp = rdp.get_epsilon(delta=1e-5)
    e_prv = prv.get_epsilon(delta=1e-5)
    print(
        f"  {name}: recorded={target:.6f}  RDP={e_rdp:.6f}  PRV={e_prv:.6f}"
    )

# ── 2. Recompute the 90-test (non-duplicate) BH-FDR family ─────────────────
print("=" * 70)
print("2. 90-test BH-FDR family (loss + mentr only)")


def benjamini_hochberg(p_values, q=0.05):
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    k = np.arange(1, m + 1)
    passed = sorted_p <= (k / m) * q
    cutoff = np.where(passed)[0][-1] if passed.any() else -1
    rejected = np.zeros(m, dtype=bool)
    for rank, orig in enumerate(order):
        rejected[orig] = rank <= cutoff
    return rejected


ms = json.load(open("experiments/cifar10/results/multisignal_attack.json"))
runs = ms["runs"]
print(f"  archived family size: {ms['metadata']['n_tests']} tests")
print(
    "  archived summary (135-test):",
    ms["summary"],
)

tests90 = [t for t in runs if t["signal"] in ("loss", "mentr")]
assert len(tests90) == 90, len(tests90)
p2 = np.array([t["uncorrected_p"] for t in tests90])
pg = np.array([t["p_value_greater"] for t in tests90])
rej2 = benjamini_hochberg(p2, 0.05)
rejg = benjamini_hochberg(pg, 0.05)
print(f"  90-test two-sided: uncorrected p<0.05 = {(p2 < 0.05).sum()}/90, BH = {rej2.sum()}/90")
print(f"  90-test one-sided: uncorrected p<0.05 = {(pg < 0.05).sum()}/90, BH = {rejg.sum()}/90")

# ── 3. Loss vs confidence divergence at sigma = 5 ───────────────────────────
print("=" * 70)
print("3. Loss vs confidence at CIFAR-10 nm=5.00")
for stem in ["dp_nm_5.00_seed42", "dp_nm_5.00_seed43", "dp_nm_5.00_seed44"]:
    d = np.load(f"experiments/cifar10/results/mia_scores/{stem}.npz")
    ml, nl = d["member_loss"], d["nonmember_loss"]
    mc, nc = d["member_confidence"], d["nonmember_confidence"]
    # loss is stored as negative cross-entropy (higher = member); confidence = p_y
    recomputed = np.exp(ml.astype(np.float64))
    max_abs = np.max(np.abs(recomputed - mc))
    n_ties_c = len(mc) - len(np.unique(mc))
    n_ties_l = len(ml) - len(np.unique(ml))
    # rank agreement
    from scipy import stats as sps

    rho = sps.spearmanr(ml, mc).statistic
    print(
        f"  {stem}: max|exp(loss)-conf|={max_abs:.3e}  ties(conf)={n_ties_c}  "
        f"ties(loss)={n_ties_l}  spearman(loss,conf)={rho:.6f}"
    )
    u = np.unique(mc)
    print(f"    unique confidences: {len(u)}  min={u.min():.6f} max={u.max():.6f}")
    if len(u) < 12:
        print("    ", u)
