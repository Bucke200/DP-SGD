"""Verify the tie-corrected Mann-Whitney U recomputation over the 132-test family.

The archived per-test p-values use the asymptotic normal approximation
z = (AUC - 0.5) / se0 with se0 = sqrt((n1+n2+1)/(12 n1 n2)), which ignores
ties in the score vectors. Ties are present (especially in the confidence
signal, and to a lesser degree in mentr). This script recomputes every
non-duplicate test (loss + mentr, 66 checkpoints = 132 tests) with
scipy.stats.mannwhitneyu(method="asymptotic"), which applies the tie
correction, then re-runs Benjamini-Hochberg at q = 0.05 and compares the
per-test verdicts with the archived (no-tie) family.
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path("experiments/cifar10/results")
FAMILY_SIGNALS = ("loss", "mentr")


def benjamini_hochberg(p_values, q=0.05):
    m = len(p_values)
    order = np.argsort(p_values)
    sp = p_values[order]
    k = np.arange(1, m + 1)
    passed = sp <= (k / m) * q
    cutoff = np.where(passed)[0][-1] if passed.any() else -1
    rej = np.zeros(m, dtype=bool)
    for rank, orig in enumerate(order):
        rej[orig] = rank <= cutoff
    return rej


orig = json.loads((RESULTS / "multisignal_attack.json").read_text(encoding="utf-8"))
ctrl = json.loads((RESULTS / "controls_attack.json").read_text(encoding="utf-8"))

orig_family = [t for t in orig["runs"] if t["signal"] in FAMILY_SIGNALS]
ctrl_family = [t for t in ctrl["runs"] if t["signal"] in FAMILY_SIGNALS]
assert len(orig_family) == 90 and len(ctrl_family) == 42

# Archived (no-tie) p-values -> archived expanded-family verdicts
arch_p2 = np.array([t["uncorrected_p"] for t in orig_family + ctrl_family])
arch_pg = np.array([t["p_value_greater"] for t in orig_family + ctrl_family])
rej_arch_2 = benjamini_hochberg(arch_p2)
rej_arch_g = benjamini_hochberg(arch_pg)

# Tie-corrected recomputation from the archived per-sample score vectors
tie_p2, tie_pg = [], []
for t in orig_family + ctrl_family:
    d = np.load(RESULTS / "mia_scores" / f"{t['stem']}.npz")
    m_s = d[f"member_{t['signal']}"]
    n_s = d[f"nonmember_{t['signal']}"]
    u2 = stats.mannwhitneyu(m_s, n_s, alternative="two-sided", method="asymptotic")
    ug = stats.mannwhitneyu(m_s, n_s, alternative="greater", method="asymptotic")
    tie_p2.append(u2.pvalue)
    tie_pg.append(ug.pvalue)

tie_p2 = np.array(tie_p2)
tie_pg = np.array(tie_pg)
rej_tie_2 = benjamini_hochberg(tie_p2)
rej_tie_g = benjamini_hochberg(tie_pg)

print(f"two-sided: archived {(rej_arch_2).sum()}/132 BH-significant, "
      f"tie-corrected {(rej_tie_2).sum()}/132, "
      f"verdict changes {int((rej_arch_2 != rej_tie_2).sum())}")
print(f"one-sided: archived {(rej_arch_g).sum()}/132 BH-significant, "
      f"tie-corrected {(rej_tie_g).sum()}/132, "
      f"verdict changes {int((rej_arch_g != rej_tie_g).sum())}")
print(f"uncorrected two-sided p<0.05: archived {(arch_p2 < 0.05).sum()}, "
      f"tie-corrected {(tie_p2 < 0.05).sum()}")
print(f"max p shift (tie vs archived, two-sided): "
      f"{float(np.max(tie_p2 - arch_p2)):+.3e} / "
      f"{float(np.min(tie_p2 - arch_p2)):+.3e}")

ok = bool((rej_arch_2 == rej_tie_2).all() and (rej_arch_g == rej_tie_g).all())
if ok:
    print("PASS: all 132 BH-FDR verdicts unchanged under the tie-corrected "
          "Mann-Whitney U test (two-sided and one-sided).")
else:
    print("FAIL: tie-corrected recomputation changed at least one BH verdict.")
    raise SystemExit(1)


# Additional dependence-robust sensitivity check used in the reviewed manuscript.
harmonic = np.sum(1.0 / np.arange(1, len(tie_p2) + 1))
q_by = 0.05 / harmonic
by_2 = benjamini_hochberg(tie_p2, q=q_by)
by_g = benjamini_hochberg(tie_pg, q=q_by)
print(f"Benjamini-Yekutieli: {by_2.sum()}/132 two-sided, {by_g.sum()}/132 one-sided")
assert (int(by_2.sum()), int(by_g.sum())) == (82, 91)
