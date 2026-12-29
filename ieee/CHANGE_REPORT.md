> Historical record: earlier journal-format revisions. See [FINAL_CHECKLIST.md](FINAL_CHECKLIST.md) for the December 29 conference-format revision.

# IEEE Preprint Package — Change Report (Revision 2)

**Source manuscript:** `PAPER.md` (8,006 words; 662-word abstract; 9 references)
**Package:** `ieee/main.tex`, `ieee/references.bib`, `ieee/figures/`, `ieee/main.pdf`
**Title (rev. 3):** *Disentangling Gradient Clipping and Gaussian Noise in DP-SGD: An Empirical Study of Membership Inference Risk*
**Target:** Generic IEEE journal formatting, published as a **GitHub preprint** (not submitted for peer review; not an IEEE-published paper)
**Review type:** Single-blind assumptions irrelevant for a preprint; author identity visible
**Class:** `\documentclass[journal,letterpaper]{IEEEtran}` — two column, 10 pt Times, default margins (untouched)
**Compiled:** 14 pages, US Letter, zero errors, zero overfull boxes, all fonts embedded (Type 1 / CID TrueType, no Type 3)
**Environment:** Windows, Python 3.13.2, torch 2.6.0+cu124, opacus 1.6.0 (pinned in `requirements.txt`); `pdflatex → bibtex → pdflatex → pdflatex`

This revision responds to an external review of the original conversion, followed by two further review rounds. Every reviewer finding was verified against the archived code and results before any change, and all corrections are recorded below.

**Round 4 changes (latest):** merged `main` (README citation fix, superseded by the revised software + preprint BibTeX); replaced the remaining causal-mediation phrasing with association language ("driven entirely by", "gap-mediation interpretation", "operate through optimization" ? "coincides with", "gap?AUC association", "accompanied by optimization-level changes", with an explicit statement that the design does not isolate the causal pathway); removed "provably disrupts" and "completely blind"; distinguished the 22 experimental configurations from the 66 trained models and scoped the noise claim to C = 1.0 (the only bound where noise was evaluated); acknowledged in Related Work that Rubio-Jornet et al. already observed clipping-only mitigation (verified from their abstract: "gradient clipping alone, with no noise added, already accounts for this entire empirical gain"); hardened `verify_tie_correction.py` to exit nonzero on any verdict change; added a GitHub Actions CI workflow (`.github/workflows/ci.yml`) running the 28-test suite, the tie-corrected FDR verification, and a LaTeX build check with font validation.

**Round 3 changes:** retitled the paper; synchronized `PAPER.md`, `README.md`, and `CITATION.cff` with the manuscript (PRV accountant, rebuilt MNIST table, regime-dependent conclusions, software citation replacing the nonexistent arXiv-preprint entry); replaced causal-mediation claims with association language; corrected the C=10, ?=0.3 accuracy wording (46.72% ? 41.46%, not equal-or-higher); reported the actual mean paired ?AUC (?0.0042/?0.0014) instead of the 0.004 bound; labeled non-overlapping seed SDs a descriptive comparison; added the independently reproduced tie-corrected Mann?Whitney check (all 132 BH verdicts unchanged); added Rubio-Jornet et al. (IEEE Access 2026) and Panesar et al. (MAKE 2026) to Related Work; added the AI-use Acknowledgment and the deployment-grade disclaimer.

---

## 1. Verification of the review findings (all confirmed)

| # | Finding | Verification |
|---|---|---|
| 1 | Privacy accountant described as RDP, but the code uses the Opacus default | `PrivacyEngine()` is called with no accountant argument in `train_dp.py`, `sweep_epsilon.py`, `sweep_clipping.py`; Opacus 1.6 defaults to `accountant="prv"`. Numerically confirmed: recorded ε (4.091074 at σ=1.1; 193.497362 at σ=0.3; 0.299963 / 31.380612 on MNIST) matches PRV recomputation (4.087 / 193.414 / 0.2997 / 31.368) and not RDP (4.446 / 216.17 / 0.586 / 36.80). |
| 2 | MNIST Table I inconsistent with the archived full-MNIST experiment | Archived `experiments/mnist/results/result_initial_without_splitting/`: baseline loss AUC **0.48979** (Table I said 0.498); DP rows 0.48955–0.49297 (Table I said 0.497–0.501). Accuracies, losses, and ε values in Table I did match the archive; only the AUC column was wrong. Table rebuilt from the archive (all 10 rows). |
| 3 | Overstated conclusions | Agreed; softened throughout (see §3). "Zero measurable reduction", "proves exact indistinguishability", "completely neutralizes", "negligible" all removed or scoped. |
| 4 | Missing experimental controls | Confirmed in code: the unclipped baseline used `shuffle=True` fixed-size minibatches while **all** Opacus runs (including the zero-noise clipping sweep) use Poisson sampling via `DPDataLoader`; noise was evaluated only at C=1.0. Both controls were run (see §2). |
| 5 | Evaluator still applies BH over 135 tests; 90-test numbers only in the paper | Confirmed: archived `multisignal_attack.json` summary was the 135-test family (115/112, 122/118). The 90-test family recomputes to **77→75/90 two-sided and 81→79/90 one-sided, zero per-test verdict changes** — matching the paper. Fixed in commit `8b65090`. |
| 6 | Authorship/venue unresolved; related work thin | Author block kept with `[MISSING]` placeholders per the author's instruction; package finalized as a GitHub preprint. Related work expanded (Liu et al.; Baluta et al.; Gopi et al. for PRV accounting). |

---

## 2. New experiments: control runs (21 runs, seeds 42–44; original 45 checkpoints untouched)

Implemented in `src/sweep_controls.py` (training, with full mechanics logging) and `src/evaluate_controls.py` (evaluation, paired analyses, expanded FDR family). Results archived in `experiments/cifar10/results/controls_sweep.json`, `controls_attack.json`, and 21 new `mia_scores/*.npz`.

**Design.** (i) A matched Poisson-sampling unclipped baseline: trained through `make_private` with noise 0 and a no-op clipping bound C=10⁹, so Poisson sampling, the per-sample gradient path, DPOptimizer normalization by the constant expected batch size, optimizer, step count, and seeds all match the DP runs. (ii) Full DP-SGD at σ∈{0.3, 1.1} across C∈{5, 10, 50}. Each run logs `sample_rate` (1/78), `steps_per_epoch` (78 — Poisson sampling randomizes batch size, not step count), `total_optimizer_steps` (3,900), `accountant_history`, and batch-size statistics (64.0 ± 8.1, range 37–93). Logged ε values are bit-identical to the original runs (4.091074 at σ=1.1; 193.497362 at σ=0.3), confirming accountant and sampling parity.

**Results (loss signal, mean across seeds).**

| Configuration | ε | Test acc | Gap | Attack AUC [95% CI] | TPR@1% |
|---|---|---|---|---|---|
| Poisson unclipped | ∞ | 50.71 ± 0.69 | +49.80 ± 1.10 | 0.8593 [0.8548, 0.8638] | 0.0320 |
| σ=0.3, C=5 | 193.50 | 46.67 ± 0.47 | +13.11 ± 0.79 | 0.5835 [0.5772, 0.5901] | 0.0125 |
| σ=1.1, C=5 | 4.09 | 19.72 ± 3.11 | +1.14 ± 0.58 | 0.5113 [0.5049, 0.5177] | 0.0121 |
| σ=0.3, C=10 | 193.50 | 41.46 ± 0.87 | +10.31 ± 0.63 | 0.5715 [0.5656, 0.5776] | 0.0127 |
| σ=1.1, C=10 | 4.09 | 9.96 ± 0.24 | −0.54 ± 0.14 | 0.4999 [0.4938, 0.5061] | 0.0088 |
| σ=0.3, C=50 | 193.50 | 10.02 ± 0.10 | −0.51 ± 0.07 | 0.5009 [0.4946, 0.5073] | 0.0099 |
| σ=1.1, C=50 | 4.09 | 10.03 ± 0.08 | +0.35 ± 0.39 | 0.5029 [0.4969, 0.5090] | 0.0101 |

**Paired per-seed differences (DP-SGD(σ,C) − pure clipping(C)); negative = noise lowers the metric; n/3 = seeds with negative difference:**

| C | ΔAUC (σ=0.3) | ΔTPR@1% (σ=0.3) | ΔAUC (σ=1.1) | ΔTPR@1% (σ=1.1) |
|---|---|---|---|---|
| 1.0 | −0.0014 ± 0.0004 (3/3) | +0.0002 ± 0.0008 (1/3) | −0.0042 ± 0.0021 (3/3) | +0.0028 ± 0.0031 (0/3) |
| 5.0 | −0.0362 ± 0.0177 (3/3) | −0.0008 ± 0.0038 (1/3) | −0.1084 ± 0.0133 (3/3) | −0.0012 ± 0.0031 (1/3) |
| 10.0 | −0.2066 ± 0.0134 (3/3) | −0.0021 ± 0.0025 (2/3) | −0.2781 ± 0.0085 (3/3) | −0.0061 ± 0.0013 (3/3) |
| 50.0 | −0.3411 ± 0.0078 (3/3) | −0.0132 ± 0.0017 (3/3) | −0.3392 ± 0.0079 (3/3) | −0.0130 ± 0.0015 (3/3) |

**Findings.** (a) The matched Poisson baseline reproduces the shuffled baseline (paired ΔAUC +0.0015 ± 0.0043, mixed sign; ΔTPR +0.0009; Δacc −0.43 ± 0.52 pp; Δgap +0.69 ± 0.69 pp) — the baseline contrast is **not** a sampling artifact. (b) Noise's empirical contribution is **regime-dependent**: at most 0.004 paired AUC at C=1; first-order at relaxed bounds, operating through regularization (σ=0.3 at C=5 even raises accuracy, 46.67% vs 45.34%, while shrinking the gap and AUC) or training collapse (σ=1.1 from C≥10; both noise levels at C=50 collapse to ≈10% accuracy, with σ=1.1 at C=50 diverging — train loss 10⁴–10⁵). (c) The non-collapsed controls fall within ≈0.02 AUC of the original pooled gap–AUC relationship, and the collapsed ones sit at gap ≈ 0, AUC ≈ 0.50 as it predicts — the gap-mediation interpretation extends without refitting. **The original hypothesis was partially contradicted, and the abstract/conclusions were rewritten from these results.**

**FDR families (q = 0.05, non-duplicate loss + mentr tests):** original 90-test family retained verbatim (77 uncorrected → 75 BH two-sided; 81 → 79 one-sided); control-only family 22/42; **expanded 132-test family (66 checkpoints): 99 uncorrected → 96 BH two-sided; 103 → 101 one-sided.** The original `multisignal_attack.json` was surgically updated in place (commit `8b65090`) — every score, AUC, CI, and aggregate verified bit-identical; only the correction fields and family metadata changed.

---

## 3. Manuscript changes in this revision

**Corrected content**
- **§II-A accountant:** "Rényi differential privacy (RDP) tracked via Opacus's PrivacyEngine" → PRV accountant (Opacus default), with Gopi et al. cited for numerical composition of the privacy loss distribution; Mironov retained as the RDP alternative, which is noted to yield looser (larger) ε for the same trajectories. All ε values labeled PRV.
- **Table I rebuilt** from `result_initial_without_splitting`: all 10 rows, correct AUCs (baseline 0.4898; DP 0.4896–0.4930); narrative corrected to 0.491 ± 0.001 (Mentr 0.4912–0.4949 noted); caption now states the 10,000-member/10,000-non-member attack split, C=1.0, and PRV accounting.
- **Arithmetic corrections:** "0.32 AUC swing" → **0.33** (0.8421 − 0.5138 = 0.3283) in Tables VII and VIII; "more than 0.336 points" → "more than 0.33 points" (§IV-B). The correctly-rounded 0.34-point statements (0.3362) were kept.
- **§IV-B obs 4 (σ=5):** "proves exact empirical indistinguishability from a coin toss" → statistically indistinguishable at the resolution of this test; failure to reject AUC = 0.5 is not proof of exact randomness. Added the verified finite-precision explanation for the loss–confidence divergence (float32 softmax saturation: ≈10% of confidences exactly 1.0; heavy quantization; Spearman 0.78–0.98 vs ≈0.999 elsewhere).

**New content**
- **§I Related Work** (new subsection): Yeom, Shokri, Song & Mittal, Carlini, plus Liu et al. [arXiv:2110.05524] and Baluta et al. [CCS 2022] on generalization versus empirical privacy; positions this work as decomposing DP-SGD itself.
- **§IV-F Control Experiments** (new subsection): matched-sampling baseline and noise at relaxed bounds, with Table IX (control results), Table X (paired per-seed ΔAUC and ΔTPR with sign counts), and Fig. 6 (AUC vs C for σ ∈ {0, 0.3, 1.1} with both baselines as references).
- **Fig. 5** now overlays the control configurations as open diamonds (original fit and points unchanged).
- **New references [6] Liu et al., [7] Baluta et al., [10] Gopi et al.** — all verified: Liu is arXiv-only (no published version exists); Baluta cited via its published CCS 2022 version (pp. 249–262, doi:10.1145/3548606.3560694, Crossref-verified); Gopi from the official NeurIPS 2021 proceedings.
- **§III-C:** bootstrap CIs explicitly labeled conditional on the trained models (evaluation resampling, not training variability).

**Softened or rescoped claims (before → after)**
- Abstract: rewritten from the control results (238 words): "empirical defense … stems from clipping-induced underfitting … rather than from calibrated noise" → "empirical defense … is governed by optimization-induced generalization — clipping-induced underfitting at tight bounds and noise-induced regularization or collapse at relaxed bounds — while formal (ε,δ) guarantees remain the noise mechanism's unique contribution."
- Central Finding: "overwhelmingly driven by clipping-induced underfitting, not noise addition" → regime-dependent statement with the paired numbers for both regimes; "leaving effectively no empirical memorization signal" → "little residual memorization signal at the resolution of these attacks" (§V-B).
- §VIII conclusion 1: "produces zero measurable reduction" → "stays within 0.5186–0.5239 … paired differences attribute at most 0.004 AUC to noise (and slightly raise TPR at 1% FPR at σ=1.1)".
- Tables VII/VIII (mechanism summary): "Empirical MIA variation ≤0.02 AUC (near zero)" / "Negligible" → "regime-dependent: ≤0.004 paired ΔAUC at C=1; −0.036 to −0.341 at C ∈ [5,50], via regularization or training collapse."
- §VII item 3: "Contingency on the Tight-Clipping Underfitting Regime" → "Regime-Dependent Mechanism Roles", now with the explicit statement that tight clipping does **not** substitute for formal (ε,δ) DP and that all claims are conditional on the evaluated architecture, dataset, training regime, and threat model.
- "completely neutralizes global-threshold attacks" → "suppresses … to near-random levels"; "zero purchase" (MNIST) → "no purchase at the resolution of this attack".

**Repository/process changes (commits)**
- `8b65090` (on main, previously approved): `evaluate_multisignal.py` corrected to the 90-test family; new `recompute_fdr_family.py` (surgical in-place correction of the archived JSON, no re-scoring, aggregates bit-identical); `requirements.txt` pinned (torch 2.6.0, torchvision 0.21.0, opacus 1.6.0, numpy 2.2.4, scipy 1.15.2 — previously missing — scikit-learn 1.6.1, matplotlib 3.10.5, pytest 8.4.1) with the previously unused `importlib_metadata` removed; README note updated. All 28 tests pass.
- This revision (branch, see PR): `sweep_controls.py` + `evaluate_controls.py` + 21 control checkpoints and archived results; the full manuscript revision; README controls section and preprint pointer; this report and the checklist. `evaluate_controls.py` initially had an indexing bug in the expanded-family verdict assignment (control tests inherited the original tests' flags); caught and fixed before any manuscript use — the shipped `controls_attack.json` is from the corrected run.

---

## 4. References (12 total; every one cited; nothing fabricated)

[1] Shokri et al., S&P 2017 · [2] Yeom et al., CSF 2018 · [3] Carlini et al., S&P 2022 · [4] Abadi et al., CCS 2016 (7 authors → et al.) · [5] Song & Mittal, USENIX Sec 2021 · [6] Liu et al., arXiv:2110.05524 (arXiv-only, verified no published version) · [7] Baluta et al., CCS 2022 (published version of arXiv:2209.08615, Crossref-verified) · [8] Dwork et al., TCC 2006 · [9] Yousefpour et al., arXiv:2109.12298 (source author list corrected to the verified arXiv authors) · [10] Gopi et al., NeurIPS 2021 · [11] Mironov, CSF 2017 · [12] Benjamini & Hochberg, 1995. DOIs included where they exist and were verified via Crossref. The author-list corrections for [7] (L. Song, not C. Song) and [9] from the December report stand.

**Unverified/missing fields:** none required. [6], [9], [10] have no DOI (arXiv/NeurIPS). Author-block `[MISSING: …]` fields remain the only placeholders in the package.

---

## 5. Open items requiring the author's decision before publication

1. **Author block** (department, organization, city, country, email, and the full author list — the source byline says "Srinjay Panja et al." but `CITATION.cff` lists one author).
2. **Public posting:** approved by the author; branch pushed and PR opened. Per IEEE policy, pre-peer-review drafts may be posted to arXiv/TechRxiv, an institutional repository, or the author's personal site without counting as prior publication; after acceptance, the posted version must be replaced with the citation/DOI or the accepted version with the IEEE copyright notice. Recommend arXiv or TechRxiv for timestamping.
3. Optional: an Acknowledgment/funding statement (none exists in the source).
