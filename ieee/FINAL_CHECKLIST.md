# Final Checklist — IEEE Preprint Package (Revision 3)

**Manuscript:** `ieee/main.tex` · **Bibliography:** `ieee/references.bib` (14 entries) · **Figures:** `ieee/figures/fig1`–`fig6` (vector PDFs) · **Compiled PDF:** `ieee/main.pdf`
**Title:** *Disentangling Gradient Clipping and Gaussian Noise in DP-SGD: An Empirical Study of Membership Inference Risk*
**Class:** `\documentclass[journal,letterpaper]{IEEEtran}` (generic IEEE journal, per the author's selection) · **Route:** GitHub preprint — **not submitted for peer review, not an IEEE-published paper**
**Compiled:** 14 pages, 612 × 792 pt (US Letter), zero errors, zero overfull boxes · **Tests:** 28/28 pass · **Environment:** pinned in `requirements.txt`

- [x] **IEEEtran journal class, two-column, US Letter, untouched margins.** 10 pt Times, default margins, no page numbers/headers/footers, `\pdfinfo` title/author set to the new title.
- [x] **Page limit.** N/A — preprint, no venue limit. 14 pages.
- [x] **Abstract within word limit, no citations or displayed equations.** One paragraph; acronyms (DP-SGD, MIA) defined; parameter symbols inline only. Describes an *association* with the generalization gap, not proved causal mediation.
- [x] **Index Terms present.** Five, alphabetical: differential privacy; membership inference attacks; privacy–utility trade-off; stochastic gradient descent; underfitting.
- [x] **Roman numeral sections, lettered subsections, 1)/2) sub-subsections.** I–VIII; §I Related Work and §IV-F Control Experiments; References unnumbered.
- [x] **Fig. captions below, TABLE captions above, all cited in text in order.** Figs. 1–6, Tables I–X.
- [x] **Equations numbered and referenced consistently.** (1)–(7), right-aligned, punctuated; (1) and (2) referenced in §V-B.
- [x] **References in IEEE style, numbered by first citation, none uncited, none fabricated.** 14 entries; all DOIs/pages verified (Crossref, USENIX, arXiv, NeurIPS, MDPI); two source author-list errors corrected (Opacus; Song); Baluta cited via its published CCS 2022 version.
- [x] **Acronyms defined at first use.** DP-SGD, MIA, AUC, Mentr, BH-FDR, TPR, FPR, ROC, RDP, PRV, DP, GPU, ReLU, SGD, LiRA, CI.
- [x] **Anonymized.** N/A — preprint with visible authorship; "Preprint. Not submitted for peer review." footnote on page 1.
- [x] **All fonts embedded, no Type 3.** `pdffonts`: Type 1 + CID TrueType, all `emb yes`, zero Type 3. `pdfinfo`: letter, PDF 1.5.
- [x] **Compiles with zero errors and no overfull boxes.** Full `pdflatex → bibtex → pdflatex → pdflatex` sequence clean; no undefined citations/references.

## Revision-3 items (this round)

- [x] **Retitled** to *Disentangling Gradient Clipping and Gaussian Noise in DP-SGD: An Empirical Study of Membership Inference Risk* — in `main.tex`, `\pdfinfo`, `PAPER.md`, `README.md`, and `CITATION.cff` (both occurrences).
- [x] **Documentation synchronized.** `PAPER.md`: new title/abstract/Central Finding, PRV accountant, rebuilt 10-row MNIST table (0.4898 baseline AUC; narrative 0.491 ± 0.001), 0.33 arithmetic, Related Work subsection, new §4.6 Control Experiments with both tables, regime-dependent mechanism matrix, rewritten Limitations and Conclusion, deployment caveat. `README.md`: regime-dependent claims throughout (no "no marginal empirical defense", no "virtually zero", no "0.32-point swing"), descriptive-comparison wording for the seed-interval overlap, deployment caveat, and a software-citation entry replacing the nonexistent arXiv preprint. `CITATION.cff`: retitled.
- [x] **Causal-mediation overclaim removed.** Abstract and Central Finding now say attack AUC "is closely associated with" / "accompanies" the generalization gap; Tables VII/VIII column renamed "Governs" → "Associated With"; §IV-E and contributions use association language; conclusions attribute the optimization channel to *observed* effects.
- [x] **C=10, σ=0.3 accuracy wording corrected.** Central Finding now reads "smaller generalization gap, with higher test accuracy at C=5 and a moderate utility cost at C=10" (accuracy falls 46.72% → 41.46% at C=10).
- [x] **Mean paired ΔAUC reported instead of a bound.** All "at most 0.004 AUC" statements replaced with the actual means: −0.0042 (σ=1.1) / −0.0014 (σ=0.3) at C=1 — in the abstract, Central Finding, contributions, §IV-F, §V-B, Tables VII/VIII, conclusion 1, and limitations.
- [x] **Statistical wording fixed.** Non-overlapping seed standard deviations explicitly labeled a descriptive comparison, not a significance test.
- [x] **Tie-corrected Mann–Whitney check included and independently reproduced.** All 132 non-duplicate tests recomputed with `scipy.stats.mannwhitneyu(method="asymptotic")` (tie-corrected): **96/132 two-sided and 101/132 one-sided BH verdicts — zero changes**; noted in §III-C.
- [x] **Related work expanded.** Rubio-Jornet et al. (IEEE Access, vol. 14, pp. 134654–134668, 2026, doi:10.1109/ACCESS.2026.3728159) and Panesar et al. (Mach. Learn. Knowl. Extr., vol. 8, no. 10, Art. 320, 2026, doi:10.3390/make8100320) verified and cited; the sensor study is positioned as a contrasting result.
- [x] **AI-use disclosure added** as an Acknowledgment (IEEE's required location for AI-generated-text disclosure): AI agent (GLM via OpenCode) assisted code, experiments, analysis, and typesetting; author directed, verified, and approved. **Wording needs your sign-off.**
- [x] **Deployment-grade disclaimer added** in §III-C and README: seeded runs and released diagnostics support research verification only; production requires `secure_mode=True`, determinism audits, and formal privacy review.
- [x] **Author block.** Still `[MISSING: …]` placeholders — **needs your details before pushing**.

## Revision 3 (final round) — additional changes

- [x] **Retitled** to *Disentangling Gradient Clipping and Gaussian Noise in DP-SGD: An Empirical Study of Membership Inference Risk* — in `main.tex`, `\pdfinfo`, `PAPER.md`, `README.md`, and `CITATION.cff`.
- [x] **Documentation synchronized.** `PAPER.md`: PRV accountant, rebuilt 10-row MNIST table (0.4898 baseline), 0.33 arithmetic, Related Work, new §4.6 Control Experiments, regime-dependent matrix, rewritten Limitations/Conclusion, deployment caveat. `README.md`: regime-dependent claims throughout, descriptive-comparison wording, software citation replacing the nonexistent arXiv preprint. `CITATION.cff`: retitled.
- [x] **Causal-mediation overclaim removed** — "closely associated with" / "accompanies" language; Table VII/VIII column "Governs" → "Associated With".
- [x] **C=10, σ=0.3 accuracy wording corrected** (falls 46.72% → 41.46%).
- [x] **Mean paired ΔAUC (−0.0042 / −0.0014) replaces "at most 0.004" everywhere.**
- [x] **Statistical wording fixed** — non-overlapping seed SDs labeled a descriptive comparison, not a significance test.
- [x] **Tie-corrected Mann–Whitney check independently reproduced** (96/132 two-sided, 101/132 one-sided; zero verdict changes) and noted in §III-C.
- [x] **Related work expanded** with verified Rubio-Jornet et al. (IEEE Access 2026) and Panesar et al. (MAKE 2026); the sensor study positioned as contrasting.
- [x] **AI-use disclosure** added as an Acknowledgment — wording awaiting author sign-off.
- [x] **Deployment-grade disclaimer** added in §III-C and README.
- [x] **14 references, 14 pages, clean compile, 28/28 tests pass.**

## Round 4 (final pre-merge)

- [x] **Merged `main`** into the branch (README citation fix; conflict resolved in favor of the revised software + preprint BibTeX, which supersedes it).
- [x] **Causal-mediation phrasing removed**: "driven entirely by" ? "coincides with"; "gap-mediation interpretation" ? "gap?AUC association"; all "operate(s) through optimization" claims ? "accompanied by optimization-level changes", with the explicit statement that the design establishes association, not the causal pathway.
- [x] **"Provably disrupts" and "completely blind" removed** (?VII-B and README/PAPER counterparts).
- [x] **22 experimental configurations distinguished from 66 trained models**; noise scoped to C = 1.0 (the only bound where noise was evaluated alongside clipping).
- [x] **Rubio-Jornet et al. clipping-only observation acknowledged** in Related Work (verified from their published abstract: "gradient clipping alone, with no noise added, already accounts for this entire empirical gain").
- [x] **CI added** (`.github/workflows/ci.yml`): 28-test pipeline suite, tie-corrected FDR verification (exits nonzero on any verdict change), and LaTeX build + font check; all three jobs pass locally.
- [x] Clean compile (14 pages), 28/28 tests, tie-corrected verification PASS.

## Before making the package public

1. ~~Author block~~ **Finalized: single author, Srinjay Panja, Independent Researcher** (email srinjay@srinjaypanja.dev; code link in the \thanks{...} footnote). No [MISSING] placeholders remain.
2. ~~AI-use disclosure~~ **Finalized per the author**: ChatGPT (OpenAI) and GLM (via OpenCode) are both credited in the Acknowledgment.
3. ~~Push approval~~ **Granted**: branch pushed and PR opened. Optional next step: arXiv/TechRxiv timestamp posting.
