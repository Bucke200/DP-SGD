# Final Checklist — IEEE Preprint Package (Revision 2)

**Manuscript:** `ieee/main.tex` · **Bibliography:** `ieee/references.bib` (12 entries) · **Figures:** `ieee/figures/fig1`–`fig6` (vector PDFs) · **Compiled PDF:** `ieee/main.pdf`
**Class:** `\documentclass[journal,letterpaper]{IEEEtran}` (generic IEEE journal, per the author's selection) · **Route:** GitHub preprint — **not submitted for peer review, not an IEEE-published paper**
**Compiled:** 13 pages, 612 × 792 pt (US Letter), zero errors, zero overfull boxes · **Tests:** 28/28 pass · **Environment:** pinned in `requirements.txt`

- [x] **IEEEtran journal class, two-column, US Letter, untouched margins.** 10 pt Times, default margins, no page numbers/headers/footers, `\pdfinfo` title/author set.
- [x] **Page limit.** N/A — preprint, no venue limit. 13 pages.
- [x] **Abstract within word limit, no citations or displayed equations.** **238 words**, one paragraph; acronyms (DP-SGD, MIA) defined; parameter symbols inline only.
- [x] **Index Terms present.** Five, alphabetical: differential privacy; membership inference attacks; privacy–utility trade-off; stochastic gradient descent; underfitting.
- [x] **Roman numeral sections, lettered subsections, 1)/2) sub-subsections.** I–VIII; new §I Related Work and §IV-F Control Experiments; References unnumbered. No Acknowledgment exists in the source; none added.
- [x] **Fig. captions below, TABLE captions above, all cited in text in order.** Figs. 1–6, Tables I–X.
- [x] **Equations numbered and referenced consistently.** (1)–(7), right-aligned, punctuated; (1) and (2) referenced in §V-B.
- [x] **References in IEEE style, numbered by first citation, none uncited, none fabricated.** 12 entries; DOIs Crossref-verified; two source author-list errors corrected (Opacus; Song); Baluta cited via its published CCS 2022 version; Gopi from NeurIPS 2021 proceedings.
- [x] **Acronyms defined at first use.** DP-SGD, MIA, AUC, Mentr, BH-FDR, TPR, FPR, ROC, RDP, PRV, DP, GPU, ReLU, SGD, LiRA, CI.
- [x] **Anonymized.** N/A — preprint with visible authorship; "Preprint. Not submitted for peer review." footnote on page 1.
- [x] **All fonts embedded, no Type 3.** `pdffonts`: Type 1 + CID TrueType, all `emb yes`, zero Type 3. `pdfinfo`: letter, PDF 1.5.
- [x] **Compiles with zero errors and no overfull boxes.** Full `pdflatex → bibtex → pdflatex → pdflatex` sequence clean; no undefined citations/references.

## Revision-specific items (external review)

- [x] **Accountant corrected:** §II-A now states the PRV accountant (Opacus default), cites Gopi et al., and labels all ε as PRV; verified numerically against archived ε.
- [x] **MNIST Table I rebuilt** from the archived full-MNIST experiment (baseline loss AUC 0.4898, not 0.498); narrative 0.491 ± 0.001.
- [x] **Arithmetic corrected:** 0.32 → 0.33 AUC swing; 0.336 → 0.33 points; 0.34-point statements verified (0.3362).
- [x] **Controls run and integrated:** 21 runs — matched Poisson-sampling unclipped baseline (AUC 0.8593 vs 0.8578 shuffled; sampling artifact excluded) and noise at C ∈ {5,10,50} (paired ΔAUC −0.036 to −0.341, regime-dependent). Tables IX/X, Fig. 6, §IV-F.
- [x] **Matched control matches gradient normalization, sampling, seeds, optimizer, and steps** (C=10⁹ no-op clip, zero noise, constant expected-batch-size normalization, 78 steps/epoch, 3,900 total).
- [x] **Sampling rate, step count, and accountant history logged per run** (q=1/78, 78 steps/epoch, 3,900 steps, batch 64.0 ± 8.1, PRV history in checkpoint metadata).
- [x] **Paired per-seed ΔAUC and ΔTPR@1%FPR reported** (Table X); overlapping CIs not used as equivalence evidence.
- [x] **FDR family recalculated for the expanded experiment** (132 tests: 99 → 96 two-sided, 103 → 101 one-sided) with the **original 90-test analysis retained separately** (multisignal_attack.json aggregates bit-identical; summary fields only).
- [x] **Conclusions conditional** on architecture, dataset, training regime, and threat model; explicit statement that clipping does not substitute for formal (ε,δ) DP.
- [x] **Abstract and conclusions driven by the new results** (regime-dependent mechanism roles), not the original hypothesis.
- [x] **Dependencies pinned** (torch 2.6.0, opacus 1.6.0, numpy 2.2.4, scipy 1.15.2, scikit-learn 1.6.1, matplotlib 3.10.5, pytest 8.4.1; missing scipy added; unused importlib_metadata removed); 28/28 tests pass.
- [x] **Preprint policies checked.** IEEE permits posting pre-peer-review drafts to arXiv/TechRxiv/institutional or personal sites (not prior publication); after acceptance the posting must be replaced with the citation/DOI or accepted version + copyright notice.

## Before making the package public

1. Fill the `[MISSING: …]` author fields and confirm the author list.
2. Confirm the preprint route (GitHub release and/or arXiv/TechRxiv). **Nothing has been pushed or posted yet.**
3. Optionally add an Acknowledgment/funding statement.
