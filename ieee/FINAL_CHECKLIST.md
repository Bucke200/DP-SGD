# Conference-format manuscript revision (December 29, 2026)

- [x] IEEEtran conference, US Letter, 13 pages; author order and contribution statement updated.
- [x] Corrected MNIST architecture and loss AUC rounding; clarified the PRV accountant, Poisson expected batch size and scope of model-output accounting.
- [x] Clarified attack direction, low-FPR interpolation, bootstrap resampling, dependence, ties and uncertainty. Removed unsupported causal and immunity claims.
- [x] Expanded references to 18, including dataset citations, BY correction and RMIA.
- [x] Recomputed all 198 archived CIFAR-10 AUCs; maximum absolute difference 1.11e-16.
- [x] Tie-corrected BH-FDR: 96/132 two-sided, 101/132 one-sided; no archived verdict changes. BY sensitivity: 82/132 and 91/132.
- [x] Local LaTeX compilation clean; fonts embedded; no Type 3 fonts.
- [x] Existing training results, checkpoints and evaluation data unchanged.

## Reproduce

From the repository root, run `python ieee/verify_statistical_sensitivity.py`. From `ieee/`, run pdflatex, bibtex, then pdflatex twice on main. The CI workflow verifies the pipeline, recomputes BH/BY sensitivity, and compiles the PDF.

## Before conference submission

- [ ] Confirm venue, template, page limit, anonymity rules, publisher, fees and presentation requirements.
- [ ] Confirm all authors approve the final manuscript, roles and order; confirm corresponding author and any required declarations.
- [ ] Check venue policy on public drafts/repository links and use the required PDF validator.

This is a reviewed research draft, not a confirmed venue-specific submission or accepted publication.
