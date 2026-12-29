# Conference manuscript · 29 December 2026

The six-page IEEEtran draft uses US Letter paper and includes references. The named and anonymous versions use the same tables, figures and bibliography. The target venue is still open.

## Checks completed on the archived results

- [x] Recomputed the 198 CIFAR-10 AUCs and interpolated true positive rates from stored score vectors. Computed the best deterministic TPR at or below 1% FPR.
- [x] Verified the confidence floor at σ = 5 and the first attainable loss thresholds for both baselines.
- [x] Verified agreement between the JSON and NumPy member indices and reconstructed the seeded order of nonmembers.
- [x] Recomputed nine paired AUC differences with 4,000 shared-image Poisson bootstrap replicates. The intervals condition on the archived models.
- [x] Reproduced tie-corrected BH counts of 96/132 two-sided and 101/132 one-sided. BY retained 82/132 and 91/132.
- [x] Checked 21 control histories and replayed all 45 finite CIFAR-10 budgets with the Opacus 1.6.0 PRV accountant at δ = 10⁻⁵.
- [x] Retained the original training code, checkpoints, scores and splits. The manuscript revision used the archive without retraining.
- [x] Built both PDFs with the full paper title in metadata, 18 references, embedded fonts and no overfull boxes or unresolved citations.

## Reproduce the reported values

From the repository root, with the dependencies in [requirements.txt](../requirements.txt) installed, run the following commands.

```bash
python ieee/conference_results.py --check
python ieee/verify_statistical_sensitivity.py
python ieee/verify_accounting.py
```

The first command reads the two CIFAR-10 evaluation JSON files, the stored scores, clipping diagnostics and split files. It verifies the scores against the archived AUCs and interpolated TPRs and compares all three generated table files with their saved versions. The other commands reproduce the sensitivity tests and the single-model privacy accounting. These checks require no GPU, model loading or dataset download.

To regenerate the table rows and plots, run `python ieee/conference_results.py`. This writes `grid.tex`, `diagnostics.tex`, `paired.tex` and three vector PDFs under `ieee/figures/` named `bounds.pdf`, `gap.pdf` and `ties.pdf`. The older illustrations and Markdown manuscript describe earlier analyses.

## Build the PDFs

Use a TeX installation with IEEEtran, BibTeX, microtype, booktabs and balance. The checked-in tables and plots allow both documents to compile without Python.

```bash
cd ieee
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error anonymous.tex
bibtex anonymous
pdflatex -halt-on-error anonymous.tex
pdflatex -halt-on-error anonymous.tex
```

Use `main.pdf` for author review. The separate `anonymous.pdf` omits author names, emails, affiliations, contributions and the repository URL. The shared source tree still contains identifying information. If the venue requires anonymous source or supplementary files, prepare a separate sanitized package and follow its policy for public preprints and repositories.

## Before submission

- [ ] Confirm the venue and track, page limit including references, paper size, required template, submission deadline and any PDF validation process.
- [ ] Select the appropriate review copy. Check the rules for anonymity, previous public drafts and AI assistance.
- [ ] Confirm the author order, names, affiliations, contact details, contribution statements and disclosure with all five authors. Designate a corresponding author if required.
- [ ] Confirm the code link resolves to the reviewed revision wherever a public link is permitted.
- [ ] Review the exact upload preview and any required forms. No submission or acceptance is implied.
