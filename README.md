# Disentangling Gradient Clipping and Gaussian Noise in DP-SGD: An Empirical Study of Membership Inference Risk

How much of the change in a membership inference attack comes from clipping gradients, and how much comes from adding Gaussian noise? This study compares 22 CIFAR-10 training configurations across three seeds using PyTorch and Opacus. An earlier single-seed MNIST experiment supplies a secondary comparison.

**[Read the six-page conference draft](ieee/main.pdf)** · [LaTeX](ieee/main.tex) · [References](ieee/references.bib) · [Reproduction and submission checklist](ieee/FINAL_CHECKLIST.md)

The 29 December 2026 draft uses the IEEE conference format. It has not been peer reviewed. The [earlier Markdown manuscript](PAPER.md) preserves the historical analysis. Use the PDF for current results, interpretation and contributions.

## Table of Contents

- [Research Paper](#research-paper)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Model Architectures](#model-architectures)
- [Experimental Results](#experimental-results)
  - [Matched comparisons](#matched-comparisons)
  - [Score ties and statistical checks](#score-ties-and-statistical-checks)
  - [MNIST comparison](#mnist-comparison)
- [Limitations & Future Work](#limitations--future-work)
- [Checkpoint Format](#checkpoint-format)
- [Research Objectives & Roadmap](#research-objectives--roadmap)
- [Citation](#citation)
- [License](#license)

---

## Research Paper

The manuscript lists Karthi B S, Srinjay Panja (Research Lead), Sujan V M, Tejash K and Vinay Kumar T, in that order.

With Poisson sampling held fixed, clipping alone at C = 1 reduced mean loss attack AUC from **0.8593 to 0.5230**. Mean test accuracy fell from **50.71% to 38.85%**. Adding noise at this bound changed the mean AUC by −0.0014 at σ = 0.3 and −0.0042 at σ = 1.1. The results varied substantially at larger clipping bounds.

To verify the tables from the saved scores, run these commands in the repository root after installing the dependencies. The checks run on CPU and leave the archived results unchanged.

```bash
python ieee/conference_results.py --check
python ieee/verify_statistical_sensitivity.py
python ieee/verify_accounting.py
```

See the [build instructions](ieee/FINAL_CHECKLIST.md) for the author and anonymous review PDFs and the scripts that generate the three vector figures.

---

## Repository Structure

```text
dp-sgd/
├── README.md
├── PAPER.md                            # Earlier Markdown manuscript (historical reference)
├── ieee/                                # Manuscript, figures, generated table rows and verification scripts
├── config.py                           # Central configuration (hyperparameters, DP settings, paths)
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── dataset.py                      # Original MNIST loaders (legacy, kept for compatibility)
│   ├── data_split.py                   # Dispatcher: routes to MNIST or CIFAR-10 subsampled splits, saves member indices
│   ├── model.py                        # SampleCNN (MNIST), CifarCNN (CIFAR-10), get_model() dispatcher
│   ├── evaluate.py                     # Model evaluation (loss & accuracy)
│   ├── utils.py                        # Seeding & device detection
│   ├── train_baseline.py               # Standard SGD baseline training
│   ├── train_dp.py                     # DP-SGD training with Opacus PrivacyEngine
│   ├── sweep_epsilon.py                # Multi-noise-multiplier sweep with checkpointing
│   ├── sweep_clipping.py               # Multi-seed gradient clipping sweep (sigma=0.0) with binding diagnostics
│   ├── evaluate_multisignal.py         # Multi-signal MIA evaluator (loss, confidence, mentr) with 90-test BH-FDR family
│   ├── sweep_controls.py               # Controls: matched Poisson-sampling unclipped baseline + DP noise at relaxed C
│   ├── evaluate_controls.py            # Control MIA evaluation: paired per-seed deltas + expanded 132-test FDR family
│   ├── recompute_fdr_family.py         # Re-derives the 90-test BH-FDR family on archived results (no re-scoring)
│   ├── verify_checkpoints.py           # Checkpoint loading verification
│   ├── threshold_attack.py             # Pluggable multi-signal MIA scoring & ROC/AUC computation
│   ├── plot_curves.py                  # Privacy-utility curve plotting
│   ├── plot_mia_curves.py              # MIA AUC and ROC curve plotting
│   ├── plot_clipping.py                # Dual-axis utility vs MIA attack AUC plot for clipping sweep
│   └── plot_multisignal.py             # Multi-signal AUC vs epsilon, clipping norm, & ROC curves
├── experiments/
│   ├── mnist/
│   │   ├── checkpoints/
│   │   ├── splits/
│   │   └── results/
│   └── cifar10/
│       ├── checkpoints/
│       ├── splits/
│       └── results/
└── tests/
    └── test_pipeline.py                # Pipeline tests
```

Output paths are dataset-scoped: all checkpoints, splits, and results go under `experiments/{dataset}/`. Checkpoint naming convention: `baseline_seed{N}.pt` for baselines, `dp_nm_{sigma}_seed{N}.pt` for DP-SGD models.

---

## Quick Start

### Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

The pinned dependencies include PyTorch, torchvision, Opacus, NumPy, Matplotlib, SciPy, scikit-learn and pytest.

### Run Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

### Full Pipeline

The following commands target CIFAR-10 under the checked-in configuration. The paper scripts include regression checks for the original archive, and new training runs may produce different results. Use a clean working copy for new training runs so that regenerated outputs stay separate from the archive. The earlier MNIST experiment used a different training size and epoch count.

```bash
# 1. Epsilon Sweep: Multi-seed training + checkpointing across seeds 42, 43, 44
python -m src.sweep_epsilon --seeds 42 43 44    # Multi-seed sweep across 3 seeds (re-uses existing checkpoints)
# (For a quick single-seed run with seed 42 default: python -m src.sweep_epsilon)

# 2. Checkpoint Verification: Validate weight integrity and accuracy match
python -m src.verify_checkpoints                # Validates checkpoints against the sweep manifest

# 3. Gradient Clipping Ablation: Multi-seed pure clipping (sigma=0.0) across seeds 42, 43, 44
python -m src.sweep_clipping --seeds 42 43 44   # 15-run clipping sweep (C in {0.5, 1, 5, 10, 50})

# 4. Multi-Signal MIA Evaluation: Evaluate loss, confidence, and mentr with BH-FDR correction across all 45 checkpoints
python -m src.evaluate_multisignal              # Outputs experiments/cifar10/results/multisignal_attack.json

# 5. Original sweep visualizations
python -m src.plot_curves                       # Privacy-utility curve (with multi-seed error bars)
python -m src.plot_mia_curves                   # Single-signal MIA AUC (bootstrap CI band), ROC curves
python -m src.plot_clipping                     # Dual-axis utility vs. attack AUC plot for clipping sweep
python -m src.plot_multisignal                  # Multi-signal AUC vs epsilon, clipping norm, & ROC curves

# 6. Matched baseline and relaxed-bound controls
python -m src.sweep_controls                    # 21 runs: matched Poisson unclipped baseline + nm in {0.3,1.1} x C in {5,10,50}
python -m src.evaluate_controls                 # Multi-signal MIA + paired per-seed deltas + expanded 132-test FDR family

# 7. Rebuild conference outputs for the exact archived design
python ieee/conference_results.py
```

---

## Configuration

All parameters are defined in [`config.py`](config.py):

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `DATASET` | `"cifar10"` | Active dataset (`"mnist"` or `"cifar10"`) |
| `SEED` | `42` | Global random seed |
| `N_TRAIN` | `5000` | Subsampled training set size |
| `EPOCHS` | `50` | Training epochs per model |
| `BATCH_SIZE` | `64` | Training batch size |
| `TEST_BATCH_SIZE` | `1000` | Evaluation batch size |
| `LR` | `0.05` | SGD learning rate |
| `MOMENTUM` | `0.0` | SGD momentum (0.0 for clean DP clipping baseline) |
| `MAX_GRAD_NORM` | `1.0` | Per-sample gradient clipping bound (C) |
| `NOISE_MULTIPLIER` | `1.1` | Default Gaussian noise multiplier (sigma) |
| `DELTA` | `1e-5` | Target DP failure probability (delta) |
| `MNIST_MEAN / STD` | `0.1307 / 0.3081` | MNIST channel normalization |
| `CIFAR10_MEAN` | `[0.4914, 0.4822, 0.4465]` | CIFAR-10 per-channel mean |
| `CIFAR10_STD` | `[0.2470, 0.2435, 0.2616]` | CIFAR-10 per-channel std |

Noise multipliers swept: `[0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.0, 3.0, 5.0]`

---

## Model Architectures

Both architectures are BatchNorm-free and pass the Opacus `ModuleValidator` for per-sample gradient computation.

**SampleCNN** (MNIST, 28x28x1):
`Conv2d(1,16,3,pad=1) -> ReLU -> MaxPool2d(2) -> Conv2d(16,32,3,pad=1) -> ReLU -> MaxPool2d(2) -> Flatten -> Linear(32*7*7,128) -> ReLU -> Linear(128,10)`

**CifarCNN** (CIFAR-10, 32x32x3):
`Conv2d(3,32,3,pad=1) -> ReLU -> Conv2d(32,32,3,pad=1) -> ReLU -> MaxPool2d(2) -> Conv2d(32,64,3,pad=1) -> ReLU -> Conv2d(64,64,3,pad=1) -> ReLU -> MaxPool2d(2) -> Flatten -> Linear(64*8*8,256) -> ReLU -> Linear(256,10)`

The `get_model()` dispatcher in `src/model.py` selects the architecture based on the active dataset. Checkpoints unwrap the Opacus `GradSampleModule` wrapper (`model._module.state_dict()`) so saved weights load directly into clean PyTorch models without Opacus runtime dependencies.

---

## Experimental Results

### Matched comparisons

For each CIFAR-10 seed (42, 43, 44), the models train for 50 epochs on 5,000 members. The attack uses those members and 5,000 sampled test images. Test accuracy uses all 10,000 test images. The reported gap subtracts accuracy on the sampled nonmembers from member accuracy.

The original 45 models and 21 additional controls form one 66-model analysis. The Poisson baseline uses a bound of 10⁹ and no noise. It matches the sampling and optimizer normalization of the clipped models. The separate shuffled baseline gave mean attack AUC 0.8578 and mean accuracy 51.13%.

| Clipping bound | Noise multiplier | Test accuracy | Loss AUC | Change in accuracy (pp) | Change in AUC |
| --- | --- | --- | --- | --- | --- |
| Effectively unclipped, Poisson | 0 | 50.71% | 0.8593 | — | — |
| 1 | 0 | 38.85% | 0.5230 | −11.86 | −0.3363 |
| 1 | 0.3 | 38.76% | 0.5216 | −0.09 | −0.0014 |
| 1 | 1.1 | 38.31% | 0.5188 | −0.53 | −0.0042 |
| 5 | 0.3 | 46.67% | 0.5835 | +1.34 | −0.0362 |
| 5 | 1.1 | 19.72% | 0.5113 | −25.62 | −0.1084 |
| 10 | 0.3 | 41.46% | 0.5715 | −5.26 | −0.2066 |
| 10 | 1.1 | 9.96% | 0.4999 | −36.76 | −0.2781 |
| 50 | 0.3 | 10.02% | 0.5009 | −39.92 | −0.3411 |
| 50 | 1.1 | 10.03% | 0.5029 | −39.91 | −0.3392 |

The clipping-only row compares C = 1 with the Poisson baseline. Each noisy row compares against clipping alone at the same bound. Differences use the unrounded per-seed values. Table I of the [paper](ieee/main.pdf) reports all 22 configurations and Table III reports the paired changes with conditional intervals.

- At C = 5, σ = 0.3, accuracy rose by 2.31, 1.38 and 0.32 percentage points across the three seeds. This setting had a large privacy budget of ε = 193.50 at δ = 10⁻⁵.
- Changing C also changes the standard deviation σC of the perturbation to the gradient sum. At C = 50, both noisy configurations produced near-chance classification accuracy.
- The Spearman correlation between the gap and loss AUC over the 22 configuration means was 0.9853. Both metrics use the same evaluation examples. This association alone cannot establish a causal mechanism.

[Clipping and noise](ieee/figures/bounds.pdf) · [Generalization gap](ieee/figures/gap.pdf) · [Tied scores at low false positive rates](ieee/figures/ties.pdf)

### Score ties and statistical checks

- **Low false positive rates.** On the Poisson baseline the first nonempty threshold gave 7.86–8.36% false positives. Linear interpolation gave a mean true positive rate of 3.20% at 1% false positives. A deterministic cutoff on the stored loss scores detected no members at or below that limit. The shuffled baseline gave 3.11% and 0%, respectively. The zeros reflect score ties.
- **Numerical precision.** At C = 1, σ = 5, the confidence floor of 10⁻¹² tied 8,658 of 15,000 member scores and 8,689 of 15,000 nonmember scores. Applying this floor to the log scores reproduced the confidence AUC in each seed.
- **Multiple testing.** The 132-test family uses loss and modified entropy for 66 models. Confidence serves as a numerical check. Tie-corrected Mann–Whitney tests at q = 0.05 gave 96 two-sided and 101 one-sided rejections after BH correction. BY gave 82 and 91. These tests assess within-model member versus nonmember separation. The original 90-test analysis remains in the archive.
- **Uncertainty.** Seed standard deviations use divisor three. The post hoc paired bootstrap shares image weights across conditions and seeds in 4,000 replicates. Its intervals describe evaluation variability for the fixed trained models. A separate rerun at C = 1, σ = 0, seed 42 yielded 36.10% accuracy versus the archived 37.66%. This illustrates training variability outside those intervals.
- **Accounting.** Opacus PRV uses 3,900 steps, sampling probability 1/78 and δ = 10⁻⁵. The verification script checks 21 recorded control histories and the 45 finite single-model budgets. Clipping alone has no finite budget here. Releasing seeds, membership indices, scores or multiple models falls outside the single-model guarantee.

### MNIST comparison

The [earlier five-epoch evaluation](experiments/mnist/results/result_initial_without_splitting/threshold_attack.json) used seed 42, 10,000 members and 10,000 nonmembers. The baseline reached 99.05% accuracy with loss AUC 0.4898. Nine noisy settings gave AUCs of 0.4895–0.4930. There was no clipping-only condition. The historical MNIST schedule has less complete accounting metadata, so the conference draft reports empirical results only for this comparison.

## Limitations & Future Work

Global thresholds may miss signals that attacks with per-example calibration, such as LiRA or RMIA, could detect. The main results concern one CNN trained on small CIFAR-10 subsets. Future work should vary the model, repeat training, use independently calibrated thresholds and compare with nonprivate controls tuned for similar utility. A low attack AUC alone cannot certify privacy.

The [original sweep](experiments/cifar10/results/multisignal_attack.json), [additional controls](experiments/cifar10/results/controls_attack.json), [per-example scores](experiments/cifar10/results/mia_scores/) and [historical walkthrough](https://github.com/Bucke200/DP-SGD/blob/2739121f313b92fd164307eff7e313fde29c127c/README.md#experimental-results) remain available. Earlier plots and fits reflect their original subsets and assumptions.

---

## Checkpoint Format

A typical checkpoint stores model weights and metadata for evaluation. The exact fields vary by experiment.

```python
{
    "model_state_dict": ...,
    "model_type": "baseline" | "dp-sgd" | "poisson-baseline",
    "epsilon": float | "inf" | None,
    "epsilon_note": str | None,
    "delta": 1e-5 | None,
    "noise_multiplier": float,
    "max_grad_norm": float,
    "epochs": int,
    "batch_size": int,
    "learning_rate": float,
    "seed": int,
    "test_accuracy": float,
    "test_loss": float,
    "training_time_sec": float,
    "clipping_diagnostics": dict | None,
}
```

Weights load directly into the appropriate model class (`SampleCNN` or `CifarCNN`) without Opacus dependencies. Use `src/verify_checkpoints.py` to validate checkpoint integrity and accuracy match.

---

## Research Objectives & Roadmap

- [x] **Objective 1**: DP-SGD baseline implementation and Opacus verification (MNIST + CIFAR-10)
- [x] **Objective 2**: Multi-epsilon privacy sweep with model checkpointing (MNIST + multi-seed CIFAR-10 across seeds 42–44 with bootstrap CIs)
- [x] **Objective 3**: Threshold Membership Inference Attack (MIA) framework and empirical evaluation (MNIST + CIFAR-10)
- [x] **Objective 4**: Privacy–Utility–Security tradeoff analysis and multi-seed gradient clipping ablation ($C \in \{0.5, 1, 5, 10, 50\}$, seeds 42–44)
- [ ] **Objective 5 (Next Steps)**: Shadow model MIA and Likelihood Ratio Attack (LiRA) framework to probe subtle clipping vs noise representations

### Planned Extensions
- [x] **Clipping-norm sweep**: $C \in \{0.5, 1, 5, 10, 50\}$ at $\sigma=0$ to isolate clipping dynamics
- [x] **Multi-seed validation**: 3 seeds across both epsilon sweep (10 conditions, 30 checkpoints) and clipping configurations for statistical confidence intervals
- [ ] **Shadow model attack**: Train shadow models to learn non-linear decision boundaries
- [ ] **LiRA**: Likelihood Ratio Attack across per-sample out-of-bag models

---

## Citation

Cite the software for the implementation and the manuscript for the findings.

```bibtex
@software{panja2026dpsgd,
  title       = {DP-SGD: Disentangling Gradient Clipping and Gaussian Noise in DP-SGD (code and experiments)},
  author      = {Panja, Srinjay},
  year        = {2026},
  url         = {https://github.com/Bucke200/DP-SGD},
  license     = {MIT}
}

@misc{panja2026dpsgdpreprint,
  title        = {Disentangling Gradient Clipping and Gaussian Noise in DP-SGD: An Empirical Study of Membership Inference Risk},
  author       = {{Karthi B S} and Panja, Srinjay and {Sujan V M} and {Tejash K} and {Vinay Kumar T}},
  year         = {2026},
  howpublished = {Research manuscript, not peer reviewed. Compiled IEEE conference-format PDF available in this repository at \texttt{ieee/main.pdf}},
  url          = {https://github.com/Bucke200/DP-SGD}
}
```

> This draft has no acceptance or publication status. Check the target conference rules before submission.

---

## License

This project is licensed under the [MIT License](LICENSE) - see the [`LICENSE`](LICENSE) file for details.
