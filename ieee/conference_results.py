"""Rebuild the conference tables and vector figures from archived scores.

Run from the repository root with python ieee/conference_results.py. No GPU, model
loading, dataset download, or retraining is needed. --check compares the
generated table rows with the checked-in rows, without writing files.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "experiments" / "cifar10"
RESULTS = DATA / "results"
SEEDS = (42, 43, 44)
N = 5000
POISSON = "poisson_unclipped"
CLIP = [f"clip_{c:.2f}" for c in (.5, 1, 5, 10, 50)]
NOISE = [f"nm_{s:.2f}" for s in (.3, .5, .7, .9, 1.1, 1.5, 2, 3, 5)]
RELAXED = [f"nm_{s:.2f}_C_{c:.2f}" for c in (5, 10, 50) for s in (.3, 1.1)]
GROUPS = [["baseline", POISSON], CLIP, NOISE, RELAXED]
KEYS = sum(GROUPS, [])
COMPARISONS = [(POISSON, CLIP[1])] + [
    (f"clip_{c:.2f}", f"nm_{s:.2f}" + (f"_C_{c:.2f}" if c != 1 else ""))
    for c in (1, 5, 10, 50) for s in (.3, 1.1)
]


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def metrics(m, n):
    """Grouped empirical ROC, with exactly one vertex per distinct score."""
    assert m.shape == n.shape == (N,)
    values, inv = np.unique(np.r_[m, n], return_inverse=True)
    assert np.isfinite(values).all()
    counts = lambda ids: np.bincount(ids, minlength=len(values))[::-1]
    tp = np.r_[0, counts(inv[:N]).cumsum()] / N
    fp = np.r_[0, counts(inv[N:]).cumsum()] / N
    # Float64 arrays store the original float32 scores, including ties.
    auc = (stats.rankdata(np.r_[m, n])[:N].sum() - N * (N + 1) / 2) / N**2
    interpolated = np.interp(.01, fp, tp)
    deterministic = tp[fp <= .01].max()
    # Independent check using the 51st-highest nonmember and a strict cutoff.
    assert deterministic == np.mean(m > np.sort(n)[-51])
    return auc, interpolated, deterministic, fp[1], tp[1]


def evaluate():
    runs, scores, tests = {}, {}, {}
    for file in ("multisignal_attack.json", "controls_attack.json"):
        data = read(file)
        stems = {(r["config_key"], r["seed"]): r["stem"]
                 for r in data["runs"] if r["signal"] == "loss"}
        for row in data["checkpoints"]:
            pair = row["config_key"], row["seed"]
            assert pair not in runs
            with np.load(RESULTS / "mia_scores" / (stems[pair] + ".npz")) as z:
                arr = {name: z[name] for name in z.files}
            for signal in ("loss", "confidence", "mentr"):
                m, n = arr["member_" + signal], arr["nonmember_" + signal]
                auc, tpr, det, f0, t0 = metrics(m, n)
                saved = row["signals"][signal]
                np.testing.assert_allclose(
                    [auc, tpr], [saved["attack_auc"], saved["tpr_at_1pct_fpr"]],
                    atol=1e-12, rtol=0)
                if signal == "loss":
                    row.update(auc=auc, interp=100*tpr, det=100*det,
                               first_fpr=100*f0, first_tpr=100*t0)
                    scores[pair] = m, n
                if signal == "mentr":
                    row["mentr"] = auc
                if signal != "confidence":
                    tests[pair, signal] = stats.mannwhitneyu(
                        m, n, method="asymptotic", alternative="two-sided").pvalue
            if pair[0] == "nm_5.00":
                log_floor = np.log(1e-12)
                capped = metrics(*(np.maximum(a, log_floor) for a in scores[pair]))
                assert abs(capped[0] - row["signals"]["confidence"]["attack_auc"]) < 1e-12
                for side in ("member", "nonmember"):
                    conf = arr[side + "_confidence"]
                    loss = arr[side + "_loss"]
                    np.testing.assert_array_equal(conf == 1, loss == 0)
                    np.testing.assert_array_equal(conf == float(np.float32(1e-12)),
                                                  loss <= log_floor)
                    row[side + "_floored"] = int(np.sum(loss <= log_floor))
            row["gap"] = 100 * row["generalization_gap"]
            runs[pair] = row
    assert set(runs) == {(k, s) for k in KEYS for s in SEEDS}
    assert len(tests) == 132
    adjusted = stats.false_discovery_control(list(tests.values()), method="bh")
    assert (adjusted <= .05).sum() == 96
    for ((pair, signal), p) in zip(tests, adjusted):
        if signal == "loss":
            runs[pair]["bh"] = int(p <= .05)
    return runs, scores


def identity_map():
    """Reconstruct the seeded, unshuffled order in threshold_attack.build_loaders."""
    all_ids = []
    for seed in SEEDS:
        path = DATA / "splits" / f"member_indices_n5000_seed{seed}"
        pool = np.load(path.with_suffix(".npy"))
        np.testing.assert_array_equal(pool, json.loads(path.with_suffix(".json").read_text()))
        assert len(np.unique(pool)) == N and pool.min() >= 0 and pool.max() < 50000
        rng = np.random.default_rng(seed)
        members = rng.choice(pool, size=N, replace=False)
        held_out = rng.choice(10000, size=N, replace=False)
        all_ids.append(np.r_[members, held_out + 50000])
    ids, index = np.unique(np.asarray(all_ids).ravel(), return_inverse=True)
    assert ((ids < 50000).sum(), (ids >= 50000).sum()) == (13551, 8721)
    return ids.size, index.reshape(3, 2*N)


def paired_intervals(scores):
    """Image-level Poisson bootstrap conditional on the archived models.

    Use the same multiplicity for all appearances of an image across seeds
    and conditions. Integrate ties by averaging strict and inclusive ranks.
    """
    size, index = identity_map()
    keys = list(dict.fromkeys(key for pair in COMPARISONS for key in pair))
    lookup = []
    for seed in SEEDS:
        seed_lookup = []
        for key in keys:
            m, n = scores[key, seed]
            order = np.argsort(n)
            lo = np.searchsorted(n[order], m, side="left")
            hi = np.searchsorted(n[order], m, side="right")
            assert abs((lo + hi).mean() / (2*N) - metrics(m, n)[0]) < 1e-12
            seed_lookup.append((order, lo, hi))
        lookup.append(seed_lookup)
    rng = np.random.default_rng(20261229)
    means = np.zeros((4000, len(keys)))
    for draw in means:
        weights = rng.poisson(1, size)
        for indices, params in zip(index, lookup):
            x, y = np.split(weights[indices], 2)
            denom = 2 * x.sum() * y.sum() * len(SEEDS)
            assert denom > 0
            for i, (order, lo, hi) in enumerate(params):
                counts = np.r_[0, y[order].cumsum()]
                draw[i] += (x @ (counts[lo] + counts[hi])) / denom
    return {pair: np.percentile(means[:, keys.index(pair[1])] -
                                means[:, keys.index(pair[0])], [2.5, 97.5])
            for pair in COMPARISONS}


def vector(runs, key, field):
    return np.array([runs[key, seed][field] for seed in SEEDS])


def generate_tables(runs, intervals):
    header = "% Generated by conference_results.py from the archived CIFAR-10 scores.\n"
    def tab(lines):
        return header + "\n".join(lines) + "\n"
    def row(*cells):
        return " & ".join(cells) + r" \\"
    def spread(v, digits):
        return rf"${v.mean():.{digits}f}\pm{v.std():.{digits}f}$"
    main = []
    for group in GROUPS:
        if main:
            main.append(r"\midrule")
        for key in group:
            r = runs[key, 42]
            v = lambda field: vector(runs, key, field)
            bound = {"baseline": "Shuffle", POISSON: "Poisson"}.get(key)
            if bound is None:
                bound = f"{r['clip_norm']:g}"
            s = r["noise_multiplier"]
            main.append(row(bound, f"{s:g}", f"{r['epsilon']:.2f}" if s else "---",
                            spread(v("test_accuracy"), 2), spread(v("gap"), 2),
                            spread(v("auc"), 4), f"{v('mentr').mean():.4f}",
                            f"{v('interp').mean():.2f}", f"{v('det').mean():.2f}",
                            str(v('bh').sum())))
    paired = []
    for i, (base, key) in enumerate(COMPARISONS):
        if i == 1:
            paired.append(r"\midrule")
        delta = lambda field: vector(runs, key, field) - vector(runs, base, field)
        r = runs[key, 42]
        auc = delta("auc")
        lo, hi = intervals[base, key]
        paired.append(row(f"{r['clip_norm']:g}", f"{r['noise_multiplier']:g}",
                          f"{r['clip_norm']*r['noise_multiplier']:g}",
                          f"${delta('test_accuracy').mean():+.2f}$",
                          *(f"${v:+.4f}$" for v in auc), spread(auc, 4),
                          rf"$[{lo:.5f},\,{hi:.5f}]$"))
    clip = read("clipping_sweep.json")
    diag = []
    for c in (.5, 1, 5, 10, 50):
        rows = [r for r in clip if r["clip_norm"] == c]
        assert sorted(r['seed'] for r in rows) == list(SEEDS)
        frac = lambda ep: np.mean([100*r["clipping_diagnostics"][ep]["clipped_fraction"]
                                  for r in rows])
        diag.append(row(f"{c:g}", f"{frac('epoch_1'):.1f}", f"{frac('epoch_50'):.1f}",
                        f"{np.mean([r['train_accuracy'] for r in rows]):.2f}",
                        f"{np.mean([r['train_loss'] for r in rows]):.4f}"))
    return {"grid": tab(main), "paired": tab(paired), "diagnostics": tab(diag)}


def report(runs):
    v = lambda key, field: vector(runs, key, field)
    for key in ("baseline", POISSON):
        print(key, "first FPR and TPR (%)", v(key, "first_fpr"), v(key, "first_tpr"))
    for field in ("member_floored", "nonmember_floored"):
        print(field, v("nm_5.00", field).sum(), "of", len(SEEDS)*N)
    means = lambda field: np.array([v(key, field).mean() for key in KEYS])
    print("Configuration-level gap vs AUC, Spearman rho:",
          stats.spearmanr(means("gap"), means("auc")).statistic)
    print("Largest absolute difference of mean AUCs, loss vs Mentr:",
          abs(means("auc") - means("mentr")).max())
    print("Accuracy changes at C=5, sigma=0.3 (pp):",
          v(RELAXED[0], "test_accuracy") - v(CLIP[2], "test_accuracy"))
    for key in (CLIP[3], RELAXED[0]):
        print(key, "accuracy and AUC", v(key, "test_accuracy"), v(key, "auc"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check table sources only")
    args = parser.parse_args()
    runs, scores = evaluate()
    report(runs)
    tables = generate_tables(runs, paired_intervals(scores))
    for name, contents in tables.items():
        path = HERE / (name + ".tex")
        if args.check:
            if path.read_text(encoding="utf-8") != contents:
                raise SystemExit(f"Out of date: {path.name}")
        else:
            path.write_text(contents, encoding="utf-8")
    print("Verified 198 AUCs and interpolated TPRs, and computed all 9 paired contrasts.")
    if not args.check:
        from conference_figures import draw
        draw(runs, vector)
