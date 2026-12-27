"""Generate IEEE-ready vector figures from the archived experiment results.

This script only re-plots existing result files (multisignal_attack.json and the
per-checkpoint MIA score archives).  It does not recompute or alter any metric.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.threshold_attack import auc_np, roc_curve_np  # noqa: E402

RESULTS = ROOT / "experiments" / "cifar10" / "results"
SCORES = RESULTS / "mia_scores"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# IEEE-friendly styling: Times-like serif, 8 pt body, thin rules.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.2,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "loss": "#0072B2",
    "confidence": "#E69F00",
    "mentr": "#009E73",
}
LABELS = {
    "loss": "Loss",
    "confidence": "Confidence",
    "mentr": "Mentr",
}
MARKERS = {"loss": "o", "confidence": "s", "mentr": "^"}

with open(RESULTS / "multisignal_attack.json", encoding="utf-8") as fh:
    DATA = json.load(fh)

AGG = DATA["aggregates"]


def epsilon_rows():
    rows = []
    for key, entry in AGG.items():
        if key.startswith("epsilon_") and key != "epsilon_baseline":
            rows.append(entry)
    return sorted(rows, key=lambda r: r["epsilon"])


def clipping_rows():
    rows = [entry for key, entry in AGG.items() if key.startswith("clipping_")]
    return sorted(rows, key=lambda r: r["clip_norm"])


def save(fig, name):
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"wrote {path}")


def fig_privacy_utility():
    rows = epsilon_rows()
    eps = np.array([r["epsilon"] for r in rows])
    acc = np.array([r["test_accuracy_mean"] for r in rows])
    std = np.array([r["test_accuracy_std"] for r in rows])
    base = AGG["epsilon_baseline"]["test_accuracy_mean"]

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    ax.errorbar(
        eps,
        acc,
        yerr=std,
        fmt="o-",
        color="#0072B2",
        ecolor="#0072B2",
        elinewidth=0.8,
        capsize=2,
        label="DP-SGD (mean $\\pm$ seed std)",
    )
    ax.axhline(
        base,
        color="#D55E00",
        linestyle="--",
        linewidth=1.0,
        label=f"Non-private baseline ({base:.2f}%)",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Privacy budget $\epsilon$ (log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlim(0.45, 320)
    ax.set_ylim(8, 56)
    ax.grid(True, which="major", linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig1_privacy_utility.pdf")


def fig_auc_vs_epsilon():
    rows = epsilon_rows()
    eps = np.array([r["epsilon"] for r in rows])
    base = AGG["epsilon_baseline"]["signals"]["loss"]["mean_auc"]
    base_hi = AGG["epsilon_baseline"]["signals"]["mentr"]["mean_auc"]

    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    for sig in ("loss", "confidence", "mentr"):
        y = np.array([r["signals"][sig]["mean_auc"] for r in rows])
        lo = np.array([r["signals"][sig]["ci_lower"] for r in rows])
        hi = np.array([r["signals"][sig]["ci_upper"] for r in rows])
        ax.errorbar(
            eps,
            y,
            yerr=[y - lo, hi - y],
            fmt=MARKERS[sig] + "-",
            color=COLORS[sig],
            ecolor=COLORS[sig],
            elinewidth=0.7,
            capsize=1.8,
            alpha=0.95,
            label=LABELS[sig],
        )
    ax.axhline(0.50, color="0.35", linestyle="--", linewidth=0.9, label="Random guess")
    ax.axhline(
        base,
        color="#D55E00",
        linestyle=":",
        linewidth=1.0,
        label=f"Non-private baseline ({base:.4f}\u2013{base_hi:.4f})",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Privacy budget $\epsilon$ (log scale)")
    ax.set_ylabel("Attack AUC")
    ax.set_xlim(0.45, 320)
    ax.set_ylim(0.47, 0.885)
    ax.grid(True, which="major", linestyle="--")
    ax.legend(loc="center right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig2_auc_vs_epsilon.pdf")


def fig_auc_vs_clip():
    rows = clipping_rows()
    c = np.array([r["clip_norm"] for r in rows])
    base = AGG["epsilon_baseline"]["signals"]["loss"]["mean_auc"]

    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    for sig in ("loss", "confidence", "mentr"):
        y = np.array([r["signals"][sig]["mean_auc"] for r in rows])
        lo = np.array([r["signals"][sig]["ci_lower"] for r in rows])
        hi = np.array([r["signals"][sig]["ci_upper"] for r in rows])
        ax.errorbar(
            c,
            y,
            yerr=[y - lo, hi - y],
            fmt=MARKERS[sig] + "-",
            color=COLORS[sig],
            ecolor=COLORS[sig],
            elinewidth=0.7,
            capsize=1.8,
            alpha=0.95,
            label=LABELS[sig],
        )
    ax.axhline(0.50, color="0.35", linestyle="--", linewidth=0.9, label="Random guess")
    ax.axhline(
        base,
        color="#D55E00",
        linestyle=":",
        linewidth=1.0,
        label=f"Non-private baseline ({base:.4f})",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Clipping norm $C$ (log scale)")
    ax.set_ylabel("Attack AUC")
    ax.set_xlim(0.38, 75)
    ax.set_ylim(0.47, 0.885)
    ax.grid(True, which="major", linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig3_auc_vs_clip.pdf")


def _pooled_roc(stems):
    pooled = {
        sig: {"member": [], "nonmember": []}
        for sig in ("loss", "confidence", "mentr")
    }
    for stem in stems:
        path = SCORES / f"{stem}.npz"
        data = np.load(path)
        for sig in pooled:
            pooled[sig]["member"].append(data[f"member_{sig}"])
            pooled[sig]["nonmember"].append(data[f"nonmember_{sig}"])
    out = {}
    for sig, parts in pooled.items():
        member = np.concatenate(parts["member"])
        nonmember = np.concatenate(parts["nonmember"])
        y = np.r_[np.ones_like(member), np.zeros_like(nonmember)]
        scores = np.r_[member, nonmember]
        fpr, tpr, _ = roc_curve_np(y, scores)
        out[sig] = (fpr, tpr, auc_np(fpr, tpr))
    return out


def fig_roc():
    configs = [
        ("Non-private baseline", ["baseline_seed42", "baseline_seed43", "baseline_seed44"], "-"),
        (
            "Clip-only ($C=1.0$, $\\sigma=0.0$)",
            ["clip_1.00_nm_0.00_seed42", "clip_1.00_nm_0.00_seed43", "clip_1.00_nm_0.00_seed44"],
            "--",
        ),
        (
            "Full DP-SGD ($C=1.0$, $\\sigma=1.1$)",
            ["dp_nm_1.10_seed42", "dp_nm_1.10_seed43", "dp_nm_1.10_seed44"],
            ":",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))
    for label, stems, style in configs:
        roc = _pooled_roc(stems)
        for sig in ("loss", "confidence", "mentr"):
            fpr, tpr, _ = roc[sig]
            axes[0].plot(fpr, tpr, style, color=COLORS[sig], linewidth=0.9)
            positive = (fpr > 0) & (tpr > 0)
            axes[1].plot(fpr[positive], tpr[positive], style, color=COLORS[sig], linewidth=0.9)

    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("False positive rate")
        ax.grid(True, linestyle="--")
        ax.set_box_aspect(1)
    axes[0].set_ylabel("True positive rate")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(1e-4, 1)
    axes[1].set_ylim(1e-4, 1)
    axes[1].plot([1e-4, 1], [1e-4, 1], color="0.55", linestyle="-.", linewidth=0.8)

    axes[0].text(0.03, 0.95, "(a)", transform=axes[0].transAxes, va="top", fontsize=8)
    axes[1].text(0.03, 0.92, "(b)", transform=axes[1].transAxes, va="top", fontsize=8)

    color_handles = [
        Line2D([0], [0], color=COLORS[s], lw=1.4, label=LABELS[s])
        for s in ("loss", "confidence", "mentr")
    ]
    style_handles = [
        Line2D([0], [0], color="0.2", lw=1.1, ls=ls, label=lab)
        for lab, _, ls in configs
    ]
    fig.legend(
        handles=color_handles + style_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        columnspacing=1.2,
        handlelength=1.8,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, "fig4_roc_curves.pdf")


def fig_gap_vs_auc():
    points = []
    entries = [("baseline", AGG["epsilon_baseline"])]
    entries += [(r["config_key"], r) for r in epsilon_rows()]
    entries += [(r["config_key"], r) for r in clipping_rows()]
    for key, r in entries:
        points.append(
            {
                "key": key,
                "x": 100.0 * r["generalization_gap_mean"],
                "xerr": 100.0 * r["generalization_gap_std"],
                "y": r["signals"]["loss"]["mean_auc"],
                "lo": r["signals"]["loss"]["ci_lower"],
                "hi": r["signals"]["loss"]["ci_upper"],
                "label": r["config_label"],
                "noise": r["noise_multiplier"],
                "clip": r["clip_norm"],
            }
        )

    fig, ax = plt.subplots(figsize=(7.16, 3.2))
    # Pooled 3-parameter logistic fit, Table V.
    L, k, x0 = 0.3463, 0.1224, 25.17
    xx = np.linspace(0, 52, 500)
    yy = 0.50 + L / (1.0 + np.exp(-k * (xx - x0)))
    ax.plot(xx, yy, color="#009E73", linewidth=1.3, label="Pooled logistic fit ($R^2 = 0.9855$)")

    for p in points:
        if p["key"] == "baseline":
            color, marker, size = "black", "*", 8
        elif p["key"].startswith("clipping_"):
            color, marker, size = "#D55E00", "o", 4
        else:
            color, marker, size = "#0072B2", "s", 4
        ax.errorbar(
            p["x"],
            p["y"],
            xerr=p["xerr"],
            yerr=[[p["y"] - p["lo"]], [p["hi"] - p["y"]]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=0.7,
            capsize=1.8,
            markersize=size,
            alpha=0.95,
            zorder=3,
        )

    ax.axhline(0.50, color="0.35", linestyle="--", linewidth=0.9, label="Random guessing")
    ax.set_xlabel(r"Mean generalization gap $\Delta_{\mathrm{gen}}$ (%) $\pm$ seed std")
    ax.set_ylabel("Attack AUC (loss signal, 95% CI)")
    ax.set_xlim(-1.2, 53)
    ax.set_ylim(0.48, 0.875)
    ax.grid(True, linestyle="--")

    annotate = [
        ("clip_5.00", "$C=5.0$", (10, 8)),
        ("clip_10.00", "$C=10.0$", (8, -14)),
        ("clip_50.00", "$C=50.0$", (-32, -2)),
        ("baseline", "Baseline", (-38, 10)),
    ]
    by_key = {p["key"]: p for p in points}
    for key, text, offset in annotate:
        p = by_key.get(key)
        if p is None:
            continue
        ax.annotate(
            text,
            (p["x"], p["y"]),
            textcoords="offset points",
            xytext=offset,
            fontsize=6.5,
            color="0.15",
        )
    ax.text(
        2.1,
        0.540,
        "$C=0.5,\\ 1.0$",
        fontsize=6.5,
        color="0.15",
    )

    # Control configurations (Section IV-F): matched Poisson baseline and
    # noise at relaxed clipping bounds, overlaid WITHOUT refitting the
    # original pooled logistic (fit still uses the original 15 configs).
    controls_path = RESULTS / "controls_attack.json"
    if controls_path.exists():
        ctrl = json.loads(controls_path.read_text(encoding="utf-8"))
        for key in ctrl["aggregates"]:
            a = ctrl["aggregates"][key]
            s = a["signals"]["loss"]
            cx = 100.0 * a["generalization_gap_mean"]
            cxe = 100.0 * a["generalization_gap_std"]
            cy = s["mean_auc"]
            ax.errorbar(
                cx,
                cy,
                xerr=cxe,
                yerr=[[cy - s["ci_lower"]], [s["ci_upper"] - cy]],
                fmt="D",
                markerfacecolor="none",
                markeredgecolor="#9467bd",
                ecolor="#9467bd",
                elinewidth=0.7,
                capsize=1.8,
                markersize=4,
                alpha=0.95,
                zorder=3,
            )

    handles = [
        Line2D([0], [0], color="#009E73", lw=1.3, label="Pooled logistic fit"),
        Line2D([0], [0], marker="*", color="black", lw=0, markersize=7, label="Non-private baseline"),
        Line2D([0], [0], marker="s", color="#0072B2", lw=0, markersize=4, label="Noise-varied ($C=1.0$)"),
        Line2D([0], [0], marker="o", color="#D55E00", lw=0, markersize=4, label="Clipping-varied ($\\sigma=0.0$)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="none",
               markeredgecolor="#9467bd", lw=0, markersize=4, label="Controls (Sec. IV-F)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig5_gap_vs_auc.pdf")


def fig_controls():
    """Noise at relaxed clipping bounds + matched Poisson baseline (Fig. 6).

    Reads the original 45-checkpoint aggregates and the control-experiment
    aggregates, and plots loss-signal attack AUC versus clipping norm for
    sigma = 0 (pure clipping), 0.3, and 1.1, with the shuffled and matched
    Poisson unclipped baselines as references.
    """
    import json as _json

    controls_path = RESULTS / "controls_attack.json"
    if not controls_path.exists():
        print(f"[skip] fig6: {controls_path} not found (run src.evaluate_controls first)")
        return

    controls = _json.loads(controls_path.read_text(encoding="utf-8"))
    original = _json.loads((RESULTS / "multisignal_attack.json").read_text(encoding="utf-8"))

    # Pure clipping (sigma = 0) from the original clipping sweep
    series = {
        "0.0": {"x": [], "y": [], "lo": [], "hi": [], "color": "#D55E00", "marker": "o"},
        "0.3": {"x": [], "y": [], "lo": [], "hi": [], "color": "#0072B2", "marker": "s"},
        "1.1": {"x": [], "y": [], "lo": [], "hi": [], "color": "#009E73", "marker": "^"},
    }
    for C in (1.0, 5.0, 10.0, 50.0):
        key = f"clipping_clip_{C:.2f}"
        s = original["aggregates"][key]["signals"]["loss"]
        series["0.0"]["x"].append(C)
        series["0.0"]["y"].append(s["mean_auc"])
        series["0.0"]["lo"].append(s["ci_lower"])
        series["0.0"]["hi"].append(s["ci_upper"])
        for nm in (0.3, 1.1):
            ckey = f"nm_{nm:.2f}_C_{C:.2f}"
            if ckey in controls["aggregates"]:
                s = controls["aggregates"][ckey]["signals"]["loss"]
            else:
                # C = 1.0 rows come from the original epsilon sweep
                s = original["aggregates"][f"epsilon_nm_{nm:.2f}"]["signals"]["loss"]
            series[f"{nm}"]["x"].append(C)
            series[f"{nm}"]["y"].append(s["mean_auc"])
            series[f"{nm}"]["lo"].append(s["ci_lower"])
            series[f"{nm}"]["hi"].append(s["ci_upper"])

    poisson = controls["aggregates"]["poisson_unclipped"]["signals"]["loss"]
    shuffled = original["aggregates"]["epsilon_baseline"]["signals"]["loss"]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    labels = {"0.0": r"$\sigma=0$ (pure clipping)", "0.3": r"$\sigma=0.3$", "1.1": r"$\sigma=1.1$"}
    for key, s in series.items():
        y = np.array(s["y"])
        lo = np.array(s["lo"])
        hi = np.array(s["hi"])
        ax.errorbar(
            s["x"], y, yerr=[y - lo, hi - y],
            fmt=s["marker"] + "-", color=s["color"], ecolor=s["color"],
            elinewidth=0.7, capsize=1.8, markersize=3.5, label=labels[key],
        )

    ax.axhline(0.50, color="0.35", linestyle="--", linewidth=0.9, label="Random guess")
    ax.axhline(
        shuffled["mean_auc"], color="0.45", linestyle=":", linewidth=1.0,
        label=f"Shuffled baseline ({shuffled['mean_auc']:.4f})",
    )
    ax.axhline(
        poisson["mean_auc"], color="black", linestyle="-.", linewidth=1.0,
        label=f"Poisson unclipped ({poisson['mean_auc']:.4f})",
    )

    ax.set_xscale("log")
    ax.set_xlabel(r"Clipping norm $C$ (log scale)")
    ax.set_ylabel("Attack AUC (loss)")
    ax.set_xlim(0.85, 60)
    ax.set_ylim(0.47, 0.90)
    ax.grid(True, which="major", linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.0)
    fig.tight_layout()
    save(fig, "fig6_controls.pdf")


if __name__ == "__main__":
    fig_privacy_utility()
    fig_auc_vs_epsilon()
    fig_auc_vs_clip()
    fig_roc()
    fig_gap_vs_auc()
    fig_controls()
