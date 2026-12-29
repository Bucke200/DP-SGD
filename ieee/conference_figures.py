"""Vector graphics for the conference manuscript, called by conference_results.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
INK, BLUE, ORANGE, GREEN = "#23334a", "#006596", "#b64608", "#00765d"
GREY = "#586574"


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2.4, pad=3)
    ax.grid(axis="y", color="#dae0e6", lw=.55)
    ax.set_axisbelow(True)


def draw(runs, vector):
    plt.rcParams.update({
        "pdf.fonttype": 42, "font.family": "DejaVu Sans",
        "font.size": 8, "axes.labelsize": 8.5, "axes.linewidth": .65,
        "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
        "mathtext.fontset": "dejavusans",
    })
    mean = lambda key, field: vector(runs, key, field).mean()
    fig, axs = plt.subplots(1, 2, figsize=(7.07, 2.45))
    fig.subplots_adjust(left=.098, right=.983, bottom=.236, top=.823, wspace=.28)
    for ax, field, title, ylim, ticks in zip(
        axs, ("auc", "test_accuracy"), ("Loss attack AUC", "Test accuracy (%)"),
        ((.469, .885), (6, 54)), ([.5, .6, .7, .8], [10, 20, 30, 40, 50])
    ):
        style(ax)
        ax.set_xscale("log")
        ax.set(xlim=(.84, 60), ylim=ylim, yticks=ticks, ylabel=title,
               xlabel="Clipping bound $C$ (log scale)")
        ax.set_xticks([1, 5, 10, 50], labels=["1", "5", "10", "50"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axhline(mean("poisson_unclipped", field), color=GREY, lw=1, ls=(0,(4,2)),
                   label="Unclipped (Poisson)")
        for s, color, marker, line in [(0, INK, "o", "-"), (.3, BLUE, "s", "--"),
                                        (1.1, ORANGE, "^", "-.")]:
            xs = [1, 5, 10, 50]
            keys = [(f"clip_{c:.2f}" if s == 0 else f"nm_{s:.2f}" +
                     ("" if c == 1 else f"_C_{c:.2f}")) for c in xs]
            vals = np.array([vector(runs, key, field) for key in keys])
            ax.errorbar(xs, vals.mean(axis=1), yerr=vals.std(axis=1), lw=1.35,
                        elinewidth=.85, capsize=2.5, color=color, ls=line, marker=marker,
                        ms=4.6, mfc="white", mew=1.05, label=rf"$\sigma={s}$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.53, 1.005), ncol=4, columnspacing=1.8, handlelength=2.7)
    finish(fig, "bounds")

    # A representative matched baseline. The straight segment contains no
    # deterministic threshold between the origin and the first positive point.
    fig, ax = plt.subplots(figsize=(3.45, 2.26))
    fig.subplots_adjust(left=.156, right=.97, top=.94, bottom=.218)
    style(ax)
    r = runs["poisson_unclipped", 42]
    fp, tp = r["first_fpr"], r["first_tpr"]
    ax.set(xlabel="False positive rate (%)", ylabel="True positive rate (%)",
           xlim=(-.16, 9.2), ylim=(-.7, 28.5), xticks=[0, 1, 2, 4, 6, 8],
           yticks=[0, 5, 10, 15, 20, 25])
    ax.plot([0, 9], [0, 9], color=GREY, lw=.8, ls=":")
    ax.text(8.92, 5.95, "Chance", ha="right", color=GREY, fontsize=7.5)
    ax.plot([0, fp], [0, tp], "--", color=BLUE, lw=1.4)
    ax.scatter([0, fp], [0, tp], s=22, zorder=4, color=INK, clip_on=False)
    ax.vlines(1, 0, r["interp"], color=ORANGE, lw=1)
    ax.scatter([1], [r["interp"]], s=30, marker="D", facecolor="white",
               edgecolor=ORANGE, lw=1.2, zorder=5)
    ax.annotate(f"First cutoff with positives\n({fp:.2f}%, {tp:.2f}%)",
                xy=(fp, tp), xytext=(.38, 22), color=INK, fontsize=7.7,
                arrowprops=dict(arrowstyle="-", color=INK, lw=.65))
    ax.annotate(f"Interpolated\n(1%, {r['interp']:.2f}%)", xy=(1, r["interp"]),
                xytext=(.35, 12.5), color=ORANGE, fontsize=7.7,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=.75))
    finish(fig, "ties")

    # Same axes and encodings in the full-range panel and magnified view.
    fig, axs = plt.subplots(1, 2, figsize=(7.07, 2.5))
    fig.subplots_adjust(left=.094, right=.979, top=.822, bottom=.235, wspace=.28)
    for i, ax in enumerate(axs):
        style(ax)
        ax.set(xlabel="Member–nonmember accuracy gap (pp)",
               xlim=((-2.8,54) if not i else (-.92,3.85)),
               ylim=((.477,.892) if not i else (.496,.527)))
        ax.set_yticks([.5,.6,.7,.8] if not i else [.50,.51,.52])
        ax.set_xticks([0,10,20,30,40,50] if not i else [0,1,2,3])
        if not i:
            ax.set_ylabel("Loss attack AUC")
            ax.axvspan(-.92,3.85,color="#ebf1f3",zorder=-2)
        ax.text(.03,.94, "All settings" if not i else "Small gaps", va="top",
                transform=ax.transAxes, weight="bold")
        groups = [
            ("Unclipped", INK, "x", lambda k: k in ("baseline","poisson_unclipped")),
            ("Clip only", BLUE, "s", lambda k: k.startswith("clip_")),
            ("Noise at $C=1$", GREEN, "o", lambda k: k.startswith("nm_") and "_C_" not in k),
            ("Noise at $C>1$", ORANGE, "^", lambda k: "_C_" in k)]
        for label,color,marker,pick in groups:
            keys = sorted({k for k,_ in runs if pick(k)})
            ax.scatter([mean(k,"gap") for k in keys], [mean(k,"auc") for k in keys],
                       marker=marker, label=label, s=22, linewidth=1.1,
                       **({"color": color} if marker=="x" else
                          {"facecolors": "none", "edgecolors": color}))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.53,1.005), ncol=4, handletextpad=.15, columnspacing=1.45)
    finish(fig, "gap")
