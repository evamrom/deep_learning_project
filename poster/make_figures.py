"""Poster figures for "Replay-Augmented Dynamic Data Pruning" (HSG style).

Every number below is copied from the paper (144_Replay_Augmented_Dynamic_D.pdf);
table/figure references are noted next to each dataset. Figures are drawn at their
final printed size (mm), so font sizes are the real printed point sizes.

Run:  python make_figures.py   ->  figures/*.pdf (poster) + ../assets/*.png (README)
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
README_ASSETS = Path(__file__).resolve().parent.parent / "assets"
README_ASSETS.mkdir(exist_ok=True)

FIRA = Path("/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/fira")
for f in FIRA.glob("FiraSans-*.otf"):
    font_manager.fontManager.addfont(str(f))

# ---- HSG palette (validated: green/violet pass CVD + normal-vision checks) ----
GREEN = "#00802F"      # HSG green  -> Mixed pruning (the efficiency story)
GREEN_DK = "#00501D"
GREEN_LT = "#CFE6D7"
VIOLET = "#7A4FC0"     # accuracy-first methods (from the HSG title gradient)
GREY = "#8A9099"       # context marks
GREY_LT = "#E4E6EA"
INK = "#16181D"
INK_SOFT = "#4A4F59"

mpl.rcParams.update({
    "font.family": "Fira Sans",
    "font.size": 18,
    "axes.edgecolor": "#B8BCC4",
    "axes.linewidth": 1.2,
    "axes.labelcolor": INK_SOFT,
    "axes.labelsize": 19,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 8,
    "ytick.major.pad": 8,
    "axes.grid": True,
    "grid.color": "#ECEDF0",
    "grid.linewidth": 1.0,
    "pdf.fonttype": 42,
    "savefig.transparent": True,
})

MM = 1 / 25.4


def fig_mm(w, h):
    return plt.figure(figsize=(w * MM, h * MM))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    # README copy: opaque white background so it stays readable in GitHub dark mode
    fig.savefig(README_ASSETS / f"{name}.png", dpi=150, transparent=False,
                facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ---------------------------------------------------------------------------
# A. CIFAR-10 compute saved per signal, best config per method  (paper Table 1)
#    Bars = compute saved vs. full-data baseline, so a longer bar is simply more saving.
# ---------------------------------------------------------------------------
def cifar10_savings():
    base_acc, base_tf = 92.56, 5272
    rows = [  # name, acc, tflops, role
        ("Mixed (OR)", 89.47, 2096, "mixed"),
        ("Random", 91.84, 3690, "other"),
        ("Margin", 92.51, 3993, "acc"),
        ("Forget", 92.52, 4169, "acc"),
        ("Loss", 91.53, 4437, "other"),
        ("EEPruning", 92.84, 4710, "acc"),
        ("Mixed (AND)", 92.36, 4791, "mixed"),
    ]
    colour = {"mixed": GREEN, "acc": VIOLET, "other": GREY}
    fig = fig_mm(280, 132)
    ax = fig.add_axes([0.19, 0.03, 0.58, 0.84])
    ys = list(range(len(rows)))[::-1]
    for y, (name, acc, tf, role) in zip(ys, rows):
        saved = (1 - tf / base_tf) * 100
        d = acc - base_acc
        ax.barh(y, saved, height=0.62, color=colour[role], zorder=2)
        ax.text(saved + 1.2, y, f"{saved:.0f} %", va="center", ha="left", fontsize=19,
                color=INK, weight="bold")
        ax.text(-2.5, y, name, va="center", ha="right", fontsize=19, color=INK,
                weight="bold" if role == "mixed" else "normal", clip_on=False)
        acc_txt = "≈ 0 pp" if abs(d) < 0.1 else f"{d:+.1f} pp".replace("-", "−")
        ax.text(1.30, y, acc_txt, va="center", ha="right", fontsize=19,
                color=INK if abs(d) < 0.5 or d > 0 else INK_SOFT,
                transform=ax.get_yaxis_transform(), clip_on=False)
    top = len(rows) - 0.35
    ax.text(0, top, "Compute saved vs. full-data training", fontsize=21, color=INK_SOFT,
            va="bottom", ha="left")
    ax.text(1.30, top, "Accuracy vs. baseline", fontsize=21, color=INK_SOFT, va="bottom",
            ha="right", transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_xlim(0, 70)
    ax.set_ylim(-0.5, len(rows) - 0.4)
    ax.axis("off")
    save(fig, "cifar10_savings")


# ---------------------------------------------------------------------------
# B. Active set shrinking during training (redrawn from paper Fig. 4;
#    values read off the published figure, 45k CIFAR-10 training samples)
# ---------------------------------------------------------------------------
EPOCHS = list(range(1, 26))
ACTIVE = [45000] * 9 + [36000, 19700, 15800, 13600, 12200, 11100, 9300, 7600,
                        6400, 5500, 4800, 4300, 3800, 3400, 3100, 2800]
VAL_ACC = [41, 52.5, 61.5, 69.5, 76, 71, 77.5, 76, 76.5, 82, 82, 73, 75, 72, 76,
           90, 90.5, 90.6, 89.8, 90.8, 90.6, 90.1, 90.0, 90.1, 90.2]


def active_set():
    fig = fig_mm(183, 112)
    pct = [a / 45000 * 100 for a in ACTIVE]
    # small multiples, shared x: accuracy on top, active share below (no dual axis)
    ax1 = fig.add_axes([0.15, 0.62, 0.80, 0.33])
    ax2 = fig.add_axes([0.15, 0.17, 0.80, 0.40], sharex=ax1)
    for ax in (ax1, ax2):
        ax.axvspan(0.5, 9.5, color="#F4F5F7", zorder=0, lw=0)
    ax1.plot(EPOCHS, VAL_ACC, color=INK, lw=2.6, zorder=3)
    ax1.set_ylim(35, 112)
    ax1.set_yticks([40, 70, 100])
    ax1.set_ylabel("Val. acc. %")
    ax1.text(1.2, 93, "warm-up: full data", fontsize=15, color=INK_SOFT, va="center")
    ax1.text(20, 97, "best 90.8 %", fontsize=17, color=INK, ha="center", va="bottom", weight="bold")
    plt.setp(ax1.get_xticklabels(), visible=False)

    ax2.fill_between(EPOCHS, pct, color=GREEN, alpha=0.9, lw=0, zorder=2, step=None)
    ax2.plot(EPOCHS, pct, color=GREEN_DK, lw=2.2, zorder=3)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 50, 100])
    ax2.set_yticklabels(["0", "50", "100"])
    ax2.set_ylabel("Active set %")
    ax2.set_xlim(0.5, 25.5)
    ax2.set_xticks([1, 5, 10, 15, 20, 25])
    ax2.set_xlabel("Epoch")
    ax2.annotate("only ≈ 6 % of the\ndata still trained on", xy=(25, 6.5), xytext=(23.6, 55),
                 ha="right", fontsize=17, color=INK, weight="bold",
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8, mutation_scale=20,
                                 shrinkB=4))
    ax2.text(10.4, 92, "pruning starts", fontsize=15, color=INK_SOFT)
    save(fig, "active_set")


# ---------------------------------------------------------------------------
# C. Replay: no replay vs dynamic replay per signal, CIFAR-10 (paper Tables 3 + 4)
#    Mixed (OR) uses the best of its five dynamic settings (Asymmetric Conservative).
# ---------------------------------------------------------------------------
def replay():
    rows = [  # name, acc no replay, acc dynamic, TF no replay, TF dynamic
        ("Mixed (OR)", 89.68, 90.97, 2105, 2662),
        ("Loss", 90.61, 91.48, 2883.9, 3220.7),
        ("Forget", 91.13, 91.84, 2557.4, 2978.7),
        ("Margin", 90.56, 90.89, 2355.0, 3075.3),
    ]
    fig = fig_mm(183, 112)
    ax = fig.add_axes([0.21, 0.17, 0.58, 0.70])
    ys = list(range(len(rows)))[::-1]
    for y, (name, a0, a1, t0, t1) in zip(ys, rows):
        ax.plot([a0, a1], [y, y], color=GREY_LT, lw=9, solid_capstyle="round", zorder=1)
        ax.scatter(a0, y, s=300, c=GREY, edgecolors="white", linewidths=2.2, zorder=3)
        ax.scatter(a1, y, s=360, c=GREEN, edgecolors="white", linewidths=2.2, zorder=4)
        ax.text(89.3, y, name, ha="right", va="center", fontsize=18, color=INK, clip_on=False)
        ax.text((a0 + a1) / 2, y + 0.3, f"+{a1 - a0:.1f} pp", ha="center", va="bottom",
                fontsize=18, color=GREEN_DK, weight="bold")
        ax.text(1.27, y, f"+{(t1 / t0 - 1) * 100:.0f} %", ha="right", va="center",
                fontsize=17, color=INK_SOFT, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(1.27, len(rows) - 0.45, "extra\ncompute", ha="right", va="bottom", fontsize=15,
            color=INK_SOFT, transform=ax.get_yaxis_transform(), clip_on=False, linespacing=1.0)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlim(89.4, 92.1)
    ax.set_xticks([89.5, 90.0, 90.5, 91.0, 91.5, 92.0])
    ax.set_xticklabels(["89.5", "90", "90.5", "91", "91.5", "92"])
    ax.set_xlabel("Test accuracy (%)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.scatter([], [], s=260, c=GREY, label="no replay")
    ax.scatter([], [], s=300, c=GREEN, label="dynamic replay")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False,
              fontsize=17, handletextpad=0.3, columnspacing=1.2)
    save(fig, "replay")


# ---------------------------------------------------------------------------
# D. Original protocol vs our framework, CIFAR-10  (paper Table 9)
# ---------------------------------------------------------------------------
def recreations():
    rows = [  # name, paper TF, adapted TF, paper acc, adapted acc
        ("Margin", 8832.7, 2387.4, 80.36, 90.07),
        ("Forget", 8194.3, 2644.7, 91.96, 90.95),
        ("EEPruning", 6783.6, 4709.6, 93.71, 92.84),
        ("Loss", 3516.7, 2461.8, 91.16, 89.98),
    ]
    fig = fig_mm(183, 112)
    ax = fig.add_axes([0.21, 0.17, 0.74, 0.70])
    ys = list(range(len(rows)))[::-1]
    for y, (name, p, a, pacc, aacc) in zip(ys, rows):
        ax.plot([a, p], [y, y], color=GREY_LT, lw=9, solid_capstyle="round", zorder=1)
        ax.scatter(p, y, s=300, c=GREY, edgecolors="white", linewidths=2.2, zorder=3)
        ax.scatter(a, y, s=360, c=GREEN, edgecolors="white", linewidths=2.2, zorder=4)
        ax.text(1150, y, name, ha="right", va="center", fontsize=18, color=INK,
                clip_on=False)
        saving = (p - a) / p * 100
        ax.text((a + p) / 2, y + 0.3, f"−{saving:.0f} %", ha="center", va="bottom",
                fontsize=18, color=GREEN_DK, weight="bold")
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlim(1400, 9500)
    ax.set_xticks([2000, 4000, 6000, 8000])
    ax.set_xticklabels(["2,000", "4,000", "6,000", "8,000"])
    ax.set_xlabel("Training compute (TFLOPs)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    # legend (2 series -> legend + direct labels)
    ax.scatter([], [], s=300, c=GREEN, label="our framework")
    ax.scatter([], [], s=260, c=GREY, label="original protocol")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False,
              fontsize=17, handletextpad=0.3, columnspacing=1.2)
    save(fig, "recreations")


if __name__ == "__main__":
    cifar10_savings()
    active_set()
    replay()
    recreations()
    print("figures written to", OUT)
