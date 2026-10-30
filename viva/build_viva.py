"""Build the viva/mid-evaluation deck and its figures.

    python viva/build_viva.py

Figures are regenerated from results/*.json so the deck can never drift
from the numbers it claims.
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
VIVA = ROOT / "viva"
FIGS = VIVA / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# palette (same validated set the report uses)
NAVY = "#10233d"
SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
CRIT = "#d03b3b"

COLOR = {"frame-GMM": S1, "pooled-GMM": S2, "pooled-SVM": S3, "wav2vec2": S4}
LABEL = {"frame-GMM": "Frame-level GMM (official baseline recipe)",
         "pooled-GMM": "Pooled GMM (proposal configuration)",
         "pooled-SVM": "Pooled SVM (proposal configuration)",
         "wav2vec2": "wav2vec2-base (modern, 70%)"}


def load():
    cls = json.load(open(RESULTS / "classical_results.json"))
    mod = json.load(open(RESULTS / "modern_results.json"))
    ana = json.load(open(RESULTS / "analysis.json"))
    full = json.load(open(RESULTS / "fulllength_check_cqcc30.json"))
    rows = [dict(model=r["model"], feature=r["feature"],
                 t1=r["tiers"]["eval"]["eer"], t2=r["tiers"]["itw"]["eer"],
                 t3=r["tiers"].get("itwtel", {}).get("eer"))
            for r in cls]
    rows.append(dict(model="wav2vec2", feature="wav2vec2",
                     t1=mod["tiers"]["eval"]["eer"],
                     t2=mod["tiers"]["itw"]["eer"],
                     t3=mod["tiers"].get("itwtel", {}).get("eer")))
    return cls, mod, ana, full, rows


def name_of(r):
    return (r["model"] if r["model"] == r["feature"]
            else f"{r['feature']} {r['model'].replace('-', ' ')}")


def fig_dumbbell(rows):
    d = sorted(rows, key=lambda r: (r["t3"] if r["t3"] is not None
                                     else r["t2"]))
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.axvline(50, color=CRIT, ls="--", lw=1.6)
    ax.text(50.9, len(d) - 0.35, "50% = random guessing", color=CRIT,
            fontsize=10, fontweight="bold", va="top")
    for i, r in enumerate(d):
        c = COLOR[r["model"]]
        pts = [v for v in (r["t1"], r["t2"], r["t3"]) if v is not None]
        ax.plot([min(pts), max(pts)], [i, i], color=c, lw=2.4, alpha=.5,
                solid_capstyle="round", zorder=2)
        ax.scatter([r["t1"]], [i], s=58, facecolor=SURFACE, edgecolor=c,
                   lw=2, zorder=3)
        ax.scatter([r["t2"]], [i], s=64, color=c, zorder=3)
        if r["t3"] is not None:
            ax.scatter([r["t3"]], [i], s=82, color=c, marker="D",
                       edgecolor=SURFACE, lw=1.3, zorder=4)
        ax.annotate(f"{r['t1']:.1f}", (r["t1"], i), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=INK2)
        # anchor the bold value to the Tier 3 diamond itself: on the SVM
        # rows Tier 2 is further right, so labelling max() would put the
        # Tier 3 number beside the Tier 2 marker.
        end = r["t3"] if r["t3"] is not None else r["t2"]
        ax.annotate(f"{end:.1f}%", (end, i), xytext=(11, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=10, fontweight="bold", color=INK)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([name_of(r) for r in d], fontsize=10)
    ax.set_xlim(-6, 105); ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlabel("Equal Error Rate (%)     ○ Tier 1 lab     "
                  "● Tier 2 real world     ◆ Tier 3 phone line",
                  fontsize=10.5, color=INK2)
    ax.grid(axis="x", color=GRID, lw=.9); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, length=0)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(FIGS / "dumbbell.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def fig_scatter(rows):
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.axhline(50, color=CRIT, ls="--", lw=1.4)
    ax.text(0.5, 51.5, "worse than guessing", color=CRIT, fontsize=9,
            fontweight="bold")
    seen = set()
    for r in rows:
        c = COLOR[r["model"]]
        lab = LABEL[r["model"]]
        ax.scatter(r["t1"], r["t2"], s=90, color=c, zorder=3, alpha=.9,
                   edgecolor=SURFACE, lw=1.3,
                   label=lab if lab not in seen else None)
        seen.add(lab)
        ax.annotate(r["feature"], (r["t1"], r["t2"]), xytext=(7, -3),
                    textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("Tier 1 EER (%) — lab benchmark", fontsize=11, color=INK2)
    ax.set_ylabel("Tier 2 EER (%) — real-world audio", fontsize=11, color=INK2)
    ax.set_xlim(-1.2, 19); ax.set_ylim(0, 100)
    ax.grid(color=GRID, lw=.9); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color(BASELINE)
    ax.tick_params(colors=MUTED)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.11),
              ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "scatter.png", dpi=170, facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)


def fig_inversion(cls):
    from config import BONAFIDE, SPOOF
    from data import InTheWild
    tag = {"frame-GMM": "framegmm", "pooled-GMM": "pooledgmm",
           "pooled-SVM": "pooledsvm"}
    worst = max(cls, key=lambda r: r["tiers"]["itw"]["eer"])
    sc = np.load(RESULTS /
                 f"scores_{tag[worst['model']]}_{worst['feature']}_itw.npy")
    y = InTheWild().labels
    mb, ms = sc[y == BONAFIDE].mean(), sc[y == SPOOF].mean()

    fig, ax = plt.subplots(figsize=(11, 4.2))
    bins = np.linspace(*np.percentile(sc, [.5, 99.5]), 60)
    ax.hist(sc[y == BONAFIDE], bins=bins, alpha=.72, lw=0, color=S1,
            label="truly real (bonafide)")
    ax.hist(sc[y == SPOOF], bins=bins, alpha=.72, lw=0, color=S2,
            label="truly cloned (spoof)")
    ax.axvline(mb, color=S1, ls="--", lw=1.8)
    ax.axvline(ms, color=S2, ls="--", lw=1.8)
    top = ax.get_ylim()[1]
    ax.annotate("", xy=(ms, top * .86), xytext=(mb, top * .86),
                arrowprops=dict(arrowstyle="<->", color=CRIT, lw=1.8))
    ax.text((mb + ms) / 2, top * .96,
            "cloned clips score HIGHER on “sounds real” — inverted",
            ha="center", va="bottom", fontsize=11, color=CRIT,
            fontweight="bold")
    ax.set_ylim(0, top * 1.2)
    ax.set_xlabel("model score   (higher = model believes REAL)", fontsize=11,
                  color=INK2)
    ax.set_ylabel("clips", fontsize=11, color=INK2)
    ax.set_title(f"{name_of(worst)} on In-the-Wild "
                 f"({worst['tiers']['itw']['eer']:.1f}% EER)", fontsize=12)
    ax.grid(axis="y", color=GRID, lw=.9); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(fontsize=10, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "inversion.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def fig_ablation(ana):
    ab = ana["ablation"]
    labs = [r["config"] for r in ab]
    x = np.arange(len(ab)); w = .36
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - w / 2, [r["eval_eer"] for r in ab], w, color=S1,
           label="Tier 1 (lab)", zorder=3)
    ax.bar(x + w / 2, [r["itw_eer"] for r in ab], w, color=S2,
           label="Tier 2 (real world)", zorder=3)
    for i, r in enumerate(ab):
        ax.annotate(f"{r['eval_eer']:.1f}", (i - w / 2, r["eval_eer"]),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=9, color=INK2)
        ax.annotate(f"{r['itw_eer']:.1f}", (i + w / 2, r["itw_eer"]),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=9, fontweight="bold", color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=10)
    ax.set_ylabel("EER (%)", fontsize=11, color=INK2)
    ax.set_title("Adding velocity helps in the lab and hurts in the wild",
                 fontsize=12)
    ax.grid(axis="y", color=GRID, lw=.9); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ablation.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def fig_pipeline():
    """Input -> two paradigms -> three tiers -> verdict."""
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.4); ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc=INK):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                                   lw=1.6, zorder=2,
                                   joinstyle="round"))
        ax.text(x + w / 2, y + h - .36, title, ha="center", fontsize=10.5,
                fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h / 2 - .28, body, ha="center", va="center",
                fontsize=9, color=tc, zorder=3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6))

    box(.2, 1.5, 2.0, 1.4, "INPUT", "ASVspoof 2019 LA\n25,380 clips\nA01–A06",
        "#eef2f7", BASELINE)
    box(3.0, 2.5, 2.6, 1.6, "MODERN — 70%",
        "wav2vec2-base\n94.4M params\nfine-tuned", "#ece9f7", S4)
    box(3.0, .3, 2.6, 1.6, "CLASSICAL — 30%",
        "MFCC + CQCC\nGMM / SVM", "#fdeee7", S2)
    box(6.4, 1.3, 2.6, 1.9, "3-TIER EVALUATION",
        "1  in-domain\n2  In-the-Wild\n3  telephony codec", "#e9f6f0", S3)
    box(9.8, 1.5, 2.0, 1.4, "OUTPUT",
        "real / cloned\n+ generalisation\nverdict", "#eef2f7", BASELINE)

    arrow(2.2, 2.2, 3.0, 3.1); arrow(2.2, 2.0, 3.0, 1.1)
    arrow(5.6, 3.1, 6.4, 2.6); arrow(5.6, 1.1, 6.4, 1.9)
    arrow(9.0, 2.25, 9.8, 2.2)
    ax.text(7.7, 1.02, "same 4-second window for both — identical input",
            ha="center", fontsize=8.5, color=MUTED, style="italic")
    fig.tight_layout()
    fig.savefig(FIGS / "pipeline.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    cls, mod, ana, full, rows = load()
    fig_pipeline()
    fig_dumbbell(rows)
    fig_scatter(rows)
    fig_inversion(cls)
    fig_ablation(ana)
    print("figures ->", FIGS)
    for p in sorted(FIGS.glob("*.png")):
        print(f"   {p.name}")
