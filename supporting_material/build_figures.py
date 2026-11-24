"""Build the mid-evaluation deck figures.

    python supporting_material/build_figures.py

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
PROJECT = ROOT / "voice_deepfake_detection"      # the research project lives here
sys.path.insert(0, str(PROJECT / "src"))
RESULTS = PROJECT / "results"
HERE = Path(__file__).resolve().parent
FIGS = HERE / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# palette (same validated set the report uses)
NAVY = "#10233d"
SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
WHITE_ = "#ffffff"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
CRIT = "#d03b3b"

COLOR = {"frame-GMM": S1, "pooled-GMM": S2, "pooled-SVM": S3, "wav2vec2": S4}
LABEL = {"frame-GMM": "Frame-level GMM (official baseline recipe)",
         "pooled-GMM": "Pooled GMM (proposal configuration)",
         "pooled-SVM": "Pooled SVM (proposal configuration)",
         "wav2vec2": "wav2vec2-base (modern, 70%)"}
# short forms for axis ticks, where the parenthetical in LABEL does not fit
SHORT = {"frame-GMM": "Frame-level GMM", "pooled-GMM": "Pooled GMM",
         "pooled-SVM": "Pooled SVM", "wav2vec2": "wav2vec2-base"}


def load():
    cls = json.load(open(RESULTS / "classical_results.json"))
    mod = json.load(open(RESULTS / "modern_results.json"))
    # t3 is None for a run that stopped at Tier 2, so every figure can ask for
    # it and simply skip the panel when it is absent.
    rows = [dict(model=r["model"], feature=r["feature"],
                 t1=r["tiers"]["eval"]["eer"], t2=r["tiers"]["itw"]["eer"],
                 t3=r["tiers"].get("itwtel", {}).get("eer"))
            for r in cls]
    rows.append(dict(model="wav2vec2", feature="wav2vec2",
                     t1=mod["tiers"]["eval"]["eer"],
                     t2=mod["tiers"]["itw"]["eer"],
                     t3=mod["tiers"].get("itwtel", {}).get("eer")))
    return cls, mod, rows


def name_of(r):
    return (r["model"] if r["model"] == r["feature"]
            else f"{r['feature']} {r['model'].replace('-', ' ')}")


def fig_dumbbell(rows):
    d = sorted(rows, key=lambda r: r["t2"])
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.axvline(50, color=CRIT, ls="--", lw=1.6)
    ax.text(50.9, len(d) - 0.35, "50% = random guessing", color=CRIT,
            fontsize=10, fontweight="bold", va="top")
    for i, r in enumerate(d):
        c = COLOR[r["model"]]
        ax.plot([r["t1"], r["t2"]], [i, i], color=c, lw=2.4, alpha=.6,
                solid_capstyle="round", zorder=2)
        # Tier 3 as a diamond on the same row. Drawn with a lighter, dashed
        # connector so the Tier 1 -> Tier 2 span stays the primary reading
        # and the channel is visibly a separate condition, not a third point
        # on the same line.
        if r.get("t3") is not None:
            ax.plot([r["t2"], r["t3"]], [i, i], color=c, lw=1.3, alpha=.35,
                    ls=":", solid_capstyle="round", zorder=2)
            ax.scatter([r["t3"]], [i], s=52, color=c, marker="D", zorder=3,
                       alpha=.85)
        ax.scatter([r["t1"]], [i], s=58, facecolor=SURFACE, edgecolor=c,
                   lw=2, zorder=3)
        ax.scatter([r["t2"]], [i], s=64, color=c, zorder=3)
        ax.annotate(f"{r['t1']:.1f}", (r["t1"], i), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=INK2)
        # Keep every Tier-2 label on its own side of the 50% line. A bold
        # "47.9" or "49.2" drawn to the RIGHT of its marker lands entirely
        # right of the dashed line, which slide 8's caption reads as "worse
        # than guessing" — the opposite of what the number says. Flip those
        # to the left. Values already past 50 stay right-offset: flipping
        # them would push a label like "55.0" back across the line.
        flip = 44 <= r["t2"] < 50
        ax.annotate(f"{r['t2']:.1f}%", (r["t2"], i),
                    xytext=(-11 if flip else 11, 0),
                    textcoords="offset points",
                    ha="right" if flip else "left", va="center",
                    fontsize=10, fontweight="bold", color=INK)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([name_of(r) for r in d], fontsize=10)
    ax.set_xlim(-6, 105); ax.set_ylim(-0.7, len(d) - 0.3)
    lab = "Equal Error Rate (%)     ○ Tier 1 lab     ● Tier 2 real world"
    if any(r.get("t3") is not None for r in d):
        lab += "     ◆ Tier 3 phone line"
    ax.set_xlabel(lab, fontsize=10.5, color=INK2)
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


def fig_family(rows):
    """Mean Tier-2 EER per model family, with every member system drawn on
    its own row so the within-family spread stays visible."""
    fam = {}
    for r in rows:
        fam.setdefault(r["model"], []).append(r["t2"])
    order = sorted(fam, key=lambda m: float(np.mean(fam[m])))

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.axvline(50, color=CRIT, ls="--", lw=1.4, zorder=1)
    ax.text(51.5, -0.62, "50% = chance", color=CRIT, fontsize=8.5,
            fontweight="bold", va="center")
    for i, m in enumerate(order):
        v = np.array(fam[m], dtype=float)
        c, mu = COLOR[m], float(v.mean())
        ax.barh(i, mu, height=.5, color=c, alpha=.20, lw=0, zorder=2)
        if v.size > 1:
            ax.plot([v.min(), v.max()], [i, i], color=c, lw=1.5, alpha=.8,
                    zorder=3)
        ax.scatter(v, np.full(v.size, i), s=40, facecolor=SURFACE,
                   edgecolor=c, lw=1.7, zorder=4)
        ax.scatter([mu], [i], marker="D", s=44, color=c, zorder=5)
        ax.annotate(f"{mu:.2f}%", (mu, i), xytext=(0, 12),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{SHORT[m]}\nn = {len(fam[m])}" for m in order],
                       fontsize=9)
    ax.set_xlim(0, 100); ax.set_ylim(-0.85, len(order) - 0.3)
    ax.set_xlabel("Tier 2 (In-the-Wild) EER (%)\n"
                  "bar + ◆ = family mean      ○ = individual system",
                  fontsize=9, color=INK2)
    ax.set_title("Model family, not lab rank, sets wild-domain behaviour",
                 fontsize=10.5, color=INK)
    ax.grid(axis="x", color=GRID, lw=.9); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, length=0)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(FIGS / "family.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def fig_validation(cls):
    """The baseline reproduction: both frame-level CQCC GMMs against the
    published ASVspoof 2019 LA baseline EER."""
    base = [r for r in cls if r.get("published_eer")]
    base.sort(key=lambda r: -r["tiers"]["eval"]["eer"])     # CQCC-30 first
    pub = base[0]["published_eer"]

    # Horizontal bars: the two gaps are 0.6 and 1.7 points on a ~10-point
    # axis, so the annotations need the long dimension to sit in.
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    ys = np.arange(len(base), dtype=float)[::-1]     # CQCC-30 on top
    ax.axvline(pub, color=NAVY, ls="--", lw=1.6, zorder=4)
    ax.text(pub - .25, len(base) - .38, f"published baseline  {pub:.2f}%",
            ha="right", va="center", fontsize=9, fontweight="bold",
            color=NAVY, zorder=5)
    for y, r in zip(ys, base):
        v = r["tiers"]["eval"]["eer"]
        ax.barh(y, v, height=.42, color=S1, alpha=.9, lw=0, zorder=3)
        ax.text(v - .3, y, f"{v:.2f}%", ha="right", va="center", fontsize=10,
                fontweight="bold", color=SURFACE, zorder=5)
        ax.annotate("", xy=(v, y + .35), xytext=(pub, y + .35),
                    arrowprops=dict(arrowstyle="<->", color=S3, lw=1.5),
                    zorder=5)
        # U+2212 so the gap reads as a minus sign, not a hyphen
        gap = f"{v - pub:+.2f} pp".replace("-", "−")
        ax.text(pub + .3, y + .35, gap, ha="left", va="center", fontsize=9.5,
                fontweight="bold", color=S3, zorder=5)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['feature'][:4].upper()}-{r['feature'][4:]}\n"
                        "frame-level GMM" for r in base], fontsize=9)
    ax.set_ylim(-.55, len(base) - .2)
    ax.set_xlim(0, pub * 1.42)
    ax.set_xlabel("Tier 1 EER (%)   — lower is better", fontsize=9.5,
                  color=INK2)
    ax.set_title("Reproducing the published CQCC-GMM baseline",
                 fontsize=10.5, color=INK)
    ax.grid(axis="x", color=GRID, lw=.9); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(FIGS / "validation.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figures built from the saved per-clip score arrays. Nothing is retrained;
# these are different views of results that already exist.
# --------------------------------------------------------------------------
TAG = {"pooled-GMM": "pooledgmm", "pooled-SVM": "pooledsvm",
       "frame-GMM": "framegmm"}


def _scores(r, tier):
    f = (RESULTS / f"scores_w2v2_{tier}.npy" if r["model"] == "wav2vec2"
         else RESULTS / f"scores_{TAG[r['model']]}_{r['feature']}_{tier}.npy")
    return np.load(f) if f.exists() else None


def _labels(tier):
    import sys
    sys.path.insert(0, str(PROJECT / "src"))
    from data import ASVspoofSplit, InTheWild
    return (InTheWild().labels if tier == "itw"
            else ASVspoofSplit("eval", lazy=True).labels)


def fig_det(rows):
    """DET curves -- the standard anti-spoofing plot.

    The EER is one point on this curve (where the two error rates cross).
    Plotting the whole curve shows the trade-off at every other operating
    point, which a single EER hides.
    """
    import sys
    sys.path.insert(0, str(PROJECT / "src"))
    from metrics import compute_det_curve

    y = _labels("itw")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    for ax, tier, title in ((axes[0], "eval", "Tier 1 — lab benchmark"),
                            (axes[1], "itw", "Tier 2 — real-world audio")):
        lab = _labels(tier)
        for r in sorted(rows, key=lambda r: r["t2"]):
            s = _scores(r, tier)
            if s is None:
                continue
            frr, far, _ = compute_det_curve(s[lab == 0], s[lab == 1])
            ax.plot(100 * far, 100 * frr, lw=1.5, alpha=.85,
                    color=COLOR.get(r["model"], MUTED))
        ax.plot([0, 100], [0, 100], ls=":", lw=1, color=BASELINE)
        ax.set_xlim(0, 60); ax.set_ylim(0, 60)
        ax.set_xlabel("False acceptance rate (%)", fontsize=9.5, color=INK2)
        ax.set_title(title, fontsize=11, color=INK)
        ax.grid(color=GRID, lw=.7); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    axes[0].set_ylabel("False rejection rate (%)", fontsize=9.5, color=INK2)
    # The diagonal gets a legend entry rather than an in-axes label: at this
    # zoom every corner of the right panel already has a curve running
    # through it, so floating text lands on top of the data.
    handles = [plt.Line2D([], [], color=c, lw=2, label=k)
               for k, c in COLOR.items()]
    handles.append(plt.Line2D([], [], color=BASELINE, ls=":", lw=1.2,
                              label="EER line (FRR = FAR)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(.5, -.03))
    fig.suptitle("Every operating point, not just the EER", fontsize=12,
                 color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(FIGS / "det.png", dpi=170, facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)


def fig_distributions(rows):
    """Score distributions for the best and the worst system, side by side.

    Same axes, same clips. The left panel separates; the right panel
    separates just as cleanly in the wrong direction.
    """
    lab = _labels("itw")
    best = min(rows, key=lambda r: r["t2"])
    worst = max(rows, key=lambda r: r["t2"])
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9))
    for ax, r in ((axes[0], best), (axes[1], worst)):
        s = _scores(r, "itw")
        lo, hi = np.percentile(s, [0.5, 99.5])
        bins = np.linspace(lo, hi, 55)
        for cls, col, nm in ((0, S1, "truly real"), (1, S2, "truly cloned")):
            ax.hist(s[lab == cls], bins=bins, alpha=.72, color=col,
                    label=nm, lw=0)
            ax.axvline(s[lab == cls].mean(), color=col, ls="--", lw=1.6)
        inverted = s[lab == 1].mean() > s[lab == 0].mean()
        ax.set_title(f"{name_of(r)} — {r['t2']:.1f}% EER"
                     + ("   (inverted)" if inverted else "   (correct order)"),
                     fontsize=10.5, color=CRIT if inverted else INK)
        ax.set_xlabel("model score  →  “sounds real”", fontsize=9, color=INK2)
        ax.set_yticks([]); ax.grid(axis="x", color=GRID, lw=.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "distributions.png", dpi=170, facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)


def fig_confusion(rows):
    """Confusion matrices at each system's equal-error operating point."""
    lab = _labels("itw")
    import sys
    sys.path.insert(0, str(PROJECT / "src"))
    from metrics import compute_eer

    pick = [min(rows, key=lambda r: r["t2"]),
            [r for r in rows if r["model"] == "wav2vec2"][0],
            max(rows, key=lambda r: r["t2"])]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5))
    for ax, r in zip(axes, pick):
        s = _scores(r, "itw")
        _, thr = compute_eer(s, lab)
        pred = np.where(s >= thr, 0, 1)
        cm = np.array([[int(((pred == p) & (lab == a)).sum())
                        for p in (0, 1)] for a in (0, 1)], dtype=float)
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{pct[i, j]:.1f}%\n{int(cm[i, j]):,}",
                        ha="center", va="center", fontsize=9.5,
                        color=WHITE_ if pct[i, j] > 55 else INK)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["said real", "said cloned"], fontsize=8.5)
        ax.set_yticklabels(["is real", "is cloned"], fontsize=8.5)
        ax.set_title(f"{name_of(r)}\n{r['t2']:.1f}% EER", fontsize=10,
                     color=INK)
        ax.tick_params(colors=MUTED, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Where the errors fall, at each system's equal-error point",
                 fontsize=11.5, color=INK)
    fig.tight_layout()
    fig.savefig(FIGS / "confusion.png", dpi=170, facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)


def fig_hyperparams():
    """The two searches, with the whole curve rather than the winner.

    Both searches are flat near their optimum. That is worth showing rather
    than hiding: it means the reported results do not balance on a knife-edge
    choice, and it is the honest reason not to over-claim the exact value.
    """
    sw = RESULTS / "hyperparam_sweep.json"
    if not sw.exists():
        return
    d = json.load(open(sw))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    # --- left: GMM component sweep -------------------------------------
    ax = axes[0]
    for kind, col in (("cqcc20", S1), ("cqcc30", S2), ("mfcc", S3)):
        pts = d["pooled_gmm"][kind]["points"]
        ks = [p["n_components"] for p in pts]
        ev = [p["dev_eer"] for p in pts]
        ax.plot(ks, ev, "-o", color=col, lw=1.9, ms=5, label=kind)
        b = d["pooled_gmm"][kind]["best"]
        ax.scatter([b["n_components"]], [b["dev_eer"]], s=150, zorder=5,
                   facecolor="none", edgecolor=col, lw=2.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("GMM components (pooled)", fontsize=10, color=INK2)
    ax.set_ylabel("dev EER (%)", fontsize=10, color=INK2)
    ax.set_title("Pooled GMM search — full train, full dev\n"
                 "chosen on dev, not on any test tier",
                 fontsize=11, color=INK)
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.annotate("ringed = selected", xy=(0.97, 0.95), xycoords="axes fraction",
                ha="right", fontsize=8.5, color=MUTED)

    # --- right: SVM grid for the proposal's feature ---------------------
    # These cells are SEARCH scores, not the final model's dev EER. Each is
    # fit on a 5,580-clip stratified subsample and scored on 6,000 dev clips,
    # because a full-train RBF fit at all nine points would dominate the
    # runtime of the whole classical arm. The winner is then refit on all
    # 25,380 train clips and scored on all 24,844 dev clips -- that refit is
    # what the slide's table reports, and it is a different number (0.67 here
    # against 0.59 refit). Labelled explicitly: the two were once shown side
    # by side with the same "dev EER" caption and read as a contradiction.
    ax = axes[1]
    pts = d["pooled_svm"]["cqcc20"]["points"]
    sel = d["pooled_svm"]["cqcc20"]["best"]
    Cs = sorted({p["C"] for p in pts})
    Gs = [str(g) for g in ("scale", "0.001", "0.01")]
    M = np.array([[next(p["dev_eer"] for p in pts
                        if p["C"] == c and p["gamma"] == g)
                   for g in Gs] for c in Cs])
    im = ax.imshow(M, cmap="Blues_r", aspect="auto")
    best = min(M.flatten())
    n_tied = int(np.sum(np.abs(M - best) < 1e-9))
    for i in range(len(Cs)):
        for j in range(len(Gs)):
            tie = abs(M[i, j] - best) < 1e-9
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=10, fontweight="bold" if tie else "normal",
                    color=CRIT if tie else INK)
    # ring the cell actually selected -- with n_tied cells equal, the scan
    # order (C ascending, then gamma) settles it, which takes the smallest C
    # among the tied: the least complex of the equally good models.
    si = Cs.index(sel["C"]); sj = Gs.index(str(sel["gamma"]))
    ax.add_patch(plt.Rectangle((sj - .5, si - .5), 1, 1, fill=False,
                               edgecolor=CRIT, lw=2.6, zorder=6))
    ax.set_xticks(range(len(Gs))); ax.set_xticklabels(Gs, fontsize=9)
    ax.set_yticks(range(len(Cs)))
    ax.set_yticklabels([f"C={c:g}" for c in Cs], fontsize=9)
    ax.set_xlabel("gamma", fontsize=10, color=INK2)
    ax.set_title("Step 1 — RBF SVM search, CQCC-20\n"
                 "selection score (%) on a subsample",
                 fontsize=11, color=INK)
    ax.tick_params(colors=MUTED, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.annotate(f"red = tied best, {n_tied} cells   ·   box = selected "
                f"(C={sel['C']:g}, gamma={sel['gamma']}, smallest C of the tied)\n"
                f"fit on 5,580 train clips, scored on 6,000 dev clips — "
                f"not the final dev EER",
                xy=(0.5, -0.30), xycoords="axes fraction", ha="center",
                fontsize=8.3, color=MUTED)

    fig.tight_layout()
    fig.savefig(FIGS / "hyperparams.png", dpi=170, facecolor=SURFACE,
                bbox_inches="tight")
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
    box(6.4, 1.3, 2.6, 1.9, "EVALUATION TIERS",
        "1  in-domain\n2  In-the-Wild\n3  telephony codec (next)",
        "#e9f6f0", S3)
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


def fig_three_tiers(rows):
    """EER across all three tiers, one line per system.

    The point of the project is the *trajectory*, not any single tier, so this
    plots the trajectory directly: lab, then real-world audio, then the same
    real-world audio through a phone line. Systems are drawn in the figures'
    usual family colours so this reads against the other panels.
    """
    have = [r for r in rows if r.get("t3") is not None]
    if not have:
        return None
    d = sorted(have, key=lambda r: r["t3"])
    fig, ax = plt.subplots(figsize=(11.8, 6.0))
    ax.axhline(50, color=CRIT, ls="--", lw=1.6)
    # on the left, where no system's label sits
    ax.text(0.02, 51.4, "50% = random guessing", color=CRIT, fontsize=9)

    x = [0, 1, 2]
    for r in d:
        c = COLOR.get(r["model"], MUTED)
        ax.plot(x, [r["t1"], r["t2"], r["t3"]], "-o", color=c, lw=1.9,
                ms=6, alpha=.9)

    # Labels at Tier 3 collide -- several systems land within a point of each
    # other. Spread them just enough to be readable, keeping the original
    # order, and draw a leader line back to the true value so the nudge cannot
    # be mistaken for the data.
    span = max(r["t3"] for r in d) - min(r["t3"] for r in d)
    gap = max(span, 1.0) * 0.052
    ys, last = [], -1e9
    for r in d:                                    # ascending by t3
        y = max(r["t3"], last + gap)
        ys.append(y)
        last = y
    for r, y in zip(d, ys):
        c = COLOR.get(r["model"], MUTED)
        ax.annotate(f"  {name_of(r)}", (2.04, y), fontsize=8.5, color=c,
                    va="center", annotation_clip=False)
        if abs(y - r["t3"]) > 0.3:
            ax.plot([2.0, 2.035], [r["t3"], y], color=c, lw=.7, alpha=.65,
                    clip_on=False)
    ax.set_xticks(x)
    ax.set_xticklabels(["Tier 1\nlab benchmark",
                        "Tier 2\nreal-world audio",
                        "Tier 3\n+ telephone channel"], fontsize=10)
    ax.set_xlim(-0.15, 2.95)
    ax.set_ylabel("Equal Error Rate (%)", fontsize=10, color=INK2)
    ax.set_title("Every system, across all three tiers", fontsize=12,
                 color=INK)
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "three_tiers.png", dpi=170, facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)
    return True


def fig_ablation():
    """What each block of the pooled vector is worth, per tier.

    Drawn as the COST of removing a block rather than the raw EER, because the
    interesting quantity is the contribution, and because the cost separates
    the tiers in a way the raw numbers do not.
    """
    p = RESULTS / "ablation_results.json"
    if not p.exists():
        return None
    d = json.load(open(p))["pooled_gmm"]
    kinds = [k for k in ("mfcc", "cqcc20", "cqcc30") if k in d]
    if not kinds:
        return None

    tier_keys, tier_lab = [], []
    for k, lab in (("eval", "Tier 1 lab"), ("itw", "Tier 2 wild"),
                   ("itwtel", "Tier 3 phone")):
        if all(k in next(iter(d[kind].values())) for kind in kinds):
            tier_keys.append(k); tier_lab.append(lab)
    cols = {"eval": S1, "itw": S2, "itwtel": S4}

    fig, axes = plt.subplots(1, len(kinds), figsize=(5.6 * len(kinds), 5.0),
                             squeeze=False, sharey=True)
    for ci, kind in enumerate(kinds):
        ax = axes[0][ci]
        rows_ = d[kind]
        full_name = next(n for n in rows_ if n.startswith("full"))
        full = rows_[full_name]
        others = [n for n in rows_ if n != full_name]
        ypos = np.arange(len(others))
        h = 0.8 / len(tier_keys)
        for ti, tk in enumerate(tier_keys):
            vals = [rows_[n][tk] - full[tk] for n in others]
            ax.barh(ypos + ti * h - 0.4 + h / 2, vals, height=h * .92,
                    color=cols[tk], label=tier_lab[ti] if ci == 0 else None)
        ax.axvline(0, color=BASELINE, lw=1.2)
        ax.set_yticks(ypos)
        if ci == 0:
            ax.set_yticklabels([n.replace(" (no static)", "")
                                .replace(" (no std)", "").replace(" (no mean)", "")
                                for n in others], fontsize=9)
        ax.set_title(f"{kind}  (full = {full['dims']}d)", fontsize=11,
                     color=INK)
        ax.set_xlabel("EER cost of removing this block (pp)", fontsize=9.5,
                      color=INK2)
        ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Feature ablation — what each part of the pooled vector buys",
                 fontsize=12.5, color=INK)
    fig.tight_layout()
    fig.savefig(FIGS / "ablation.png", dpi=170, facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)
    return True


def copy_result_figures():
    """Bring figures the analysis modules wrote into figures/.

    tsne_embeddings.py and attention.py save beside their JSON, in results/,
    because they belong to the project rather than to the deck. make_deck's
    pic() reads only from figures/, so copy rather than teach every consumer
    two locations.
    """
    import shutil
    done = []
    for n in ("tsne_embeddings.png", "attention_patterns.png"):
        src = RESULTS / n
        if src.exists():
            shutil.copy2(src, FIGS / n)
            done.append(n)
    return done


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    cls, mod, rows = load()
    fig_pipeline()
    fig_dumbbell(rows)
    fig_scatter(rows)
    fig_inversion(cls)
    fig_family(rows)
    fig_validation(cls)
    fig_det(rows)
    fig_distributions(rows)
    fig_confusion(rows)
    fig_hyperparams()
    if fig_three_tiers(rows):
        print("   (three_tiers.png built — Tier 3 present)")
    if fig_ablation():
        print("   (ablation.png built)")
    for n in copy_result_figures():
        print(f"   (copied {n} from results/)")
    print("figures ->", FIGS)
    for p in sorted(FIGS.glob("*.png")):
        print(f"   {p.name}")
