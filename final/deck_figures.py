"""Presentation-sized variants of three figures, for the final deck.

The problem these solve is purely one of rendering, not of data. The shared
figures in supporting_material/figures/ are drawn large — three_tiers.png is
11.8in wide, tsne_embeddings.png is 16.2in — because the long deck and the
report give them a full page. The final deck gives them a third of a slide,
so python-pptx scales them down by 0.33x-0.6x and every label inside scales
with it:

    figure              drawn at   shown at   8.5pt label lands at
    three_tiers.png     11.8in      6.96in          5.0pt
    tsne_embeddings.png 16.2in      5.30in          2.8pt
    pipeline.png        12.0in      7.60in          5.4pt

Nothing below 7pt is readable from the back of a room, so those labels were
decoration rather than information.

The fix is to render each figure AT the size the slide gives it. At 1:1 a
matplotlib fontsize of 11 is 11pt on the slide, because a matplotlib inch and
a PowerPoint inch are the same inch. Everything here reads the same cached
results as the shared figures -- same numbers, same colours, same ordering --
and differs only in how large it is drawn and how much of the labelling is
left to the slide instead of baked into the image.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "supporting_material"))

from build_figures import (                                     # noqa: E402
    load, name_of, COLOR, SHORT, FIGS, RESULTS,
    INK, INK2, MUTED, GRID, CRIT, S4)

# the t-SNE scatter colours, as src/tsne_embeddings.py defines them
S_BONA, S_SPOOF = "#2a78d6", "#eb6834"

# Displayed size on the slide. Changing a number here means changing the
# matching pic() call in make_final_deck.py -- the whole point is that the
# two agree, so they are asserted against each other at build time.
THREE_TIERS_IN = (10.0, 3.5)
TSNE_IN = (5.3, 1.78)
PIPELINE_IN = (8.3, 8.3 * 4.4 / 12)      # keeps the drawing's own aspect
DUMBBELL_IN = (11.5, 3.7)
SWEEP_IN = (5.45, 2.75)
SVM_IN = (5.45, 2.75)
INVERSION_IN = (7.1, 2.75)
VALIDATION_IN = (5.3, 2.15)
CONFUSION_IN = (6.3, 2.25)

# The slide background is white. SURFACE (#fcfcfb) is the shared figures'
# warm off-white, which on a page is invisible and on a slide draws a faint
# rectangle around every figure. These render onto the slide's own white.
PAPER = "#ffffff"


def fig_three_tiers_deck(rows):
    """The trajectory chart, drawn for a slide rather than for a page.

    Two differences from the shared version, both about what a room can read:

    1. No per-system labels. Ten of them at 8.5pt became 5pt once scaled, and
       spreading them far enough apart to be legible at presentation size
       would have displaced them further than the data they point at. The
       colour legend carries the same information at 11pt -- four families
       rather than ten systems -- and the table beside the chart names the
       specific systems that matter.
    2. No figure title. The slide already has a headline; repeating it inside
       the image spends vertical space that the plot needs.

    wav2vec2 is drawn heavier and labelled directly, because it is the one
    line the audience is asked to follow across all three tiers.
    """
    have = [r for r in rows if r.get("t3") is not None]
    if not have:
        return None
    fig, ax = plt.subplots(figsize=THREE_TIERS_IN)
    x = [0, 1, 2]

    # Labelled through the legend rather than annotated on the line itself.
    # As floating text it had nowhere to sit: above the line at the left it
    # ran into the legend, and further right the rising curves cross it.
    ax.axhline(50, color=CRIT, ls="--", lw=1.8, zorder=1,
               label="50% = random guessing")

    seen = set()
    for r in sorted(have, key=lambda r: r["t3"]):
        fam = r["model"]
        c = COLOR.get(fam, MUTED)
        modern = fam == "wav2vec2"
        ax.plot(x, [r["t1"], r["t2"], r["t3"]], "-o",
                color=c, lw=3.2 if modern else 1.9, ms=8 if modern else 6,
                alpha=1.0 if modern else .85, zorder=4 if modern else 3,
                label=SHORT.get(fam, fam) if fam not in seen else None)
        seen.add(fam)

    ax.set_xticks(x)
    ax.set_xticklabels(["Tier 1\nlab", "Tier 2\nreal world",
                        "Tier 3\nphone line"], fontsize=12)
    ax.set_xlim(-0.08, 2.08)
    ax.set_ylim(-4, 95)
    ax.set_ylabel("Equal Error Rate (%)\nlower is better", fontsize=11.5,
                  color=INK2)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=11)
    # Outside the axes, in a reserved right-hand column. Ten trajectories
    # crossing twice leave no empty corner: upper left the box covered the
    # steep pooled-SVM rise, lower right it covered wav2vec2 at Tier 3. A
    # legend that hides the data it explains is worse than no legend.
    ax.legend(fontsize=11.5, loc="center left", bbox_to_anchor=(1.02, .52),
              frameon=False, labelspacing=.85, handlelength=1.9,
              borderaxespad=0)
    # tight_layout ignores a legend placed outside, and bbox_inches="tight"
    # would change the saved size -- which is the one thing that must not
    # change, since the slide shows this figure at exactly figsize.
    fig.subplots_adjust(left=.088, right=.735, top=.975, bottom=.165)
    out = FIGS / "three_tiers_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_tsne_deck():
    """The three embedding maps, with every scrap of text taken out.

    src/tsne_embeddings.py caches the 2-D coordinates it computed in
    results/embeddings_*.npz, so this re-renders the same points -- no model
    is loaded and no t-SNE is recomputed. The panel titles, the suptitle and
    the legend are dropped because at 5.3in wide they land between 2.8 and
    3.6pt; the slide draws the tier labels in deck type above the panels and
    names the two colours in its subtitle instead.
    """
    panels = []
    for tier in ("eval", "itw", "itwtel"):
        f = RESULTS / f"embeddings_{tier}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        panels.append((z["tsne"], z["labels"]))

    fig, axes = plt.subplots(1, 3, figsize=TSNE_IN, squeeze=False)
    for ax, (Z, y) in zip(axes[0], panels):
        for cls, col in ((0, S_BONA), (1, S_SPOOF)):
            m = y == cls
            ax.scatter(Z[m, 0], Z[m, 1], s=1.6, c=col, alpha=.55,
                       linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c3c2b7")
            sp.set_linewidth(.8)
    fig.subplots_adjust(left=.004, right=.996, top=.99, bottom=.01,
                        wspace=.045)
    out = FIGS / "tsne_deck.png"
    fig.savefig(out, dpi=300, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_pipeline_deck():
    """The same block diagram, drawn at the width the slide gives it.

    Identical geometry to build_figures.fig_pipeline -- same boxes, same
    coordinates, same arrows -- at 8.8in instead of 12in, with the type sized
    so it survives the trip: 11.5pt headings and 10pt bodies on the slide,
    against 6.6 and 5.7 before.
    """
    from build_figures import BASELINE, S2, S3
    fig, ax = plt.subplots(figsize=PIPELINE_IN)
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.4); ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc=INK):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                                   lw=1.8, zorder=2, joinstyle="round"))
        ax.text(x + w / 2, y + h - .34, title, ha="center", fontsize=11.5,
                fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h / 2 - .3, body, ha="center", va="center",
                fontsize=10, color=tc, zorder=3, linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))

    box(.2, 1.5, 2.0, 1.4, "INPUT", "ASVspoof 2019 LA\n25,380 clips\nA01–A06",
        "#eef2f7", BASELINE)
    box(3.0, 2.5, 2.6, 1.6, "DEEP — 70%",
        "wav2vec2-base\n94.4M params\nfine-tuned", "#ece9f7", S4)
    # "MFCC + CQCC" read as though the two feature sets were concatenated.
    # They are three separate systems; nothing is ever combined.
    box(3.0, .3, 2.6, 1.6, "CLASSICAL — 30%",
        "MFCC or CQCC\nGMM / SVM", "#fdeee7", S2)
    # Plain words, matching the slides: the diagram used to say "in-domain",
    # "telephony codec" and "generalisation verdict", none of which appear
    # anywhere else in this deck any more.
    box(6.4, 1.3, 2.6, 1.9, "THREE TESTS",
        "1  lab\n2  real world\n3  phone line", "#e9f6f0", S3)
    box(9.8, 1.5, 2.0, 1.4, "OUTPUT",
        "real or fake\n+ how much\nit drops", "#eef2f7", BASELINE)

    arrow(2.2, 2.2, 3.0, 3.1); arrow(2.2, 2.0, 3.0, 1.1)
    arrow(5.6, 3.1, 6.4, 2.6); arrow(5.6, 1.1, 6.4, 1.9)
    arrow(9.0, 2.25, 9.8, 2.2)
    # Left-aligned from 6.05 rather than centred on 7.7: the type is larger
    # here, and centred the line reached back to x=5.1, which put its first
    # words inside the CLASSICAL box. 6.05 clears the box edge at 5.6.
    ax.text(6.05, .62, "same 4-second window for both — identical input",
            ha="left", fontsize=9.5, color=MUTED, style="italic")
    fig.tight_layout()
    out = FIGS / "pipeline_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_dumbbell_deck(rows):
    """Every system's jump from the lab to real audio, in one picture.

    This replaces the ten-row results table on the slide. The table is still
    in the long deck; for a room, a line that starts short and ends long is
    read instantly and a grid of thirty numbers is not.
    """
    d = sorted(rows, key=lambda r: r["t2"])
    fig, ax = plt.subplots(figsize=DUMBBELL_IN)
    ax.axvline(50, color=CRIT, ls="--", lw=1.8, zorder=1)
    ax.text(51.2, len(d) - .3, "50% = random guessing", color=CRIT,
            fontsize=11, fontweight="bold", va="top")
    for i, r in enumerate(d):
        c = COLOR[r["model"]]
        ax.plot([r["t1"], r["t2"]], [i, i], color=c, lw=3.0, alpha=.6,
                solid_capstyle="round", zorder=2)
        # No Tier 3 marker. The slide's caption is "it starts at the lab
        # score and ends at the real-world score, so shorter is better" --
        # and for the two pooled SVMs the Tier 3 diamond sits far to the
        # LEFT of Tier 2, so the longest lines belonged to the systems with
        # the best Tier 3 scores. The picture contradicted its own caption.
        # Tier 3 arrives on the next slide, where the whole trajectory is
        # the point.
        ax.scatter([r["t1"]], [i], s=74, facecolor=PAPER, edgecolor=c,
                   lw=2.2, zorder=3)
        ax.scatter([r["t2"]], [i], s=80, color=c, zorder=3)
        ax.annotate(f"{r['t1']:.1f}", (r["t1"], i), xytext=(-9, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=10, color=INK2)
        # Keep every Tier-2 label on its own side of the 50% line: a bold
        # "47.9" drawn to the RIGHT of its marker lands entirely right of
        # the dashed line and reads as "worse than guessing" -- the opposite
        # of what the number says.
        flip = 44 <= r["t2"] < 50
        ax.annotate(f"{r['t2']:.1f}%", (r["t2"], i),
                    xytext=(-12 if flip else 12, 0),
                    textcoords="offset points",
                    ha="right" if flip else "left", va="center",
                    fontsize=11, fontweight="bold", color=INK)
    ax.set_yticks(range(len(d)))
    # disp() spells the features the way every slide and table does
    # (CQCC-20, not cqcc20), so the picture and the words agree.
    from make_deck import disp
    ax.set_yticklabels([disp(r) for r in d], fontsize=11)
    ax.set_xlim(-7, 106); ax.set_ylim(-.7, len(d) - .25)
    ax.set_xlabel("Equal Error Rate (%)        ○ Tier 1 lab        "
                  "● Tier 2 real world", fontsize=11.5, color=INK2)
    ax.grid(axis="x", color=GRID, lw=.9); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=10.5)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    fig.tight_layout()
    out = FIGS / "dumbbell_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_sweep_deck():
    """How the GMM setting was chosen: the whole curve, not just the winner.

    Only the GMM panel. The shared figure also carries the SVM grid, but
    that one needs a caveat spoken aloud -- its cells are selection scores
    from a subsample, not the final dev figure -- and a slide that needs a
    caveat to avoid being wrong is a slide that invites the wrong question.
    The SVM's settings were chosen the same way and the slide says so.
    """
    sw = RESULTS / "hyperparam_sweep.json"
    if not sw.exists():
        return None
    import json
    d = json.load(open(sw))
    fig, ax = plt.subplots(figsize=SWEEP_IN)
    ks = None
    for kind, col, labl in (("cqcc20", "#2a78d6", "CQCC-20"),
                            ("cqcc30", "#eb6834", "CQCC-30"),
                            ("mfcc", "#1baf7a", "MFCC")):
        pts = d["pooled_gmm"][kind]["points"]
        ks = [p["n_components"] for p in pts]
        ax.plot(ks, [p["dev_eer"] for p in pts], "-o", color=col, lw=2.4,
                ms=7, label=labl)
        b = d["pooled_gmm"][kind]["best"]
        ax.scatter([b["n_components"]], [b["dev_eer"]], s=260, zorder=5,
                   facecolor="none", edgecolor=col, lw=2.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of components in the GMM", fontsize=10.5,
                  color=INK2)
    ax.set_ylabel("Tuning-set EER (%)\nlower is better", fontsize=10,
                  color=INK2)
    ax.grid(color=GRID, lw=.9); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9.5)
    # centre right: every curve is low or flat there, so the box sits
    # in empty space instead of over the MFCC line
    ax.legend(frameon=False, fontsize=10, loc="center right")
    # Bottom left: every curve starts high on the left, so this corner is
    # the only empty one. Under the legend it collided with it.
    ax.annotate("ringed = chosen", xy=(.02, .04),
                xycoords="axes fraction", ha="left", fontsize=9.5,
                color=MUTED)
    fig.tight_layout()
    out = FIGS / "sweep_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_svm_deck():
    """The SVM grid: nine settings, three feature sets, as a heat map.

    The GMM search is a curve because its one setting is ordered. The SVM
    has two settings and no natural ordering between them, so a grid of
    cells is the honest shape -- and it shows at a glance that CQCC's cells
    are nearly all equally good while MFCC's are nearly all equally poor.

    The cells are SELECTION scores, measured on a subsample; the slide says
    so. They are not the final dev figures.
    """
    sw = RESULTS / "hyperparam_sweep.json"
    if not sw.exists():
        return None
    import json
    d = json.load(open(sw))
    feats = ("mfcc", "cqcc20", "cqcc30")
    names = ("MFCC", "CQCC-20", "CQCC-30")
    combos = [(C, gam) for C in (1.0, 10.0, 100.0)
              for gam in ("scale", "0.001", "0.01")]

    M = np.array([[next(p["dev_eer"] for p in d["pooled_svm"][f]["points"]
                        if p["C"] == C and str(p["gamma"]) == gam)
                   for f in feats] for C, gam in combos])

    fig, ax = plt.subplots(figsize=SVM_IN)
    # per-column normalisation: MFCC sits around 12% and CQCC around 1%, so
    # one shared scale would paint the whole CQCC half a single flat colour
    norm = (M - M.min(axis=0)) / np.ptp(M, axis=0)
    ax.imshow(norm, cmap="Blues_r", aspect="auto", vmin=0, vmax=1)

    best = {j: min(range(len(combos)), key=lambda i: M[i, j])
            for j in range(len(feats))}
    for i in range(len(combos)):
        for j in range(len(feats)):
            chosen = (d["pooled_svm"][feats[j]]["best"]["C"],
                      str(d["pooled_svm"][feats[j]]["best"]["gamma"]))
            is_pick = combos[i] == chosen
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=9.5, fontweight="bold" if is_pick else "normal",
                    color="#ffffff" if norm[i, j] < .45 else INK)
            if is_pick:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1,
                                           fill=False, edgecolor=CRIT,
                                           lw=2.0, zorder=5))
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_yticks(range(len(combos)))
    ax.set_yticklabels([f"C={C:g}   γ={gam}" for C, gam in combos],
                       fontsize=9)
    ax.set_xlabel("Every cell is a tuning-set EER (%) — lower is better",
                  fontsize=9.5, color=INK2)
    ax.tick_params(colors=MUTED, length=0)
    for t in ax.get_yticklabels() + ax.get_xticklabels():
        t.set_color(INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    out = FIGS / "svm_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_inversion_deck(cls):
    """What a score above 50% actually looks like.

    The single most useful picture in the deck for an audience meeting the
    idea cold: two humps, and the fake one sits on the "sounds real" side.
    """
    from config import BONAFIDE, SPOOF
    from data import InTheWild
    tag = {"frame-GMM": "framegmm", "pooled-GMM": "pooledgmm",
           "pooled-SVM": "pooledsvm"}
    worst = max(cls, key=lambda r: r["tiers"]["itw"]["eer"])
    f = RESULTS / f"scores_{tag[worst['model']]}_{worst['feature']}_itw.npy"
    if not f.exists():
        return None
    sc = np.load(f)
    y = InTheWild().labels
    mb, ms = sc[y == BONAFIDE].mean(), sc[y == SPOOF].mean()

    fig, ax = plt.subplots(figsize=INVERSION_IN)
    bins = np.linspace(*np.percentile(sc, [.5, 99.5]), 60)
    # No in-figure legend: at this size the only free corner is the one the
    # red headline needs. The slide names the two colours instead.
    ax.hist(sc[y == BONAFIDE], bins=bins, alpha=.75, lw=0, color="#2a78d6")
    ax.hist(sc[y == SPOOF], bins=bins, alpha=.75, lw=0, color="#eb6834")
    ax.axvline(mb, color="#2a78d6", ls="--", lw=1.8)
    ax.axvline(ms, color="#eb6834", ls="--", lw=1.8)
    top = ax.get_ylim()[1]
    ax.annotate("", xy=(ms, top * .84), xytext=(mb, top * .84),
                arrowprops=dict(arrowstyle="<->", color=CRIT, lw=2.0))
    ax.text((mb + ms) / 2, top * .94, "the fakes score HIGHER on "
            "“sounds real”", ha="center", va="bottom",
            fontsize=12, color=CRIT, fontweight="bold")
    ax.set_ylim(0, top * 1.2)
    ax.set_xlabel("what the system thinks   →   higher = "
                  "“this is a real voice”", fontsize=11.5,
                  color=INK2)
    ax.set_yticks([])
    ax.grid(axis="y", color=GRID, lw=.9); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=11)
    fig.tight_layout()
    out = FIGS / "inversion_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_validation_deck(cls):
    """Our two baseline systems against the published number."""
    base = [r for r in cls if r.get("published_eer")]
    if not base:
        return None
    base.sort(key=lambda r: -r["tiers"]["eval"]["eer"])
    pub = base[0]["published_eer"]
    fig, ax = plt.subplots(figsize=VALIDATION_IN)
    ys = np.arange(len(base), dtype=float)[::-1]
    ax.axvline(pub, color="#10233d", ls="--", lw=1.8, zorder=4)
    ax.text(pub - .22, len(base) - .34, f"published  {pub:.2f}%",
            ha="right", va="center", fontsize=10.5, fontweight="bold",
            color="#10233d", zorder=5)
    for y, r in zip(ys, base):
        v = r["tiers"]["eval"]["eer"]
        ax.barh(y, v, height=.44, color="#2a78d6", alpha=.92, lw=0, zorder=3)
        ax.text(v - .28, y, f"{v:.2f}%", ha="right", va="center",
                fontsize=11.5, fontweight="bold", color="#ffffff", zorder=5)
        gap = f"{v - pub:+.2f}".replace("-", "−")
        ax.text(pub + .28, y + .34, gap, ha="left", va="center",
                fontsize=11, fontweight="bold", color="#1baf7a", zorder=5)
    ax.set_yticks(ys)
    # Name the system, not just the feature set: there are three systems per
    # feature set, so "CQCC-20 = 7.91%" alone is ambiguous.
    ax.set_yticklabels([f"{r['feature'][:4].upper()}-{r['feature'][4:]}\n"
                        "frame-GMM" for r in base], fontsize=10.5)
    ax.set_ylim(-.5, len(base) - .15)
    ax.set_xlim(0, pub * 1.38)
    ax.set_xlabel("Tier 1 score (%)  —  lower is better", fontsize=11,
                  color=INK2)
    ax.grid(axis="x", color=GRID, lw=.9); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=0)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    fig.tight_layout()
    out = FIGS / "validation_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def fig_confusion_deck():
    """wav2vec2's confusion matrix at each tier, from the saved scores.

    Counts are recomputed from scores_w2v2_*.npy at each tier's own
    equal-error threshold, not reconstructed from the rounded precision and
    recall in the JSON -- a reconstruction would be a derived number
    presented as a measured one.
    """
    from build_figures import _scores, _labels
    import sys as _sys
    _sys.path.insert(0, str(RESULTS.parent / "src"))
    from metrics import compute_eer

    tiers = [("eval", "Tier 1 — lab"), ("itw", "Tier 2 — real world"),
             ("itwtel", "Tier 3 — phone")]
    row = dict(model="wav2vec2", feature="wav2vec2")
    fig, axes = plt.subplots(1, 3, figsize=CONFUSION_IN)
    for ax, (tier, title) in zip(axes, tiers):
        s = _scores(row, tier)
        lab = _labels(tier) if tier != "itwtel" else _labels("itw")
        if s is None:
            plt.close(fig)
            return None
        _, thr = compute_eer(s, lab)
        pred = np.where(s >= thr, 0, 1)
        cm = np.array([[int(((pred == p) & (lab == a)).sum())
                        for p in (0, 1)] for a in (0, 1)], dtype=float)
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{pct[i, j]:.1f}%", ha="center", va="center",
                        fontsize=11.5, fontweight="bold",
                        color="#ffffff" if pct[i, j] > 55 else INK)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["said\nreal", "said\nfake"], fontsize=10.5)
        ax.set_yticklabels(["is real", "is fake"], fontsize=10.5)
        ax.set_title(title, fontsize=11.5, color=INK, pad=8)
        ax.tick_params(colors=MUTED, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    out = FIGS / "confusion_deck.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    plt.close(fig)
    return out


def build_deck_figures():
    """Regenerate every variant, so the deck can never ship a stale one."""
    cls, _, rows = load()
    made = [fig_three_tiers_deck(rows), fig_tsne_deck(), fig_pipeline_deck(),
            fig_dumbbell_deck(rows), fig_sweep_deck(), fig_svm_deck(),
            fig_inversion_deck(cls), fig_validation_deck(cls),
            fig_confusion_deck()]
    return [p for p in made if p]


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for p in build_deck_figures():
        print(f"  {p.name}")
