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
    load, COLOR, SHORT, FIGS, RESULTS,
    INK, INK2, MUTED, GRID, CRIT, S4)

# the t-SNE scatter colours, as src/tsne_embeddings.py defines them
S_BONA, S_SPOOF = "#2a78d6", "#eb6834"

# Displayed size on the slide. Changing a number here means changing the
# matching pic() call in make_final_deck.py -- the whole point is that the
# two agree, so they are asserted against each other at build time.
THREE_TIERS_IN = (10.0, 3.5)
TSNE_IN = (5.3, 1.78)
PIPELINE_IN = (8.3, 8.3 * 4.4 / 12)      # keeps the drawing's own aspect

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
    ax.set_xticklabels(["Tier 1\nlab benchmark",
                        "Tier 2\nreal-world audio",
                        "Tier 3\n+ telephone channel"], fontsize=12)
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
    box(3.0, 2.5, 2.6, 1.6, "MODERN — 70%",
        "wav2vec2-base\n94.4M params\nfine-tuned", "#ece9f7", S4)
    box(3.0, .3, 2.6, 1.6, "CLASSICAL — 30%",
        "MFCC + CQCC\nGMM / SVM", "#fdeee7", S2)
    box(6.4, 1.3, 2.6, 1.9, "EVALUATION TIERS",
        "1  in-domain\n2  In-the-Wild\n3  telephony codec", "#e9f6f0", S3)
    box(9.8, 1.5, 2.0, 1.4, "OUTPUT",
        "real / cloned\n+ generalisation\nverdict", "#eef2f7", BASELINE)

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


def build_deck_figures():
    """Regenerate all three, so the deck can never ship a stale variant."""
    _, _, rows = load()
    made = [fig_three_tiers_deck(rows), fig_tsne_deck(), fig_pipeline_deck()]
    return [p for p in made if p]


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for p in build_deck_figures():
        print(f"  {p.name}")
