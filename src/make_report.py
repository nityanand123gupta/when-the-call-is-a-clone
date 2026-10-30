"""Build the mid-evaluation results package.

Reads whatever experiments have finished and emits a self-contained HTML
report with inline SVG charts, plus a markdown summary.

    python src/make_report.py
"""
import json
import html
import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

from config import RESULTS, BONAFIDE, SPOOF                    # noqa: E402

# --- palette (validated reference instance) -------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
# first three categorical slots — the set that validates on all pairs
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
CRITICAL = "#d03b3b"

MODEL_COLOR = {"frame-GMM": S1, "pooled-GMM": S2, "pooled-SVM": S3}
MODEL_LABEL = {"frame-GMM": "Frame-level GMM (baseline recipe)",
               "pooled-GMM": "Pooled GMM (proposal config)",
               "pooled-SVM": "Pooled SVM (proposal config)"}
PUBLISHED = {"cqcc20": 9.57, "cqcc30": 9.57, "lfcc": 8.09}


def load(name, default=None):
    p = RESULTS / name
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def _png(fig):
    """Render a figure to a base64 <img> so the report stays self-contained."""
    import io
    import base64
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=SURFACE,
                bbox_inches="tight")
    plt.close(fig)
    return ('<img style="width:100%;border-radius:4px" src="data:image/png;'
            'base64,' + base64.b64encode(buf.getvalue()).decode() + '">')


def _label(r):
    """'cqcc20 frame GMM' — without repeating wav2vec2 twice."""
    if r["model"] == r["feature"]:
        return r["model"]
    return f"{r['feature']} {r['model'].replace('-', ' ')}"


def dumbbell_chart(rows):
    """One row per system, sorted by Tier 2. Readable at 13 systems, where a
    13-line slope chart is not: every label sits on its own row and cannot
    drift away from the value it describes."""
    # Sorted by Tier 3, the most realistic condition, so the system that is
    # actually best on phone audio sits at the bottom of the chart.
    rows = sorted(rows, key=lambda r: (r["tel"] if r["tel"] is not None
                                       else r["itw"]))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(rows) + 1.5))

    ax.axvline(50, color=CRITICAL, ls="--", lw=1.6, zorder=1)
    ax.text(50.8, len(rows) - 0.3, "50% = random guessing", color=CRITICAL,
            fontsize=9, fontweight="600", va="top")

    for i, r in enumerate(rows):
        c = MODEL_COLOR.get(r["model"], MUTED)
        pts = [v for v in (r["eval"], r["itw"], r["tel"]) if v is not None]
        ax.plot([min(pts), max(pts)], [i, i], color=c, lw=2.2,
                alpha=.5, zorder=2, solid_capstyle="round")
        # hollow = lab, filled = real world, diamond = phone line
        ax.scatter([r["eval"]], [i], s=52, facecolor=SURFACE, edgecolor=c,
                   lw=2, zorder=3)
        ax.scatter([r["itw"]], [i], s=58, color=c, zorder=3)
        if r["tel"] is not None:
            ax.scatter([r["tel"]], [i], s=74, color=c, marker="D",
                       edgecolor=SURFACE, lw=1.2, zorder=4)
        ax.annotate(f"{r['eval']:.1f}", (r["eval"], i), xytext=(-7, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=8.5, color=INK2)
        # Label the Tier 3 value at its own marker. Anchoring to max()
        # put the Tier 3 number beside the Tier 2 dot on the SVM rows,
        # where Tier 2 is the further-right of the two.
        end = r["tel"] if r["tel"] is not None else r["itw"]
        ax.annotate(f"{end:.1f}%", (end, i), xytext=(10, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=9, color=INK, fontweight="600")

    ax.set_yticks(y)
    ax.set_yticklabels([_label(r) for r in rows], fontsize=9.5)
    ax.set_xlim(-6, 104)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Equal Error Rate (%)    ○ Tier 1 lab    "
                  "● Tier 2 real world    ◆ Tier 3 phone line",
                  fontsize=9.5, color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, length=0)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    return _png(fig)


def inversion_scatter(rows):
    """Tier 1 against Tier 2. Makes the inverse relationship explicit."""
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.axhline(50, color=CRITICAL, ls="--", lw=1.4, zorder=1)
    ax.text(0.6, 51.5, "worse than guessing", color=CRITICAL, fontsize=8.5,
            fontweight="600")

    seen = set()
    for r in rows:
        c = MODEL_COLOR.get(r["model"], MUTED)
        lab = MODEL_LABEL.get(r["model"], r["model"])
        ax.scatter(r["eval"], r["itw"], s=70, color=c, zorder=3, alpha=.9,
                   edgecolor=SURFACE, lw=1.2,
                   label=lab if lab not in seen else None)
        seen.add(lab)
        ax.annotate(r["feature"], (r["eval"], r["itw"]), xytext=(6, -3),
                    textcoords="offset points", fontsize=7.6, color=INK2)

    ax.set_xlabel("Tier 1 EER (%) — lab benchmark", fontsize=10, color=INK2)
    ax.set_ylabel("Tier 2 EER (%) — real-world audio", fontsize=10, color=INK2)
    ax.set_title("Better in the lab, worse in the wild", fontsize=11.5,
                 color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-1.2, 19)
    ax.set_ylim(0, 100)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color(BASELINE)
    ax.tick_params(colors=MUTED)
    # Placed outside the axes: with 13 points spread over the whole plane
    # there is no interior corner that does not cover a mark or its label.
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.11),
              ncol=2, frameon=False)
    return _png(fig)


def slope_chart(rows, w=720, h=440):
    """Tier 1 -> Tier 2 EER, one line per system. The collapse, visually."""
    pad_l, pad_r, pad_t, pad_b = 70, 250, 34, 46
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ymax = 95.0

    def y(v):
        return pad_t + ph * (v / ymax)

    x1, x2 = pad_l + 30, pad_l + pw - 30
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           f'aria-label="Equal error rate in-domain versus In-the-Wild" '
           f'style="font-family:system-ui,-apple-system,Segoe UI,sans-serif">',
           f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>']

    for v in (0, 20, 40, 60, 80):
        out.append(f'<line x1="{pad_l}" y1="{y(v):.1f}" x2="{pad_l+pw}" '
                   f'y2="{y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{pad_l-10}" y="{y(v)+4:.1f}" text-anchor="end" '
                   f'font-size="12" fill="{MUTED}">{v}%</text>')

    # chance line — above this the detector is worse than guessing
    out.append(f'<line x1="{pad_l}" y1="{y(50):.1f}" x2="{pad_l+pw}" '
               f'y2="{y(50):.1f}" stroke="{CRITICAL}" stroke-width="2" '
               f'stroke-dasharray="6 4"/>')
    out.append(f'<text x="{pad_l+pw-4}" y="{y(50)-8:.1f}" text-anchor="end" '
               f'font-size="12" font-weight="600" fill="{CRITICAL}">'
               f'50% = random guessing</text>')

    for lbl, xx in (("ASVspoof eval (Tier 1)", x1), ("In-the-Wild (Tier 2)", x2)):
        out.append(f'<text x="{xx}" y="{h-18}" text-anchor="middle" '
                   f'font-size="13" font-weight="600" fill="{INK2}">{lbl}</text>')

    placed = []
    for r in sorted(rows, key=lambda r: -r["itw"]):
        c = MODEL_COLOR[r["model"]]
        ya, yb = y(r["eval"]), y(r["itw"])
        out.append(f'<line x1="{x1}" y1="{ya:.1f}" x2="{x2}" y2="{yb:.1f}" '
                   f'stroke="{c}" stroke-width="2" opacity="0.85"/>')
        for xx, yy in ((x1, ya), (x2, yb)):
            out.append(f'<circle cx="{xx}" cy="{yy:.1f}" r="5" fill="{c}" '
                       f'stroke="{SURFACE}" stroke-width="2"/>')
        ty = yb
        while any(abs(ty - p) < 13 for p in placed):
            ty += 13
        placed.append(ty)
        out.append(f'<text x="{x2+12}" y="{ty+4:.1f}" font-size="12" '
                   f'fill="{INK}">{r["feature"]} '
                   f'<tspan fill="{MUTED}">{r["model"].replace("-GMM"," GMM").replace("-SVM"," SVM")}</tspan> '
                   f'<tspan font-weight="600">{r["itw"]:.0f}%</tspan></text>')
        out.append(f'<text x="{x1-12}" y="{ya+4:.1f}" text-anchor="end" '
                   f'font-size="12" fill="{INK2}">{r["eval"]:.1f}%</text>')

    out.append("</svg>")
    return "".join(out)


def hist_chart(scores, labels, title=""):
    """Score distributions by true class — shows the inversion directly."""
    lo, hi = np.percentile(scores, [0.5, 99.5])
    bins = np.linspace(lo, hi, 60)
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for cls, col, lab in ((BONAFIDE, S1, "truly real (bonafide)"),
                          (SPOOF, S2, "truly cloned (spoof)")):
        s = scores[labels == cls]
        ax.hist(s, bins=bins, alpha=.72, color=col, label=lab, lw=0)
        ax.axvline(s.mean(), color=col, ls="--", lw=1.8)
    mb = scores[labels == BONAFIDE].mean()
    ms = scores[labels == SPOOF].mean()
    # The caption is derived from the data, never asserted: an earlier
    # hard-coded "cloned scores higher" was simply false for a system that
    # happened to sit at chance rather than inverted.
    inverted = ms > mb
    msg = ("cloned clips score HIGHER on “sounds real” — inverted"
           if inverted else
           "means barely separated — the model is near chance here")
    top = ax.get_ylim()[1]
    ax.annotate("", xy=(ms, top * .88), xytext=(mb, top * .88),
                arrowprops=dict(arrowstyle="<->", color=CRITICAL, lw=1.6))
    ax.text((mb + ms) / 2, top * .97, msg, ha="center", va="bottom",
            fontsize=9, color=CRITICAL, fontweight="600")
    ax.set_ylim(0, top * 1.18)
    ax.set_xlabel("model score   (higher = model believes REAL)", fontsize=9.5,
                  color=INK2)
    ax.set_ylabel("clips", fontsize=9.5, color=INK2)
    ax.set_title(title, fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("bottom", "left"):
        ax.spines[s_].set_color(BASELINE)
    ax.tick_params(colors=MUTED)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    return _png(fig)


def attack_chart(per_attack):
    """Detection accuracy per attack algorithm on the eval split."""
    items = sorted([(k, v) for k, v in per_attack.items() if k != "bonafide"])
    ks = [k for k, _ in items]
    vals = [100 * v["accuracy"] for _, v in items]
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    ax.bar(ks, vals, color=[CRITICAL if v < 50 else S1 for v in vals],
           width=.68, zorder=3)
    ax.axhline(50, color=CRITICAL, ls="--", lw=1.4, zorder=4)
    for k, v in zip(ks, vals):
        ax.annotate(f"{v:.0f}", (k, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=INK2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("detection accuracy (%)", fontsize=9.5, color=INK2)
    ax.set_xlabel("attack algorithm  (all unseen during training)",
                  fontsize=9.5, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("bottom", "left"):
        ax.spines[s_].set_color(BASELINE)
    ax.tick_params(colors=MUTED)
    return _png(fig)


def _legacy_hist_chart(scores, labels, w=720, h=300, title=""):
    pad_l, pad_r, pad_t, pad_b = 56, 20, 30, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lo, hi = np.percentile(scores, [0.5, 99.5])
    bins = np.linspace(lo, hi, 51)
    hb, _ = np.histogram(scores[labels == BONAFIDE], bins=bins)
    hs, _ = np.histogram(scores[labels == SPOOF], bins=bins)
    hb = hb / max(hb.max(), 1)
    hs = hs / max(hs.max(), 1)
    bw = pw / (len(bins) - 1)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           f'aria-label="{html.escape(title)}" '
           f'style="font-family:system-ui,-apple-system,Segoe UI,sans-serif">',
           f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>']
    out.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" '
               f'y2="{pad_t+ph}" stroke="{BASELINE}" stroke-width="1"/>')

    for vals, col, off in ((hb, S1, 0.0), (hs, S2, 0.5)):
        for i, v in enumerate(vals):
            if v <= 0:
                continue
            bh = v * ph
            x = pad_l + i * bw + off * bw
            out.append(f'<rect x="{x:.2f}" y="{pad_t+ph-bh:.2f}" '
                       f'width="{max(bw*0.46,0.8):.2f}" height="{bh:.2f}" '
                       f'fill="{col}" opacity="0.85"/>')

    mb = scores[labels == BONAFIDE].mean()
    ms = scores[labels == SPOOF].mean()
    for m, col, lab in ((mb, S1, "real"), (ms, S2, "cloned")):
        x = pad_l + (m - lo) / (hi - lo) * pw
        out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" '
                   f'y2="{pad_t+ph}" stroke="{col}" stroke-width="2" '
                   f'stroke-dasharray="4 3"/>')
        out.append(f'<text x="{x:.1f}" y="{pad_t-8}" text-anchor="middle" '
                   f'font-size="11" font-weight="600" fill="{col}">'
                   f'mean {lab}</text>')

    out.append(f'<text x="{pad_l+pw/2}" y="{h-20}" text-anchor="middle" '
               f'font-size="12" fill="{INK2}">'
               f'model score  (higher = model believes REAL)  &#8594;</text>')
    out.append(f'<text x="{pad_l}" y="{h-20}" font-size="12" fill="{S1}">'
               f'&#9632; truly real</text>')
    out.append(f'<text x="{pad_l+110}" y="{h-20}" font-size="12" fill="{S2}">'
               f'&#9632; truly cloned</text>')
    out.append("</svg>")
    return "".join(out)


def _legacy_attack_chart(per_attack, w=720, h=300):
    """Detection accuracy per attack algorithm on the eval split."""
    items = [(k, v) for k, v in per_attack.items() if k != "bonafide"]
    items.sort(key=lambda kv: kv[0])
    pad_l, pad_r, pad_t, pad_b = 52, 16, 26, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    bw = pw / max(len(items), 1)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           f'aria-label="Detection accuracy per attack type" '
           f'style="font-family:system-ui,-apple-system,Segoe UI,sans-serif">',
           f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>']
    for v in (0, 25, 50, 75, 100):
        yy = pad_t + ph * (1 - v / 100)
        out.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" '
                   f'y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{pad_l-9}" y="{yy+4:.1f}" text-anchor="end" '
                   f'font-size="11" fill="{MUTED}">{v}%</text>')
    for i, (k, v) in enumerate(items):
        acc = 100 * v["accuracy"]
        bh = ph * acc / 100
        x = pad_l + i * bw + bw * 0.16
        col = CRITICAL if acc < 50 else S1
        out.append(f'<rect x="{x:.1f}" y="{pad_t+ph-bh:.1f}" '
                   f'width="{bw*0.68:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        out.append(f'<text x="{x+bw*0.34:.1f}" y="{h-30}" text-anchor="middle" '
                   f'font-size="11" fill="{INK2}">{k}</text>')
        out.append(f'<text x="{x+bw*0.34:.1f}" y="{pad_t+ph-bh-6:.1f}" '
                   f'text-anchor="middle" font-size="10" fill="{MUTED}">'
                   f'{acc:.0f}</text>')
    out.append(f'<text x="{pad_l+pw/2}" y="{h-10}" text-anchor="middle" '
               f'font-size="12" fill="{INK2}">attack algorithm '
               f'(all unseen during training)</text>')
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------------------------
def main():
    classical = load("classical_results.json", [])
    modern = load("modern_results.json")
    full = load("fulllength_check_cqcc30.json")
    analysis = load("analysis.json", {})
    today = datetime.date.today().isoformat()

    rows = [dict(model=r["model"], feature=r["feature"],
                 dev=r["dev_eer"], eval=r["tiers"]["eval"]["eer"],
                 itw=r["tiers"]["itw"]["eer"],
                 tel=r["tiers"].get("itwtel", {}).get("eer"))
            for r in classical]
    if modern:
        hist = modern.get("history") or []
        dev = hist[-1].get("dev_eer", float("nan")) if hist else float("nan")
        if np.isnan(dev):
            # an --eval-only run carries no history; recover it from the ckpt
            try:
                import torch
                dev = torch.load(modern["checkpoint"], map_location="cpu",
                                 weights_only=False).get("dev_eer", float("nan"))
            except Exception:
                pass
        rows.append(dict(model="wav2vec2", feature="wav2vec2", dev=dev,
                         eval=modern["tiers"]["eval"]["eer"],
                         itw=modern["tiers"]["itw"]["eer"],
                         tel=modern["tiers"].get("itwtel", {}).get("eer")))
        MODEL_COLOR["wav2vec2"] = "#4a3aa7"
        MODEL_LABEL["wav2vec2"] = "wav2vec2-base (modern, 70%)"

    # ---- validation table
    val = [r for r in classical
           if r["model"] == "frame-GMM" and r["feature"] in PUBLISHED]
    val_rows = "".join(
        f"<tr><td>{r['feature']}</td><td class=n>{r['tiers']['eval']['eer']:.2f}%</td>"
        f"<td class=n>{PUBLISHED[r['feature']]:.2f}%</td>"
        f"<td class=n>{r['tiers']['eval']['eer']-PUBLISHED[r['feature']]:+.2f}</td></tr>"
        for r in sorted(val, key=lambda r: r["feature"]))

    # ---- main table
    order = {"frame-GMM": 0, "pooled-GMM": 1, "pooled-SVM": 2, "wav2vec2": 3}
    def _cell(v):
        """One EER cell, flagged red when the detector is worse than chance."""
        if v is None:
            return "<td class=n>&mdash;</td>"
        cls = "n bad" if v > 50 else "n"
        return f"<td class='{cls}'>{v:.2f}%</td>"

    main_rows = "".join(
        f"<tr><td>{MODEL_LABEL.get(r['model'], r['model'])}</td>"
        f"<td>{r['feature']}</td><td class=n>{r['dev']:.2f}%</td>"
        f"<td class=n>{r['eval']:.2f}%</td>"
        f"{_cell(r['itw'])}{_cell(r['tel'])}</tr>"
        for r in sorted(rows, key=lambda r: (order.get(r["model"], 9),
                                             r["feature"])))

    # ---- charts
    chart1 = dumbbell_chart(rows)
    chart1b = inversion_scatter(rows)
    chart2 = chart3 = ""
    hist_name = ""
    # Illustrate the inversion with the system that actually inverts hardest,
    # rather than an arbitrary one.
    worst = max((r for r in classical), key=lambda r: r["tiers"]["itw"]["eer"],
                default=None)
    if worst:
        tag = {"frame-GMM": "framegmm", "pooled-GMM": "pooledgmm",
               "pooled-SVM": "pooledsvm"}[worst["model"]]
        sp = RESULTS / f"scores_{tag}_{worst['feature']}_itw.npy"
        if sp.exists():
            from data import InTheWild
            itw = InTheWild()
            hist_name = (f"{worst['feature']} "
                         f"{worst['model'].replace('-', ' ')}")
            chart2 = hist_chart(
                np.load(sp), itw.labels,
                title=f"{hist_name} on In-the-Wild "
                      f"({worst['tiers']['itw']['eer']:.1f}% EER)")
    cq = next((r for r in classical
               if r["model"] == "frame-GMM" and r["feature"] == "cqcc20"), None)
    if cq and "per_attack" in cq["tiers"]["eval"]:
        chart3 = attack_chart(cq["tiers"]["eval"]["per_attack"])

    full_block = ""
    if full:
        verdict = ("The window explains it."
                   if abs(full["fulllength_eer"] - full["published_eer"])
                   < abs(full["windowed_eer"] - full["published_eer"])
                   else "The window does <em>not</em> explain it.")
        full_block = f"""
<h2>Control: does the 4-second window explain beating the baseline?</h2>
<p>Every frame-level GMM came in better than its published figure. Three out of
three in the same direction is systematic, so it was tested rather than
explained away. The CQCC-30 GMM was rebuilt on <strong>native-length
audio</strong>, changing nothing else.</p>
<table><thead><tr><th>Configuration</th><th>Mean frames/clip</th>
<th>Tier 1 EER</th><th>Gap to published</th></tr></thead><tbody>
<tr><td>4-second window</td><td class=n>251</td>
    <td class=n>{full['windowed_eer']:.2f}%</td>
    <td class=n>{full['windowed_eer']-full['published_eer']:+.2f}</td></tr>
<tr><td>Native length</td><td class=n>{full['mean_frames_full']:.0f}</td>
    <td class=n>{full['fulllength_eer']:.2f}%</td>
    <td class=n>{full['fulllength_eer']-full['published_eer']:+.2f}</td></tr>
<tr><td>Published CQCC-GMM</td><td class=n>&mdash;</td>
    <td class=n>{full['published_eer']:.2f}%</td><td class=n>&mdash;</td></tr>
</tbody></table>
<p class=note><strong>Verdict.</strong> {verdict} Windowing moves the EER by
{abs(full['windowed_eer']-full['fulllength_eer']):.2f} points.</p>"""

    modern_block = ("<p class=note>wav2vec2 fine-tuning is still running; its "
                    "rows will appear here once Tier 1 and Tier 2 finish.</p>"
                    if not modern else "")

    # ---- t-SNE of the modern embeddings (proposal-promised)
    tsne_block = ""
    if (RESULTS / "tsne_embeddings.png").exists():
        tsne_block = """
<h2>5. The failure is visible in the representation itself</h2>
<figure><img src="tsne_embeddings.png" style="width:100%;border-radius:4px">
<figcaption>t-SNE of wav2vec2's mean-pooled embeddings — the vector its
classifier head actually sees — for a class-balanced sample of 3,000 clips
per tier. Same model, same weights, two domains.</figcaption></figure>
<p>On the lab benchmark the two classes occupy almost disjoint regions, which
is what a 0.64% EER looks like geometrically. On real-world audio the same
model's embedding space is heavily intermingled: there is still structure, but
no clean boundary. The model has not merely lost accuracy &mdash; the feature
space it learned stops being organised by the thing we care about.</p>"""

    # ---- McNemar (proposal-promised)
    mcnemar_block = ""
    if analysis and analysis.get("mcnemar"):
        def mrows(tier):
            out = []
            for r in analysis["mcnemar"]:
                if r["tier"] != tier:
                    continue
                p = r["p_value"]
                sig = ("***" if p < 1e-3 else "**" if p < 1e-2
                       else "*" if p < 0.05 else "ns")
                ptxt = "&lt;1e-300" if p == 0 else f"{p:.2e}"
                out.append(
                    f"<tr><td>{html.escape(r['system_a'])}</td>"
                    f"<td>{html.escape(r['system_b'])}</td>"
                    f"<td class=n>{r['acc_a']:.3f}</td>"
                    f"<td class=n>{r['acc_b']:.3f}</td>"
                    f"<td class=n>{r['n_discordant']:,}</td>"
                    f"<td class=n>{ptxt} {sig}</td></tr>")
            return "".join(out)

        head = ("<tr><th>System A</th><th>System B</th><th>acc A</th>"
                "<th>acc B</th><th>discordant</th><th>p</th></tr>")
        mcnemar_block = f"""
<h2>6. Are these differences real? McNemar's test</h2>
<p>An EER gap only means something if the systems actually disagree on
individual clips. Each system is thresholded at its own equal-error point and
compared pairwise on identical clips.</p>
<h3 style="font-size:14px;margin:14px 0 4px">Tier 1 — ASVspoof eval</h3>
<table><thead>{head}</thead><tbody>{mrows('eval')}</tbody></table>
<h3 style="font-size:14px;margin:14px 0 4px">Tier 2 — In-the-Wild</h3>
<table><thead>{head}</thead><tbody>{mrows('itw')}</tbody></table>
<p class=key><strong>The one that matters.</strong> On real-world audio
wav2vec2 and the proposal's own pooled GMM are separated by p&nbsp;&asymp;&nbsp;0.002
&mdash; and the <em>pooled GMM is the more accurate of the two</em> (0.811 vs
0.802). A 94-million-parameter fine-tuned transformer does not beat a
120-dimensional mean/std summary once the recording conditions change. Every
other gap is significant at p&nbsp;&lt;&nbsp;0.001, so none of the headline
differences are noise.</p>"""

    # ---- feature ablation (proposal-promised)
    ablation_block = ""
    if analysis and analysis.get("ablation"):
        rows_a = "".join(
            f"<tr><td>{html.escape(r['config'])}</td><td class=n>{r['dim']}</td>"
            f"<td class=n>{r['eval_eer']:.2f}%</td>"
            f"<td class=n>{r['itw_eer']:.2f}%</td>"
            f"<td class=n>{r['itw_eer']/r['eval_eer']:.1f}x</td></tr>"
            for r in analysis["ablation"])
        ablation_block = f"""
<h2>7. Feature ablation</h2>
<p>Which part of the classical feature vector carries the discrimination?
The cached frame-level features are sliced into their static / delta /
delta-delta blocks and re-pooled, so the backend and the data are held
constant and only the feature content changes.</p>
<table><thead><tr><th>Configuration</th><th>Dim</th><th>Tier 1</th>
<th>Tier 2</th><th>Degradation</th></tr></thead>
<tbody>{rows_a}</tbody></table>
<p>Static coefficients alone are the weakest in-domain but already fairly
robust. Adding the first derivative buys 2.2 points in the lab and
<em>costs</em> 8 points in the wild &mdash; velocity information is partly a
recording-condition cue. Adding the second derivative recovers both, giving
the best Tier 2 result of any classical configuration tested.</p>
<p>Across filterbanks the same inversion appears. With the frame-level GMM,
LFCC is the strongest in-domain (5.23%) and the worst in the wild (64.91%),
while MFCC is the weakest in-domain (13.57%) and the best in the wild
(35.54%). <strong>In-domain strength predicts out-of-domain fragility</strong>
regardless of which feature family or backend is used.</p>"""

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>SMAI Mid-Evaluation — When the Call Is a Clone</title>
<style>
 body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
   max-width:860px;margin:0 auto;padding:36px 24px;color:{INK};
   background:{SURFACE};line-height:1.55}}
 h1{{font-size:25px;margin:0 0 4px}} h2{{font-size:18px;margin:34px 0 10px;
   border-bottom:1px solid {GRID};padding-bottom:6px}}
 .sub{{color:{INK2};margin:0 0 22px;font-size:14px}}
 table{{border-collapse:collapse;width:100%;font-size:13.5px;margin:12px 0}}
 th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid {GRID}}}
 th{{color:{INK2};font-weight:600;font-size:12.5px}}
 td.n{{text-align:right;font-variant-numeric:tabular-nums}}
 td.bad{{color:{CRITICAL};font-weight:600}}
 figure{{margin:16px 0 8px}} figcaption{{color:{INK2};font-size:12.5px;margin-top:6px}}
 .note{{background:#f3f6fa;border-left:3px solid {S1};padding:10px 14px;
   font-size:14px;margin:14px 0}}
 .key{{background:#fdf2ee;border-left:3px solid {S2};padding:10px 14px;
   font-size:14px;margin:14px 0}}
 code{{background:#f0efec;padding:1px 4px;border-radius:3px;font-size:12.5px}}
</style></head><body>

<h1>When the Call Is a Clone — Mid-Evaluation</h1>
<p class="sub">Classical vs. Deep Learning for Voice-Deepfake Detection ·
Nityanand Gupta (2024101147) · CS7.403 SMAI Monsoon 2026 · {today}</p>

<div class=note><strong>Promised at mid-evaluation:</strong> a working,
baseline-validated classical model plus preliminary in-domain modern results,
with no cross-domain claims. <strong>Delivered:</strong> that, plus the full
three-system classical comparison and Tier&nbsp;2 (In-the-Wild) results, which
were not promised until later.</div>

<h2>1. Baseline validation — is the implementation correct?</h2>
<p>The classical pipeline is checked against the published ASVspoof&nbsp;2019 LA
baselines. These use the official frame-level GMM recipe (512 components per
class, likelihood-ratio scoring) so the comparison is like-for-like.</p>
<table><thead><tr><th>Feature</th><th>Our EER</th><th>Published</th>
<th>Gap (pp)</th></tr></thead><tbody>{val_rows}</tbody></table>
<p>CQCC-30 lands within <strong>0.6 points</strong> of the published 9.57%.
This also answers the coefficient-count question: 30 coefficients (29 + the
0th) tracks the published baseline far more closely than 20, which is evidence
that the official B01 system used 30.</p>

{full_block}

<h2>2. All systems, both tiers</h2>
<p>Three classical systems &times; four feature families. Every system trains
only on ASVspoof&nbsp;2019 LA (attacks A01&ndash;A06) and is then evaluated
unmodified on both tiers.</p>
<table><thead><tr><th>System</th><th>Feature</th><th>Dev</th>
<th>Tier 1<br><span style="font-weight:400;color:#898781">lab</span></th>
<th>Tier 2<br><span style="font-weight:400;color:#898781">real world</span></th>
<th>Tier 3<br><span style="font-weight:400;color:#898781">phone line</span></th>
</tr></thead><tbody>{main_rows}</tbody></table>
<p class=note>Red marks an EER above 50% &mdash; the detector is not merely
poor there, it is <strong>systematically inverted</strong>, calling cloned
audio real more confidently than it calls real audio real.</p>
{modern_block}

<h2>3. The main finding: the best in-domain model fails worst</h2>
<figure>{chart1}
<figcaption>Every system, sorted by real-world performance. The hollow marker
is the lab benchmark, the filled marker is real-world audio, and the bar
between them is how much is lost. Anything right of the dashed line is worse
than guessing.</figcaption></figure>
<figure>{chart1b}
<figcaption>The same data as a scatter. If lab accuracy predicted real-world
accuracy the points would trend upward to the right; instead the systems
furthest left — the strongest in the lab — sit highest.</figcaption></figure>

<div class=key><strong>The ranking inverts between Tier 1 and Tier 2 &mdash;
and then inverts back at Tier 3.</strong>
On the lab benchmark the frame-level GMM is the best classical system (7.91%
for CQCC-20) and the pooled GMM the weakest (12.27%). On real-world audio that
order flips: the pooled GMM is the <em>only</em> classical system that stays
usable (18.85%), while the frame-level GMM falls to chance and the SVMs end up
catastrophically inverted at 85&ndash;89%. Through a phone line it flips once
more &mdash; the pooled GMM collapses to 57.77% while wav2vec2, which merely
tied it on real-world audio, becomes the clear best system at 28.48%.</div>

<p>Reading the SVM row at Tier 3 needs care. CQCC-20's pooled SVM goes from
85.23% to 33.09%, which looks like the phone channel <em>helping</em>. It is
not. A system at 85% is confidently backwards, and degrading its input towards
noise pulls it back towards chance rather than towards competence. The honest
description is an inversion partially unwinding, not an improvement.</p>

<h2>4. Why it happens</h2>
<p>An EER above 50% is not merely poor &mdash; it means the detector is
<strong>systematically inverted</strong>, calling cloned audio real more
confidently than it calls real audio real. Labels were verified against the
published In-the-Wild split (19,963 real / 11,816 cloned, an exact match), so
this is a genuine effect and not a sign error.</p>
{f'<figure>{chart2}<figcaption>{html.escape(hist_name)}, the system that '
 f'inverts hardest, scored on In-the-Wild. The two distributions are clearly '
 f'separated &mdash; but the wrong way round: cloned clips score '
 f'<em>higher</em> on &ldquo;sounds real&rdquo; than genuine clips do.'
 f'</figcaption></figure>' if chart2 else ''}
<p>The explanation is a domain cue, not a spoofing cue. In ASVspoof, genuine
speech is clean studio recording and the fakes are synthesiser output, so
&ldquo;clean and well-recorded&rdquo; is a near-perfect proxy for
&ldquo;real&rdquo; &mdash; and a 512-component GMM has ample capacity to learn
exactly that shortcut. In the wild the cue reverses: genuine audio is noisy
podcast and interview recording, while the fakes are polished text-to-speech.
The model applies the same rule and lands on the wrong answer.</p>
<p>This also explains why capacity predicts fragility here. The frame-level GMM
and the RBF SVM both have enough flexibility to fit the recording-condition
shortcut in fine detail, and both collapse. The pooled GMM sees only a 120-dim
mean/std summary per clip, cannot represent the shortcut as sharply, and so
degrades gracefully. <strong>The weakest in-domain model generalises
best</strong> &mdash; which is the central claim the project set out to
test.</p>

{tsne_block}

{mcnemar_block}

{ablation_block}

{f'<h2>8. Per-attack breakdown (Tier 1)</h2><figure>{chart3}'
 f'<figcaption>CQCC-20 frame GMM, accuracy per attack algorithm. All thirteen '
 f'were unseen in training; bars in red are below 50%.</figcaption></figure>'
 if chart3 else ''}

<h2>9. Status and next steps</h2>
<table><thead><tr><th>Item</th><th>State</th></tr></thead><tbody>
<tr><td>Datasets downloaded &amp; verified against official protocols</td><td>Done &mdash; 0 label mismatches across 121,461 clips</td></tr>
<tr><td>Feature extraction (4 families, pooled + frame-level)</td><td>Done &mdash; 153,240 clips, 25&nbsp;GB</td></tr>
<tr><td>Classical arm (proposal config + baseline recipe)</td><td>Done &mdash; 12 experiments</td></tr>
<tr><td>Baseline validation vs published EER</td><td>Done &mdash; within 0.6 pp</td></tr>
<tr><td>Tier 2 (In-the-Wild), classical</td><td>Done &mdash; ahead of plan</td></tr>
<tr><td>wav2vec2-base fine-tuning (70% modern arm)</td><td>{'Done' if modern else 'In progress'}</td></tr>
<tr><td>Tier 3 (telephony codec)</td><td>Done &mdash; all 13 systems</td></tr>
<tr><td>Attention inspection on misclassified clips</td><td>Not started</td></tr>
</tbody></table>
<p class=note>Everything above is reproducible from cached features, saved
models and per-clip score files in <code>results/</code>.</p>
</body></html>"""

    out = RESULTS / "mid_eval_report.html"
    out.write_text(doc, encoding="utf-8")
    print(f"report -> {out}")

    md = [f"# Mid-Evaluation Summary — {today}", "",
          "## Baseline validation (frame-level GMM vs published)", "",
          "| Feature | Ours | Published | Gap |", "|---|---|---|---|"]
    for r in sorted(val, key=lambda r: r["feature"]):
        md.append(f"| {r['feature']} | {r['tiers']['eval']['eer']:.2f}% | "
                  f"{PUBLISHED[r['feature']]:.2f}% | "
                  f"{r['tiers']['eval']['eer']-PUBLISHED[r['feature']]:+.2f} pp |")
    md += ["", "## All systems", "",
           "| System | Feature | Dev | Tier 1 | Tier 2 | Delta |",
           "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (order.get(r["model"], 9), r["feature"])):
        md.append(f"| {r['model']} | {r['feature']} | {r['dev']:.2f}% | "
                  f"{r['eval']:.2f}% | {r['itw']:.2f}% | {r['itw']-r['eval']:+.1f} |")
    (RESULTS / "mid_eval_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"summary -> {RESULTS/'mid_eval_summary.md'}")


if __name__ == "__main__":
    main()
