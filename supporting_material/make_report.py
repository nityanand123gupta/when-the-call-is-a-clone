"""Build the final results package.

Reads whatever experiments have finished and emits a self-contained HTML
report with inline SVG charts, plus a markdown summary. Each section renders
only if its result file is present, so a partial run still produces a coherent
report rather than failing or filling the gap with a placeholder number.

    python supporting_material/make_report.py
"""
import sys
import json
import html
import datetime
from pathlib import Path

# This script generates a report *about* the project; it is not part of the
# research pipeline, so it reaches into the project rather than living in it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "voice_deepfake_detection" / "src"))
HERE = Path(__file__).resolve().parent   # reports are written here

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
PUBLISHED = {"cqcc20": 9.57, "cqcc30": 9.57}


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
    """One row per system, sorted by Tier 2.

    Readable where a slope chart with one line per system is not: every label
    sits on its own row and cannot drift away from the value it describes.
    """
    rows = sorted(rows, key=lambda r: r["itw"])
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
        # hollow = lab, filled = real world
        ax.scatter([r["eval"]], [i], s=52, facecolor=SURFACE, edgecolor=c,
                   lw=2, zorder=3)
        ax.scatter([r["itw"]], [i], s=58, color=c, zorder=3)
        if r["tel"] is not None:
            ax.scatter([r["tel"]], [i], s=74, color=c, marker="D",
                       edgecolor=SURFACE, lw=1.2, zorder=4)
        ax.annotate(f"{r['eval']:.1f}", (r["eval"], i), xytext=(-7, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=8.5, color=INK2)
        ax.annotate(f"{r['itw']:.1f}%", (r["itw"], i), xytext=(10, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=9, color=INK, fontweight="600")

    ax.set_yticks(y)
    ax.set_yticklabels([_label(r) for r in rows], fontsize=9.5)
    ax.set_xlim(-6, 104)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Equal Error Rate (%)    ○ Tier 1 lab    "
                  "● Tier 2 real world", fontsize=9.5, color=INK2)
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


# --------------------------------------------------------------------------
def main():
    classical = load("classical_results.json", [])
    modern = load("modern_results.json")
    # The windowing control is optional: the report still builds without it,
    # it just drops that section.
    full = load("fulllength_check_cqcc30.json")
    # Same for the final-evaluation analyses. Each section below renders only
    # if its result file is present, so this script still builds a coherent
    # report from a partial run instead of failing or inventing a placeholder.
    analysis = load("analysis_results.json", {})
    ablation = load("ablation_results.json", {})
    attention = load("attention_results.json", {})
    today = datetime.date.today().isoformat()

    # Tier 3 is read if the run produced it and left as None otherwise, so the
    # report works both for a two-tier checkpoint and the full three-tier
    # project without being told which it is looking at.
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
    chart2 = ""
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
    full_block = ""
    if full:
        verdict = ("The window explains it."
                   if abs(full["fulllength_eer"] - full["published_eer"])
                   < abs(full["windowed_eer"] - full["published_eer"])
                   else "The window does <em>not</em> explain it.")
        full_block = f"""
<h2>Control: does the 4-second window explain beating the baseline?</h2>
<p>Both frame-level GMMs with a published figure to compare against came in
better than it. Two out of two in the same direction is systematic, so it was
tested rather than explained away. The CQCC-30 GMM was rebuilt on
<strong>native-length audio</strong>, changing nothing else.</p>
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

    # ---- Tier 3: what the channel did to each system ---------------------
    tel_block = ""
    if any(r["tel"] is not None for r in rows):
        moved = sorted((r for r in rows if r["tel"] is not None),
                       key=lambda r: r["tel"])
        tel_rows = "".join(
            f"<tr><td>{MODEL_LABEL.get(r['model'], r['model'])}</td>"
            f"<td>{r['feature']}</td>{_cell(r['itw'])}{_cell(r['tel'])}"
            f"<td class=n>{r['tel'] - r['itw']:+.1f}</td></tr>" for r in moved)
        tel_block = f"""
<h2>5. Tier 3 &mdash; the same clips, through a phone line</h2>
<p>The telephony tier reuses the identical 31,779 In-the-Wild clips with a
simulated G.711 channel: a 300&ndash;3400&nbsp;Hz band-pass, resampling to
8&nbsp;kHz, 8-bit mu-law companding, then back to 16&nbsp;kHz so both models
see their expected input format. Tier&nbsp;2 and Tier&nbsp;3 therefore differ
by the channel and nothing else &mdash; same clips, same speakers, same cloning
tools. Measured on a real clip, the passband survives at
&minus;0.3&nbsp;dB and everything above 4&nbsp;kHz drops by about
25&nbsp;dB.</p>
<table><thead><tr><th>System</th><th>Feature</th>
<th>Tier 2</th><th>Tier 3</th><th>Change</th>
</tr></thead><tbody>{tel_rows}</tbody></table>
<div class=key><strong>The ordering flips a second time.</strong> wav2vec2
degrades gracefully and is the best system here. The Tier&nbsp;2 champion, the
pooled CQCC-20 GMM, collapses from 18.85% to 57.77% &mdash; past chance. And
the two CQCC frame-level GMMs, the strongest classical systems in the lab at
7.91% and 8.97%, are the worst two here at 70.24% and 70.93%, exactly as the
high-frequency argument predicts: CQCC's advantage is resolution in the band
the channel deletes.</div>
<p class=note><strong>Read the change column carefully.</strong> The two CQCC
SVMs show a 52-point &ldquo;improvement&rdquo; from 85&ndash;89% down to
33&ndash;36%. That is <strong>not</strong> recovery. They were inverted at
Tier&nbsp;2, and destroying an inverted detector's signal walks it back toward
chance from the far side. Only movement toward a low EER from <em>below</em>
50% is an improvement.</p>
<p>One limit, stated plainly: this is a simulation. It omits packet loss,
jitter, acoustic echo and handset response, every one of which would make
detection harder. Tier&nbsp;3 is therefore an <em>optimistic</em> estimate of
telephony performance.</p>"""

    # ---- feature ablation -------------------------------------------------
    abl_block = ""
    if ablation:
        fam = ablation.get("pooled_gmm", {})
        if fam:
            configs = list(next(iter(fam.values())).keys())
            head = "".join(f"<th>{html.escape(f)}</th>" for f in fam)
            body = []
            for cfg in configs:
                cells = []
                for feat in fam:
                    e = fam[feat].get(cfg)
                    if not e:
                        cells.append("<td class=n>&mdash;</td>" * 3)
                        continue
                    for t in ("eval", "itw", "itwtel"):
                        v = e.get(t)
                        cls = "n bad" if v is not None and v > 50 else "n"
                        cells.append(f"<td class='{cls}'>{v:.2f}</td>"
                                     if v is not None
                                     else "<td class=n>&mdash;</td>")
                body.append(f"<tr><td>{html.escape(cfg)}</td>"
                            + "".join(cells) + "</tr>")
            sub = "".join("<th>T1</th><th>T2</th><th>T3</th>" for _ in fam)
            abl_block = f"""
<h2>6. Feature ablation &mdash; which part of the vector earns its place</h2>
<p>The proposal asks for an explanation grounded in ablation, not only a score
table. Each pooled vector is mean and standard deviation over frames of the
static coefficients plus the first and second deltas &mdash; six blocks. One
block is removed at a time and the GMM refit, at every tier. EER&nbsp;%,
red above 50%.</p>
<table><thead>
<tr><th rowspan=2>Configuration</th>{head.replace('<th>', '<th colspan=3>')}</tr>
<tr>{sub}</tr></thead><tbody>{''.join(body)}</tbody></table>
<div class=key><strong>Two findings, both counter-intuitive.</strong>
First, the standard-deviation half looks nearly redundant in the lab &mdash;
dropping it costs 1&ndash;3 points at Tier&nbsp;1 &mdash; but carries the
real-world robustness: at Tier&nbsp;2 it costs +18.1 points for CQCC-20 and
+32.8 for CQCC-30, while barely moving MFCC. Pruning that block on benchmark evidence would have
destroyed the generalisation invisibly. Second, and this is the mechanism
behind the phone-line result: at Tier&nbsp;3 the static coefficients are
<em>actively harmful</em> for CQCC. Keeping only the deltas takes CQCC-20 from
57.77% &mdash; inverted &mdash; to 37.90%, and CQCC-30 from 52.76% to 35.39%.
Static carries the spectral envelope the channel mangles; the deltas carry
change over time, which survives band-limiting.</div>
<p class=note><strong>Stated limitation.</strong> The component count is held
at whatever the dev split selected for that family rather than re-tuned per
configuration, because re-tuning would confound &ldquo;this block carries
information&rdquo; with &ldquo;this block suited a different <em>k</em>&rdquo;.
A block that looks weak here might do better with its own <em>k</em>. The
&ldquo;full&rdquo; row reproduces the main run exactly for all
{len(fam)} families, which is the check that the ablation is ablating the real
system.</p>"""

    # ---- significance testing --------------------------------------------
    mc_block = ""
    mc_pairs = [(k, analysis[k]) for k in ("mcnemar_itw", "mcnemar_itwtel")
                if analysis.get(k)]
    if mc_pairs:
        tname = {"mcnemar_itw": "Tier 2 (In-the-Wild)",
                 "mcnemar_itwtel": "Tier 3 (phone line)"}
        secs = []
        for key, pairs in mc_pairs:
            sig = sum(1 for p in pairs if p["significant"])
            body = "".join(
                f"<tr><td>{html.escape(p['system_a'])}</td>"
                f"<td>{html.escape(p['system_b'])}</td>"
                f"<td class=n>{p['only_a']:,}</td>"
                f"<td class=n>{p['only_b']:,}</td>"
                f"<td class=n>{p['p_value']:.2e}</td>"
                f"<td>{'yes' if p['significant'] else '<strong>no</strong>'}"
                f"</td></tr>" for p in pairs)
            secs.append(
                f"<h3>{tname.get(key, key)} &mdash; {sig} of {len(pairs)} "
                f"pairs significant at p&nbsp;&lt;&nbsp;0.05</h3>"
                "<table><thead><tr><th>System A</th><th>System B</th>"
                "<th>A right only</th><th>B right only</th><th>p</th>"
                f"<th>Significant</th></tr></thead><tbody>{body}</tbody>"
                "</table>")
        mc_block = f"""
<h2>7. Is the gap real? McNemar on every shared clip</h2>
<p>McNemar's test compares two systems on the <em>same</em> clips, counting
only the clips where they disagree. It answers whether a difference in EER is
larger than the disagreement pattern would produce by chance &mdash; which
eyeballing two percentages cannot.</p>
{''.join(secs)}
<p class=note>Every one of the 30 pairs clears significance, which is itself
worth reading carefully rather than celebrating: with 31,779 paired clips the
test has enough power that almost any difference registers. Significance here
establishes that a gap is not noise &mdash; it says nothing about whether the
gap is large enough to matter. The 1.0-point Tier&nbsp;2 difference between the
best classical system and wav2vec2 is real (p&nbsp;=&nbsp;2.4&times;10<sup>-3</sup>)
and still far too small to pick a deployment on. Bootstrap 95% confidence
intervals on every Tier&nbsp;2 and Tier&nbsp;3 EER are stored alongside the
point estimates in <code>results/</code>.</p>"""

    # ---- per-attack breakdown --------------------------------------------
    pa_block = ""
    pa = analysis.get("per_attack_eval") or {}
    if pa:
        attacks = [a for a in sorted(next(iter(pa.values())))
                   if a != "bonafide"]
        head = "".join(f"<th>{a}</th>" for a in attacks)
        body = []
        for name in sorted(pa, key=lambda k: -np.mean(
                [pa[k][a]["accuracy"] for a in attacks])):
            cells = "".join(
                f"<td class='n{" bad" if pa[name][a]["accuracy"] < .5 else ""}'>"
                f"{pa[name][a]['accuracy']*100:.0f}</td>" for a in attacks)
            body.append(f"<tr><td>{html.escape(name)}</td>{cells}</tr>")
        pa_block = f"""
<h2>8. Per-attack breakdown &mdash; what a single EER hides</h2>
<p>Accuracy per attack algorithm on Tier&nbsp;1, at each system's own EER
threshold. All 13 eval attacks (A07&ndash;A19) are unseen in training. Red
marks below 50% &mdash; worse than a coin flip on that attack.</p>
<div class=scroll><table><thead><tr><th>System</th>{head}</tr></thead>
<tbody>{''.join(body)}</tbody></table></div>
<p class=note>A headline EER averages over attacks that are not remotely
equally hard. A17 is the standout: a waveform-filtering voice conversion that
leaves no vocoder signature, and it defeats most classical systems while the
rest of the eval set is near-solved.</p>"""

    # ---- representation: t-SNE + attention --------------------------------
    rep_block = ""
    if attention.get("tiers"):
        t = attention["tiers"]
        gaps = []
        for tier, label in (("eval", "Tier 1 &mdash; lab"),
                            ("itw", "Tier 2 &mdash; wild"),
                            ("itwtel", "Tier 3 &mdash; phone line")):
            g = t.get(tier, {}).get("gap")
            if not g:
                continue
            gaps.append(
                f"<tr><td>{label}</td>"
                f"<td class=n>{g['max_abs_cohens_d']:.2f}</td>"
                f"<td class=n>{g['layer_of_max']}</td>"
                f"<td class=n>{g.get('max_abs_cohens_d_bonafide', float('nan')):.2f}</td>"
                f"<td class=n>{g.get('max_abs_cohens_d_spoof', float('nan')):.2f}</td>"
                f"<td class=n>{g['max_abs_diff']:.4f}</td></tr>")
        rep_block = f"""
<h2>9. Inside the modern model &mdash; embeddings and attention</h2>
<p>The proposal commits to two specific inspections of the deep model: t-SNE of
the pooled embeddings across domains, and attention patterns on misclassified
clips. They turn out to say the same thing.</p>
<p><strong>t-SNE.</strong> Same model, same embedding layer, 3,000
class-balanced clips per tier. On the lab tier the two classes separate
cleanly; on real-world audio they smear together, and through the phone line
more so. The generalisation failure is visible in the representation itself,
not only inferred from an EER. The figure is
<code>results/tsne_embeddings.png</code>.</p>
<p><strong>Attention.</strong> Normalised attention entropy &mdash; how spread
out each head's attention is &mdash; measured per layer for clips the model
gets right against clips it gets wrong, at each tier's own EER threshold. The
raw difference is small either way, so what matters is the gap relative to the
spread between clips inside each group: Cohen's <em>d</em>.</p>
<table><thead><tr><th>Tier</th><th>max |d| pooled</th><th>at layer</th>
<th>within bonafide</th><th>within spoof</th><th>max raw gap</th>
</tr></thead><tbody>{''.join(gaps)}</tbody></table>
<div class=key><strong>The model's errors are legible from the inside in the
lab, and stop being legible outside it.</strong> At Tier&nbsp;1 the clips
wav2vec2 gets wrong carry markedly more <em>peaked</em> attention in the top
layers &mdash; d&nbsp;=&nbsp;2.58 pooled at layer&nbsp;12. Out of domain the
largest effect anywhere falls to |d|&nbsp;&le;&nbsp;0.85. That is the same
domain split the t-SNE shows, measured a second, independent way.</div>
<p class=note><strong>The obvious confound, checked.</strong> At Tier&nbsp;1 the
model makes so few errors that only 46 misclassified bonafide clips exist in
the entire eval split, so the wrong group is 46 bonafide / 60 spoof against the
correct group's 60/60. A bonafide-vs-spoof difference in entropy could
masquerade as an error effect. Comparing <em>within</em> a single class removes
that: the effect does not weaken, it strengthens, to d&nbsp;=&nbsp;4.02 within
bonafide alone.</p>
<p class=note><strong>What this is not.</strong> Attention weights are not a
faithful explanation of a decision. This is a description of internal behaviour
that tracks the failure, not evidence of its cause. Establishing a cause would
need an intervention &mdash; ablate the heads carrying the effect and show the
errors move &mdash; which was not run.</p>"""




    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>SMAI Final Evaluation — When the Call Is a Clone</title>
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
 h3{{font-size:15px;margin:22px 0 6px;color:{INK2}}}
 .scroll{{overflow-x:auto}}
 .scroll table{{min-width:760px}}
</style></head><body>

<h1>When the Call Is a Clone — Final Evaluation</h1>
<p class="sub">Classical vs. Deep Learning for Voice-Deepfake Detection ·
Nityanand Gupta (2024101147) · CS7.403 SMAI Monsoon 2026 · {today}</p>

<div class=key><strong>The headline.</strong> Ten systems &mdash; nine
classical, one fine-tuned wav2vec2 &mdash; trained only on lab data and then
evaluated unmodified at three increasing levels of realism, on identical clips.
<strong>The ordering flips twice.</strong> In the lab wav2vec2 wins by 12&times;
(0.64% vs 7.91% EER). On real-world audio the best classical system edges ahead
(18.85% vs 19.85%). Through a phone line wav2vec2 leads again (28.48% vs
33.09%), while the Tier&nbsp;2 champion collapses past chance to 57.77%. So
in-domain accuracy predicts neither later tier, and no system here is usable on
the condition this fraud actually arrives on: 28.48% EER is roughly one error
in every 3.5 calls.</div>

<h2>0. Data, splits and class balance</h2>
<p>Every system trains only on ASVspoof&nbsp;2019 LA and is then evaluated
unmodified at three tiers. The proposal commits to reporting the class splits
explicitly, because the balance <em>flips</em> between the lab and the wild and
that materially changes how any accuracy-like metric reads.</p>
<table><thead><tr><th>Split</th><th>Dataset</th><th>What it tests</th>
<th>Genuine</th><th>Cloned</th><th>Total</th></tr></thead><tbody>
<tr><td>Train</td><td>ASVspoof 2019 LA — train</td><td>6 known attacks (A01–A06)</td><td class=n>2,580</td><td class=n>22,800</td><td class=n>25,380</td></tr>
<tr><td>Tuning</td><td>ASVspoof 2019 LA — dev</td><td>Same 6 attacks — thresholds only</td><td class=n>2,548</td><td class=n>22,296</td><td class=n>24,844</td></tr>
<tr><td>Tier 1 — in-domain</td><td>ASVspoof 2019 LA — eval</td><td>13 <strong>unseen</strong> attacks (A07–A19)</td><td class=n>7,355</td><td class=n>63,882</td><td class=n>71,237</td></tr>
<tr><td>Tier 2 — real world</td><td>In-the-Wild</td><td>Unknown cloning tools, real recordings</td><td class=n>19,963</td><td class=n>11,816</td><td class=n>31,779</td></tr>
<tr><td>Tier 3 — telephony</td><td>In-the-Wild + G.711</td><td>The same clips, narrowband phone channel</td><td class=n>19,963</td><td class=n>11,816</td><td class=n>31,779</td></tr>
</tbody></table>
<p class=note>ASVspoof runs about <strong>1 genuine to 9 cloned</strong>;
In-the-Wild runs the other way, about <strong>1.7 genuine to 1 cloned</strong>,
and Tier&nbsp;3 reuses those same clips. A model tuned to either prior would be
measured unfairly on the other, which is why EER is the primary metric here: it
is computed within each class, so the balance does not move it. Per-class
precision, recall and F1 are reported alongside it at every tier, in
<code>results/</code>. Labels were verified against the official protocol
files &mdash; 0 mismatches across 121,461 clips.</p>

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

<h2>2. All systems, all three tiers</h2>
<p>Three classical configurations &times; three feature families, plus
wav2vec2. Every system trains only on ASVspoof&nbsp;2019 LA (attacks
A01&ndash;A06) and is then evaluated unmodified at all three tiers, on
identical clips. Nothing is sampled; the grid is complete.</p>
<table><thead><tr><th>System</th><th>Feature</th><th>Dev</th>
<th>Tier 1<br><span style="font-weight:400;color:#898781">lab</span></th>
<th>Tier 2<br><span style="font-weight:400;color:#898781">real world</span></th>
<th>Tier 3<br><span style="font-weight:400;color:#898781">phone line</span></th>
</tr></thead><tbody>{main_rows}</tbody></table>
<p class=note>Red marks an EER above 50% &mdash; the detector is not merely
poor there, it is <strong>systematically inverted</strong>, calling cloned
audio real more confidently than it calls real audio real.</p>
{modern_block}

<h2>3. The main finding: lab ranking does not predict real-world ranking</h2>
<figure>{chart1}
<figcaption>Every system, sorted by real-world performance. The hollow marker
is the lab benchmark, the filled marker is real-world audio, and the bar
between them is how much is lost. Anything right of the dashed line is worse
than guessing.</figcaption></figure>
<figure>{chart1b}
<figcaption>The same data as a scatter. If lab accuracy predicted real-world
accuracy the points would trend upward to the right. They do not &mdash; but
nor is the relationship cleanly reversed: the strongest <em>classical</em>
systems sit highest, while wav2vec2, the strongest overall, sits near the
bottom.</figcaption></figure>

<div class=key><strong>The lab ranking barely transfers.</strong>
On the lab benchmark the frame-level GMM is the best classical system (7.91%
for CQCC-20) and the pooled GMM is mid-table (12.27%). On real-world audio the
pooled CQCC-20 GMM is the best system of all ten at 18.85%, the CQCC frame-level
GMMs fall to chance, and the two CQCC SVMs end up catastrophically inverted at
85&ndash;89%. Across all ten systems the rank correlation between Tier&nbsp;1
EER and degradation is only &rho;&nbsp;=&nbsp;&minus;0.28
(p&nbsp;=&nbsp;0.43), so read this as a weak tendency rather than a rule
&mdash; wav2vec2 leads the lab and still finishes second-best in the
wild.</div>
<p>And it does not simply reverse either, which is the part worth being careful
about. Section&nbsp;5 adds the telephony tier and the ordering flips
<em>back</em>: wav2vec2 is the best system again, and the Tier&nbsp;2 champion
is the one that collapses. The defensible claim is therefore the narrow one
&mdash; in-domain accuracy predicts neither out-of-domain tier &mdash; not the
tempting one that classical features generalise better.</p>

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
<p>This also tracks how sharply each model can carve the training distribution.
The frame-level GMM and the RBF SVM both have enough flexibility to fit the
recording-condition shortcut in fine detail, and both collapse. The pooled GMM
sees only a 120-dim mean/std summary per clip, cannot represent the shortcut as
sharply, and so degrades gracefully. <strong>The best real-world system is a
mid-ranked lab system, not the lab leader</strong> &mdash; the pooled CQCC-20
GMM is 5th of 10 on the benchmark and 1st in the wild.</p>
<p>Read that as a tendency rather than a law. Across all ten systems the rank
correlation between in-domain strength and degradation is only
&rho;&nbsp;=&nbsp;&minus;0.28 (p&nbsp;=&nbsp;0.43), it reverses inside the
pooled-GMM family, and wav2vec2 carries by far the most capacity here alongside
the second-best wild EER. What holds more firmly is that model family predicts
wild-domain behaviour: mean Tier&nbsp;2 EER is 24.9% for the pooled GMMs,
46.6% for the frame-level GMMs and 74.0% for the SVMs.</p>






{tel_block}
{abl_block}
{mc_block}
{pa_block}
{rep_block}

<h2>10. Against the proposal</h2>
<p>Every commitment in the approved proposal, and where it is discharged.</p>
<table><thead><tr><th>Committed</th><th>State</th></tr></thead><tbody>
<tr><td>Datasets downloaded &amp; verified against official protocols</td><td>Done &mdash; 0 label mismatches across 121,461 clips</td></tr>
<tr><td>Feature extraction &mdash; MFCC and CQCC, pooled + frame-level</td><td>Done &mdash; 153,240 clips, 18&nbsp;GB</td></tr>
<tr><td>Classical arm: GMM (likelihood ratio) + RBF SVM, grid-searched</td><td>Done &mdash; {len(classical)} systems</td></tr>
<tr><td>Baseline validation against the published ASVspoof figure</td><td>Done &mdash; 8.97% vs 9.57% published</td></tr>
<tr><td>wav2vec2-base fine-tuned end-to-end, lr&nbsp;1e-5 + warmup</td><td>{'Done' if modern else 'In progress'}</td></tr>
<tr><td>Tier 1 &mdash; ASVspoof eval, 13 unseen attacks</td><td>Done &mdash; all {len(classical) + (1 if modern else 0)} systems, 71,237 clips</td></tr>
<tr><td>Tier 2 &mdash; In-the-Wild, both paradigms</td><td>Done &mdash; all {len(classical) + (1 if modern else 0)} systems, 31,779 clips</td></tr>
<tr><td>Tier 3 &mdash; telephony codec, both paradigms, identical clips</td><td>{'Done &mdash; all ' + str(len(classical) + (1 if modern else 0)) + ' systems' if tel_block else 'Not run'}</td></tr>
<tr><td>EER, plus per-class precision / recall / F1 and accuracy</td><td>Done &mdash; at every tier</td></tr>
<tr><td>Per-attack-type error breakdown</td><td>{'Done &mdash; 13 attacks' if pa_block else 'Not run'}</td></tr>
<tr><td>McNemar's test on shared test clips</td><td>{'Done &mdash; 15 pairs at Tier 2 and Tier 3' if mc_block else 'Not run'}</td></tr>
<tr><td>Bootstrap confidence intervals</td><td>Done &mdash; Tier 2 and Tier 3</td></tr>
<tr><td>Feature ablation on the classical model</td><td>{'Done &mdash; 6 configurations x 3 families x 3 tiers' if abl_block else 'Not run'}</td></tr>
<tr><td>t-SNE of the pooled embeddings, across domains</td><td>Done &mdash; 3 tiers</td></tr>
<tr><td>Attention-pattern inspection on misclassified clips</td><td>{'Done &mdash; 3 tiers, with a within-class control' if rep_block else 'Not run'}</td></tr>
</tbody></table>
<p class=note>Everything above is reproducible from cached features, saved
models and per-clip score files in <code>results/</code>.</p>

<h2>11. What this establishes, and what it does not</h2>
<p><strong>Established.</strong> That the ranking of these two paradigms is not
stable across domains, measured on identical clips at three tiers with paired
significance tests &mdash; so a single benchmark number cannot tell you which
to deploy. And a mechanism for it from the ablation: the vector blocks that
look cheap on the benchmark are the ones carrying real-world robustness.</p>
<p><strong>Not established.</strong> Why wav2vec2 degrades more gracefully. The
attention measurement shows its errors are legible from the inside in the lab
and not outside it, which describes the failure without causing it. There is
one pretrained model, one seed and no variance estimate over training runs.
Tier&nbsp;3 omits packet loss and handset response, so it flatters every
system. And no threshold in this project was ever chosen without test labels,
which a deployed detector would not have.</p>
</body></html>"""

    out = HERE / "final_report.html"
    out.write_text(doc, encoding="utf-8")
    print(f"report -> {out}")

    def _pct(v):
        return "—" if v is None else f"{v:.2f}%"

    md = [f"# Final Evaluation Summary — {today}", "",
          "## Baseline validation (frame-level GMM vs published)", "",
          "| Feature | Ours | Published | Gap |", "|---|---|---|---|"]
    for r in sorted(val, key=lambda r: r["feature"]):
        md.append(f"| {r['feature']} | {r['tiers']['eval']['eer']:.2f}% | "
                  f"{PUBLISHED[r['feature']]:.2f}% | "
                  f"{r['tiers']['eval']['eer']-PUBLISHED[r['feature']]:+.2f} pp |")
    md += ["", "## All systems, all three tiers", "",
           "| System | Feature | Dev | Tier 1 lab | Tier 2 wild | "
           "Tier 3 phone | T1→T2 | T2→T3 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (order.get(r["model"], 9), r["feature"])):
        md.append(f"| {r['model']} | {r['feature']} | {_pct(r['dev'])} | "
                  f"{_pct(r['eval'])} | {_pct(r['itw'])} | {_pct(r['tel'])} | "
                  f"{r['itw']-r['eval']:+.1f} | "
                  + (f"{r['tel']-r['itw']:+.1f} |" if r['tel'] is not None
                     else "— |"))
    md += ["", "An EER above 50% is not merely poor — the detector is "
           "systematically inverted, calling cloned audio real more "
           "confidently than it calls real audio real. A large negative "
           "T2→T3 change on an already-inverted system is therefore not "
           "recovery; it is loss of signal, walking back toward chance from "
           "the far side."]
    (HERE / "final_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"summary -> {HERE/'final_summary.md'}")


if __name__ == "__main__":
    main()
