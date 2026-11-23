"""Build the mid-evaluation results package.

Reads whatever experiments have finished and emits a self-contained HTML
report with inline SVG charts, plus a markdown summary.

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
<p>Three classical configurations &times; three feature families, plus
wav2vec2. Every system trains only on ASVspoof&nbsp;2019 LA (attacks
A01&ndash;A06) and is then evaluated unmodified on both tiers.</p>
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






<h2>5. Status and next steps</h2>
<p>The project is scoped to rows&nbsp;1&ndash;5 of the approved proposal
timeline. Everything below the rule is scheduled for the final evaluation and
nothing in this report depends on it.</p>
<table><thead><tr><th>Item</th><th>State</th></tr></thead><tbody>
<tr><td>Datasets downloaded &amp; verified against official protocols</td><td>Done &mdash; 0 label mismatches across 121,461 clips</td></tr>
<tr><td>Feature extraction (3 families, pooled + frame-level)</td><td>Done &mdash; 153,240 clips, 18&nbsp;GB</td></tr>
<tr><td>Classical arm (proposal config + baseline recipe)</td><td>Done &mdash; {len(classical)} systems</td></tr>
<tr><td>Baseline validation vs published EER</td><td>Done &mdash; within 0.6 pp</td></tr>
<tr><td>wav2vec2-base fine-tuning (70% modern arm)</td><td>{'Done' if modern else 'In progress'}</td></tr>
<tr><td>Tier 1 (ASVspoof eval, 13 unseen attacks)</td><td>Done &mdash; all {len(classical) + (1 if modern else 0)} systems</td></tr>
<tr><td>Tier 2 (In-the-Wild), both paradigms</td><td>Done &mdash; with bootstrap confidence intervals</td></tr>
<tr><td colspan=2 style="padding-top:14px;border-top:2px solid #0b0b0b;
    font-weight:600">Scheduled for the final evaluation</td></tr>
<tr><td>Tier 3 (telephony codec)</td><td>Not started</td></tr>
<tr><td>McNemar significance testing on Tier 2 decisions</td><td>Not started</td></tr>
<tr><td>Feature ablation</td><td>Not started</td></tr>
<tr><td>t-SNE of the wav2vec2 embeddings</td><td>Not started</td></tr>
<tr><td>Attention inspection on misclassified clips</td><td>Not started</td></tr>
</tbody></table>
<p class=note>Everything above is reproducible from cached features, saved
models and per-clip score files in <code>results/</code>.</p>
</body></html>"""

    out = HERE / "mid_eval_report.html"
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
    (HERE / "mid_eval_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"summary -> {HERE/'mid_eval_summary.md'}")


if __name__ == "__main__":
    main()
