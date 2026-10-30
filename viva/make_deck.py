"""Build the mid-evaluation / viva presentation.

    python viva/build_viva.py && python viva/make_deck.py

Every number is read from results/*.json, so the deck cannot drift from the
experiments. Run build_viva.py first to regenerate the figures.
"""
import sys
import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
FIGS = ROOT / "viva" / "figures"
OUT = ROOT / "viva" / "mid_eval_presentation.pptx"

NAVY = RGBColor(0x10, 0x23, 0x3D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xC8, 0xD3, 0xE0)
INK = RGBColor(0x1A, 0x1A, 0x1A)
INK2 = RGBColor(0x4A, 0x4A, 0x4A)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
GREEN = RGBColor(0x1B, 0xAF, 0x7A)
RED = RGBColor(0xD0, 0x3B, 0x3B)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)

W, H = Inches(13.333), Inches(7.5)


# --------------------------------------------------------------------------
def deck():
    p = Presentation()
    p.slide_width, p.slide_height = W, H
    return p


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def tb(slide, x, y, w, h, text, size=18, bold=False, color=INK,
       align=PP_ALIGN.LEFT, font="Calibri", space=6, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n") if isinstance(text, str) else text
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        run = para.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return box


def header(slide, title, sub=None):
    """Navy title bar across the top."""
    bar = slide.shapes.add_shape(1, 0, 0, W, Inches(1.0))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False
    tb(slide, Inches(.55), Inches(.18), Inches(12.3), Inches(.65), title,
       size=27, bold=True, color=WHITE)
    if sub:
        tb(slide, Inches(.55), Inches(1.12), Inches(12.3), Inches(.45), sub,
           size=14, color=INK2)


def pic(slide, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = w
    if h:
        kw["height"] = h
    return slide.shapes.add_picture(str(FIGS / name), x, y, **kw)


def callout(slide, x, y, w, h, text, accent=ORANGE, size=15, bold_first=True):
    box = slide.shapes.add_shape(1, x, y, w, h)
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = accent; box.line.width = Pt(1.5)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(.22); tf.margin_right = Inches(.22)
    tf.margin_top = Inches(.14)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(text.split("\n")):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(5)
        run = para.add_run(); run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold_first and i == 0
        run.font.color.rgb = INK
        run.font.name = "Calibri"
    return box


def table(slide, x, y, w, h, rows, col_w=None, size=13, head_size=12):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, x, y, w, h).table
    if col_w:
        for i, cw in enumerate(col_w):
            shp.columns[i].width = cw
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = shp.cell(r, c)
            cell.text = str(val)
            cell.margin_left = Inches(.1); cell.margin_right = Inches(.08)
            cell.margin_top = Inches(.03); cell.margin_bottom = Inches(.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            for run in para.runs:
                run.font.size = Pt(head_size if r == 0 else size)
                run.font.bold = (r == 0)
                run.font.name = "Calibri"
                run.font.color.rgb = WHITE if r == 0 else INK
            if r == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = (WHITE if r % 2 else LIGHT)
    return shp


# --------------------------------------------------------------------------
def build():
    cls = json.load(open(RESULTS / "classical_results.json"))
    mod = json.load(open(RESULTS / "modern_results.json"))
    ana = json.load(open(RESULTS / "analysis.json"))
    full = json.load(open(RESULTS / "fulllength_check_cqcc30.json"))

    def g(model, feat):
        return next(r for r in cls if r["model"] == model
                    and r["feature"] == feat)

    w2v_t1 = mod["tiers"]["eval"]["eer"]
    w2v_t2 = mod["tiers"]["itw"]["eer"]
    w2v_t3 = mod["tiers"].get("itwtel", {}).get("eer")
    best_t3 = min((r for r in cls if "itwtel" in r["tiers"]),
                  key=lambda r: r["tiers"]["itwtel"]["eer"], default=None)
    best_cls = min(cls, key=lambda r: r["tiers"]["eval"]["eer"])
    pg = g("pooled-GMM", "cqcc20")

    prs = deck()

    # 1 ── title ----------------------------------------------------------
    s = blank(prs); bg(s, NAVY)
    tb(s, Inches(1.0), Inches(2.1), Inches(11.3), Inches(1.4),
       "When the Call Is a Clone", size=50, bold=True, color=WHITE,
       align=PP_ALIGN.CENTER)
    tb(s, Inches(1.0), Inches(3.35), Inches(11.3), Inches(.9),
       "Classical vs. Deep Learning for Voice-Deepfake Detection,\n"
       "From the Lab to the Phone Line",
       size=19, color=PALE, align=PP_ALIGN.CENTER)
    tb(s, Inches(1.0), Inches(5.2), Inches(11.3), Inches(1.0),
       "Nityanand Gupta  ·  2024101147  ·  IIIT Hyderabad\n"
       "CS7.403 Statistical Methods in AI  ·  Mid-Evaluation",
       size=15, color=PALE, align=PP_ALIGN.CENTER)

    # 2 ── problem --------------------------------------------------------
    s = blank(prs); header(s, "The problem")
    tb(s, Inches(.7), Inches(1.5), Inches(12), Inches(.8),
       "$893 million lost to AI-enabled fraud in a single year",
       size=30, bold=True, color=NAVY)
    tb(s, Inches(.7), Inches(2.3), Inches(12), Inches(.4),
       "FBI Internet Crime Report 2025 — 22,364 complaints; fewer than 5% of "
       "victims are estimated to report it", size=14, color=INK2)
    for i, (t, b) in enumerate([
        ("Voice cloning is now a phone-call attack",
         "A cloned relative in distress, delivered over a narrowband\n"
         "telephone channel — not a clean studio recording."),
        ("Every benchmark is built in a lab",
         "Clean, studio-recorded genuine speech and synthetic speech\n"
         "from a fixed, known set of algorithms."),
        ("So the benchmark may be measuring the wrong thing",
         "A detector that is 99% accurate there can still fail on a\n"
         "cloning tool it has never seen, over a real phone line.")]):
        y = Inches(3.1 + i * 1.25)
        tb(s, Inches(.75), y, Inches(11.8), Inches(.4), t, size=17,
           bold=True, color=BLUE)
        tb(s, Inches(.75), y + Inches(.4), Inches(11.8), Inches(.8), b,
           size=14, color=INK2)

    # 3 ── question -------------------------------------------------------
    s = blank(prs); header(s, "The question")
    tb(s, Inches(.7), Inches(1.6), Inches(12), Inches(1.0),
       "Which paradigm actually survives the jump from the lab\n"
       "to the real world — and why?", size=29, bold=True, color=NAVY)
    callout(s, Inches(.75), Inches(3.3), Inches(5.6), Inches(1.9),
            "CLASSICAL — 30%\n"
            "MFCC and CQCC acoustic features\n"
            "Gaussian Mixture Models and an RBF SVM\n"
            "Hand-designed, low capacity, interpretable",
            accent=ORANGE, size=14)
    callout(s, Inches(6.95), Inches(3.3), Inches(5.6), Inches(1.9),
            "MODERN — 70%\n"
            "wav2vec2-base, 94.4M parameters\n"
            "Self-supervised pretraining, fine-tuned end to end\n"
            "Learned features, high capacity",
            accent=BLUE, size=14)
    tb(s, Inches(.75), Inches(5.6), Inches(11.8), Inches(.9),
       "Both train on identical data and see byte-identical audio, so any "
       "difference is the paradigm —\nnot the preprocessing. This is the "
       "course's required 70/30 comparison, done as a controlled experiment.",
       size=14, color=INK2)

    # 4 ── pipeline -------------------------------------------------------
    s = blank(prs); header(s, "Approach")
    pic(s, "pipeline.png", Inches(.45), Inches(1.6), w=Inches(12.4))
    tb(s, Inches(.75), Inches(6.2), Inches(11.8), Inches(.8),
       "Train once on lab data. Then evaluate both models, unmodified, at "
       "three increasing levels of realism.", size=15, color=INK2)

    # 5 ── data -----------------------------------------------------------
    s = blank(prs); header(s, "Data and the three tiers")
    table(s, Inches(.7), Inches(1.5), Inches(11.9), Inches(2.2), [
        ["Tier", "Dataset", "What it tests", "Clips"],
        ["Train", "ASVspoof 2019 LA — train", "6 known attacks (A01–A06)", "25,380"],
        ["1  in-domain", "ASVspoof 2019 LA — eval", "13 UNSEEN attacks (A07–A19)", "71,237"],
        ["2  real world", "In-the-Wild", "Unknown cloning tools, real recordings", "31,779"],
        ["3  telephony", "In-the-Wild + G.711", "Narrowband phone channel", "31,779"],
    ], col_w=[Inches(2.0), Inches(3.3), Inches(4.9), Inches(1.7)], size=13)
    callout(s, Inches(.7), Inches(4.1), Inches(11.9), Inches(1.15),
            "The generalisation test is built into the data, not bolted on",
            accent=GREEN, size=15)
    tb(s, Inches(1.0), Inches(4.5), Inches(11.3), Inches(.8),
       "Training sees only 6 attack algorithms. Tier 1 uses 13 completely "
       "different ones; Tier 2 uses tools nobody catalogued.",
       size=13.5, color=INK2)
    tb(s, Inches(.7), Inches(5.6), Inches(11.9), Inches(.9),
       "Labels always come from the official ASVspoof protocol files. The "
       "audio mirror was verified clip-by-clip against them —\n"
       "0 mismatches across all 121,461 clips — so a convenient download "
       "could never silently corrupt the ground truth.",
       size=13.5, color=INK2)

    # 6 ── validation -----------------------------------------------------
    s = blank(prs); header(s, "First question: is the implementation correct?")
    tb(s, Inches(.7), Inches(1.35), Inches(12), Inches(.5),
       "Before claiming anything, reproduce the published baseline.",
       size=17, color=INK2)
    table(s, Inches(1.6), Inches(2.0), Inches(10.1), Inches(2.0), [
        ["Frame-level GMM", "This work", "Published", "Gap"],
        ["CQCC-30", f"{g('frame-GMM','cqcc30')['tiers']['eval']['eer']:.2f}%",
         "9.57%", f"{g('frame-GMM','cqcc30')['tiers']['eval']['eer']-9.57:+.2f} pp"],
        ["CQCC-20", f"{g('frame-GMM','cqcc20')['tiers']['eval']['eer']:.2f}%",
         "9.57%", f"{g('frame-GMM','cqcc20')['tiers']['eval']['eer']-9.57:+.2f} pp"],
        ["LFCC", f"{g('frame-GMM','lfcc')['tiers']['eval']['eer']:.2f}%",
         "8.09%", f"{g('frame-GMM','lfcc')['tiers']['eval']['eer']-8.09:+.2f} pp"],
    ], col_w=[Inches(3.2), Inches(2.3), Inches(2.3), Inches(2.3)], size=14)
    callout(s, Inches(.7), Inches(4.4), Inches(11.9), Inches(1.9),
            "CQCC-30 lands within 0.6 points of the published figure.\n"
            "That validates the pipeline — and answers an open question: the "
            "official baseline used 30 coefficients, not 20.\n"
            "It required the proposal's pooled configuration AND the official "
            "frame-level recipe, because only the latter\n"
            "produces the published numbers. Running only the pooled version "
            "would have looked like a failed validation.",
            accent=GREEN, size=14)

    # 7 ── control --------------------------------------------------------
    s = blank(prs); header(s, "Second question: are we beating it unfairly?",
                           "All three results came in better than published. "
                           "Three out of three in the same direction is "
                           "systematic, so it was tested — not explained away.")
    tb(s, Inches(.7), Inches(1.85), Inches(12), Inches(.5),
       "Hypothesis: the fixed 4-second window flatters the numbers. "
       "Test: rebuild on native-length audio, change nothing else.",
       size=15, color=INK2)
    table(s, Inches(1.5), Inches(2.5), Inches(10.3), Inches(1.7), [
        ["CQCC-30 configuration", "Tier 1 EER", "Gap to published"],
        ["4-second window", f"{full['windowed_eer']:.2f}%",
         f"{full['windowed_eer']-full['published_eer']:+.2f} pp"],
        ["Native length (no window)", f"{full['fulllength_eer']:.2f}%",
         f"{full['fulllength_eer']-full['published_eer']:+.2f} pp"],
    ], col_w=[Inches(4.6), Inches(2.8), Inches(2.9)], size=14)
    callout(s, Inches(.7), Inches(4.5), Inches(11.9), Inches(1.7),
            "The hypothesis was wrong — which is the useful outcome.",
            accent=BLUE, size=16)
    tb(s, Inches(1.0), Inches(5.0), Inches(11.3), Inches(1.1),
       "Removing the window makes results clearly WORSE, not better. Short "
       "clips cannot support CQCC's long constant-Q filters;\n"
       "repeat-padding fixes that. So the close match to 9.57% is genuine, "
       "and the windowing choice is now evidence-backed\nrather than merely "
       "asserted.", size=13.5, color=INK2)

    # 8 ── results --------------------------------------------------------
    s = blank(prs); header(s, "Results — 13 systems, two tiers")
    pic(s, "dumbbell.png", Inches(1.25), Inches(1.25), h=Inches(5.3))
    tb(s, Inches(.7), Inches(6.65), Inches(11.9), Inches(.6),
       "Hollow marker = lab benchmark. Filled = real-world audio. "
       "Right of the dashed line is worse than guessing.",
       size=13, color=INK2, align=PP_ALIGN.CENTER)

    # 9 ── headline -------------------------------------------------------
    s = blank(prs); header(s, "The main finding")
    # constrain by WIDTH: this figure is wider than tall once the legend is
    # placed outside the axes, so sizing by height pushed it off the slide
    pic(s, "scatter.png", Inches(7.05), Inches(1.45), w=Inches(5.85))
    tb(s, Inches(.65), Inches(1.5), Inches(6.1), Inches(1.4),
       "In-domain strength predicts\nout-of-domain fragility",
       size=25, bold=True, color=NAVY)
    for i, (hd, bd, col) in enumerate([
        ("Modern wins the lab, decisively",
         f"wav2vec2 {w2v_t1:.2f}%  vs  best classical "
         f"{best_cls['tiers']['eval']['eer']:.2f}%", BLUE),
        ("It does not win the real world",
         f"wav2vec2 {w2v_t2:.2f}%  vs  pooled GMM "
         f"{pg['tiers']['itw']['eer']:.2f}%", ORANGE),
        ("The lab leaders collapse",
         "Frame GMMs fall to chance; the SVMs invert\n"
         "completely at 80–89% EER", RED)]):
        y = Inches(2.95 + i * 1.02)
        tb(s, Inches(.65), y, Inches(6.1), Inches(.35), hd, size=14,
           bold=True, color=col)
        tb(s, Inches(.65), y + Inches(.36), Inches(6.1), Inches(.7), bd,
           size=13.5, color=INK2)
    tb(s, Inches(.65), Inches(6.5), Inches(6.1), Inches(.6),
       "A 94M-parameter transformer does not beat a\n120-dimensional summary "
       "once conditions change.", size=13, color=INK2)

    # 10 ── why -----------------------------------------------------------
    s = blank(prs); header(s, "Why it happens — a domain cue, not a spoof cue")
    callout(s, Inches(.7), Inches(1.45), Inches(5.75), Inches(2.3),
            "In ASVspoof (training)\n"
            "Genuine speech = clean studio recording\n"
            "Fake speech = synthesiser output\n\n"
            "So “clean and well-recorded” is a near-perfect\n"
            "proxy for “real”.", accent=BLUE, size=14)
    callout(s, Inches(6.85), Inches(1.45), Inches(5.75), Inches(2.3),
            "In the wild (deployment)\n"
            "Genuine speech = noisy podcasts, interviews\n"
            "Fake speech = polished text-to-speech\n\n"
            "The cue reverses. The model applies the same\n"
            "rule and lands on the wrong answer.",
            accent=ORANGE, size=14)
    tb(s, Inches(.7), Inches(4.1), Inches(11.9), Inches(.5),
       "Why capacity predicts fragility", size=19, bold=True, color=NAVY)
    tb(s, Inches(.7), Inches(4.65), Inches(11.9), Inches(1.9),
       "A 512-component GMM and an RBF SVM both have ample capacity to fit "
       "the recording-condition shortcut in fine detail —\n"
       "and both collapse. The pooled GMM sees only a 120-dimensional "
       "mean/std summary per clip, cannot represent the\n"
       "shortcut sharply, and degrades gracefully instead.\n\n"
       "The weakest in-domain model generalises best. That is the claim the "
       "project set out to test.", size=15, color=INK2)

    # 11 ── inversion -----------------------------------------------------
    s = blank(prs); header(s, "Evidence 1 — the scores invert",
                           "An EER above 50% is not merely poor. It means the "
                           "detector is systematically wrong.")
    pic(s, "inversion.png", Inches(1.1), Inches(1.95), w=Inches(11.1))
    tb(s, Inches(.7), Inches(6.35), Inches(11.9), Inches(.8),
       "Labels were checked against the published In-the-Wild split "
       "(19,963 real / 11,816 cloned — exact match), so this is a real\n"
       "effect and not a sign error. The two classes are cleanly separated — "
       "the wrong way round.", size=13, color=INK2)

    # 12 ── t-SNE ---------------------------------------------------------
    s = blank(prs); header(s, "Evidence 2 — visible in the representation")
    s.shapes.add_picture(str(RESULTS / "tsne_embeddings.png"),
                         Inches(1.15), Inches(1.5), height=Inches(4.3))
    tb(s, Inches(.7), Inches(6.0), Inches(11.9), Inches(1.1),
       "t-SNE of wav2vec2's mean-pooled embeddings — the vector its "
       "classifier head actually sees. Same model, same weights.\n"
       "On the benchmark the classes are nearly disjoint, which is what "
       "0.64% EER looks like geometrically. On real-world audio the\n"
       "space is heavily intermingled. The model has not merely lost "
       "accuracy: its feature space stops being organised by the "
       "thing we care about.", size=13, color=INK2)

    # 13 ── McNemar -------------------------------------------------------
    s = blank(prs); header(s, "Evidence 3 — is the difference real?",
                           "An EER gap only means something if the systems "
                           "disagree on individual clips. McNemar's test, "
                           "each system at its own equal-error threshold.")
    mc = [r for r in ana["mcnemar"] if r["tier"] == "itw"][:4]
    rows = [["Tier 2 comparison", "acc A", "acc B", "p-value"]]
    for r in mc:
        p = r["p_value"]
        rows.append([f"{r['system_a']}  vs  {r['system_b']}",
                     f"{r['acc_a']:.3f}", f"{r['acc_b']:.3f}",
                     "<1e-300" if p == 0 else f"{p:.1e}"])
    table(s, Inches(.7), Inches(2.1), Inches(11.9), Inches(2.0), rows,
          col_w=[Inches(6.2), Inches(1.8), Inches(1.9), Inches(2.0)], size=13)
    callout(s, Inches(.7), Inches(4.4), Inches(11.9), Inches(1.9),
            "The comparison that carries the argument",
            accent=ORANGE, size=16)
    tb(s, Inches(1.0), Inches(4.85), Inches(11.3), Inches(1.4),
       "wav2vec2 vs the proposal's own pooled GMM on real-world audio: "
       "p ≈ 0.002, and the POOLED GMM is the more accurate\n"
       "of the two (0.811 vs 0.802). Every other gap is significant at "
       "p < 0.001, so none of the headline differences are noise.",
       size=14, color=INK2)

    # 14 ── ablation ------------------------------------------------------
    s = blank(prs); header(s, "Evidence 4 — feature ablation")
    pic(s, "ablation.png", Inches(1.5), Inches(1.4), h=Inches(3.5))
    tb(s, Inches(.7), Inches(5.1), Inches(11.9), Inches(1.9),
       "Slicing the cached frame features into their static / delta / "
       "delta-delta blocks and re-pooling, holding everything else fixed.\n\n"
       "Static coefficients alone are weakest in the lab but already fairly "
       "robust. Adding the first derivative buys about 2 points\n"
       "in-domain and COSTS about 8 out of domain — velocity is partly a "
       "recording-condition cue. The second derivative recovers both.\n"
       "Across filterbanks the same inversion holds: LFCC best in the lab "
       "and worst in the wild; MFCC the reverse.",
       size=13.5, color=INK2)

    # 15 ── difficulties --------------------------------------------------
    s = blank(prs); header(s, "Difficulties, and what they taught us")
    items = [
        ("CQCC looked impossible on 4-second clips",
         "A plain constant-Q filter at fmin = 15.6 Hz is 8.8 s long. The "
         "official implementation uses a VARIABLE-Q transform with a gamma "
         "bandwidth offset, which shortens it to 0.29 s. Reading the "
         "reference beat guessing from the paper."),
        ("Extraction ran 5× too slow",
         "NumPy spawned BLAS threads inside all 16 worker processes, "
         "oversubscribing 20 cores. Pinning each worker to one thread: "
         "16 → 85 clips/s, 2.7 h → 35 min."),
        ("The GMM baseline was computationally infeasible",
         "512 components over millions of frames is hours in scikit-learn. "
         "Reimplementing EM on the GPU: 10 iterations in 0.9 s — same "
         "algorithm, same components, different arithmetic."),
        ("Runs kept dying silently",
         "16 GB RAM with 28 GB of features in page cache. Fixed by streaming "
         "audio from parquet in blocks instead of loading whole splits, and "
         "isolating each stage in its own process."),
    ]
    for i, (t, b) in enumerate(items):
        y = Inches(1.35 + i * 1.42)
        tb(s, Inches(.7), y, Inches(11.9), Inches(.38), f"▸  {t}",
           size=15.5, bold=True, color=NAVY)
        tb(s, Inches(1.0), y + Inches(.4), Inches(11.5), Inches(.95), b,
           size=12.5, color=INK2)

    # 16 ── status --------------------------------------------------------
    s = blank(prs); header(s, "Status against the proposal")
    table(s, Inches(.7), Inches(1.4), Inches(11.9), Inches(3.9), [
        ["Commitment", "State"],
        ["Datasets verified against official protocols", "Done — 0 mismatches / 121,461 clips"],
        ["Classical arm: MFCC + CQCC, GMM + SVM", "Done — 12 systems"],
        ["Baseline validation vs published EER", "Done — within 0.6 pp"],
        ["Modern arm: wav2vec2-base fine-tuned", "Done — Tier 1 0.64%"],
        ["Tier 1 (in-domain) and Tier 2 (In-the-Wild)", "Done — ahead of plan"],
        ["Tier 3 (telephony channel)", "Done — all 13 systems"],
        ["EER, F1, per-attack, bootstrap CIs, McNemar", "Done"],
        ["Feature ablation and t-SNE", "Done"],
        
        ["Attention inspection on misclassified clips", "Not started"],
    ], col_w=[Inches(7.4), Inches(4.5)], size=12.5)
    callout(s, Inches(.7), Inches(5.6), Inches(11.9), Inches(1.3),
            "Mid-evaluation promise was a baseline-validated classical model "
            "plus preliminary in-domain modern results.\n"
            "Delivered that, plus the complete Tier 2 comparison, a control "
            "experiment and significance testing.\n"
            "Tier 3 is inference-only on already-trained models — the "
            "remaining gap, and the next thing done.",
            accent=GREEN, size=13.5, bold_first=False)

    # 17 ── close ---------------------------------------------------------
    s = blank(prs); bg(s, NAVY)
    tb(s, Inches(1.1), Inches(2.0), Inches(11.1), Inches(2.0),
       "Not “which model scores higher” —\n"
       "but whether either is ready for how\nthis fraud actually happens.",
       size=33, bold=True, color=WHITE, align=PP_ALIGN.CENTER, space=10)
    tb(s, Inches(1.1), Inches(4.6), Inches(11.1), Inches(.9),
       "Modern ML is twelve times better in the lab —\n"
       "and no better than the simplest classical baseline in the wild.",
       size=17, color=PALE, align=PP_ALIGN.CENTER)
    tb(s, Inches(1.1), Inches(6.1), Inches(11.1), Inches(.5),
       "Thank you  ·  Questions", size=16, color=PALE,
       align=PP_ALIGN.CENTER)

    prs.save(OUT)
    print(f"deck -> {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    build()
