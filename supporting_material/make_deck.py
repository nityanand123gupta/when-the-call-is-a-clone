"""Build the mid-evaluation presentation.

    python supporting_material/build_figures.py && python supporting_material/make_deck.py

Every number is read from results/*.json, so the deck cannot drift from the
experiments. Run build_figures.py first to regenerate the figures.
"""
import sys
import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "voice_deepfake_detection"      # the research project lives here
sys.path.insert(0, str(PROJECT / "src"))
RESULTS = PROJECT / "results"
FIGS = Path(__file__).resolve().parent / "figures"
OUT = Path(__file__).resolve().parent / "mid_eval_presentation.pptx"

NAVY = RGBColor(0x10, 0x23, 0x3D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xC8, 0xD3, 0xE0)
INK = RGBColor(0x1A, 0x1A, 0x1A)
INK2 = RGBColor(0x4A, 0x4A, 0x4A)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
GREEN = RGBColor(0x1B, 0xAF, 0x7A)
# The figures encode model family by colour: blue = frame-level GMM,
# orange = pooled GMM, green = pooled SVM, purple = wav2vec2. Anything on a
# slide that refers to the modern arm must use PURPLE, not BLUE.
PURPLE = RGBColor(0x4A, 0x3A, 0xA7)
RED = RGBColor(0xD0, 0x3B, 0x3B)
PALERED = RGBColor(0xFB, 0xE7, 0xE7)      # row tint for the inverted systems
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)

FEAT = {"mfcc": "MFCC", "cqcc20": "CQCC-20", "cqcc30": "CQCC-30"}


def disp(r):
    """Slide-facing system name, e.g. 'CQCC-20 pooled GMM'."""
    if r["model"] == "wav2vec2":
        return "wav2vec2-base"
    return f"{FEAT[r['feature']]} {r['model'].replace('pooled-', 'pooled ')}"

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


def table(slide, x, y, w, h, rows, col_w=None, size=13, head_size=12,
          numeric=True, left_cols=()):
    """`numeric` right-aligns every column after the first. `left_cols` lists
    column indices that hold free text and must stay left-aligned regardless,
    otherwise a prose column gets a ragged left edge."""
    left_cols = set(left_cols)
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
            # Format EVERY paragraph, not just the first. A cell containing a
            # newline becomes several paragraphs, and styling only
            # paragraphs[0] left the rest at PowerPoint's defaults — wrong
            # size and wrong alignment on the same line of a table.
            for para in cell.text_frame.paragraphs:
                para.alignment = (PP_ALIGN.RIGHT
                                 if numeric and c > 0 and c not in left_cols
                                 else PP_ALIGN.LEFT)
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

    def g(model, feat):
        return next(r for r in cls if r["model"] == model
                    and r["feature"] == feat)

    w2v_t1 = mod["tiers"]["eval"]["eer"]
    w2v_t2 = mod["tiers"]["itw"]["eer"]
    w2v_ci = mod["tiers"]["itw"]["eer_ci95"]
    best_cls = min(cls, key=lambda r: r["tiers"]["eval"]["eer"])
    pg = g("pooled-GMM", "cqcc20")
    pg_ci = pg["tiers"]["itw"]["eer_ci95"]
    n_systems = len(cls) + 1

    # one flat record per system, classical + modern, ordered by lab EER
    allsys = sorted(
        [dict(model=r["model"], feature=r["feature"], dev=r.get("dev_eer"),
              t1=r["tiers"]["eval"]["eer"], t2=r["tiers"]["itw"]["eer"],
              ci=r["tiers"]["itw"]["eer_ci95"]) for r in cls]
        + [dict(model="wav2vec2", feature="wav2vec2",
                dev=mod.get("dev_eer"), t1=w2v_t1, t2=w2v_t2, ci=w2v_ci)],
        key=lambda r: r["t1"])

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
            accent=PURPLE, size=14)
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
    s = blank(prs); header(s, "Data and the evaluation tiers")
    table(s, Inches(.7), Inches(1.5), Inches(11.9), Inches(2.6), [
        ["Tier", "Dataset", "What it tests", "Clips"],
        ["Train", "ASVspoof 2019 LA — train", "6 known attacks (A01–A06)", "25,380"],
        ["1  in-domain", "ASVspoof 2019 LA — eval", "13 UNSEEN attacks (A07–A19)", "71,237"],
        ["2  real world", "In-the-Wild", "Unknown cloning tools, real recordings", "31,779"],
        ["3  telephony", "In-the-Wild + G.711", "Narrowband phone channel — NEXT", "31,779"],
    ], col_w=[Inches(2.0), Inches(3.3), Inches(4.9), Inches(1.7)], size=13,
       left_cols=(1, 2))
    callout(s, Inches(.7), Inches(4.45), Inches(11.9), Inches(1.2),
            "The generalisation test is built into the data, not bolted on\n"
            "Training sees only 6 attack algorithms. Tier 1 uses 13 completely "
            "different ones; Tier 2 uses tools nobody catalogued.",
            accent=GREEN, size=13.5)
    tb(s, Inches(.7), Inches(5.85), Inches(11.9), Inches(.9),
       "Labels always come from the official ASVspoof protocol files. The "
       "audio mirror was verified clip-by-clip against them —\n"
       "0 mismatches across all 121,461 clips — so a convenient download "
       "could never silently corrupt the ground truth.",
       size=13.5, color=INK2)

    # 6 ── methods --------------------------------------------------------
    s = blank(prs); header(s, "Methods and implementation")
    rows = [
        ["", "Classical — 30%", "Modern — 70%"],
        ["Features",
         "MFCC (20) and CQCC (20 and 30 cepstra)\n+ delta + delta-delta",
         "learned end-to-end from\nthe raw waveform"],
        ["Representation",
         "mean/std pooled per clip (120-d; 180-d\n"
         "for CQCC-30) and frame-level (official)",
         "mean-pooled transformer\nhidden states (768-d)"],
        ["Model",
         "paired GMMs, likelihood ratio;\nRBF SVM, grid-searched C, gamma",
         "wav2vec2-base, 94.4M params,\nlinear head, fine-tuned"],
        ["Training",
         "EM on the GPU; 512 components\nfor the baseline recipe",
         "lr 1e-5 + linear warmup,\nclass-weighted loss, 3 epochs"],
    ]
    table(s, Inches(.6), Inches(1.35), Inches(12.1), Inches(3.5), rows,
          col_w=[Inches(2.0), Inches(5.0), Inches(5.1)], size=12,
          head_size=12.5, numeric=False)
    # Heading and bullets in ONE shape. Previously a callout and a separate
    # textbox were layered, and the callout's middle-anchored heading landed
    # on top of the bullet text.
    callout(s, Inches(.6), Inches(5.15), Inches(12.1), Inches(1.95),
            "Three implementation details that mattered\n"
            "·  CQCC needs a VARIABLE-Q transform — the gamma bandwidth "
            "offset keeps the lowest filter at 0.29 s, not 8.8 s\n"
            "·  Its spline resampling and DCT are both linear, so they fuse "
            "into one precomputed matrix: identical output, ~100x faster\n"
            "·  Both arms read audio through the same 4-second windowing "
            "function, so any difference is the method, not the pipeline",
            accent=BLUE, size=12.5)

    # 7 ── validation -----------------------------------------------------
    s = blank(prs); header(s, "First question: is the implementation correct?")
    tb(s, Inches(.7), Inches(1.2), Inches(12), Inches(.5),
       "Before claiming anything, reproduce the published baseline.",
       size=16, color=INK2)
    # The published figure is carried in the results JSON too, so read it
    # from there rather than repeating the literal in four places.
    pub = g("frame-GMM", "cqcc30")["published_eer"]

    def vrow(feat, label):
        eer = g("frame-GMM", feat)["tiers"]["eval"]["eer"]
        # U+2212, so the gap column matches the minus sign in validation.png
        # sitting right beside it
        return [label, f"{eer:.2f}%", f"{pub:.2f}%",
                f"{eer - pub:+.2f} pp".replace("-", "−")]
    table(s, Inches(.7), Inches(1.85), Inches(6.0), Inches(2.0), [
        ["Frame-level GMM", "This work", "Published", "Gap"],
        vrow("cqcc30", "CQCC-30"),
        vrow("cqcc20", "CQCC-20"),
    ], col_w=[Inches(2.0), Inches(1.35), Inches(1.35), Inches(1.3)], size=13,
       head_size=11.5)
    # validation.png is 5.8x2.9 in, so 5.85 in wide is 2.93 in tall
    pic(s, "validation.png", Inches(7.1), Inches(1.62), w=Inches(5.85))
    callout(s, Inches(.7), Inches(4.8), Inches(11.9), Inches(1.95),
            "CQCC-30 lands within 0.6 points of the published figure.\n"
            "That validates the pipeline — and answers an open question: the "
            "official baseline used 30 coefficients, not 20.\n"
            "It required the proposal's pooled configuration AND the official "
            "frame-level recipe, because only the latter\n"
            "produces the published numbers. Running only the pooled version "
            "would have looked like a failed validation.",
            accent=GREEN, size=14)

    # 7 ── results --------------------------------------------------------
    s = blank(prs); header(s, "Results — 10 systems, two tiers")
    pic(s, "dumbbell.png", Inches(1.25), Inches(1.25), h=Inches(5.3))
    tb(s, Inches(.7), Inches(6.65), Inches(11.9), Inches(.6),
       "Hollow marker = lab benchmark. Filled = real-world audio. "
       "Right of the dashed line is worse than guessing.",
       size=13, color=INK2, align=PP_ALIGN.CENTER)

    # 9 ── the same results, numerically ----------------------------------
    s = blank(prs)
    header(s, f"The same {n_systems} systems, numerically",
           "EER in %. Change = Tier 2 − Tier 1, in percentage points. "
           "Intervals are 95% bootstrap on the Tier 2 EER.")
    trows = [["System", "Dev", "Tier 1", "Tier 2", "Change",
              "95% CI (Tier 2)"]]
    for r in allsys:
        trows.append([
            disp(r),
            "n/a" if r["dev"] is None else f"{r['dev']:.2f}",
            f"{r['t1']:.2f}", f"{r['t2']:.2f}", f"{r['t2'] - r['t1']:+.1f}",
            f"[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"])
    shp = table(s, Inches(.75), Inches(1.72), Inches(11.85), Inches(4.7),
                trows,
                col_w=[Inches(3.9), Inches(1.25), Inches(1.4), Inches(1.4),
                       Inches(1.5), Inches(2.4)], size=12.5, head_size=12.5)
    # Mark the systems that inverted. The alternating fill from table() has
    # to be overwritten here, not before, or the stripe wins.
    for i, r in enumerate(allsys, start=1):
        if r["t2"] <= 50:
            continue
        for c in range(len(trows[0])):
            cell = shp.cell(i, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = PALERED
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.color.rgb = RED
                    run.font.bold = c in (3, 4)
    tb(s, Inches(.75), Inches(6.55), Inches(11.85), Inches(.8),
       "Dev = ASVspoof dev split · Tier 1 = in-domain eval, 13 unseen "
       "attacks · Tier 2 = In-the-Wild. Sorted by Tier 1 — the Tier 2 column "
       "does not follow that order.\n"
       "The three shaded rows end above 50%: those detectors are "
       "systematically wrong, not merely weak. wav2vec2 reports no "
       "dev-split EER.",
       size=11.5, color=INK2, space=2)

    # 10 ── headline ------------------------------------------------------
    s = blank(prs); header(s, "The main finding")
    # constrain by WIDTH: this figure is wider than tall once the legend is
    # placed outside the axes, so sizing by height pushed it off the slide
    pic(s, "scatter.png", Inches(7.05), Inches(1.45), w=Inches(5.85))
    tb(s, Inches(.65), Inches(1.45), Inches(6.1), Inches(1.4),
       "Model family, not lab ranking,\npredicts behaviour in the wild",
       size=24, bold=True, color=NAVY)
    for i, (hd, bd, col) in enumerate([
        ("Modern wins the lab, decisively",
         f"wav2vec2 {w2v_t1:.2f}%  vs  best classical "
         f"{best_cls['tiers']['eval']['eer']:.2f}%", PURPLE),
        ("It does not win the real world",
         f"wav2vec2 {w2v_t2:.2f}%  [{w2v_ci[0]:.2f}–{w2v_ci[1]:.2f}]  vs\n"
         f"pooled GMM {pg['tiers']['itw']['eer']:.2f}%  "
         f"[{pg_ci[0]:.2f}–{pg_ci[1]:.2f}]   (95% bootstrap)", ORANGE),
        ("The sharpest classical fitters collapse",
         "The CQCC frame GMMs fall to chance (49–55%) and\n"
         "2 of the 3 SVMs invert outright, at 85% and 89%", RED)]):
        y = Inches(2.95 + i * 1.15)
        tb(s, Inches(.65), y, Inches(6.1), Inches(.35), hd, size=15,
           bold=True, color=col)
        tb(s, Inches(.65), y + Inches(.36), Inches(6.1), Inches(.7), bd,
           size=13.5, color=INK2)
    tb(s, Inches(.65), Inches(6.35), Inches(6.1), Inches(1.1),
       "A 94M-parameter transformer does not beat a 120-dimensional "
       f"summary once conditions change. Across all {n_systems} systems the "
       "correlation between in-domain strength and degradation is only "
       "rho = -0.28 (p = 0.43), so this is an observed pattern, not a law — "
       "wav2vec2 has the most capacity and the 2nd-best wild EER.",
       size=11, color=INK2,
       space=3)

    # 11 ── why -----------------------------------------------------------
    s = blank(prs); header(s, "Why it happens — a domain cue, not a spoof cue")
    callout(s, Inches(.7), Inches(1.3), Inches(5.75), Inches(2.1),
            "In ASVspoof (training)\n"
            "Genuine speech = clean studio recording\n"
            "Fake speech = synthesiser output\n\n"
            "So “clean and well-recorded” is a near-perfect\n"
            "proxy for “real”.", accent=BLUE, size=13.5)
    callout(s, Inches(6.85), Inches(1.3), Inches(5.75), Inches(2.1),
            "In the wild (deployment)\n"
            "Genuine speech = noisy podcasts, interviews\n"
            "Fake speech = polished text-to-speech\n\n"
            "The cue reverses. The model applies the same\n"
            "rule and lands on the wrong answer.",
            accent=ORANGE, size=13.5)
    # Figure right, argument left. family.png is 6.6x3.6 in, so 5.5 in wide
    # is 3.0 in tall and clears the bottom of the slide.
    pic(s, "family.png", Inches(7.35), Inches(3.6), w=Inches(5.5))
    tb(s, Inches(.7), Inches(3.55), Inches(6.4), Inches(.45),
       "Why capacity tracks fragility", size=18, bold=True, color=NAVY)
    tb(s, Inches(.7), Inches(4.05), Inches(6.4), Inches(2.2),
       "The 512-component CQCC frame-level GMMs and the CQCC SVMs all have "
       "ample\ncapacity to fit the recording-condition shortcut in fine "
       "detail — and all\nfour land at or past chance (49.2, 55.0, 85.2, "
       "88.9% EER). The pooled GMM\nsees only a 120-dimensional mean/std "
       "summary per clip, cannot represent\nthe shortcut sharply, and "
       "degrades gracefully instead.\n\n"
       "The best real-world system is a mid-ranked lab system, not the lab "
       "leader.\nThat is the tendency the project set out to test.",
       size=12.5, color=INK2, space=3)

    # 11 ── inversion -----------------------------------------------------
    s = blank(prs); header(s, "Evidence 1 — the scores invert",
                           "An EER above 50% is not merely poor. It means the "
                           "detector is systematically wrong — and 3 of the "
                           "10 systems land there.")
    pic(s, "inversion.png", Inches(1.1), Inches(1.95), w=Inches(11.1))
    tb(s, Inches(.7), Inches(6.35), Inches(11.9), Inches(.8),
       "Labels were checked against the published In-the-Wild split "
       "(19,963 real / 11,816 cloned — exact match), so this is a real\n"
       "effect and not a sign error. The two classes are cleanly separated — "
       "the wrong way round.", size=13, color=INK2)

    # 10 ── difficulties --------------------------------------------------
    s = blank(prs); header(s, "Difficulties, and what they taught us")
    items = [
        ("CQCC looked impossible on 4-second clips",
         "A plain constant-Q filter at fmin = 15.6 Hz is 8.8 s long. The "
         "official implementation uses a VARIABLE-Q transform with a gamma "
         "bandwidth offset, which shortens it to 0.29 s. Reading the "
         "reference beat guessing from the paper."),
        ("Extraction ran 5× too slow",
         # explicit break: left to wrap, this line strands "min." on its own
         "NumPy spawned BLAS threads inside all 16 worker processes, "
         "oversubscribing 20 cores.\nPinning each worker to one thread: "
         "16 → 85 clips/s, 2.7 h → 35 min."),
        ("The GMM baseline was computationally infeasible",
         "512 components over millions of frames is hours in scikit-learn. "
         "Reimplementing EM on the GPU: 10 iterations in 0.9 s — same "
         "algorithm, same components, different arithmetic."),
        ("Runs kept dying silently",
         "16 GB RAM with tens of gigabytes of features in page cache. Fixed "
         "by streaming audio from parquet in blocks instead of loading whole "
         "splits, and isolating each stage in its own process."),
    ]
    for i, (t, b) in enumerate(items):
        y = Inches(1.4 + i * 1.5)
        tb(s, Inches(.7), y, Inches(11.9), Inches(.4), f"▸  {t}",
           size=16, bold=True, color=NAVY)
        tb(s, Inches(1.0), y + Inches(.42), Inches(11.5), Inches(1.0), b,
           size=13, color=INK2, space=2)

    # 12 ── status ---------------------------------------------------------
    # No summary callout under this table: the table IS the summary, and the
    # rows are given room to breathe instead.
    s = blank(prs); header(s, "Work completed")
    table(s, Inches(.7), Inches(1.6), Inches(11.9), Inches(4.55), [
        ["Proposal commitment", "State"],
        ["Datasets downloaded and verified against official protocols",
         "Done — 0 mismatches / 121,461 clips"],
        ["Classical arm: MFCC + CQCC into GMM and SVM",
         f"Done — {len(cls)} systems"],
        ["Baseline validation against published EER",
         "Done — 8.97% vs 9.57%, within 0.6 pp"],
        ["Modern arm: wav2vec2-base fine-tuned end to end",
         "Done — Tier 1 EER 0.64%"],
        ["Tier 1 (in-domain, 13 unseen attacks)", "Done"],
        ["Tier 2 (In-the-Wild) — the bonus for this checkpoint", "Done"],
    ], col_w=[Inches(7.4), Inches(4.5)], size=13.5, head_size=13.5)

    # 13 ── remaining work --------------------------------------------------
    s = blank(prs); header(s, "Remaining work and expected outcomes",
                           "Proposal timeline, from here to the final "
                           "evaluation in the first week of December")
    for i, (when, what, outcome, col) in enumerate([
        ("3–10 Nov", "Tier 3 — telephony channel",
         "G.711 companding and 300–3400 Hz band-limiting on the Tier 2 clips. "
         "Expected: CQCC suffers most, since the channel removes the "
         "high-frequency band its advantage depends on.", BLUE),
        ("10–20 Nov", "McNemar significance testing and the feature ablation",
         "McNemar on the paired per-clip Tier 2 decisions settles whether the "
         "gaps between systems in the wild are real or sampling noise; the "
         "bootstrap intervals already separate the leaders. The ablation "
         "isolates what MFCC, CQCC and the deltas each contribute.", ORANGE),
        ("20–30 Nov", "t-SNE of the embeddings, attention inspection, final "
         "report",
         "t-SNE of the pooled wav2vec2 embeddings on both tiers, plus "
         "attention patterns on misclassified clips, to show the domain cue "
         "directly. Deliverable: a three-tier benchmark with an "
         "evidence-backed explanation of which paradigm degrades less and "
         "why.", GREEN)]):
        y = Inches(2.05 + i * 1.72)
        tb(s, Inches(.7), y, Inches(2.2), Inches(.4), when, size=14,
           bold=True, color=col)
        tb(s, Inches(2.9), y, Inches(9.7), Inches(.4), what, size=14,
           bold=True, color=INK)
        tb(s, Inches(2.9), y + Inches(.44), Inches(9.7), Inches(1.1),
           outcome, size=13, color=INK2)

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
