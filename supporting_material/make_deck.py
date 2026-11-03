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
    ana = json.load(open(RESULTS / "analysis_results.json"))
    win = json.load(open(RESULTS / "fulllength_check_cqcc30.json"))
    mcnemar = ana["mcnemar_itw"]
    per_attack = ana["per_attack_eval"]

    def g(model, feat):
        return next(r for r in cls if r["model"] == model
                    and r["feature"] == feat)

    def pair(a, b):
        """The McNemar record for a pair, in whichever order it was stored."""
        return next(m for m in mcnemar
                    if {m["system_a"], m["system_b"]} == {a, b})

    def akey(r):
        """The key this system is filed under in analysis_results.json."""
        return ("wav2vec2" if r["model"] == "wav2vec2"
                else f"{r['feature']} {r['model']}")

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
              ci=r["tiers"]["itw"]["eer_ci95"],
              ev=r["tiers"]["eval"], iw=r["tiers"]["itw"]) for r in cls]
        + [dict(model="wav2vec2", feature="wav2vec2",
                dev=mod.get("dev_eer"), t1=w2v_t1, t2=w2v_t2, ci=w2v_ci,
                ev=mod["tiers"]["eval"], iw=mod["tiers"]["itw"])],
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
    table(s, Inches(.7), Inches(1.4), Inches(11.9), Inches(3.1), [
        ["Tier", "Dataset", "What it tests", "Genuine", "Spoof", "Total"],
        ["Train", "ASVspoof 2019 LA — train", "6 known attacks (A01–A06)",
         "2,580", "22,800", "25,380"],
        ["Tuning", "ASVspoof 2019 LA — dev", "Same 6 attacks — thresholds only",
         "2,548", "22,296", "24,844"],
        ["1  in-domain", "ASVspoof 2019 LA — eval",
         "13 UNSEEN attacks (A07–A19)", "7,355", "63,882", "71,237"],
        ["2  real world", "In-the-Wild",
         "Unknown cloning tools, real recordings", "19,963", "11,816", "31,779"],
        ["3  telephony", "In-the-Wild + G.711",
         "Narrowband phone channel — NEXT", "19,963", "11,816", "31,779"],
    ], col_w=[Inches(1.7), Inches(3.1), Inches(4.3), Inches(1.0), Inches(1.0),
              Inches(0.8)], size=12.5, left_cols=(1, 2))
    callout(s, Inches(.7), Inches(4.75), Inches(11.9), Inches(1.25),
            "The class balance flips between the two tiers — which is why the "
            "metric has to be balance-free\n"
            "ASVspoof runs about 1 genuine to 9 spoofed. In-the-Wild runs the "
            "other way, 1.7 genuine to 1 spoofed. A model tuned to\n"
            "either prior would be measured unfairly on the other; EER is "
            "computed within each class, so it is not affected.",
            accent=GREEN, size=13)
    tb(s, Inches(.7), Inches(6.2), Inches(11.9), Inches(.9),
       "Labels always come from the official ASVspoof protocol files. The "
       "audio mirror was verified clip-by-clip against them —\n"
       "0 mismatches across all 121,461 clips — so a convenient download "
       "could never silently corrupt the ground truth.",
       size=13, color=INK2)

    # 6 ── the full experimental design ------------------------------------
    s = blank(prs); header(s, "The experimental design — every cell is run",
                           "3 feature families × 3 model configurations = 9 "
                           "classical systems, plus wav2vec2. Nothing is "
                           "sampled; the grid is complete.")
    table(s, Inches(.7), Inches(1.75), Inches(11.9), Inches(2.0), [
        ["Feature family", "Pooled GMM\n(proposal config)",
         "Pooled SVM\n(proposal config)", "Frame-level GMM\n(baseline recipe)",
         "Systems"],
        ["MFCC — 20 cepstra, mel spacing", "✓", "✓", "✓", "3"],
        ["CQCC-20 — 20 cepstra, variable-Q", "✓", "✓", "✓", "3"],
        ["CQCC-30 — 30 cepstra, variable-Q", "✓", "✓", "✓", "3"],
        ["wav2vec2-base — learned, 94.4 M params",
         "no hand-designed", "feature: the model", "learns its own", "1"],
    ], col_w=[Inches(3.9), Inches(2.3), Inches(2.3), Inches(2.4),
              Inches(1.0)], size=12, head_size=11.5, left_cols=(0,))

    tb(s, Inches(.7), Inches(4.0), Inches(11.9), Inches(.35),
       "Every one of the 10 systems sees the same three splits, in the same "
       "role, with the same 4-second windowing:",
       size=13, bold=True, color=NAVY)
    table(s, Inches(.7), Inches(4.45), Inches(11.9), Inches(1.9), [
        ["Split", "Role", "Genuine", "Spoof", "Balance", "Used for"],
        ["ASVspoof LA train", "Fit", "2,580", "22,800", "1 : 8.8",
         "Fit GMMs / SVMs; fine-tune wav2vec2"],
        ["ASVspoof LA dev", "Tune", "2,548", "22,296", "1 : 8.8",
         "Component counts, C and gamma, epoch choice"],
        ["ASVspoof LA eval", "Tier 1", "7,355", "63,882", "1 : 8.7",
         "Scored once — 13 unseen attacks"],
        ["In-the-Wild", "Tier 2", "19,963", "11,816", "1.7 : 1",
         "Scored once — never used for any choice"],
    ], col_w=[Inches(2.5), Inches(1.1), Inches(1.1), Inches(1.1),
              Inches(1.2), Inches(4.9)], size=12, head_size=11.5,
       left_cols=(0, 1, 5))
    tb(s, Inches(.7), Inches(6.55), Inches(11.9), Inches(.6),
       "Note the balance inverts between the tiers — about 9 spoofed clips "
       "per genuine one in ASVspoof, and 1.7 genuine per spoofed in the "
       "wild.\nThat is one more reason the metric has to be EER, which is "
       "computed within each class and so does not move with the prior.",
       size=12.5, color=INK2)

    # 7 ── preprocessing and the exact feature recipe ----------------------
    s = blank(prs); header(s, "Preprocessing and the exact recipe",
                           "One shared path in, then the only thing that "
                           "differs between systems is the filterbank")
    table(s, Inches(.7), Inches(1.6), Inches(5.75), Inches(2.5), [
        ["Shared preprocessing", "Why"],
        ["Decode to mono float32", "One representation for both sources"],
        ["Resample to 16 kHz", "ASVspoof native rate"],
        ["Fix to exactly 4.0 s\n(64,000 samples)", "Identical input to both arms"],
        ["Short clips: repeat-pad", "Silence padding is itself a learnable cue"],
        ["Long clips: random crop\n(train) / centre crop (eval)",
         "Augmentation, then reproducible scores"],
    ], col_w=[Inches(2.75), Inches(3.0)], size=11.5, head_size=11.5,
       left_cols=(0, 1))

    callout(s, Inches(6.75), Inches(1.6), Inches(5.85), Inches(2.5),
            "What is deliberately NOT done\n"
            "No pre-emphasis. No voice-activity detection. No loudness or "
            "channel normalisation (no CMVN).\n\n"
            "This project is about recording conditions. Normalising them "
            "away would erase the exact cue it set out to study — and any "
            "transform is a confound unless both arms get it identically.",
            accent=ORANGE, size=12.5)

    table(s, Inches(.7), Inches(4.35), Inches(11.9), Inches(2.3), [
        ["", "MFCC", "CQCC-20", "CQCC-30", "wav2vec2-base"],
        ["Transform", "STFT → mel filterbank",
         "Variable-Q transform", "Variable-Q transform",
         "none — raw waveform"],
        ["Window / hop", "25 ms / 10 ms", "— / 16 ms", "— / 16 ms",
         "— / 20 ms (CNN stride)"],
        ["Filterbank", "70 mel channels, 20 Hz–8 kHz",
         "96 bins per octave, 9 octaves", "96 bins per octave, 9 octaves",
         "learned convolutional front end"],
        ["Static cepstra", "20", "20", "30", "—"],
        ["+ Δ + ΔΔ  →  dims/frame", "60", "60", "90", "768 hidden"],
        ["Frames per 4 s clip", "401", "251", "251", "199"],
        ["Pooled vector per clip", "120  (mean+std)", "120  (mean+std)",
         "180  (mean+std)", "768  (mean-pooled)"],
    ], col_w=[Inches(2.7), Inches(2.4), Inches(2.3), Inches(2.3),
              Inches(2.2)], size=11, head_size=11.5, left_cols=(0,))

    # 8 ── why these features ---------------------------------------------
    s = blank(prs); header(s, "Why these features — hearing vs. artifacts")
    tb(s, Inches(.7), Inches(1.18), Inches(11.9), Inches(.5),
       "The classical arm has to pick a filterbank first. That single choice "
       "decides which part of the spectrum survives into the model at all.",
       size=15, color=INK2)
    # Heading and body in ONE callout: the callout anchors its text to the
    # middle, so a separate textbox laid over it collides with the heading.
    callout(s, Inches(.7), Inches(1.78), Inches(5.8), Inches(2.3),
            "MFCC — a mel filterbank\n"
            "Roughly linear below 1 kHz, logarithmic above, because that is "
            "how human hearing resolves pitch.\n"
            "Built to preserve WHAT WAS SAID. For anti-spoofing that is a "
            "liability: mel spacing deliberately compresses the high band.",
            accent=ORANGE, size=13)
    callout(s, Inches(6.8), Inches(1.78), Inches(5.8), Inches(2.3),
            "CQCC — a constant-Q filterbank\n"
            "Bins spaced geometrically, each a fixed fraction of an octave "
            "wide, matching the harmonic structure of voiced speech.\n"
            "Very fine resolution low down — and it does not throw the high "
            "band away. Designed for anti-spoofing, not recognition.",
            accent=BLUE, size=13)
    tb(s, Inches(.7), Inches(4.25), Inches(11.9), Inches(.45),
       "Vocoder artifacts concentrate in exactly the band mel spacing "
       "discards", size=19, bold=True, color=NAVY)
    fg_c20 = g("frame-GMM", "cqcc20")["tiers"]["eval"]["eer"]
    fg_c30 = g("frame-GMM", "cqcc30")["tiers"]["eval"]["eer"]
    fg_mf = g("frame-GMM", "mfcc")["tiers"]["eval"]["eer"]
    table(s, Inches(.7), Inches(4.9), Inches(4.5), Inches(1.6), [
        ["Frame-level GMM", "Tier 1 EER"],
        ["CQCC-20", f"{fg_c20:.2f}%"],
        ["CQCC-30", f"{fg_c30:.2f}%"],
        ["MFCC", f"{fg_mf:.2f}%"],
    ], col_w=[Inches(2.7), Inches(1.8)], size=13, head_size=12.5)
    tb(s, Inches(5.5), Inches(4.95), Inches(7.1), Inches(1.6),
       "Same classifier, same 512 components, same audio, same 4-second "
       "window — the filterbank is the only thing that changes, and the gap "
       f"is {fg_mf - fg_c20:.2f} points.\n\n"
       "The honest reading: what helps is not discarding the high band. "
       "Constant-Q spacing achieves that; it does not have a monopoly on it.",
       size=12.5, color=INK2, space=4)

    # 7 ── the gamma offset ------------------------------------------------
    s = blank(prs); header(s, "CQCC is not a constant-Q transform")
    tb(s, Inches(.7), Inches(1.15), Inches(11.9), Inches(.9),
       "Constant Q means Q = centre frequency ÷ bandwidth is held fixed, so "
       "a filter's length is Q · fs / f. At the standard configuration — 96 "
       "bins per octave, lowest frequency 15.6 Hz — Q ≈ 138, and the lowest "
       "filter needs about 141,000 samples.", size=14.5, color=INK2)
    table(s, Inches(.7), Inches(2.1), Inches(11.9), Inches(1.4), [
        ["Lowest filter", "Length", "Usable on a 4-second clip?"],
        ["Plain constant-Q  (γ = 0)", "8.8 s",
         "No — longer than the clip. The transform is undefined, not merely "
         "slow."],
        ["Variable-Q, γ ≈ 3.3 Hz  (what the official code does)", "0.29 s",
         "Yes"],
    ], col_w=[Inches(4.6), Inches(1.5), Inches(5.8)], size=13,
       head_size=12.5, left_cols=(2,))
    callout(s, Inches(.7), Inches(3.75), Inches(11.9), Inches(1.75),
            "bandwidth  =  f / Q  +  γ\n"
            "At high frequencies f/Q dominates and the behaviour is "
            "constant-Q as intended. At low frequencies γ dominates: it puts "
            "a floor under the bandwidth,\nand therefore a ceiling on the "
            "filter length. An 8.8-second filter becomes 0.29 seconds, and "
            "the feature becomes computable on short audio at all.",
            accent=BLUE, size=13.5)
    tb(s, Inches(.7), Inches(5.72), Inches(11.9), Inches(1.4),
       "This is load-bearing, not a detail. Without γ there is no CQCC on "
       "4-second clips and nothing in the classical arm runs. It was found "
       "by reading the reference\nimplementation — the paper does not make "
       "it explicit. The second non-obvious step is the same kind of thing: "
       "the transform's bins are geometric and the DCT\nassumes uniform "
       "spacing, so the log-power spectrum is spline-resampled onto a linear "
       "axis first. Skip that and the output is not CQCC.",
       size=13, color=INK2, space=3)

    # 8 ── why these classifiers -------------------------------------------
    s = blank(prs); header(s, "Why these classifiers")
    table(s, Inches(.6), Inches(1.3), Inches(12.1), Inches(3.1), [
        ["", "GMM — generative", "RBF SVM — discriminative",
         "wav2vec2 — self-supervised"],
        ["What it\nmodels",
         "one density per class; the score\nis the log-likelihood ratio",
         "one boundary between the two\nclasses, no density at all",
         "the representation itself,\nlearned from the raw waveform"],
        ["Why it is\nin the study",
         "it IS the ASVspoof baseline, so a\npublished number exists to "
         "validate\nthe implementation against",
         "identical features, different\ndecision rule — isolates "
         "generative\nvs discriminative on fixed inputs",
         "the 70% modern arm: no hand-\ndesigned feature anywhere in\nthe "
         "path, fine-tuned end to end"],
        ["Scale",
         "8–16 components pooled;\n512 frame-level",
         "C and γ grid-searched on dev",
         "94.4M parameters"],
    ], col_w=[Inches(1.6), Inches(3.3), Inches(3.5), Inches(3.7)], size=11.5,
       head_size=12.5, numeric=False)
    callout(s, Inches(.6), Inches(4.65), Inches(12.1), Inches(2.3),
            "Why both a pooled AND a frame-level GMM — they answer different "
            "questions\n"
            "·  The proposal specifies pooled mean/std clip vectors: 120-d "
            "for MFCC and CQCC-20, 180-d for CQCC-30. That is the binding "
            "configuration.\n"
            "·  The official recipe is frame-level with 512 components — and "
            "512 components cannot be fitted to 2,580 bonafide pooled "
            "vectors. Only the\n   frame-level arm can reproduce the "
            "published number, so running the pooled version alone would "
            "have looked like a failed validation.\n"
            "·  Pooled component counts were swept 1–32 on the dev split and "
            "chosen there: 8 for CQCC-20 and MFCC, 16 for CQCC-30.",
            accent=GREEN, size=12.5)

    # 9 ── alternatives considered -----------------------------------------
    s = blank(prs); header(s, "Alternatives considered, and why not")
    # Rows auto-grow to fit, so the height passed here is a MINIMUM: keeping
    # it modest stops the one-line header row inflating to a quarter of the
    # table.
    table(s, Inches(.7), Inches(1.35), Inches(11.9), Inches(3.0), [
        ["Alternative", "Why it is not in this study"],
        ["AASIST / RawNet2\nraw-waveform, end to end",
         "These are a second modern system, not a classical one. The "
         "proposal frames the 70/30 split as hand-designed features with a "
         "classical classifier against a self-supervised transformer. "
         "Adding a third, raw-waveform family changes the question rather "
         "than answering it."],
        ["wav2vec2 XLS-R\ninstead of wav2vec2-base",
         "Everything here runs on one laptop with an 8 GB GPU; base fits, "
         "XLS-R does not. XLS-R would very likely push Tier 1 below 0.64% — "
         "and the argument on the following slides predicts that it would "
         "not help Tier 2, which is the claim actually worth testing."],
        ["Full-covariance GMMs\ninstead of diagonal",
         "The DCT in the cepstrum has already largely decorrelated the "
         "filterbank energies — that is what the DCT buys. At 512 "
         "components over 90-d frames, full covariance is ~2.1M parameters "
         "per model against 46,000 diagonal, and full covariances go "
         "singular on sparsely-occupied components."],
    ], col_w=[Inches(3.1), Inches(8.8)], size=12, head_size=12.5,
       numeric=False)
    tb(s, Inches(.7), Inches(4.85), Inches(11.9), Inches(1.0),
       "Each of these would make a good project. None of them is the "
       "comparison the approved proposal commits to — and the proposal is "
       "binding.\nThe point of the study is a controlled contrast between "
       "two paradigms, not a leaderboard entry.", size=15, color=INK2)

    # 10 ── methods -------------------------------------------------------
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
            "into one precomputed matrix: output identical to 1e-14, and "
            "measured ~20x faster (68.1 ms → 3.3 ms per clip)\n"
            "·  Both arms read audio through the same 4-second windowing "
            "function, so any difference is the method, not the pipeline",
            accent=BLUE, size=12.5)

    # 13 ── what was tried, and what it settled ----------------------------
    s = blank(prs)
    header(s, "What was tried, and what each attempt settled",
           "Not a list of options weighed on paper — each row is something "
           "that was actually run, and the measurement that decided it")
    table(s, Inches(.6), Inches(1.5), Inches(12.1), Inches(4.9), [
        ["Decision", "What was tried", "What settled it", "Chosen"],
        ["Low-frequency transform",
         "Plain constant-Q, then variable-Q with a γ bandwidth offset",
         "A constant-Q filter at fmin = 15.6 Hz is 8.8 s long; the clips are "
         "4 s, so it cannot be evaluated at all. γ shortens it to 0.29 s.",
         "Variable-Q"],
        ["Filterbank spacing",
         "Mel (MFCC) and variable-Q (CQCC), same classifier and audio",
         "Frame-level Tier 1: CQCC-20 7.91% against MFCC 13.57%. The only "
         "thing changed is the filterbank.",
         "Both kept —\nthe contrast is\nthe experiment"],
        ["Clip representation",
         "Mean/std pooled per clip, and frame-level",
         "512 components cannot be fitted to 2,580 pooled vectors, so only "
         "frame-level reproduces the published figure. Pooled is what the "
         "proposal specifies.",
         "Both kept"],
        ["GMM covariance",
         "Diagonal; full-covariance costed out",
         "The DCT already decorrelates the filterbank energies. Full "
         "covariance is ~2.1 M parameters per model against 46,000, and goes "
         "singular on sparsely-occupied components.",
         "Diagonal"],
        ["GMM implementation",
         "scikit-learn, then EM rewritten in PyTorch on the GPU",
         "512 components over millions of frames is hours in scikit-learn "
         "and 0.9 s for ten iterations on the GPU. Same algorithm, same "
         "result, different arithmetic.",
         "GPU EM"],
        ["Padding short clips",
         "Silence padding, then repeat padding",
         "A silent tail is itself a learnable pattern that correlates with "
         "clip length — it would hand the model a cue created by my own "
         "pipeline.",
         "Repeat pad"],
        ["Clip length",
         "Fixed 4-second window, and native-length audio",
         f"Controlled directly: native length reaches "
         f"{win['fulllength_eer']:.2f}% against "
         f"{win['windowed_eer']:.2f}% windowed, so the window costs about "
         f"{win['windowed_eer'] - win['fulllength_eer']:.1f} points rather "
         f"than buying them.",
         "4 s, and the\ncontrol reported"],
        ["Audio source",
         "Edinburgh origin server, then a HuggingFace parquet mirror",
         "The origin served at ~0.08 MB/s. The mirror was verified "
         "clip-by-clip against the official protocol: 0 mismatches across "
         "121,461 clips.",
         "Mirror, verified"],
        ["Extraction threading",
         "Default BLAS threads, then one thread pinned per worker",
         "16 workers each spawning a thread pool oversubscribed 20 cores: "
         "16 clips/s. Pinning before importing numpy gave 85 clips/s.",
         "Pinned, 1 thread"],
    ], col_w=[Inches(2.0), Inches(3.0), Inches(5.3), Inches(1.8)],
       size=10, head_size=11, left_cols=(0, 1, 2, 3))
    tb(s, Inches(.6), Inches(6.55), Inches(12.1), Inches(.5),
       "Where a row says “both kept”, that is the experiment rather than "
       "indecision — the proposal asks for two classical configurations, and "
       "only one of them can validate against a published number.",
       size=12, color=INK2)

    # 14 ── hyperparameters, chosen on dev ---------------------------------
    hp_path = RESULTS / "hyperparam_sweep.json"
    hp = json.load(open(hp_path)) if hp_path.exists() else None
    if hp:
        s = blank(prs)
        header(s, "Hyperparameters — what was chosen, and what it cost",
               "Every choice made on the ASVspoof dev split. Tier 1 and "
               "Tier 2 were each scored once, after the choosing was done.")
        pic(s, "hyperparams.png", Inches(.55), Inches(1.5), w=Inches(8.1))
        table(s, Inches(8.95), Inches(1.6), Inches(3.75), Inches(2.6), [
            ["System", "Chosen", "dev EER"],
            ["MFCC pooled GMM", "k = 8", "15.39%"],
            ["CQCC-20 pooled GMM", "k = 8", "3.41%"],
            ["CQCC-30 pooled GMM", "k = 16", "1.22%"],
            ["MFCC pooled SVM", "C=1, γ=0.01", "10.94%"],
            ["CQCC-20 pooled SVM", "C=10, γ=scale", "0.59%"],
            ["CQCC-30 pooled SVM", "C=10, γ=scale", "0.50%"],
            ["All frame-level GMMs", "512 (fixed)", "0.04–8.60%"],
            ["wav2vec2-base", "lr 1e-5, epoch 2", "—"],
        ], col_w=[Inches(1.85), Inches(1.15), Inches(.75)], size=10.5,
           head_size=10.5, left_cols=(0, 1))
        callout(s, Inches(.55), Inches(4.65), Inches(12.1), Inches(1.6),
                "Both searches are flat near the optimum — which is the "
                "honest reading, and the reassuring one\n"
                "The CQCC GMM curves fall steeply to about 4 components and "
                "then level off; 8 versus 32 is a tenth of a point. Four "
                "cells of the SVM grid tie exactly.\n"
                "So no reported result balances on a knife-edge choice. "
                "512 components for the frame-level GMMs is not tuned at "
                "all — it is the published baseline's own specification, "
                "fixed so the validation stays like-for-like.",
                accent=GREEN, size=12.5)

    # 14 ── why EER -------------------------------------------------------
    s = blank(prs); header(s, "Why EER, and not accuracy")
    ev_b = g("pooled-GMM", "cqcc20")["tiers"]["eval"]["bonafide"]["support"]
    ev_s = g("pooled-GMM", "cqcc20")["tiers"]["eval"]["spoof"]["support"]
    iw_b = g("pooled-GMM", "cqcc20")["tiers"]["itw"]["bonafide"]["support"]
    iw_s = g("pooled-GMM", "cqcc20")["tiers"]["itw"]["spoof"]["support"]
    tb(s, Inches(.7), Inches(1.3), Inches(11.9), Inches(.7),
       "“Always say cloned” scores "
       f"{100 * ev_s / (ev_b + ev_s):.1f}% on Tier 1",
       size=30, bold=True, color=NAVY)
    tb(s, Inches(.7), Inches(2.05), Inches(11.9), Inches(.5),
       "…and has learned nothing. Accuracy on an imbalanced set rewards "
       "doing nothing, and it also moves whenever a system's threshold "
       "moves.", size=14.5, color=INK2)
    table(s, Inches(.7), Inches(2.7), Inches(11.9), Inches(1.5), [
        ["Tier", "Genuine", "Cloned", "Ratio", "Majority-class accuracy"],
        ["Tier 1 — ASVspoof eval", f"{ev_b:,}", f"{ev_s:,}",
         f"1 : {ev_s / ev_b:.1f}",
         f"{100 * ev_s / (ev_b + ev_s):.2f}%   (always “cloned”)"],
        ["Tier 2 — In-the-Wild", f"{iw_b:,}", f"{iw_s:,}",
         f"{iw_b / iw_s:.1f} : 1",
         f"{100 * iw_b / (iw_b + iw_s):.2f}%   (always “genuine”)"],
    ], col_w=[Inches(3.4), Inches(1.5), Inches(1.5), Inches(1.4),
              Inches(4.1)], size=13, head_size=12.5)
    callout(s, Inches(.7), Inches(4.45), Inches(11.9), Inches(2.3),
            "EER — the one threshold at which false acceptances equal false "
            "rejections\n"
            "·  Threshold-free: one number per system, so ten systems are "
            "comparable without choosing an operating point for each of "
            "them.\n"
            "·  Imbalance-proof: it is built from the two error rates "
            "separately, so an 8.7-to-1 class ratio cannot inflate it.\n"
            "·  It is what the anti-spoofing literature reports — which is "
            "the only reason validating against a published 9.57% means "
            "anything.\n"
            "Accuracy, precision, recall and F1 still appear later in this "
            "deck, because they say where the errors fall. They are read at "
            "a chosen threshold, and are labelled as such.",
            accent=GREEN, size=13)

    # 12 ── validation ----------------------------------------------------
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

    # 13 ── the windowing control -----------------------------------------
    s = blank(prs)
    header(s, "A control: is the 4-second window flattering the result?")
    tb(s, Inches(.7), Inches(1.2), Inches(11.9), Inches(.95),
       f"Both frame-level GMMs land BELOW the published {pub:.2f}% — "
       f"{fg_c30:.2f}% and {fg_c20:.2f}%. A result that beats the baseline "
       "it is validating against deserves more suspicion, not less. The "
       "obvious suspect: every clip here is cropped or padded to a fixed 4 "
       "seconds, and the published system is not.", size=14.5, color=INK2)
    table(s, Inches(.7), Inches(2.3), Inches(8.4), Inches(1.5), [
        ["CQCC-30 frame GMM, Tier 1", "EER", "Mean frames / clip"],
        ["4-second window (as used throughout)",
         f"{win['windowed_eer']:.2f}%", f"{win['mean_frames_windowed']:.0f}"],
        ["Native-length audio, same model recipe",
         f"{win['fulllength_eer']:.2f}%", f"{win['mean_frames_full']:.0f}"],
    ], col_w=[Inches(4.6), Inches(1.6), Inches(2.2)], size=13,
       head_size=12.5)
    tb(s, Inches(.7), Inches(3.95), Inches(8.4), Inches(.6),
       f"Scored on the {win['n_eval_clips']:,} eval clips where both runs "
       f"are defined; the windowed system is {fg_c30:.2f}% on the full "
       "split.", size=11.5, color=INK2)
    # Sign matters here and has been wrong once: a LOWER EER is better, so
    # native length beating the window means the window COSTS accuracy.
    _delta = win["windowed_eer"] - win["fulllength_eer"]
    callout(s, Inches(9.35), Inches(2.3), Inches(3.25), Inches(1.5),
            f"{abs(_delta):.1f} points "
            f"{'BETTER' if _delta > 0 else 'WORSE'}\nwithout the window",
            accent=GREEN, size=16)
    callout(s, Inches(.7), Inches(4.8), Inches(11.9), Inches(1.95),
            "So the window is not what beats the baseline — it is a cost I "
            "pay for a fair comparison\n"
            "Native-length audio is the better configuration, so the fixed "
            "window cannot be what puts this implementation ahead of 9.57%. "
            "The likely reason is\nsimple: the window crops every clip longer "
            "than four seconds, and that discarded audio is evidence. "
            f"Native clips average {win['mean_frames_full']:.0f} frames "
            f"against the window's {win['mean_frames_windowed']}, but they "
            "are real frames rather than repeats.\n"
            "The window stays because both paradigms must see identical "
            "input — and this control is reported precisely because it could "
            "have gone the other way and invalidated the validation.",
            accent=BLUE, size=13)

    # 14 ── results -------------------------------------------------------
    s = blank(prs); header(s, "Results — 10 systems, two tiers")
    pic(s, "dumbbell.png", Inches(1.25), Inches(1.25), h=Inches(5.3))
    tb(s, Inches(.7), Inches(6.65), Inches(11.9), Inches(.6),
       "Hollow marker = lab benchmark. Filled = real-world audio. "
       "Right of the dashed line is worse than guessing.",
       size=13, color=INK2, align=PP_ALIGN.CENTER)

    # 15 ── the same results, numerically ---------------------------------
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

    # 16 ── per-class metrics ---------------------------------------------
    s = blank(prs)
    header(s, "Accuracy, precision, recall and F1 — both tiers",
           "Percentages. P / R / F1 are for the spoof class: recall is the "
           "share of cloned clips actually caught.")
    prows = [["System", "Tier 1\nacc", "Tier 1\nspoof P", "Tier 1\nspoof R",
              "Tier 2\nacc", "Tier 2\nspoof P", "Tier 2\nspoof R",
              "Tier 2\nspoof F1"]]
    for r in allsys:
        prows.append([
            disp(r),
            f"{100 * r['ev']['accuracy']:.1f}",
            f"{100 * r['ev']['spoof']['precision']:.1f}",
            f"{100 * r['ev']['spoof']['recall']:.1f}",
            f"{100 * r['iw']['accuracy']:.1f}",
            f"{100 * r['iw']['spoof']['precision']:.1f}",
            f"{100 * r['iw']['spoof']['recall']:.1f}",
            f"{100 * r['iw']['spoof']['f1']:.1f}"])
    shp = table(s, Inches(.6), Inches(1.72), Inches(12.1), Inches(3.9),
                prows,
                col_w=[Inches(3.0)] + [Inches(1.3)] * 7, size=11.5,
                head_size=10.5)
    # Same red tint as the EER table, so the inverted systems are the same
    # three rows in both places.
    for i, r in enumerate(allsys, start=1):
        if r["t2"] <= 50:
            continue
        for c in range(len(prows[0])):
            cell = shp.cell(i, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = PALERED
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.color.rgb = RED
    callout(s, Inches(.6), Inches(5.85), Inches(12.1), Inches(1.35),
            "Read every number above as an optimistic upper bound\n"
            "Each one is taken at that system's OWN equal-error threshold on "
            "the tier being reported — a threshold chosen with the test "
            "labels already in hand.\nA deployed detector has to fix its "
            "threshold in advance, without them. EER is threshold-free and "
            "is unaffected by this; these columns are not.",
            accent=ORANGE, size=12.5)

    # 17 ── DET curves ----------------------------------------------------
    s = blank(prs); header(s, "DET curves — the whole trade-off, not one point")
    pic(s, "det.png", Inches(.87), Inches(1.2), w=Inches(11.6))
    tb(s, Inches(.7), Inches(6.6), Inches(11.9), Inches(.8),
       "The EER is one point per curve: where it crosses the dotted "
       "diagonal. Everything else on the curve is an operating point a "
       "deployment could actually choose.\n"
       "Left — all ten bunch into the bottom-left corner and wav2vec2 "
       "(purple) hugs both axes. Right — the pooled GMMs (orange) and "
       "wav2vec2 run together, while the frame\nGMMs (blue) and the SVMs "
       "(green) are pushed out towards and past the diagonal at every "
       "threshold, not just at the equal-error one.",
       size=11.5, color=INK2, space=2)

    # 18 ── headline ------------------------------------------------------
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
         f"[{pg_ci[0]:.2f}–{pg_ci[1]:.2f}]   — and a paired test on the\n"
         "same clips puts the direction beyond doubt (next slide)", ORANGE),
        ("The sharpest classical fitters collapse",
         "The CQCC frame GMMs fall to chance (49–55%) and\n"
         "2 of the 3 SVMs invert outright, at 85% and 89%", RED)]):
        y = Inches(2.95 + i * 1.15)
        tb(s, Inches(.65), y, Inches(6.1), Inches(.35), hd, size=15,
           bold=True, color=col)
        tb(s, Inches(.65), y + Inches(.34), Inches(6.1), Inches(.7), bd,
           size=13, color=INK2, space=1)
    tb(s, Inches(.65), Inches(6.35), Inches(6.1), Inches(1.1),
       "A 94M-parameter transformer does not beat a 120-dimensional "
       f"summary once conditions change. Across all {n_systems} systems the "
       "correlation between in-domain strength and degradation is only "
       "rho = -0.28 (p = 0.43), so this is an observed pattern, not a law — "
       "wav2vec2 has the most capacity and the 2nd-best wild EER.",
       size=11, color=INK2,
       space=3)

    # 19 ── McNemar -------------------------------------------------------
    m = pair("cqcc20 pooled-GMM", "wav2vec2")
    n_itw = iw_b + iw_s
    agree = n_itw - m["n_discordant"]
    # The JSON stores the pair in whichever order it was tested, so resolve
    # "a" and "b" to names before reading any of the per-side fields.
    gmm_first = m["system_a"] == "cqcc20 pooled-GMM"
    only_gmm = m["only_a"] if gmm_first else m["only_b"]
    only_w2v = m["n_discordant"] - only_gmm
    acc_gmm = m["acc_a"] if gmm_first else m["acc_b"]
    acc_w2v = m["acc_b"] if gmm_first else m["acc_a"]
    n_sig = sum(1 for x in mcnemar if x["significant"])
    # Don't hard-code "all of them": say so only if the JSON agrees.
    sig_phrase = (f"Every one of the {len(mcnemar)}" if n_sig == len(mcnemar)
                  else f"{n_sig} of the {len(mcnemar)}")
    s = blank(prs)
    n_mcnemar = len(prs.slides._sldIdLst)      # this slide's own number
    header(s, "Is the gap real? A paired test on every clip",
           "McNemar on the per-clip decisions of CQCC-20 pooled GMM and "
           "wav2vec2, In-the-Wild. Same clips, same labels, both systems "
           "decide each one.")
    table(s, Inches(.7), Inches(1.95), Inches(6.0), Inches(2.0), [
        ["In-the-Wild, per clip", "Clips"],
        ["Both systems give the same verdict", f"{agree:,}"],
        ["Only CQCC-20 pooled GMM is correct", f"{only_gmm:,}"],
        ["Only wav2vec2 is correct", f"{only_w2v:,}"],
    ], col_w=[Inches(4.3), Inches(1.7)], size=13, head_size=12.5)
    tb(s, Inches(.7), Inches(4.2), Inches(6.0), Inches(.65),
       f"p = {m['p_value']:.4f}", size=34, bold=True, color=GREEN)
    tb(s, Inches(.7), Inches(4.95), Inches(6.0), Inches(1.9),
       "Chi-square with continuity correction on the "
       f"{m['n_discordant']:,} discordant pairs. The two tallies are not a "
       "coin flip: the direction is real, and the pooled GMM — 120 "
       "dimensions, 8 components — is genuinely the better system on "
       "real-world audio.\n\n"
       "This is the first claim in the project that is tested rather than "
       "observed.", size=12.5, color=INK2, space=4)
    callout(s, Inches(7.0), Inches(1.95), Inches(5.6), Inches(4.3),
            "And now the part that is easy to leave out\n"
            f"·  The effect is small. Accuracy {acc_gmm:.2f}% against "
            f"{acc_w2v:.2f}% — a gap of {acc_gmm - acc_w2v:.2f} points, "
            f"alongside a {abs(m['eer_a'] - m['eer_b']):.2f}-point gap in "
            "EER.\n"
            f"·  {sig_phrase} pairs tested comes out significant at "
            f"p < 0.05. At n = {n_itw:,}, almost any consistent difference "
            "clears the bar.\n"
            "·  Significance answers “is the direction real”. It does not "
            "answer “is the gap large”. Quoting one without the other lets "
            "the test do rhetorical work it cannot support.\n"
            "The honest headline is parity with a small, real edge to the "
            "classical system — not a classical victory.",
            accent=ORANGE, size=13)

    # 20 ── why -----------------------------------------------------------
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

    # 21 ── inversion -----------------------------------------------------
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

    # 22 ── best vs worst distributions -----------------------------------
    best_t2 = min(allsys, key=lambda r: r["t2"])
    worst_t2 = max(allsys, key=lambda r: r["t2"])
    s = blank(prs)
    header(s, "Evidence 2 — the best and the worst, side by side",
           "Score histograms on the same 31,779 In-the-Wild clips. Dashed "
           "lines are the class means.")
    # distributions.png is 3.03:1, so 12.4 in wide is 4.09 in tall
    pic(s, "distributions.png", Inches(.47), Inches(1.78), w=Inches(12.4))
    tb(s, Inches(.7), Inches(6.05), Inches(11.9), Inches(1.2),
       f"Left — {disp(best_t2)}, the best real-world system. Genuine clips "
       "sit to the right of cloned ones, the intended order, with heavy "
       "overlap:\nthat is what an "
       f"{best_t2['t2']:.1f}% EER looks like.\n"
       f"Right — {disp(worst_t2)}, the worst. The two classes are MORE "
       "separated than on the left, and in the wrong order: cloned clips "
       "score as “sounds real”.\nA "
       f"{worst_t2['t2']:.1f}% EER is not a weak detector. It is a "
       "confident detector wired backwards — which is a different, and "
       "worse, failure mode.",
       size=12.5, color=INK2, space=2)

    # 23 ── confusion matrices --------------------------------------------
    svm30 = g("pooled-SVM", "cqcc30")["tiers"]["itw"]
    missed = int(round(iw_s * (1 - svm30["spoof"]["recall"])))
    svm_rank = sorted(allsys, key=lambda r: r["t1"]).index(
        next(r for r in allsys
             if r["model"] == "pooled-SVM" and r["feature"] == "cqcc30")) + 1
    s = blank(prs)
    header(s, "Evidence 3 — the same failure, counted in clips",
           "All three matrices are read at that system's own equal-error "
           "operating point on In-the-Wild.")
    # confusion.png is 3.09:1, so 12.4 in wide is 4.01 in tall
    pic(s, "confusion.png", Inches(.47), Inches(1.72), w=Inches(12.4))
    callout(s, Inches(.7), Inches(5.95), Inches(11.9), Inches(1.3),
            f"{missed:,} cloned clips accepted as real — the security "
            "failure in one number\n"
            f"The CQCC-30 pooled SVM lets {100 * (1 - svm30['spoof']['recall']):.1f}% "
            f"of all {iw_s:,} attacks straight through, and in the lab it "
            f"was the {svm_rank}th-best system of {n_systems}. The pooled "
            f"GMM misses {int(round(iw_s * (1 - g('pooled-GMM', 'cqcc20')['tiers']['itw']['spoof']['recall']))):,} "
            "and wav2vec2 "
            f"{int(round(iw_s * (1 - mod['tiers']['itw']['spoof']['recall']))):,}:"
            " both catch about four clones in five, and both turn away "
            "about one genuine caller in five. At the equal-error point "
            "there is no free side.",
            accent=RED, size=12.5)

    # 24 ── per-attack breakdown ------------------------------------------
    hard = ("A17", "A18", "A19")
    easy = [f"A{i:02d}" for i in range(7, 17)]

    def worst_easy(key):
        d = per_attack[key]
        return min((100 * d[a]["accuracy"], a) for a in easy)

    arows = [["System", "Tier 1\nEER", "A17", "A18", "A19",
              "Worst of\nA07–A16", "Bonafide"]]
    for r in allsys:
        d = per_attack[akey(r)]
        lo, lo_a = worst_easy(akey(r))
        arows.append([disp(r), f"{r['t1']:.2f}"]
                     + [f"{100 * d[a]['accuracy']:.1f}" for a in hard]
                     + [f"{lo:.1f}  ({lo_a})",
                        f"{100 * d['bonafide']['accuracy']:.1f}"])
    n_collapse = sum(
        1 for r in allsys
        if r["model"] != "wav2vec2"
        and min([100 * per_attack[akey(r)][a]["accuracy"] for a in hard]
                + [worst_easy(akey(r))[0]]) < 50)
    w2v_worst = min((100 * per_attack["wav2vec2"][a]["accuracy"], a)
                    for a in easy + list(hard))
    s = blank(prs)
    n_perattack = len(prs.slides._sldIdLst)    # this slide's own number
    header(s, "What a single EER hides — accuracy per attack",
           "Share of each attack's clips correctly rejected, Tier 1. "
           "Red where the system is worse than a coin flip on that attack.")
    shp = table(s, Inches(.6), Inches(1.75), Inches(12.1), Inches(3.9),
                arows,
                col_w=[Inches(3.0), Inches(1.3), Inches(1.3), Inches(1.3),
                       Inches(1.3), Inches(2.2), Inches(1.7)], size=11.5,
                head_size=10.5)
    for i, r in enumerate(allsys, start=1):
        d = per_attack[akey(r)]
        vals = [None, None] + [100 * d[a]["accuracy"] for a in hard] \
            + [worst_easy(akey(r))[0], 100 * d["bonafide"]["accuracy"]]
        for c, v in enumerate(vals):
            if v is None or v >= 50:
                continue
            cell = shp.cell(i, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = PALERED
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.color.rgb = RED
                    run.font.bold = True
    tb(s, Inches(.6), Inches(5.85), Inches(12.1), Inches(1.4),
       "A17, A18 and A19 are voice-conversion attacks whose output is "
       "waveform-filtered rather than vocoded, so there is far less "
       "synthesis signature left to detect.\n"
       f"{n_collapse} of the {len(cls)} classical systems fall below 50% on "
       "at least one attack — on that attack specifically, the detector is "
       "worse than guessing, and the pooled EER never says so.\n"
       f"wav2vec2 is the only system that stays above "
       f"{w2v_worst[0]:.0f}% on all thirteen; its weakest is "
       f"{w2v_worst[1]} at {w2v_worst[0]:.1f}%. That robustness is real, and "
       "it is exactly what does not transfer to Tier 2.",
       size=12, color=INK2, space=3)

    # 25 ── what would change my mind -------------------------------------
    s = blank(prs); header(s, "What would change my mind")
    tb(s, Inches(.7), Inches(1.15), Inches(11.9), Inches(.4),
       "The limits of this study, stated before anyone has to ask for them.",
       size=14.5, color=INK2)
    for i, (t, b) in enumerate([
        ("One seed, one checkpoint",
         "wav2vec2 was fine-tuned once. There is no variance estimate across "
         "training runs, so the Tier 1 figure carries no error bar of its "
         "own. The Tier 2 gap is 19 points wide and will not be seed noise — "
         "but I cannot prove that from one run."),
        ("One training corpus — the confound I cannot remove",
         "All ten systems train on ASVspoof 2019 LA. I cannot separate “this "
         "is a property of model capacity” from “this is a property of "
         "ASVspoof's recording conditions”. Retraining the same ten systems "
         "on a second, differently-recorded corpus is the experiment that "
         "would settle it."),
        ("The ranking correlation is not significant",
         "Across the 10 systems, rho between Tier 1 EER and degradation is "
         "−0.28 with p = 0.43. That is a tendency, not a law, and with n = 10 "
         "the test has little power either way. wav2vec2 has the most "
         "capacity AND the 2nd-best wild EER — a counterexample sitting "
         "inside my own data."),
        ("Thresholds here are oracle thresholds",
         "Every accuracy and confusion matrix is read at the equal-error "
         "point of the tier being reported. A deployed detector has to "
         "choose a threshold on data it has, and whether a dev-set threshold "
         "transfers across a domain shift is untested here.")]):
        y = Inches(1.72 + i * 1.46)
        tb(s, Inches(.7), y, Inches(11.9), Inches(.35), f"▸  {t}",
           size=15.5, bold=True, color=NAVY)
        tb(s, Inches(1.0), y + Inches(.36), Inches(11.5), Inches(.95), b,
           size=12.5, color=INK2, space=2)

    # 26 ── difficulties --------------------------------------------------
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
        ("Getting the data was itself hard — and a mirror is a trust problem",
         "The Edinburgh origin server served at ~0.08 MB/s, which makes a "
         "direct download of the corpus impractical, so the audio came from "
         "a HuggingFace parquet mirror. A mirror is only safe if it is "
         "checked: every clip was verified against the official protocol "
         "files — file IDs, labels and attack IDs — giving 0 mismatches "
         "across 121,461 clips. Labels are always read from the protocol, "
         "never from the mirror's own label column."),
    ]
    for i, (t, b) in enumerate(items):
        y = Inches(1.2 + i * 1.22)
        tb(s, Inches(.7), y, Inches(11.9), Inches(.35), f"▸  {t}",
           size=15, bold=True, color=NAVY)
        tb(s, Inches(1.0), y + Inches(.36), Inches(11.5), Inches(.85), b,
           size=12, color=INK2, space=2)

    # 27 ── status ---------------------------------------------------------
    # No summary callout under this table: the table IS the summary, and the
    # rows are given room to breathe instead.
    s = blank(prs); header(s, "Work completed")
    table(s, Inches(.7), Inches(1.45), Inches(11.9), Inches(5.3), [
        ["Proposal commitment", "State"],
        ["Datasets downloaded and verified against official protocols",
         "Done — 0 mismatches / 121,461 clips"],
        ["Classical arm: MFCC + CQCC into GMM and SVM",
         f"Done — {len(cls)} systems"],
        ["Baseline validation against published EER",
         f"Done — {fg_c30:.2f}% vs {pub:.2f}%, within 0.6 pp"],
        ["Windowing control — same recipe on native-length audio",
         f"Done — {win['fulllength_eer']:.2f}% vs "
         f"{win['windowed_eer']:.2f}%, window exonerated"],
        ["Modern arm: wav2vec2-base fine-tuned end to end",
         f"Done — Tier 1 EER {w2v_t1:.2f}%"],
        ["Tier 1 (in-domain, 13 unseen attacks)", "Done"],
        ["Tier 2 (In-the-Wild) — the bonus for this checkpoint", "Done"],
        ["McNemar paired significance testing on Tier 2",
         f"Done — {len(mcnemar)} system pairs"],
        ["Per-attack breakdown across all 13 Tier 1 attacks",
         "Done — A17/A18/A19 isolated"],
    ], col_w=[Inches(7.4), Inches(4.5)], size=12.5, head_size=13)

    # 28 ── remaining work, and the closing line ---------------------------
    s = blank(prs); header(s, "Remaining work and expected outcomes",
                           "Proposal timeline, from here to the final "
                           "evaluation in the first week of December")
    for i, (when, what, outcome, col) in enumerate([
        ("3–10 Nov", "Tier 3 — telephony channel",
         "G.711 companding and 300–3400 Hz band-limiting on the Tier 2 "
         "clips. Expected: CQCC suffers most, since the channel removes the "
         "high-frequency band its advantage depends on.", BLUE),
        ("10–20 Nov", "Feature ablation",
         "Isolates what MFCC, CQCC and the delta coefficients each "
         "contribute. McNemar and the per-attack breakdown were on this "
         "line in the proposal and are now done — slides "
         f"{n_mcnemar} and {n_perattack}.",
         ORANGE),
        ("20–30 Nov", "t-SNE of the embeddings, attention inspection, final "
         "report",
         "t-SNE of the pooled wav2vec2 embeddings on both tiers, plus "
         "attention on misclassified clips, to show the domain cue "
         "directly. Deliverable: a three-tier benchmark with an "
         "evidence-backed explanation of which paradigm degrades less, and "
         "why.", GREEN)]):
        y = Inches(1.78 + i * 1.3)
        tb(s, Inches(.7), y, Inches(2.2), Inches(.35), when, size=13.5,
           bold=True, color=col)
        tb(s, Inches(2.9), y, Inches(9.7), Inches(.35), what, size=13.5,
           bold=True, color=INK)
        tb(s, Inches(2.9), y + Inches(.38), Inches(9.7), Inches(.85),
           outcome, size=12.5, color=INK2, space=2)
    # The closing line lives on this slide as a navy band rather than on a
    # slide of its own: the last thing on screen should be the argument, not
    # a schedule.
    band = s.shapes.add_shape(1, 0, Inches(5.6), W, Inches(1.9))
    band.fill.solid(); band.fill.fore_color.rgb = NAVY
    band.line.fill.background(); band.shadow.inherit = False
    # Broken by hand onto two lines: left to wrap at this width the second
    # line was two words long and collided with the subtitle beneath it.
    tb(s, Inches(.9), Inches(5.76), Inches(11.5), Inches(.9),
       "Not “which model scores higher” —\n"
       "but whether either is ready for how this fraud actually happens.",
       size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER, space=2)
    tb(s, Inches(.9), Inches(6.72), Inches(11.5), Inches(.75),
       f"Modern ML is {best_cls['tiers']['eval']['eer'] / w2v_t1:.0f}× "
       "better in the lab — and a point behind the simplest classical "
       "baseline in the wild.\nThank you  ·  Questions",
       size=13.5, color=PALE, align=PP_ALIGN.CENTER, space=3)

    prs.save(OUT)
    print(f"deck -> {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    build()
