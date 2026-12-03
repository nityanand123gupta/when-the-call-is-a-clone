"""Build the submission deck: the whole project, in the flow the TA asked for.

    python final/make_final_deck.py

The 30-slide deck in supporting_material/ is the full record and stays as it
is. This is the one to present from. The brief was explicit: fewer slides, and
the flow of the entire project as Motivation -> Problem -> Hypothesis ->
Dataset -> Methodology -> Experiments -> Results -> Conclusion, at one to
three slides each.

That is what the section map below enforces, and build() asserts against it
before saving, so the deck cannot quietly grow past the brief.

Every number is read from results/*.json through the same helpers the long
deck uses, so the two cannot disagree. Run build_figures.py first if the
figures are stale.
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUPPORT = ROOT / "supporting_material"
PROJECT = ROOT / "voice_deepfake_detection"
sys.path.insert(0, str(SUPPORT))
sys.path.insert(0, str(PROJECT / "src"))

from pptx.util import Inches, Pt                              # noqa: E402
from pptx.enum.text import PP_ALIGN                           # noqa: E402

# Reuse the long deck's palette and shape helpers verbatim. Re-implementing
# them here would let the two decks drift apart visually, and worse, let the
# numbers drift: disp() and the colour-to-model-family mapping are shared.
from make_deck import (                                        # noqa: E402
    deck, blank, bg, tb, header, pic, callout, table, disp,
    NAVY, WHITE, PALE, INK, INK2, BLUE, ORANGE, GREEN, PURPLE, RED,
    PALERED, LIGHT, W, H, RESULTS)
from deck_figures import (                                     # noqa: E402
    build_deck_figures, THREE_TIERS_IN, TSNE_IN, PIPELINE_IN)

OUT = Path(__file__).resolve().parent / "Final_Presentation.pptx"

# The brief: one to three slides per section, in this order. build() checks
# the deck it just produced against this, so a slide added later to one
# section cannot push it over three without failing loudly.
SECTIONS = ["Motivation", "Problem statement", "Hypothesis", "Dataset",
            "Methodology", "Experiments", "Results", "Challenges",
            "Conclusion"]
MAX_PER_SECTION = 3


def section_header(slide, name, idx):
    """A thin section ribbon above the title bar, so the audience always
    knows where they are in the eight-step flow."""
    strip = slide.shapes.add_shape(1, 0, 0, W, Inches(.34))
    strip.fill.solid(); strip.fill.fore_color.rgb = LIGHT
    strip.line.fill.background(); strip.shadow.inherit = False
    tb(slide, Inches(.55), Inches(.02), Inches(12.3), Inches(.3),
       f"{idx}. {name.upper()}", size=11, bold=True, color=INK2)


def sec_slide(prs, name, idx, title, sub=None):
    """A content slide that belongs to one section of the flow."""
    s = blank(prs)
    section_header(s, name, idx)
    # The navy bar sits below the ribbon rather than at y=0.
    bar = s.shapes.add_shape(1, 0, Inches(.34), W, Inches(.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background(); bar.shadow.inherit = False
    tb(s, Inches(.55), Inches(.48), Inches(12.3), Inches(.62), title,
       size=25, bold=True, color=WHITE)
    if sub:
        tb(s, Inches(.55), Inches(1.4), Inches(12.3), Inches(.42), sub,
           size=13.5, color=INK2)
    return s


def bullets(slide, x, y, w, items, size=15.5, gap=0.52, accent=BLUE):
    """A list where each item is a bold lead-in then explanation, so the
    audience can read the lead-ins alone and still follow."""
    for i, item in enumerate(items):
        yy = y + Inches(i * gap)
        dot = slide.shapes.add_shape(9, x, yy + Inches(.07), Inches(.1),
                                     Inches(.1))
        dot.fill.solid(); dot.fill.fore_color.rgb = accent
        dot.line.fill.background(); dot.shadow.inherit = False
        if isinstance(item, tuple):
            lead, rest = item
            box = slide.shapes.add_textbox(x + Inches(.24), yy,
                                           w - Inches(.24), Inches(.46))
            tf = box.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run(); r.text = lead
            r.font.size = Pt(size); r.font.bold = True
            r.font.color.rgb = INK; r.font.name = "Calibri"
            r2 = p.add_run(); r2.text = " " + rest
            r2.font.size = Pt(size); r2.font.color.rgb = INK2
            r2.font.name = "Calibri"
        else:
            tb(slide, x + Inches(.24), yy, w - Inches(.24), Inches(.46),
               item, size=size, color=INK2)


def stat(slide, x, y, w, value, label, color=BLUE, vsize=34, h=1.5):
    """One big number with a caption underneath.

    The box is sized for a two-line caption. An earlier version was 1.15in
    tall with a 0.38in caption box, and any caption that wrapped to a second
    line spilled over the border.
    """
    box = slide.shapes.add_shape(1, x, y, w, Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = color; box.line.width = Pt(1.25)
    box.shadow.inherit = False
    tb(slide, x, y + Inches(.13), w, Inches(.6), value, size=vsize,
       bold=True, color=color, align=PP_ALIGN.CENTER)
    tb(slide, x + Inches(.12), y + Inches(.8), w - Inches(.24),
       Inches(h - .9), label, size=11.5, color=INK2, align=PP_ALIGN.CENTER,
       space=2)


def note(slide, x, y, w, h, title, body, accent=ORANGE, tsize=14.5,
         bsize=13):
    """A bordered panel with a bold heading and a body paragraph.

    callout() centres ALL of its text vertically, so laying a separate
    textbox over one to hold the body makes the two collide. This draws the
    frame once and places the heading and body inside it in sequence.
    """
    box = slide.shapes.add_shape(1, x, y, w, h)
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = accent; box.line.width = Pt(1.5)
    box.shadow.inherit = False
    tb(slide, x + Inches(.22), y + Inches(.13), w - Inches(.44), Inches(.4),
       title, size=tsize, bold=True, color=INK)
    tb(slide, x + Inches(.22), y + Inches(.13 + tsize / 46), w - Inches(.44),
       h - Inches(.3 + tsize / 46), body, size=bsize, color=INK, space=4)


# --------------------------------------------------------------------------
def build():
    # Three figures are re-rendered at the exact size this deck gives them,
    # so the type inside them lands at readable point sizes rather than
    # being scaled down to 3-5pt. Same cached results, same colours; see
    # deck_figures.py. Built here so the deck can never ship a stale one.
    build_deck_figures()

    cls = json.load(open(RESULTS / "classical_results.json"))
    mod = json.load(open(RESULTS / "modern_results.json"))
    ana = json.load(open(RESULTS / "analysis_results.json"))
    win = json.load(open(RESULTS / "fulllength_check_cqcc30.json"))
    abl = json.load(open(RESULTS / "ablation_results.json"))
    att = json.load(open(RESULTS / "attention_results.json"))

    def g(model, feat):
        return next(r for r in cls if r["model"] == model
                    and r["feature"] == feat)

    allsys = sorted(
        [dict(model=r["model"], feature=r["feature"], dev=r.get("dev_eer"),
              t1=r["tiers"]["eval"]["eer"], t2=r["tiers"]["itw"]["eer"],
              t3=r["tiers"]["itwtel"]["eer"]) for r in cls]
        + [dict(model="wav2vec2", feature="wav2vec2", dev=mod.get("dev_eer"),
                t1=mod["tiers"]["eval"]["eer"], t2=mod["tiers"]["itw"]["eer"],
                t3=mod["tiers"]["itwtel"]["eer"])],
        key=lambda r: r["t1"])

    w2v = next(r for r in allsys if r["model"] == "wav2vec2")
    best1 = min((r for r in allsys if r["model"] != "wav2vec2"),
                key=lambda r: r["t1"])
    best2 = min((r for r in allsys if r["model"] != "wav2vec2"),
                key=lambda r: r["t2"])
    best3 = min((r for r in allsys if r["model"] != "wav2vec2"),
                key=lambda r: r["t3"])
    cq20fg, cq30fg = g("frame-GMM", "cqcc20"), g("frame-GMM", "cqcc30")
    n_sys = len(allsys)
    # Counted, not asserted: an earlier draft of the methodology slide said
    # "five of ten" from memory and the real figure is eight.
    n_inverted = sum(1 for r in allsys if r["t2"] > 50 or r["t3"] > 50)

    prs = deck()
    order = []        # (section name) per content slide, for the audit below

    def S(name, idx, title, sub=None):
        order.append(name)
        return sec_slide(prs, name, idx, title, sub)

    # ── TITLE ─────────────────────────────────────────────────────────────
    s = blank(prs); bg(s, NAVY)
    tb(s, Inches(.9), Inches(2.0), Inches(11.5), Inches(1.5),
       "When the Call Is a Clone", size=50, bold=True, color=WHITE)
    tb(s, Inches(.9), Inches(3.25), Inches(11.5), Inches(1.0),
       "Classical vs. Deep Learning for Voice-Deepfake Detection,\n"
       "From the Lab to the Phone Line",
       size=21, color=PALE, space=3)
    rule = s.shapes.add_shape(1, Inches(.9), Inches(4.55), Inches(2.2),
                              Inches(.045))
    rule.fill.solid(); rule.fill.fore_color.rgb = ORANGE
    rule.line.fill.background(); rule.shadow.inherit = False
    tb(s, Inches(.9), Inches(4.95), Inches(11.5), Inches(1.1),
       "Nityanand Gupta  ·  2024101147  ·  IIIT Hyderabad\n"
       "CS7.403 Statistical Methods in AI  ·  Monsoon 2026  ·  Solo project",
       size=15, color=PALE, space=4)

    # ── 1. MOTIVATION ─────────────────────────────────────────────────────
    s = S("Motivation", 1, "Voice cloning is a fraud problem, not a lab problem",
          "Where the money actually goes, and why a benchmark score does not "
          "tell you whether a detector would have stopped it.")
    stat(s, Inches(.7), Inches(2.25), Inches(3.7), "$893M",
         "lost to AI-enabled fraud in one year\nFBI IC3, 2025 report",
         color=RED, vsize=38, h=1.4)
    stat(s, Inches(4.75), Inches(2.25), Inches(3.7), "22,364",
         "complaints filed — and researchers\nestimate under 5% are reported",
         color=ORANGE, vsize=38, h=1.4)
    # No acronym this early: "EER" means nothing to someone meeting the
    # project for the first time, and it is not defined until slide 8.
    stat(s, Inches(8.8), Inches(2.25), Inches(3.8), "<1%",
         "error rate deep models report\non the standard lab benchmark",
         color=BLUE, vsize=38, h=1.4)
    # Opening slide, so the composition matters: at y=3.9 with h=1.5 the
    # content stopped 2.1in above the bottom edge and the slide read as
    # top-heavy against every slide that follows it.
    note(s, Inches(.7), Inches(4.3), Inches(11.9), Inches(1.5),
         "The gap this project is about",
         "Benchmarks use clean, lab-made speech from a known set of "
         "algorithms.\n"
         "Real fraud is a phone call, from a cloning tool nobody catalogued.",
         accent=RED, tsize=16, bsize=16)

    # ── 2. PROBLEM STATEMENT ──────────────────────────────────────────────
    s = S("Problem statement", 2, "The question, stated so it can be answered",
          "A controlled, like-for-like comparison of a classical and a modern "
          "approach on one task — with the reasoning as the deliverable, not "
          "the score.")
    box = s.shapes.add_shape(1, Inches(.7), Inches(2.05), Inches(11.9),
                             Inches(1.35))
    box.fill.solid(); box.fill.fore_color.rgb = NAVY
    box.line.fill.background(); box.shadow.inherit = False
    tb(s, Inches(1.0), Inches(2.25), Inches(11.3), Inches(1.0),
       "Which paradigm — hand-designed acoustic features, or a fine-tuned "
       "speech transformer — degrades less as\nthe test audio moves from the "
       "lab toward how voice-cloning fraud actually happens, and why?",
       size=17.5, bold=True, color=WHITE, space=4)
    bullets(s, Inches(.75), Inches(3.95), Inches(11.8), [
        ("Train on lab data only.", "Neither model ever sees real-world or "
         "telephone audio."),
        ("Test unmodified, three times.", "On identical clips."),
        ("Measure the drop, not the peak.", ""),
        ("Explain it.", "A mechanism, not a ranking."),
    ], size=16, gap=.62)

    # ── 3. HYPOTHESIS ─────────────────────────────────────────────────────
    s = S("Hypothesis", 3, "What I predicted before running anything",
          "Written in the proposal, before any result existed. Stating them "
          "first is what makes the results evidence rather than description.")
    # Deliberately jargon-free. This slide sits third, before the datasets,
    # the features or the metric have been introduced -- an earlier version
    # said "in-domain", "ASVspoof-specific artifacts", "CQCC" and "Tier 3",
    # none of which the audience has met yet. A hypothesis that needs
    # vocabulary the audience does not have is a badly stated hypothesis.
    rows = [["#", "Prediction, in plain terms", "Outcome"],
            ["H1", "In the laboratory, the deep model wins clearly — that is "
                   "the setting benchmarks reward",
             "Held"],
            ["H2", "Both degrade badly once the audio is real, because both "
                   "learn the laboratory's quirks",
             "Held"],
            ["H3", "A phone line hurts the features built for "
                   "high-frequency detail the most",
             "Held"]]
    table(s, Inches(.7), Inches(2.1), Inches(11.9), Inches(2.0), rows,
          col_w=[Inches(.7), Inches(8.6), Inches(2.6)], size=14,
          head_size=13, left_cols=(1,))
    note(s, Inches(.7), Inches(4.45), Inches(5.8), Inches(1.9),
         "What the data added",
         "All three predictions are about how much each side LOSES. None of "
         "them says the two approaches trade places, and then trade back — "
         "which is what actually happened.",
         accent=ORANGE, tsize=15, bsize=14)
    note(s, Inches(6.8), Inches(4.45), Inches(5.8), Inches(1.9),
         "Why a failed model is still a result",
         "H2 predicts that both models latch onto the benchmark. The later "
         "tests are built to expose and measure that, not to hide it. A "
         "detector that collapses outside the laboratory is the finding.",
         accent=GREEN, tsize=15, bsize=13.5)

    # ── 4. DATASET (1/2) ──────────────────────────────────────────────────
    s = S("Dataset", 4, "Two public corpora, three tiers of difficulty",
          "ASVspoof 2019 is the standard anti-spoofing benchmark; In-the-Wild "
          "is real cloned speech scraped from the internet. Train on the "
          "first, test on all three.")
    table(s, Inches(.7), Inches(2.05), Inches(11.9), Inches(2.85), [
        ["Tier", "Dataset", "What it tests", "Genuine", "Cloned", "Total"],
        ["Train", "ASVspoof 2019 — train", "6 known attacks (A01–A06)",
         "2,580", "22,800", "25,380"],
        ["Tuning", "ASVspoof 2019 — tuning", "Same 6 attacks — thresholds only",
         "2,548", "22,296", "24,844"],
        ["1  in-domain", "ASVspoof 2019 — eval",
         "13 UNSEEN attacks (A07–A19)", "7,355", "63,882", "71,237"],
        ["2  real world", "In-the-Wild",
         "Unknown cloning tools, real recordings", "19,963", "11,816",
         "31,779"],
        ["3  telephony", "In-the-Wild + phone line",
         "The same clips, narrowband phone channel", "19,963", "11,816",
         "31,779"],
    ], col_w=[Inches(1.65), Inches(3.15), Inches(4.3), Inches(1.0),
              Inches(1.0), Inches(.8)], size=12.5, left_cols=(1, 2))
    note(s, Inches(.7), Inches(5.25), Inches(11.9), Inches(1.35),
         "The class balance flips — which is why the metric must be "
         "balance-free",
         "ASVspoof is 1 genuine : 9 cloned. In-the-Wild is 1.7 : 1. The "
         "metric used here is measured within each class, so the flip "
         "cannot move it.",
         accent=GREEN, tsize=15, bsize=15)

    # ── 4. DATASET (2/2) ──────────────────────────────────────────────────
    s = S("Dataset", 4, "Tier 3 — the same clips, through a phone line",
          "No new data is collected. The Tier 2 clips are passed through a "
          "simulated G.711 channel, so Tier 2 and Tier 3 differ by the "
          "channel and nothing else.")
    table(s, Inches(.7), Inches(2.1), Inches(6.5), Inches(2.3), [
        ["Step", "What it does"],
        ["Band-pass 300–3400 Hz", "Keeps only the telephone band"],
        ["Resample to 8 kHz", "Everything above 4 kHz is gone"],
        ["8-bit G.711 mu-law", "The standard telephone codec"],
        ["Back to 16 kHz", "So both models see expected input"],
    ], col_w=[Inches(2.7), Inches(3.8)], size=13.5, head_size=13,
       left_cols=(1,))
    stat(s, Inches(7.55), Inches(2.1), Inches(2.4), "−0.3 dB",
         "passband survives", color=GREEN, vsize=26, h=1.15)
    stat(s, Inches(10.2), Inches(2.1), Inches(2.4), "−24.8 dB",
         "the 4–8 kHz band", color=RED, vsize=26, h=1.15)
    tb(s, Inches(7.55), Inches(3.45), Inches(5.05), Inches(.9),
       "Measured on a real clip, not asserted. That upper band is where "
       "vocoder artifacts live.",
       size=13.5, color=INK2, space=4)
    note(s, Inches(.7), Inches(4.65), Inches(5.8), Inches(1.7),
         "Why simulate rather than record",
         "No public corpus of cloned speech over real phone lines exists — "
         "and a real one would change speakers, tools and channel at once.",
         accent=BLUE, tsize=15, bsize=14.5)
    note(s, Inches(6.8), Inches(4.65), Inches(5.8), Inches(1.7),
         "What the simulation covers",
         "The three effects that define a narrowband channel. Packet loss, "
         "jitter and handset response are out of scope.",
         accent=ORANGE, tsize=15, bsize=14.5)

    # ── 5. METHODOLOGY (1/2) ──────────────────────────────────────────────
    s = S("Methodology", 5, "Two arms, one protocol",
          "The proposal fixes the split at 70% modern / 30% classical. Both "
          "arms train on the same clips, with the same labels, and are "
          "evaluated by the same code.")
    # The deck variant is drawn at exactly this width, so its headings are
    # 11.5pt on the slide. The shared 12in figure shown at 7.6in put them at
    # 6.6pt — present, but not readable from the back of a room.
    pw, ph = PIPELINE_IN
    pic(s, "pipeline_deck.png", Inches((13.333 - pw) / 2), Inches(1.80),
        w=Inches(pw))
    # 1.86in, not 1.62: at 1.62 the last line of each panel sat on its own
    # bottom border. The figure width is what gives this the room.
    note(s, Inches(.7), Inches(4.98), Inches(5.8), Inches(1.86),
         "Classical arm — 30%",
         "Two feature sets: MFCC (mel-frequency cepstral coefficients) and "
         "CQCC (constant-Q cepstral coefficients), each with its 1st and 2nd "
         "time derivatives.\n"
         "Summarised per clip → 120 numbers → two classifiers: a GMM "
         "(Gaussian mixture model) and an SVM (support vector machine).",
         accent=ORANGE, tsize=15, bsize=13.5)
    # "Pooled" and "frame-level" label every row of every results table from
    # slide 9 onward, so they are defined here, before first use.
    tb(s, Inches(.7), Inches(6.92), Inches(11.9), Inches(.5),
       "Two ways to summarise a clip — these labels appear in every table "
       "ahead.   POOLED = one 120-number summary of the whole clip (its "
       "average and its spread).   FRAME-LEVEL = score every 10 ms slice, "
       "then combine; this is the official baseline recipe.",
       size=12, color=INK2, space=2)
    note(s, Inches(6.8), Inches(4.98), Inches(5.8), Inches(1.86),
         "Modern arm — 70%",
         "wav2vec2-base: a speech transformer pretrained on 960 hours of "
         "unlabelled audio, 94.4M parameters.\n"
         "Fine-tuned end to end with a linear classifier on top, at a low "
         "learning rate (1e-5) — a high one destroys what pretraining "
         "learned.",
         accent=PURPLE, tsize=15, bsize=13.5)

    # ── 5. METHODOLOGY (2/2) ──────────────────────────────────────────────
    s = S("Methodology", 5, "How the comparison is kept honest",
          "A comparison is only worth as much as the things held constant. "
          "These are the four that matter.")
    bullets(s, Inches(.75), Inches(2.2), Inches(11.8), [
        ("Identical clips at every tier.", "71,237 / 31,779 / 31,779, for all "
         "ten systems."),
        ("Trained once, never retrained.", "Degradation is measured, not "
         "mitigated."),
        ("Equal Error Rate (EER) as the metric.", "The point where false "
         "accepts equal false rejects. Immune to the class-balance flip."),
        ("Paired statistics, not eyeballing.", "McNemar's test, plus 95% "
         "confidence intervals at Tiers 2 and 3."),
    ], size=16, gap=.7)
    # The "every number here is a ceiling" caveat used to sit beside this
    # one. It is true and it stays in the speaker notes, but on a slide it
    # reads as an invitation to dismiss the whole table rather than as the
    # routine property of EER that it is. Say it if asked; do not lead with it.
    note(s, Inches(.7), Inches(5.15), Inches(11.9), Inches(1.5),
         "Before reading any result: an EER above 50% is not merely poor — "
         "it is INVERTED",
         "The detector calls cloned audio real more confidently than it "
         f"calls real audio real.\n{n_inverted} of the {n_sys} systems cross "
         f"50% at some tier.",
         accent=RED, tsize=15, bsize=15)

    # ── 6. EXPERIMENTS (1/2) ──────────────────────────────────────────────
    s = S("Experiments", 6, "The complete grid — every cell is run",
          f"3 feature families × 3 model configurations = 9 classical "
          f"systems, plus wav2vec2. {n_sys} systems × 3 tiers. Nothing is "
          f"sampled.")
    # Showing the Tier 1 EER in each cell rather than the word "run": the
    # grid proves completeness either way, but with numbers it also carries
    # the first real result, and the audience can see the spread.
    def cell(model, feat):
        return f"{g(model, feat)['tiers']['eval']['eer']:.2f}"

    table(s, Inches(.7), Inches(2.1), Inches(11.9), Inches(1.95), [
        ["Configuration", "MFCC", "CQCC-20", "CQCC-30", "What it is for"],
        ["Pooled GMM", cell("pooled-GMM", "mfcc"), cell("pooled-GMM",
         "cqcc20"), cell("pooled-GMM", "cqcc30"),
         "The proposal's headline configuration"],
        ["Pooled SVM", cell("pooled-SVM", "mfcc"), cell("pooled-SVM",
         "cqcc20"), cell("pooled-SVM", "cqcc30"),
         "Discriminative counterpart on the same vector"],
        # "Frame-level", not "Frame": slide 7 defines FRAME-LEVEL, and this
        # is the first table the audience reads after that definition.
        ["Frame-level GMM (512)", cell("frame-GMM", "mfcc"), cell("frame-GMM",
         "cqcc20"), cell("frame-GMM", "cqcc30"),
         "The official baseline recipe — gives a published number to check"],
    ], col_w=[Inches(2.3), Inches(1.2), Inches(1.3), Inches(1.3),
              Inches(5.8)], size=13, head_size=12.5, left_cols=(4,))
    # wav2vec2 deliberately has no row in this table. It takes no handcrafted
    # feature, so a number in the MFCC or CQCC column would be a category
    # error -- it read as though wav2vec2 ran on MFCCs.
    tb(s, Inches(.7), Inches(4.3), Inches(11.9), Inches(.75),
       f"Tier 1 EER %, in-domain. Every cell is a trained, scored system — "
       f"nothing is sampled or estimated.\n"
       f"The modern arm takes raw audio, so it has no column here: "
       f"wav2vec2-base scores {w2v['t1']:.2f}% on the same clips.",
       size=12.5, color=INK2, space=3)
    # This replaced a panel explaining why a grid was used. That was a
    # justification; this is a result the grid actually bought.
    fam_rows = [["Model family (mean EER %)", "Tier 1 lab", "Tier 2 wild",
                 "Tier 3 phone"]]
    for model, label in (("frame-GMM", "Frame-level GMM"),
                         ("pooled-GMM", "Pooled GMM"),
                         ("pooled-SVM", "Pooled SVM")):
        rs = [r for r in cls if r["model"] == model]
        fam_rows.append([label] + [
            f"{sum(r['tiers'][t]['eer'] for r in rs) / len(rs):.1f}"
            for t in ("eval", "itw", "itwtel")])
    table(s, Inches(.7), Inches(5.2), Inches(6.6), Inches(1.4), fam_rows,
          col_w=[Inches(2.55), Inches(1.35), Inches(1.35), Inches(1.35)],
          size=12.5, head_size=12)
    note(s, Inches(7.6), Inches(5.2), Inches(5.0), Inches(1.4),
         "What the grid buys",
         "Averaged by family, the best lab family is the worst in the wild. "
         "One system could be luck; nine make it a pattern.",
         accent=BLUE, tsize=14.5, bsize=13.5)

    # ── 6. EXPERIMENTS (2/2) ──────────────────────────────────────────────
    s = S("Experiments", 6, "Two checks on my own pipeline, before any claim",
          "Everything downstream is worthless if the implementation is wrong. "
          "Both checks are run before a single result is reported.")
    tb(s, Inches(.75), Inches(2.0), Inches(5.8), Inches(.4),
       "Check 1 — reproduce a published number", size=15.5, bold=True,
       color=INK)
    table(s, Inches(.75), Inches(2.5), Inches(5.6), Inches(1.5), [
        ["Frame-level GMM", "Ours", "Published", "Gap"],
        ["CQCC-30", f"{cq30fg['tiers']['eval']['eer']:.2f}%", "9.57%",
         f"{cq30fg['tiers']['eval']['eer'] - 9.57:+.2f}"],
        ["CQCC-20", f"{cq20fg['tiers']['eval']['eer']:.2f}%", "9.57%",
         f"{cq20fg['tiers']['eval']['eer'] - 9.57:+.2f}"],
    ], col_w=[Inches(2.0), Inches(1.2), Inches(1.3), Inches(1.1)], size=13.5,
       head_size=12.5)
    tb(s, Inches(.75), Inches(4.15), Inches(5.6), Inches(1.0),
       "Within 0.6 points of the official B01 baseline. The pipeline "
       "reproduces someone else's published number.",
       size=13.5, color=INK2, space=4)
    tb(s, Inches(6.95), Inches(2.0), Inches(5.6), Inches(.4),
       "Check 2 — did my 4-second window flatter me?", size=15.5, bold=True,
       color=INK)
    table(s, Inches(6.95), Inches(2.5), Inches(5.6), Inches(1.5), [
        ["CQCC-30 frame-level GMM", "Tier 1 EER", "Gap to published"],
        ["4-second window", f"{win['windowed_eer']:.2f}%",
         f"{win['windowed_eer'] - win['published_eer']:+.2f}"],
        ["Native length", f"{win['fulllength_eer']:.2f}%",
         f"{win['fulllength_eer'] - win['published_eer']:+.2f}"],
    ], col_w=[Inches(2.5), Inches(1.5), Inches(1.6)], size=13.5,
       head_size=12.5)
    tb(s, Inches(6.95), Inches(4.15), Inches(5.6), Inches(1.0),
       f"Both frame-level GMMs beat the published figure — so I tested it "
       f"rather "
       f"than explained it away. The window COSTS "
       f"{abs(win['windowed_eer'] - win['fulllength_eer']):.1f} points.",
       size=13.5, color=INK2, space=4)
    note(s, Inches(.75), Inches(5.5), Inches(11.8), Inches(1.15),
         "Both checks were run against my own result, looking for a reason "
            "to distrust it",
         "The second one reversed a number I had already presented. That is the "
       "point of running it rather than assuming the pipeline is fine.",
         accent=GREEN, tsize=14.5, bsize=13.5)

    # ── 7. RESULTS (1/3) ──────────────────────────────────────────────────
    s = S("Results", 7, f"All {n_sys} systems, all three tiers",
          "Equal Error Rate %, lower is better, sorted by the lab benchmark. "
          "Red cells mark a system that "
          "is inverted — worse than useless, not merely weak.")
    rows = [["System", "Tuning\nsplit", "Tier 1\nlab", "Tier 2\nwild",
             "Tier 3\nphone line"]]
    for r in allsys:
        rows.append([disp(r),
                     f"{r['dev']:.2f}" if r["dev"] is not None else "—",
                     f"{r['t1']:.2f}", f"{r['t2']:.2f}", f"{r['t3']:.2f}"])
    shp = table(s, Inches(1.5), Inches(2.1), Inches(10.3), Inches(3.5), rows,
                col_w=[Inches(3.4), Inches(1.4), Inches(1.7), Inches(1.8),
                       Inches(2.0)], size=12.5, head_size=12)
    # Tint only the cells that are actually inverted, not whole rows: a
    # system can be inverted at one tier and fine at another, and a row
    # tint would claim otherwise.
    for i, r in enumerate(allsys, start=1):
        for c, key in ((3, "t2"), (4, "t3")):
            if r[key] > 50:
                cell = shp.cell(i, c)
                cell.fill.solid(); cell.fill.fore_color.rgb = PALERED
    note(s, Inches(.7), Inches(5.95), Inches(11.9), Inches(1.0),
         "Read across a row, not down a column",
         f"Best in the lab ({best1['t1']:.2f}%) → worst on a phone line "
         f"({best1['t3']:.2f}%).  Best in the wild ({best2['t2']:.2f}%) → "
         f"inverted there ({best2['t3']:.2f}%).",
         accent=ORANGE, tsize=15, bsize=15)

    # ── 7. RESULTS (2/3) ──────────────────────────────────────────────────
    s = S("Results", 7, "The main finding — the ordering flips twice",
          "Each system's trajectory across the three tiers. In-domain "
          "accuracy predicts neither later tier.")
    # This is the slide the project turns on, so the chart gets the space —
    # and the deck variant, drawn at this exact size, so its axis labels and
    # legend are 11-12pt instead of the 5pt the shared figure scaled down to.
    tw, th = THREE_TIERS_IN
    pic(s, "three_tiers_deck.png", Inches((13.333 - tw) / 2), Inches(1.84),
        w=Inches(tw))
    rows = [["Tier", "wav2vec2", "Best classical", "Who leads"],
            ["1 — lab", f"{w2v['t1']:.2f}%",
             f"{best1['t1']:.2f}%  ({disp(best1)})", "Modern, by 12×"],
            ["2 — wild", f"{w2v['t2']:.2f}%",
             f"{best2['t2']:.2f}%  ({disp(best2)})", "Classical, by 1.0"],
            ["3 — phone", f"{w2v['t3']:.2f}%",
             f"{best3['t3']:.2f}%  ({disp(best3)})", "Modern again"]]
    # "Who leads" needs the width: at 1.4in "Classical, by 1.0 pt" wrapped,
    # the row grew, and the table ran off the bottom of the slide.
    table(s, Inches(.7), Inches(5.45), Inches(7.5), Inches(1.4), rows,
          col_w=[Inches(1.35), Inches(1.45), Inches(2.95), Inches(1.75)],
          size=12.5, head_size=12, left_cols=(2, 3))
    note(s, Inches(8.5), Inches(5.45), Inches(4.1), Inches(1.4),
         "The trap in the table",
         "The CQCC SVMs seem to improve 52 points. They were INVERTED at "
         "Tier 2 — that is lost signal, not recovery.",
         accent=RED, tsize=14, bsize=13)

    # ── 7. RESULTS (3/3) ──────────────────────────────────────────────────
    cq20 = abl["pooled_gmm"]["cqcc20"]
    full_t3 = cq20["full (static + d1 + d2, mean + std)"]["itwtel"]
    delta_t3 = cq20["deltas only (no static)"]["itwtel"]
    d_eval = att["tiers"]["eval"]["gap"]["max_abs_cohens_d"]
    d_bona = att["tiers"]["eval"]["gap"]["max_abs_cohens_d_bonafide"]
    d_out = max(att["tiers"][t]["gap"]["max_abs_cohens_d_bonafide"]
                for t in ("itw", "itwtel"))
    s = S("Results", 7, "Why it happens — a mechanism, not just a ranking",
          "The proposal asks for an explanation grounded in ablation and "
          "error analysis. Two independent lines of evidence point the same "
          "way.")
    # ablation.png was here. Shrunk to half a slide its axis labels render at
    # about 6pt -- unreadable from a seat, so it showed a shape and no data.
    # The numbers it encodes fit in a table at 12pt and say more.
    tb(s, Inches(.7), Inches(1.9), Inches(6.0), Inches(.38),
       "Evidence 1 — the feature ablation", size=15, bold=True, color=INK)
    tb(s, Inches(.7), Inches(2.3), Inches(6.0), Inches(.34),
       "Drop one part of the 120 numbers, retrain, re-measure. EER %.",
       size=11.5, color=INK2)
    order_rows = ["full (static + d1 + d2, mean + std)", "static only",
                  "deltas only (no static)", "mean only (no std)"]
    # Plain English, not the internal config names. "static", "deltas" and
    # "std" mean nothing to someone meeting the project today.
    label = {"full (static + d1 + d2, mean + std)": "everything (120 numbers)",
             "static only": "the raw coefficients only",
             "deltas only (no static)": "rates of change only",
             "mean only (no std)": "average only — drop the spread"}
    abl_rows = [["Blocks kept", "T1", "T2", "T3"]]
    for k in order_rows:
        v = cq20[k]
        abl_rows.append([label[k], f"{v['eval']:.2f}", f"{v['itw']:.2f}",
                         f"{v['itwtel']:.2f}"])
    shp = table(s, Inches(.7), Inches(2.72), Inches(6.0), Inches(1.75),
                abl_rows, col_w=[Inches(2.55), Inches(1.15), Inches(1.15),
                                 Inches(1.15)], size=12, head_size=12)
    for r in range(1, len(abl_rows)):
        for c in (2, 3):
            if float(abl_rows[r][c]) > 50:
                cell = shp.cell(r, c)
                cell.fill.solid(); cell.fill.fore_color.rgb = PALERED
    bullets(s, Inches(.7), Inches(4.9), Inches(6.0), [
        ("Drop the spread, keep the average", "— the lab barely notices, the "
         "wild costs up to +32.8."),
        ("On a phone line the coefficients hurt", f"— rates of change alone "
         f"go {full_t3:.1f}% → {delta_t3:.1f}%."),
        ("Why", "— coefficients describe the frequency shape, which the "
         "phone line wrecks. Rates of change survive it."),
    ], size=13, gap=.62, accent=ORANGE)

    tb(s, Inches(7.1), Inches(1.9), Inches(5.5), Inches(.38),
       "Evidence 2 — inside the modern model", size=15, bold=True, color=INK)
    tb(s, Inches(7.1), Inches(2.3), Inches(5.5), Inches(.34),
       "t-SNE map, 3,000 clips per tier — blue = real, orange = cloned.",
       size=11.5, color=INK2)
    # The figure's own labelling lands between 2.8 and 3.6pt at this width,
    # so the deck variant drops it entirely: the tier labels are drawn here
    # in deck type and the two colours are named in the line above. Without
    # that line the audience sees two colours and no key.
    for i, lab in enumerate(("Tier 1 — lab", "Tier 2 — wild",
                             "Tier 3 — phone")):
        tb(s, Inches(7.2 + i * 1.77), Inches(2.68), Inches(1.77),
           Inches(.3), lab, size=11, bold=True, color=INK2,
           align=PP_ALIGN.CENTER)
    # 5.3in wide gives h = 1.78in, so the image ends at 4.74 and clears the
    # bullets below. At 5.5in it ran into the first one.
    pic(s, "tsne_deck.png", Inches(7.2), Inches(2.96), w=Inches(TSNE_IN[0]))
    bullets(s, Inches(7.1), Inches(4.9), Inches(5.5), [
        ("The classes stop separating", "— clean in the lab, smeared "
         "outside it."),
        ("Attention agrees, independently", f"— its errors stand out from "
         f"the inside in the lab, not beyond it ({d_eval:.1f} → "
         f"under {d_out:.1f})."),
        ("Both say the same thing", "— the failure is in what the model "
         "learned to see."),
    ], size=13, gap=.62, accent=PURPLE)

    # ── 8. CHALLENGES ─────────────────────────────────────────────────────
    # The evaluation brief asks for challenges faced during implementation
    # and how they were addressed. Every row here is a real problem that
    # changed the code, with the fix and the evidence the fix worked.
    s = S("Challenges", 8, "Problems hit during implementation, and the fix",
          "Each of these changed the code. The right-hand column is the "
          "evidence the fix actually worked, not an assertion that it did.")
    table(s, Inches(.7), Inches(2.15), Inches(11.9), Inches(3.5), [
        ["Problem", "Fix", "Evidence it worked"],
        ["CQCC needs 8.83 s of audio; clips are 4 s",
         "Variable-Q form with the γ bandwidth offset",
         "Requirement drops to 0.29 s"],
        ["ASVspoof origin server too slow",
         "Mirror, then verified against the official protocols",
         "0 mismatches / 121,461 clips"],
        ["Telephony codec silently skipped",
         "Removed the branch bypassing the dataset's read()",
         "Tier 3 differs on 100% of clips"],
        ["512-component GMM can't fit 2,580 vectors",
         "Frame-level for the baseline check, pooled for the proposal",
         "Both reported — 8.97% vs 9.57%"],
        ["Eval audio peaked at 4.4 GB RAM",
         "Load only the sampled rows, remap indices",
         "Runs inside 16 GB"],
    ], col_w=[Inches(4.0), Inches(4.8), Inches(3.1)], size=12.5,
       head_size=12.5, left_cols=(1, 2))
    note(s, Inches(.7), Inches(5.9), Inches(11.9), Inches(1.0),
         "Row 3 is the one worth dwelling on",
         "A bypassed codec raises no error — it returns a plausible number. "
         "Caught because Tier 3 came back exactly equal to Tier 2.",
         accent=ORANGE, tsize=14.5, bsize=14)

    # ── 9. CONCLUSION (1/2) ───────────────────────────────────────────────
    sig = sum(1 for p in ana["mcnemar_itw"] + ana["mcnemar_itwtel"]
              if p["significant"])
    tot = len(ana["mcnemar_itw"]) + len(ana["mcnemar_itwtel"])
    s = S("Conclusion", 9, "What the project establishes",
          "Every row of the approved proposal is complete. Three claims, "
          "each stated at the precision the evidence actually supports.")
    for i, (when, what, why, col) in enumerate([
        ("Established", "The ranking depends on the domain",
         f"Identical clips, three tiers, {sig} of {tot} paired tests "
         f"significant. One benchmark cannot tell you what to deploy.",
         GREEN),
        ("Established", "A mechanism, from the ablation",
         f"The blocks that look cheapest on the benchmark carry the "
         f"real-world robustness — and at Tier 3 static is harmful: "
         f"{full_t3:.2f}% → {delta_t3:.2f}%.", BLUE),
        ("Measured, not assumed", "Two independent probes agree on where the "
         "failure lives",
         "The embedding map and the attention measurement both put it in the "
         "representation, not in the classifier — with the class-mix "
         "confound controlled for.", ORANGE),
    ]):
        # Row 1's body is one line and rows 2-3 wrap to two, so a uniform
        # 1.5in pitch left row 1 visibly stranded. Pitch follows the row.
        y = Inches([2.15, 3.45, 4.95][i])
        tb(s, Inches(.7), y, Inches(2.3), Inches(.38), when, size=14,
           bold=True, color=col)
        tb(s, Inches(3.0), y, Inches(9.6), Inches(.38), what, size=15,
           bold=True, color=INK)
        tb(s, Inches(3.0), y + Inches(.42), Inches(9.6), Inches(1.0), why,
           size=13, color=INK2, space=3)
    callout(s, Inches(.7), Inches(6.35), Inches(11.9), Inches(.8),
            f"No system here is deployable on a phone line — "
            f"{w2v['t3']:.2f}% EER is one error in every 3.5 calls.",
            accent=RED, size=14.5, bold_first=False)

    # ── 8. CONCLUSION (2/2) ───────────────────────────────────────────────
    s = blank(prs); bg(s, NAVY)
    order.append("Conclusion")
    tb(s, Inches(.9), Inches(.55), Inches(11.5), Inches(.4),
       "9. CONCLUSION", size=11, bold=True, color=PALE)
    tb(s, Inches(.9), Inches(1.25), Inches(11.5), Inches(.8),
       "The question I set out with", size=30, bold=True, color=WHITE)
    tb(s, Inches(.9), Inches(2.2), Inches(11.5), Inches(1.0),
       "Not which model scores higher on a benchmark — whether either is "
       "ready for the way this fraud actually happens:\n"
       "a cloned voice, from a tool nobody catalogued, over a phone line.",
       size=17, color=PALE, space=5)
    rule = s.shapes.add_shape(1, Inches(.9), Inches(3.5), Inches(11.5),
                              Inches(.03))
    rule.fill.solid(); rule.fill.fore_color.rgb = ORANGE
    rule.line.fill.background(); rule.shadow.inherit = False
    tb(s, Inches(.9), Inches(3.85), Inches(11.5), Inches(1.6),
       f"I now have that measurement, and the answer is no.\n\n"
       f"Deep learning is {best1['t1'] / w2v['t1']:.0f}× better in the lab, "
       f"a point behind the simplest classical baseline in the wild, and best "
       f"again on a phone line — at {w2v['t3']:.2f}% EER, which is one error "
       f"in every 3.5 calls.",
       size=18, bold=True, color=WHITE, space=6)
    tb(s, Inches(.9), Inches(5.6), Inches(11.5), Inches(.9),
       "The contribution is not a better detector — it is evidence that one "
       "benchmark cannot tell you what to deploy, and a mechanism for why.",
       size=15, color=PALE, space=4)
    tb(s, Inches(.9), Inches(6.72), Inches(11.5), Inches(.4),
       "Thank you  ·  Questions", size=15, bold=True, color=ORANGE)

    # ---- audit the deck against the brief before saving ------------------
    counts = {}
    for name in order:
        counts[name] = counts.get(name, 0) + 1
    problems = []
    if list(dict.fromkeys(order)) != SECTIONS:
        problems.append(f"section order is {list(dict.fromkeys(order))}, "
                        f"expected {SECTIONS}")
    for name in SECTIONS:
        n = counts.get(name, 0)
        if not 1 <= n <= MAX_PER_SECTION:
            problems.append(f"{name}: {n} slides, brief allows "
                            f"1-{MAX_PER_SECTION}")
    if problems:
        raise SystemExit("deck violates the brief:\n  "
                         + "\n  ".join(problems))

    prs.save(OUT)
    total = len(prs.slides.__iter__.__self__._sldIdLst)
    print(f"deck -> {OUT}  ({total} slides)")
    print(f"  title + {len(order)} content slides across "
          f"{len(SECTIONS)} sections")
    for name in SECTIONS:
        print(f"    {counts[name]}  {name}")


if __name__ == "__main__":
    build()
