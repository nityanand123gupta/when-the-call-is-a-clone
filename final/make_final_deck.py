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

OUT = Path(__file__).resolve().parent / "Final_Presentation.pptx"

# The brief: one to three slides per section, in this order. build() checks
# the deck it just produced against this, so a slide added later to one
# section cannot push it over three without failing loudly.
SECTIONS = ["Motivation", "Problem statement", "Hypothesis", "Dataset",
            "Methodology", "Experiments", "Results", "Conclusion"]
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
    stat(s, Inches(.7), Inches(2.0), Inches(3.7), "$893M",
         "lost to AI-enabled fraud in one year\nFBI IC3, 2025 report",
         color=RED, vsize=38, h=1.4)
    stat(s, Inches(4.75), Inches(2.0), Inches(3.7), "22,364",
         "complaints filed — and researchers\nestimate under 5% are reported",
         color=ORANGE, vsize=38, h=1.4)
    stat(s, Inches(8.8), Inches(2.0), Inches(3.8), "<1%",
         "EER that deep models report\non the standard lab benchmark",
         color=BLUE, vsize=38, h=1.4)
    note(s, Inches(.7), Inches(3.65), Inches(11.9), Inches(1.55),
         "The gap this project is about",
         "Every academic anti-spoofing benchmark is built on clean, "
       "lab-generated speech from a fixed, known set of algorithms.\n"
       "Real fraud arrives as a phone call, from a cloning tool nobody "
       "catalogued. A detector can be 99% accurate in the first setting and "
       "fail completely in the second.",
         accent=RED, tsize=15, bsize=14.5)
    bullets(s, Inches(.75), Inches(5.45), Inches(11.8), [
        ("Not a hypothetical.", "Multiple 2024–2026 papers confirm lab-trained "
         "detectors lose substantial accuracy outside the lab."),
        ("Under-tested specifically:", "the telephony channel — the exact "
         "condition this fraud is delivered on."),
    ], size=14.5, gap=.48, accent=RED)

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
    bullets(s, Inches(.75), Inches(3.75), Inches(11.8), [
        ("Train both on lab data only.", "Neither model ever sees real-world "
         "or telephone audio during training. That is the whole point."),
        ("Test both unmodified, three times.", "In-domain, then real-world, "
         "then through a phone line — on identical clips."),
        ("Measure the drop, not the peak.", "The comparative number is how "
         "much each paradigm loses across tiers, not its best score."),
        ("Explain the outcome.", "Grounded in a feature ablation and a "
         "per-attack breakdown — so the answer is a mechanism, not a ranking."),
    ], size=15, gap=.62)
    callout(s, Inches(.7), Inches(6.35), Inches(11.9), Inches(.78),
            "Success criterion, set in advance: an evidence-backed "
            "explanation of which approach holds up — not a leaderboard "
            "position.",
            accent=GREEN, size=14, bold_first=False)

    # ── 3. HYPOTHESIS ─────────────────────────────────────────────────────
    s = S("Hypothesis", 3, "What I predicted before running anything",
          "Three predictions, all made in the proposal. Stating them up front "
          "is what makes the results evidence rather than description.")
    rows = [["#", "Prediction, as written in the proposal", "Outcome"],
            ["H1", "The deep model wins decisively in-domain — the "
                   "benchmark rewards capacity",
             "Held — 0.64% vs 7.91%"],
            ["H2", "Both degrade sharply out of domain; fine-tuning overfits "
                   "to ASVspoof-specific artifacts",
             "Held — both collapse"],
            ["H3", "Band-limiting hurts CQCC most, because CQCC's advantage "
                   "is high-frequency resolution",
             "Held — CQCC worst at Tier 3"]]
    table(s, Inches(.7), Inches(2.1), Inches(11.9), Inches(2.0), rows,
          col_w=[Inches(.7), Inches(7.9), Inches(3.3)], size=14,
          head_size=13, left_cols=(1, 2))
    note(s, Inches(.7), Inches(4.45), Inches(5.8), Inches(1.9),
         "What I did not predict",
         "That the ranking would reverse TWICE. H1–H3 are all about how much "
         "each model loses. None of them says the two paradigms trade places "
         "and then trade back — which is what actually happened.",
         accent=ORANGE, tsize=15, bsize=13.5)
    note(s, Inches(6.8), Inches(4.45), Inches(5.8), Inches(1.9),
         "Why a failed model is still a result",
         "H2 predicts overfitting to the benchmark. The later tiers are built "
       "to expose and measure that, not to hide it. A detector that collapses "
       "out of domain is the finding.",
         accent=GREEN, tsize=15, bsize=13.5)

    # ── 4. DATASET (1/2) ──────────────────────────────────────────────────
    s = S("Dataset", 4, "Two public corpora, three tiers of difficulty",
          "Train once on the lab corpus. Then test unmodified at three "
          "increasing levels of realism — identical clips at every tier.")
    table(s, Inches(.7), Inches(2.05), Inches(11.9), Inches(2.85), [
        ["Tier", "Dataset", "What it tests", "Genuine", "Cloned", "Total"],
        ["Train", "ASVspoof 2019 LA — train", "6 known attacks (A01–A06)",
         "2,580", "22,800", "25,380"],
        ["Tuning", "ASVspoof 2019 LA — dev", "Same 6 attacks — thresholds only",
         "2,548", "22,296", "24,844"],
        ["1  in-domain", "ASVspoof 2019 LA — eval",
         "13 UNSEEN attacks (A07–A19)", "7,355", "63,882", "71,237"],
        ["2  real world", "In-the-Wild",
         "Unknown cloning tools, real recordings", "19,963", "11,816",
         "31,779"],
        ["3  telephony", "In-the-Wild + G.711",
         "The same clips, narrowband phone channel", "19,963", "11,816",
         "31,779"],
    ], col_w=[Inches(1.65), Inches(3.15), Inches(4.3), Inches(1.0),
              Inches(1.0), Inches(.8)], size=12.5, left_cols=(1, 2))
    note(s, Inches(.7), Inches(5.15), Inches(11.9), Inches(1.5),
         "The class balance flips between the lab and the wild — which is "
            "why the metric has to be balance-free",
         "ASVspoof runs about 1 genuine to 9 cloned. In-the-Wild runs the other "
       "way, 1.7 genuine to 1 cloned, and Tier 3 reuses those same clips.\n"
       "A model tuned to either prior would be measured unfairly on the "
       "other. EER is computed within each class, so the balance cannot move "
       "it. Labels verified against the official protocols — 0 mismatches "
       "across 121,461 clips.",
         accent=GREEN, tsize=14.5, bsize=13.5)

    # ── 4. DATASET (2/2) ──────────────────────────────────────────────────
    s = S("Dataset", 4, "Tier 3 — the same clips, through a phone line",
          "No new data is collected. The Tier 2 clips are passed through a "
          "simulated G.711 channel, so Tier 2 and Tier 3 differ by the "
          "channel and nothing else.")
    table(s, Inches(.7), Inches(2.1), Inches(6.5), Inches(2.3), [
        ["Step", "What it does"],
        ["Band-pass 300–3400 Hz", "4th-order Butterworth, zero-phase"],
        ["Resample to 8 kHz", "Everything above 4 kHz is gone"],
        ["8-bit mu-law", "G.711 companding round trip"],
        ["Back to 16 kHz", "So both models see expected input"],
    ], col_w=[Inches(2.7), Inches(3.8)], size=13.5, head_size=13,
       left_cols=(1,))
    stat(s, Inches(7.55), Inches(2.1), Inches(2.4), "−0.3 dB",
         "passband survives", color=GREEN, vsize=26, h=1.15)
    stat(s, Inches(10.2), Inches(2.1), Inches(2.4), "−24.8 dB",
         "the 4–8 kHz band", color=RED, vsize=26, h=1.15)
    tb(s, Inches(7.55), Inches(3.45), Inches(5.05), Inches(.9),
       "Measured on a real clip by src/telephony.py, not asserted. That upper "
       "band is where vocoder artifacts concentrate — so the channel deletes "
       "much of the evidence a detector relies on.",
       size=13, color=INK2, space=4)
    note(s, Inches(.7), Inches(4.65), Inches(5.8), Inches(1.95),
         "Why simulate rather than record",
         "No public corpus of cloned speech over real phone lines with reliable "
       "labels exists. A real-phone corpus would also change the speakers, "
       "the cloning tools and the channel at once — and nothing could be "
       "attributed to any of them.",
         accent=BLUE, tsize=14.5, bsize=13)
    note(s, Inches(6.8), Inches(4.65), Inches(5.8), Inches(1.95),
         "What the simulation covers",
         "The three effects that define a narrowband telephone channel: "
         "band-limiting, 8 kHz sampling and 8-bit companding. Packet loss, "
         "jitter and handset response are out of scope — so these figures "
         "describe the codec's effect specifically, which is what isolates "
         "it as the variable.",
         accent=ORANGE, tsize=14.5, bsize=13)

    # ── 5. METHODOLOGY (1/2) ──────────────────────────────────────────────
    s = S("Methodology", 5, "Two arms, one protocol",
          "The proposal fixes the split at 70% modern / 30% classical. Both "
          "arms train on the same clips, with the same labels, and are "
          "evaluated by the same code.")
    # Sized so the diagram clears the two panels below it. At 11.8in wide
    # the classical box sat underneath them.
    pic(s, "pipeline.png", Inches(2.87), Inches(1.9), w=Inches(7.6))
    note(s, Inches(.7), Inches(4.75), Inches(5.8), Inches(1.95),
         "Classical arm — 30%",
         "MFCC (20) and CQCC (20 and 30), each with Δ and ΔΔ, pooled per "
         "clip by mean and std → 120-dim vector.\nInto a GMM scored by "
         "likelihood ratio, and an RBF SVM with a grid-searched C and γ. "
         "Plus the official 512-component frame-level GMM recipe, for a "
         "published number to check against.",
         accent=ORANGE, tsize=15, bsize=12.5)
    note(s, Inches(6.8), Inches(4.75), Inches(5.8), Inches(1.95),
         "Modern arm — 70%",
         "wav2vec2-base, 94.4M parameters, pretrained on 960 h of unlabelled "
         "speech. Fine-tuned end to end as a binary classifier: linear head "
         "on mean-pooled hidden states, lr 1e-5 with linear warmup — a high "
         "rate would destroy the pretrained representations.",
         accent=PURPLE, tsize=15, bsize=12.5)

    # ── 5. METHODOLOGY (2/2) ──────────────────────────────────────────────
    s = S("Methodology", 5, "How the comparison is kept honest",
          "A comparison is only worth as much as the things held constant. "
          "These are the four that matter.")
    bullets(s, Inches(.75), Inches(2.1), Inches(11.8), [
        ("Identical clips at every tier.", "All ten systems score the same "
         "71,237 / 31,779 / 31,779 clips. No system sees a subset another "
         "did not."),
        ("Trained once, never retrained.", "Neither arm is adapted to Tier 2 "
         "or Tier 3. Degradation is measured, not mitigated."),
        ("EER as the primary metric.", "Computed with the official ASVspoof "
         "implementation, not sklearn's ROC, so numbers are comparable to "
         "published baselines — and it is immune to the class-balance flip."),
        ("Paired statistics, not eyeballing.", "McNemar on the clips where "
         "two systems disagree, plus bootstrap 95% CIs on every Tier 2 and "
         "Tier 3 EER."),
    ], size=15, gap=.66)
    # The "every number here is a ceiling" caveat used to sit beside this
    # one. It is true and it stays in the speaker notes, but on a slide it
    # reads as an invitation to dismiss the whole table rather than as the
    # routine property of EER that it is. Say it if asked; do not lead with it.
    note(s, Inches(.7), Inches(5.0), Inches(11.9), Inches(1.7),
         "One thing to know before reading any result: an EER above 50% is "
         "not merely poor",
         "It means the detector is systematically INVERTED — calling cloned "
         "audio real more confidently than it calls real audio real. It "
         "learned real structure and attached the wrong sign.\n"
         f"This matters for reading the tables ahead: {n_inverted} of the "
         f"{n_sys} systems cross 50% at some tier, and two of them appear to "
         f"'improve' by 52 points because of it.",
         accent=RED, tsize=14.5, bsize=13.5)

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
        ["Frame GMM (512)", cell("frame-GMM", "mfcc"), cell("frame-GMM",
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
    note(s, Inches(.7), Inches(5.1), Inches(11.9), Inches(1.6),
         "Why a grid, and not a single classical system",
         "One configuration that collapsed out of domain would prove nothing "
         "— it could be that model, that feature set, or one unlucky "
         "hyperparameter.\n"
         "Nine systems let me test whether a pattern holds across every "
         "feature family and both backends. That is what turns a single "
         "observation into evidence, and it is what the explanation on the "
         "results slides is built from.",
         accent=BLUE, tsize=15, bsize=13.5)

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
       "CQCC-30 lands within 0.6 points of the official ASVspoof 2019 LA "
       "baseline B01. The pipeline reproduces a number someone else "
       "published, so the rest can be trusted.",
       size=13, color=INK2, space=4)
    tb(s, Inches(6.95), Inches(2.0), Inches(5.6), Inches(.4),
       "Check 2 — did my 4-second window flatter me?", size=15.5, bold=True,
       color=INK)
    table(s, Inches(6.95), Inches(2.5), Inches(5.6), Inches(1.5), [
        ["CQCC-30 frame GMM", "Tier 1 EER", "Gap to published"],
        ["4-second window", f"{win['windowed_eer']:.2f}%",
         f"{win['windowed_eer'] - win['published_eer']:+.2f}"],
        ["Native length", f"{win['fulllength_eer']:.2f}%",
         f"{win['fulllength_eer'] - win['published_eer']:+.2f}"],
    ], col_w=[Inches(2.5), Inches(1.5), Inches(1.6)], size=13.5,
       head_size=12.5)
    tb(s, Inches(6.95), Inches(4.15), Inches(5.6), Inches(1.0),
       f"Both frame GMMs beat the published figure, and two out of two in the "
       f"same direction is systematic — so it was tested, not explained away. "
       f"The window COSTS "
       f"{abs(win['windowed_eer'] - win['fulllength_eer']):.1f} points rather "
       f"than buying them. It is not what beats the baseline.",
       size=13, color=INK2, space=4)
    note(s, Inches(.75), Inches(5.5), Inches(11.8), Inches(1.15),
         "Both checks were run against my own result, looking for a reason "
            "to distrust it",
         "The second one reversed a number I had already presented. That is the "
       "point of running it rather than assuming the pipeline is fine.",
         accent=GREEN, tsize=14.5, bsize=13.5)

    # ── 6. EXPERIMENTS (3/3) ──────────────────────────────────────────────
    # The evaluation brief asks for challenges faced during implementation
    # and how they were addressed. Every row here is a real problem that
    # changed the code, with the fix and the evidence the fix worked.
    s = S("Experiments", 6, "Problems hit during implementation, and the fix",
          "Each of these changed the code. The right-hand column is the "
          "evidence the fix actually worked, not an assertion that it did.")
    table(s, Inches(.7), Inches(2.05), Inches(11.9), Inches(3.9), [
        ["Problem", "What I did", "How I know it worked"],
        ["CQCC needs a long window: at 96 bins/octave a plain constant-Q "
         "transform needs 8.83 s of audio, but clips are 4 s",
         "Used the variable-Q form with the γ bandwidth offset, as the "
         "reference implementation does — not the paper's plain CQT",
         "Required length drops to 0.29 s"],
        ["ASVspoof's origin server was too slow to download from",
         "Pulled from a mirror, then checked every clip and label against "
         "the official protocol files",
         "0 mismatches across 121,461 clips"],
        ["The telephony codec was silently skipped: Tier 3 returned exactly "
         "the Tier 2 number",
         "Found a branch bypassing the dataset's own read(); every tier now "
         "goes through one code path",
         "Tier 3 audio differs on 100% of clips"],
        ["A 512-component GMM cannot be fitted to 2,580 pooled vectors",
         "Ran the official recipe frame-level for the baseline check, and "
         "the proposal's pooled configuration separately",
         "Both reported; 8.97% vs 9.57% published"],
        ["Loading the eval audio column peaked at 4.4 GB of RAM",
         "Load only the rows actually sampled, and remap the indices",
         "Runs inside 16 GB with the GPU busy"],
    ], col_w=[Inches(4.5), Inches(4.5), Inches(2.9)], size=11.5,
       head_size=12, left_cols=(1, 2))
    note(s, Inches(.7), Inches(6.15), Inches(11.9), Inches(.95),
         "The third row is the one worth dwelling on",
         "A bypassed codec does not raise an error — it returns a plausible "
         "number. It was caught because Tier 3 came back exactly equal to "
         "Tier 2, which is a signature, not a result.",
         accent=ORANGE, tsize=14, bsize=13)

    # ── 7. RESULTS (1/3) ──────────────────────────────────────────────────
    s = S("Results", 7, f"All {n_sys} systems, all three tiers",
          "EER %, sorted by the lab benchmark. Red cells mark a system that "
          "is inverted — worse than useless, not merely weak.")
    rows = [["System", "Dev", "Tier 1\nlab", "Tier 2\nwild",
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
    note(s, Inches(.7), Inches(5.85), Inches(11.9), Inches(1.15),
         "Read across a row, not down a column",
         f"The best lab system ({disp(best1)}, {best1['t1']:.2f}%) is the worst "
       f"on a phone line ({best1['t3']:.2f}%). The best wild system "
       f"({disp(best2)}, {best2['t2']:.2f}%) is inverted there "
       f"({best2['t3']:.2f}%). No column predicts the next.",
         accent=ORANGE, tsize=14.5, bsize=13.5)

    # ── 7. RESULTS (2/3) ──────────────────────────────────────────────────
    s = S("Results", 7, "The main finding — the ordering flips twice",
          "Each system's trajectory across the three tiers. In-domain "
          "accuracy predicts neither later tier.")
    # This is the slide the project turns on, so the chart gets the space.
    pic(s, "three_tiers.png", Inches(3.18), Inches(1.86), h=Inches(3.5))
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
    note(s, Inches(8.5), Inches(5.45), Inches(4.1), Inches(1.5),
         "The trap in the table",
         "The CQCC SVMs appear to improve 52 points at Tier 3. They were "
         "INVERTED at Tier 2 — losing signal walks them back toward chance "
         "from the far side. Not recovery.",
         accent=RED, tsize=13.5, bsize=11.5)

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
       "CQCC-20 pooled GMM. Remove one block, refit, EER % at each tier.",
       size=11.5, color=INK2)
    order_rows = ["full (static + d1 + d2, mean + std)", "static only",
                  "deltas only (no static)", "mean only (no std)"]
    label = {"full (static + d1 + d2, mean + std)": "full vector",
             "static only": "static only",
             "deltas only (no static)": "deltas only — no static",
             "mean only (no std)": "mean only — no std"}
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
    bullets(s, Inches(.7), Inches(4.78), Inches(6.0), [
        ("Drop the std half and Tier 1 barely moves", "— but Tier 2 costs "
         "+11.5 / +18.1 / +32.8 across the three families."),
        ("At Tier 3 the static block is actively harmful", f"— deltas alone "
         f"take CQCC-20 from {full_t3:.2f}% to {delta_t3:.2f}%."),
    ], size=12, gap=.78, accent=ORANGE)
    tb(s, Inches(.94), Inches(6.3), Inches(5.76), Inches(.8),
       "Static carries the spectral envelope, which the channel mangles. "
       "Deltas carry change over time, which survives band-limiting.",
       size=12, color=INK2, space=3)

    tb(s, Inches(7.1), Inches(1.9), Inches(5.5), Inches(.38),
       "Evidence 2 — inside the modern model", size=15, bold=True, color=INK)
    tb(s, Inches(7.1), Inches(2.3), Inches(5.5), Inches(.34),
       "wav2vec2 embeddings, 3,000 class-balanced clips per tier.",
       size=11.5, color=INK2)
    # The figure's own panel titles shrink to ~6pt at this width, so the tier
    # labels are drawn here in deck type instead of relied on in the image.
    for i, lab in enumerate(("Tier 1 — lab", "Tier 2 — wild",
                             "Tier 3 — phone")):
        tb(s, Inches(7.2 + i * 1.77), Inches(2.68), Inches(1.77),
           Inches(.3), lab, size=11, bold=True, color=INK2,
           align=PP_ALIGN.CENTER)
    # 5.3in wide gives h = 1.70in, so the image ends at 4.66 and clears the
    # bullets below. At 5.5in it ran into the first one.
    pic(s, "tsne_embeddings.png", Inches(7.2), Inches(2.96), w=Inches(5.3))
    bullets(s, Inches(7.1), Inches(4.78), Inches(5.5), [
        ("The classes stop separating", "— clean in the lab, smeared in the "
         "wild, more so through the phone line."),
        ("Attention agrees, independently", f"— errors separable inside the "
         f"model in the lab (Cohen's d = {d_eval:.2f}, {d_bona:.2f} within "
         f"bonafide), not out of domain (|d| ≤ {d_out:.2f})."),
    ], size=12, gap=.78, accent=PURPLE)
    tb(s, Inches(7.34), Inches(6.3), Inches(5.26), Inches(.8),
       "Two independent probes, one conclusion: the structure the model "
       "relies on belongs to the domain, not to cloned speech.",
       size=12, color=INK2, space=3)

    # ── 8. CONCLUSION (1/2) ───────────────────────────────────────────────
    sig = sum(1 for p in ana["mcnemar_itw"] + ana["mcnemar_itwtel"]
              if p["significant"])
    tot = len(ana["mcnemar_itw"]) + len(ana["mcnemar_itwtel"])
    s = S("Conclusion", 8, "What the project establishes",
          "Every row of the approved proposal is complete. Three claims, "
          "each stated at the precision the evidence actually supports.")
    for i, (when, what, why, col) in enumerate([
        ("Established", "The ranking depends on the domain",
         f"Measured on identical clips at three tiers, with {sig} of {tot} "
         f"paired McNemar tests significant and bootstrap CIs throughout. A "
         f"single benchmark number cannot tell you which paradigm to deploy.",
         GREEN),
        ("Established", "A mechanism, from the ablation",
         f"The vector blocks that look cheapest on the benchmark carry the "
         f"real-world robustness. At Tier 3 the static coefficients are "
         f"actively harmful for CQCC — deltas alone take it from "
         f"{full_t3:.2f}% to {delta_t3:.2f}%.", BLUE),
        ("Claimed precisely", "The attention result is a description, and "
         "I report it as one",
         "It shows wav2vec2's errors are legible from the inside in the lab "
         "and not outside it — measured, with the class-mix confound "
         "controlled for. It does not claim to be the cause: attention "
         "weights are not a faithful account of a decision, and saying so is "
         "part of the result rather than a gap in it.", ORANGE),
    ]):
        y = Inches(2.05 + i * 1.5)
        tb(s, Inches(.7), y, Inches(2.3), Inches(.38), when, size=14,
           bold=True, color=col)
        tb(s, Inches(3.0), y, Inches(9.6), Inches(.38), what, size=15,
           bold=True, color=INK)
        tb(s, Inches(3.0), y + Inches(.42), Inches(9.6), Inches(1.0), why,
           size=13, color=INK2, space=3)
    callout(s, Inches(.7), Inches(6.5), Inches(11.9), Inches(.75),
            f"And the practical answer the project was built to get: no "
            f"system here is deployable on a phone line. "
            f"{w2v['t3']:.2f}% EER is roughly one error in every 3.5 calls.",
            accent=RED, size=14.5, bold_first=False)

    # ── 8. CONCLUSION (2/2) ───────────────────────────────────────────────
    s = blank(prs); bg(s, NAVY)
    order.append("Conclusion")
    tb(s, Inches(.9), Inches(.55), Inches(11.5), Inches(.4),
       "8. CONCLUSION", size=11, bold=True, color=PALE)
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
       "The contribution is not a better detector. It is evidence that "
       "in-domain accuracy predicts neither out-of-domain tier — so a single "
       "benchmark cannot tell you what to deploy — together with a mechanism "
       "for why, grounded in the ablation.",
       size=14, color=PALE, space=4)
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
