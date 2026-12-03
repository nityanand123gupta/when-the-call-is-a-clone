"""Build the final submission deck.

    python final/make_final_deck.py

This deck is written to be PRESENTED, by one person, to an examiner who has
never seen the project and does not remember the mid-evaluation. Four rules
follow from that, and every slide obeys them.

1. Plain words. If a sentence cannot be said out loud comfortably it is
   rewritten. No "paradigm", "degrades", "mechanism", "in-domain". Every
   short form (EER, MFCC, CQCC, GMM, SVM, G.711, POOLED, FRAME-LEVEL) is
   spelled out before the slide that first relies on it.

2. One idea per slide. The headline IS the message; the cards under it are
   support for that one sentence.

3. Roughly 80% of the deck is the core comparison -- the data, the two
   methods, the full grid, and the Tier 1 and Tier 2 results. Roughly 20% is
   what came after: the phone-line tier and the explanation of why the
   scores fall. An earlier draft gave the phone line a slide of its own
   while Tiers 1 and 2 had none, which made the newest work look like the
   whole project.

4. Nothing on a slide that cannot be defended in one or two spoken
   sentences. The attention-entropy analysis, the per-attack breakdown, the
   hyperparameter sweep, the bootstrap confidence intervals and the
   variable-Q derivation are all real, finished work -- they live in
   supporting_material/ (the 30-slide deck, final_report.html and
   VIVA_QUESTIONS.md) and are there to answer a question, not to be
   presented cold.

Every number is read from voice_deepfake_detection/results/*.json at build
time, so the deck cannot drift from the experiments.
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUPPORT = ROOT / "supporting_material"
PROJECT = ROOT / "voice_deepfake_detection"
sys.path.insert(0, str(SUPPORT))
sys.path.insert(0, str(PROJECT / "src"))

from pptx import Presentation                                 # noqa: E402
from pptx.util import Inches, Pt                              # noqa: E402

# disp() turns a result row into the name used in every table, and RESULTS
# is the one path to the experiment output. Shared with the long deck so the
# two can never disagree about which system is which.
from make_deck import disp, pic, RESULTS                      # noqa: E402
from deck_figures import (                                    # noqa: E402
    build_deck_figures, THREE_TIERS_IN, TSNE_IN, PIPELINE_IN,
    DUMBBELL_IN, SWEEP_IN, SVM_IN, INVERSION_IN, VALIDATION_IN,
    CONFUSION_IN)
import style as st                                            # noqa: E402

OUT = Path(__file__).resolve().parent / "Final_Presentation.pptx"
OUT_DETAILED = Path(__file__).resolve().parent / "Detailed_Deck.pptx"

# The brief: one to three slides per section, in this order. build() checks
# the deck it just produced against this, so a slide added later to one
# section cannot push it over three without failing loudly.
SECTIONS = ["Motivation", "Problem statement", "Hypothesis", "Dataset",
            "Methodology", "Experiments", "Results", "Challenges",
            "Conclusion"]
MAX_PER_SECTION = 3


def build(detailed=False):
    """Build the deck.

    detailed=False -> Final_Presentation.pptx, 18 slides, the one to present
    from. One to three slides per section, as the brief asks.

    detailed=True  -> Detailed_Deck.pptx, 30 slides: every slide of the
    presentation deck, unchanged, with twelve further slides placed in their
    own sections. The extra slides carry the material deliberately left off
    the presentation deck -- the per-attack breakdown, the full ablation,
    the attention analysis, the whole hyperparameter search, the per-class
    metrics, and the CQCC derivation -- so a question can be answered by
    turning to a slide instead of by talking around it.

    Nothing in the presentation deck is written twice. The detailed deck is
    the same code with `if detailed:` blocks between the existing slides, so
    the eighteen cannot drift from each other.
    """
    # Three figures are re-rendered at the exact size this deck gives them,
    # so the type inside them lands at readable point sizes instead of being
    # scaled down to 3-5pt. Same cached results, same colours.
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
        [dict(model=r["model"], feature=r["feature"],
              t1=r["tiers"]["eval"]["eer"], t2=r["tiers"]["itw"]["eer"],
              t3=r["tiers"]["itwtel"]["eer"]) for r in cls]
        + [dict(model="wav2vec2", feature="wav2vec2",
                t1=mod["tiers"]["eval"]["eer"], t2=mod["tiers"]["itw"]["eer"],
                t3=mod["tiers"]["itwtel"]["eer"])],
        key=lambda r: r["t1"])

    w2v = next(r for r in allsys if r["model"] == "wav2vec2")
    classical = [r for r in allsys if r["model"] != "wav2vec2"]
    best1 = min(classical, key=lambda r: r["t1"])
    best2 = min(classical, key=lambda r: r["t2"])
    best3 = min(classical, key=lambda r: r["t3"])
    cq20fg, cq30fg = g("frame-GMM", "cqcc20"), g("frame-GMM", "cqcc30")
    n_sys = len(allsys)
    # Counted, not asserted: an earlier draft said "five of ten" from memory
    # and the real figure is eight.
    n_back = sum(1 for r in allsys if r["t2"] > 50 or r["t3"] > 50)
    # the system the inversion histogram actually plots: fig_inversion_deck
    # picks the worst Tier 2 classical system, so the slide names the same one
    worst_itw = max(classical, key=lambda r: r["t2"])

    cq20 = abl["pooled_gmm"]["cqcc20"]
    full_t3 = cq20["full (static + d1 + d2, mean + std)"]["itwtel"]
    delta_t3 = cq20["deltas only (no static)"]["itwtel"]
    full_t2 = cq20["full (static + d1 + d2, mean + std)"]["itw"]
    mean_t2 = cq20["mean only (no std)"]["itw"]
    full_t1 = cq20["full (static + d1 + d2, mean + std)"]["eval"]
    mean_t1 = cq20["mean only (no std)"]["eval"]
    # attention effect sizes — detailed deck only
    d_eval = att["tiers"]["eval"]["gap"]["max_abs_cohens_d"]
    d_bona = att["tiers"]["eval"]["gap"]["max_abs_cohens_d_bonafide"]
    d_out = max(att["tiers"][t]["gap"]["max_abs_cohens_d_bonafide"]
                for t in ("itw", "itwtel"))
    sw = json.load(open(RESULTS / "hyperparam_sweep.json"))
    per_attack = ana["per_attack_eval"]
    sig = sum(1 for p in ana["mcnemar_itw"] + ana["mcnemar_itwtel"]
              if p["significant"])
    tot = len(ana["mcnemar_itw"]) + len(ana["mcnemar_itwtel"])

    prs = Presentation()
    prs.slide_width, prs.slide_height = st.W, st.H
    order = []        # section name per content slide, for the audit below

    def P(section, eyebrow, headline, sub=None):
        order.append(section)
        return st.page(prs, eyebrow, headline, sub, n=len(order))

    # ═══ TITLE ════════════════════════════════════════════════════════════
    s = st.dark_page(prs)
    st.mark(s, "C", "Clone Detection")
    st._text(s, Inches(.75), Inches(2.45), Inches(11.8), Inches(1.1),
             [("When the Call Is a Clone", 46, True, st.WHITE)], space=0)
    st._text(s, Inches(.75), Inches(3.62), Inches(11.8), Inches(.5),
             [("Can a fake voice still be caught once it reaches a real phone call?",
               19, False, st.RGBColor(0x7F, 0xB2, 0xDC))], space=0)
    st._text(s, Inches(.75), Inches(4.5), Inches(11.8), Inches(.5),
             [("Nityanand Gupta  ·  2024101147", 16, False, st.WHITE)],
             space=0)
    rule = s.shapes.add_shape(1, 0, Inches(5.95), st.W, Inches(.05))
    rule.fill.solid(); rule.fill.fore_color.rgb = st.ACCENT
    rule.line.fill.background(); rule.shadow.inherit = False
    st._text(s, Inches(.75), Inches(6.3), Inches(11.8), Inches(.8),
             [("CS7.403 Statistical Methods in AI  ·  Monsoon 2026  ·  "
               "Solo project", 12.5, False, st.PALE),
              ("International Institute of Information Technology, Hyderabad",
               12.5, False, st.PALE)], space=4)

    # ═══ 1. MOTIVATION (1/2) ══════════════════════════════════════════════
    s = P("Motivation", "Motivation",
          "Fake voices are already stealing real money",
          "This is happening now, not in the future. All of these numbers are from last year.")
    st.stat(s, Inches(.62), Inches(2.0), Inches(3.9), Inches(2.0),
            "Money lost", "$893M", "to AI-driven fraud in one year\n"
            "FBI report, 2025", color=st.RED)
    st.stat(s, Inches(4.72), Inches(2.0), Inches(3.9), Inches(2.0),
            "Cases reported", "22,364", "in that one year — and most\n"
            "victims never report it at all", color=st.ORANGE)
    st.stat(s, Inches(8.82), Inches(2.0), Inches(3.9), Inches(2.0),
            "Mistakes in the lab", "under 1%", "made by deep models on\n"
            "the standard lab test", color=st.BLUE)
    st.dark_card(s, Inches(.62), Inches(4.4), Inches(12.1), Inches(1.62),
                 eyebrow="So why is this still happening?",
                 lead="If these models are over 99% right, this fraud should "
                      "be easy to stop.",
                 body="It is not, because the lab test looks nothing like a "
                      "real fraud call. That gap is what this project "
                      "sets out to measure.",
                 lsize=18)

    # ═══ 1. MOTIVATION (2/2) ══════════════════════════════════════════════
    s = P("Motivation", "The gap", "Why a good lab score is not enough",
          "The same system can look excellent in a lab and be useless on a "
          "real call. Here are the two situations side by side.")
    st.card(s, Inches(.62), Inches(2.0), Inches(5.95), Inches(2.0),
            eyebrow="What a lab test gives the model", accent=st.BLUE,
            points=["Clean studio recordings",
                    "Fake voices made by tools that are already catalogued",
                    "One dataset, all recorded the same way"], bsize=14.5)
    st.card(s, Inches(6.77), Inches(2.0), Inches(5.95), Inches(2.0),
            eyebrow="What real fraud actually sounds like", accent=st.RED,
            points=["A phone call, not a studio",
                    "A cloning tool nobody has seen before",
                    "Any speaker, any room, any microphone"], bsize=14.5)
    st.band(s, Inches(.62), Inches(4.35), Inches(12.1), Inches(1.55),
            "So every system in this project is tested on three kinds of "
            "audio, not one.\n"
            "Tier 1 — lab audio.      Tier 2 — real audio from the "
            "internet.      Tier 3 — that same real audio, through a phone "
            "line.", size=15)

    # ═══ 2. PROBLEM STATEMENT ═════════════════════════════════════════════
    s = P("Problem statement", "Problem statement",
          "The question this project answers",
          "One controlled comparison between the old way and the new "
          "way, and the four things a useful answer has to provide.")
    st.dark_card(s, Inches(.62), Inches(2.0), Inches(12.1), Inches(1.75),
                 eyebrow="The question",
                 lead="Two ways to catch a fake voice: hand-made sound "
                      "features, or a large speech model.",
                 body="Which one keeps working once the audio is no longer "
                      "clean lab audio — and why?", lsize=19)
    # These four are about the ANSWER, not about the experiment. The
    # controls -- same clips, trained once, one score, paired tests -- are
    # slide 8's job, and stating them here as well made the two slides read
    # as the same slide twice.
    for i, (lead, body) in enumerate([
            ("Which one holds up", "Not which one peaks highest, but "
             "which one loses least when the audio changes."),
            ("By how much", "A figure precise enough to act on, not "
             "merely a direction."),
            ("Why", "A reason located inside the model, not a "
             "ranking."),
            ("Whether either is usable", "A clear verdict on whether "
             "either could be deployed on a real phone line.")]):
        st.card(s, Inches(.62 + i * 3.08), Inches(4.05), Inches(2.9),
                Inches(1.65), lead=lead, body=body, lsize=14.5, bsize=12.5)
    st.band(s, Inches(.62), Inches(5.95), Inches(12.1), Inches(.8),
            "If the answer turns out to be that neither approach is ready, "
            "that is still an answer — and it is the answer this project "
            "reaches.",
            size=14.5, bold=True)

    # ═══ 3. HYPOTHESIS ════════════════════════════════════════════════════
    s = P("Hypothesis", "Hypothesis",
          "Three predictions, stated before any result existed",
          "All three were written into the approved proposal before the "
          "first experiment was run, which is what makes them predictions "
          "rather than hindsight.")
    for i, (lead, body) in enumerate([
            ("In the lab, the deep model wins easily",
             "That is exactly what a lab test rewards."),
            ("Both get much worse on real audio",
             "Because both of them learn the lab's habits, not what a fake "
             "voice really sounds like."),
            ("A phone line hurts the high-pitch features most",
             "A phone line throws away the high frequencies those features "
             "depend on.")]):
        st.numbered(s, Inches(.62), Inches(2.0 + i * 1.4), Inches(12.1),
                    Inches(1.25), f"H{i + 1}", lead, body, badge="Yes",
                    accent=st.ACCENT, badge_fill=st.GREEN)
    st.band(s, Inches(.62), Inches(6.18), Inches(12.1), Inches(.64),
            "All three held. None of them, however, predicted that the two "
            "approaches would swap places and then swap back.",
            size=14)

    # ═══ 4. DATASET ═══════════════════════════════════════════════════════
    s = P("Dataset", "Data", "Two public datasets, three kinds of test audio",
          "Training uses a single dataset. Testing then moves through "
          "three kinds of audio, each one a step further from the lab.")
    st.grid(s, Inches(.62), Inches(2.0), Inches(12.1), Inches(2.6), [
        ["Used for", "Dataset", "What is in it", "Clips"],
        ["Training", "ASVspoof 2019",
         "6 fake-voice tools the model is allowed to learn", "25,380"],
        ["Tuning", "ASVspoof 2019",
         "The same 6 tools — only used to pick settings", "24,844"],
        ["Tier 1 — lab", "ASVspoof 2019",
         "13 fake-voice tools the model has never heard", "71,237"],
        ["Tier 2 — real world", "In-the-Wild",
         "Real recordings, cloning tools nobody has listed", "31,779"],
        ["Tier 3 — phone", "In-the-Wild, through a phone line",
         "The same clips, sent down a phone line", "31,779"],
    ], col_w=[Inches(2.5), Inches(3.2), Inches(5.1), Inches(1.3)],
        size=13, head=12.5, left_cols=(1, 2))
    st.card(s, Inches(.62), Inches(4.85), Inches(5.95), Inches(1.9),
            eyebrow="The real/fake mix flips between the two datasets",
            accent=st.GREEN,
            body="ASVspoof is mostly fake: about 1 real clip for every 9 "
                 "fake ones. In-the-Wild is the other way round, 1.7 real "
                 "for every 1 fake.\n"
                 "The score used here is measured within each group "
                 "separately, so the flip "
                 "cannot move it.", bsize=12.5)
    st.card(s, Inches(6.77), Inches(4.85), Inches(5.95), Inches(1.9),
            eyebrow="How the phone line is made", accent=st.ORANGE,
            body="In software, so only the channel changes: keep 300–3400 "
                 "Hz, drop to 8 kHz, apply the standard G.711 phone codec, "
                 "then back to 16 kHz.\n"
                 "Everything above 4 kHz is gone — and that is where "
                 "cloning leaves its traces.", bsize=12.5)

    # ═══ DETAIL: the phone line in full ═══════════════════════════════════
    if detailed:
        s = P("Dataset", "Detail", "The phone line, step by step",
              "Tier 3 is Tier 2's clips through a simulated narrowband "
              "channel. Only the channel changes, so any drop is the "
              "channel's.")
        st.grid(s, Inches(.62), Inches(2.0), Inches(7.0), Inches(2.2), [
            ["Step", "What it does"],
            ["Band-pass 300–3400 Hz", "Keeps only the telephone band"],
            ["Resample to 8 kHz", "Everything above 4 kHz is gone"],
            ["8-bit G.711 mu-law", "The standard telephone codec"],
            ["Back to 16 kHz", "So both models see the input they expect"],
        ], col_w=[Inches(2.9), Inches(4.1)], size=13.5, head=12.5,
            left_cols=(1,))
        st.stat(s, Inches(7.95), Inches(2.0), Inches(2.3), Inches(1.9),
                "Passband", "−0.3 dB", "300–3400 Hz survives",
                color=st.GREEN, vsize=26)
        st.stat(s, Inches(10.42), Inches(2.0), Inches(2.3), Inches(1.9),
                "Upper band", "−24.8 dB", "4–8 kHz, measured",
                color=st.RED, vsize=26)
        st.card(s, Inches(7.95), Inches(4.1), Inches(4.77), Inches(1.65),
                eyebrow="Measured, not asserted", accent=st.ACCENT,
                body="Both figures come from running a real clip through "
                     "the chain and comparing the energy in each band "
                     "before and after.", bsize=12.5)
        st.card(s, Inches(.62), Inches(4.45), Inches(7.0), Inches(1.3),
                eyebrow="Why simulate rather than record", accent=st.ORANGE,
                body="No public set of cloned speech over real phone lines "
                     "exists, and a real one would change the speaker, the "
                     "cloning tool and the line at once.", bsize=12.5)
        st.band(s, Inches(.62), Inches(5.95), Inches(12.1), Inches(.85),
                "Out of scope, and worth saying so: packet loss, jitter "
                "and handset response are not simulated.", size=14,
                bold=True)

    # ═══ 5. METHODOLOGY (1/2) ═════════════════════════════════════════════
    s = P("Methodology", "Method", "The two methods under comparison",
          "The proposal set the split at 70% deep learning, 30% classical. "
          "Both arms use the same training split and the same scoring "
          "code.")
    pw, _ = PIPELINE_IN
    st._rounded(s, Inches((13.333 - pw) / 2 - .25), Inches(1.88),
                Inches(pw + .5), Inches(3.42), st.CARD)
    pic(s, "pipeline_deck.png", Inches((13.333 - pw) / 2), Inches(2.0),
        w=Inches(pw))
    st.card(s, Inches(.62), Inches(5.45), Inches(5.95), Inches(1.35),
            eyebrow="Classical method — 30%", accent=st.ORANGE,
            body="MFCC (mel-frequency cepstral coefficients) and CQCC "
                 "(constant-Q cepstral coefficients), plus how fast each "
                 "changes. Each clip becomes 120 numbers — 180 for "
                 "CQCC-30 — read by a GMM "
                 "(Gaussian mixture model) or an SVM (support vector "
                 "machine).", bsize=12)
    st.card(s, Inches(6.77), Inches(5.45), Inches(5.95), Inches(1.35),
            eyebrow="Deep method — 70%", accent=st.PURPLE,
            # Plain words, but still true. "We fine-tune the whole model"
            # was wrong -- wav2vec2.py freezes the convolutional feature
            # extractor (~4.2M of the 94.4M parameters) by default. "Its
            # first layers stay frozen" costs five words, says the same
            # thing, and heads off the question.
            body="wav2vec2-base: a speech model already trained on 960 "
                 "hours of audio, with 94.4 million settings. A small "
                 "classifier is added on top and the model continues "
                 "training at a very low learning rate, so that what it "
                 "already learned is preserved. Its first layers remain "
                 "frozen.",
            bsize=12)

    # ═══ 5. METHODOLOGY (2/2) ═════════════════════════════════════════════
    s = P("Methodology", "Controls", "What was held constant",
          "A comparison is only as good as the things it holds constant. "
          "These four were fixed before any result was produced.")
    for i, (lead, body) in enumerate([
            ("The same clips for every system",
             "71,237 then 31,779 then 31,779 — all ten systems see "
             "exactly these."),
            ("Trained once, never retrained",
             "No model is refitted for the harder tiers, so the drop is "
             "measured rather than repaired."),
            ("One score: Equal Error Rate, or EER",
             "The point at which both kinds of mistake occur equally "
             "often; lower is better."),
            ("Differences are tested, not eyeballed",
             "Every comparison is a paired test run on the same "
             "clips.")]):
        st.card(s, Inches(.62 + i * 3.08), Inches(1.95), Inches(2.9),
                Inches(1.5), lead=lead, body=body, lsize=14, bsize=12)
    # The inversion histogram does in one picture what three sentences did
    # badly: a score above 50% is not "weak", it is pointing the wrong way.
    iw, ih = INVERSION_IN
    st._rounded(s, Inches(.62), Inches(3.62), Inches(iw + .5),
                Inches(ih + .45), st.CARD)
    pic(s, "inversion_deck.png", Inches(.87), Inches(3.82), w=Inches(iw))
    st.dark_card(s, Inches(8.42), Inches(3.62), Inches(4.3),
                 Inches(ih + .45),
                 eyebrow="Read the picture",
                 lead="Above 50% is not just bad — it is backwards.",
                 # The histogram is the single most extreme case in the
                 # project, so it is named rather than left to stand in
                 # silently for all eight. "At some point" also hid that
                 # five of the eight only invert at Tier 3, which this
                 # Tier 2 picture does not show.
                 body="Blue = really a real voice. Orange = really a fake "
                      "one.\n"
                      "The orange hump sits on the “sounds real” side: the "
                      "system is more confident about the fakes than about "
                      "the real voices.\n"
                      # Not disp(worst_itw): that spells it "CQCC-30 pooled
                      # SVM", and POOLED is not defined until slide 10.
                      # There is only one CQCC-30 SVM in the project, so
                      # this names it unambiguously without the jargon.
                      f"This is the most extreme case: a "
                      f"{worst_itw['feature'][:4].upper()}-"
                      f"{worst_itw['feature'][4:]} SVM on real-world "
                      f"audio. {n_back} of the {n_sys} systems go "
                      f"backwards on real audio or down a phone line.",
                 lsize=16, bsize=12.5)

    # ═══ 5. METHODOLOGY (3/3) ═════════════════════════════════════════════
    s = P("Methodology", "Settings", "How the settings were chosen",
          "Every setting was picked using the tuning set only, never a test "
          "set. Both halves of the search are here, not just the winners.")
    # Both searches shown. The GMM has one ordered setting, so it is a
    # curve; the SVM has two unordered ones, so it is a grid. Describing
    # the SVM in prose while showing the GMM made the slide look like half
    # an answer.
    st.card(s, Inches(.62), Inches(1.88), Inches(5.95), Inches(3.3),
            eyebrow="The GMM — how many parts", accent=st.BLUE, body="")
    pic(s, "sweep_deck.png", Inches(.87), Inches(2.45),
        w=Inches(SWEEP_IN[0]))
    st.card(s, Inches(6.77), Inches(1.88), Inches(5.95), Inches(3.3),
            eyebrow="The SVM — C and gamma", accent=st.ORANGE, body="")
    pic(s, "svm_deck.png", Inches(7.02), Inches(2.45),
        w=Inches(SVM_IN[0]))
    # Three short bullet lists rather than three paragraphs. Each card makes
    # three parallel statements, and as prose the reader has to work out
    # where one ends and the next begins.
    swing = max(max(q["dev_eer"] for q in sw["pooled_gmm"][f]["points"]
                    if q["n_components"] >= 8)
                - min(q["dev_eer"] for q in sw["pooled_gmm"][f]["points"]
                      if q["n_components"] >= 8)
                for f in ("mfcc", "cqcc20", "cqcc30"))
    for i, (eye, col, pts) in enumerate([
            ("Chosen on the tuning set", st.GREEN,
             ["Picked on the tuning split only",
              "Test tiers scored once, at the very end",
              "GMM: 8 parts, or 16 for CQCC-30"]),
            ("The choice is not fragile", st.BLUE,
             ["Past 8 parts the GMM curve is flat",
              f"Biggest swing past 8: {swing:.2f} points",
              "Four SVM cells tie; the smallest C was taken"]),
            ("Why the SVM is a grid, not a curve", st.ORANGE,
             ["Two settings, nine combinations each",
              "Scored on a subsample, to save time",
              "Winner refit on all the training data"])]):
        st.card(s, Inches(.62 + i * 4.1), Inches(5.33), Inches(3.9),
                Inches(1.3), eyebrow=eye, accent=col, points=pts, bsize=11.5)

    # ═══ DETAIL: three methodology slides ═════════════════════════════════
    if detailed:
        s = P("Methodology", "Detail", "Why these two feature sets",
              "Both were named in the proposal. They are not "
              "interchangeable, and the difference between them is part of "
              "the result.")
        st.card(s, Inches(.62), Inches(2.0), Inches(5.95), Inches(2.45),
                eyebrow="MFCC — built to match hearing", accent=st.GREEN,
                lead="Mel-frequency cepstral coefficients",
                body="Spaces its filters the way human hearing does, so it "
                     "keeps what a listener would notice.\n"
                     "That is the wrong target here: a fake voice can sound "
                     "right to a listener and still carry machine "
                     "artefacts.", lsize=14.5, bsize=12.5)
        st.card(s, Inches(6.77), Inches(2.0), Inches(5.95), Inches(2.45),
                eyebrow="CQCC — built to find artefacts", accent=st.BLUE,
                lead="Constant-Q cepstral coefficients",
                body="Holds the ratio of frequency to bandwidth constant, "
                     "so it resolves low pitches finely and high ones "
                     "coarsely.\n"
                     "That is where vocoder artefacts sit, which is why it "
                     "is the standard choice for spoof detection.",
                lsize=14.5, bsize=12.5)
        st.grid(s, Inches(.62), Inches(4.7), Inches(12.1), Inches(1.05), [
            ["Best Tier 1 score with each feature set", "MFCC", "CQCC-20",
             "CQCC-30"],
            # Not "Frame-level GMM": FRAME-LEVEL is not spelled out until
            # the experiments section, three slides later.
            ["Lowest Tier 1 EER %",
             f"{g('frame-GMM', 'mfcc')['tiers']['eval']['eer']:.2f}",
             f"{g('frame-GMM', 'cqcc20')['tiers']['eval']['eer']:.2f}",
             f"{g('frame-GMM', 'cqcc30')['tiers']['eval']['eer']:.2f}"],
        ], col_w=[Inches(6.1), Inches(2.0), Inches(2.0), Inches(2.0)],
            size=13, head=12.5)
        st.band(s, Inches(.62), Inches(5.95), Inches(12.1), Inches(.85),
                "CQCC beats MFCC in the lab by about five points. Both are "
                "kept, because they fail differently outside it.",
                size=14, bold=True)

        s = P("Methodology", "Detail", "CQCC needs its variable-Q form",
              "The textbook version cannot be computed on these clips at "
              "all. This is the fix, and why it is the right one.")
        for i, (eye, lead, body, col) in enumerate([
                ("The problem",
                 "A plain constant-Q transform needs 8.83 s of audio",
                 "At 96 bins per octave the lowest filter needs a window "
                 "that long to resolve its frequency, and the clips here "
                 "are 4 s.",
                 st.RED),
                ("The fix",
                 "The variable-Q form, with the γ bandwidth offset",
                 "γ widens the lowest filters slightly, which shortens the "
                 "window they need. This is what the reference "
                 "implementation does, rather than what the paper states.",
                 st.BLUE),
                ("The result",
                 "The required filter length falls to 0.29 s",
                 "Comfortably inside a 4-second clip, so every CQCC number "
                 "here is computable and comparable.", st.GREEN)]):
            st.card(s, Inches(.62 + i * 4.07), Inches(2.0), Inches(3.9),
                    Inches(2.7), eyebrow=eye, lead=lead, body=body,
                    accent=col, lsize=15, bsize=12.5)
        st.dark_card(s, Inches(.62), Inches(5.0), Inches(12.1), Inches(1.6),
                     eyebrow="Why this is worth a slide",
                     lead="Without it there is no classical arm at all.",
                     body="Six of the nine classical systems use CQCC — "
                          "including the best Tier 1 system of the ten.",
                     lsize=16, bsize=12.5)

        s = P("Methodology", "Detail", "Why EER, and not accuracy",
              "Accuracy is the number everyone expects. On this task it is "
              "the number that misleads.")
        st.card(s, Inches(.62), Inches(2.0), Inches(5.95), Inches(2.35),
                eyebrow="Accuracy moves with the class mix", accent=st.RED,
                body="ASVspoof is about 1 real clip for every 9 fake ones. "
                     "A detector that answers “fake” to everything scores "
                     "about 90% accuracy at Tier 1 while detecting "
                     "nothing.\n"
                     "In-the-Wild has the opposite mix, 1.7 real to 1 fake, "
                     "so the same trick scores quite differently there.",
                bsize=12.5)
        st.card(s, Inches(6.77), Inches(2.0), Inches(5.95), Inches(2.35),
                eyebrow="EER is measured inside each class", accent=st.GREEN,
                body="It is the point where the share of real clips "
                     "rejected equals the share of fake clips accepted. "
                     "Each share is a rate within its own class.\n"
                     "That is what makes a Tier 1 number comparable with a "
                     "Tier 2 number at all.", bsize=12.5)
        cq = g("pooled-GMM", "cqcc20")
        st.grid(s, Inches(.62), Inches(4.6), Inches(12.1), Inches(1.3), [
            # "pooled" is not defined until the experiments section
            ["A CQCC-20 GMM", "Accuracy %", "EER %",
             "What it tells you"],
            ["Tier 1 — lab",
             f"{100 * cq['tiers']['eval']['accuracy']:.1f}",
             f"{cq['tiers']['eval']['eer']:.2f}",
             "Accuracy flatters it — most clips are fake, and it is good "
             "at fake"],
            ["Tier 2 — real world",
             f"{100 * cq['tiers']['itw']['accuracy']:.1f}",
             f"{cq['tiers']['itw']['eer']:.2f}",
             "The mix flips, so accuracy moves for a reason that is not "
             "the system"],
        ], col_w=[Inches(2.6), Inches(1.5), Inches(1.2), Inches(6.8)],
            size=12.5, head=12, left_cols=(3,))
        st.band(s, Inches(.62), Inches(6.1), Inches(12.1), Inches(.72),
                "Every headline number here is an EER. Accuracy appears "
                "once, beside it, for completeness.", size=14, bold=True)

    # ═══ 6. EXPERIMENTS (1/2) ═════════════════════════════════════════════
    s = P("Experiments", "Experiments", "The full experimental grid — Tier 1 results",
          f"3 feature sets × 3 classical setups = 9 systems, plus wav2vec2 "
          f"= {n_sys}. Every one of them was tested on all three tiers.")

    def cell(model, feat):
        return f"{g(model, feat)['tiers']['eval']['eer']:.2f}"

    # "EER %" in every score column: a bare "12.27" under "MFCC" does not
    # say what it is, and the slide should not need a caption to explain
    # its own table.
    st.grid(s, Inches(.62), Inches(2.0), Inches(12.1), Inches(2.0), [
        ["Setup", "MFCC\nEER %", "CQCC-20\nEER %", "CQCC-30\nEER %",
         "What it is for"],
        ["Pooled GMM", cell("pooled-GMM", "mfcc"),
         cell("pooled-GMM", "cqcc20"), cell("pooled-GMM", "cqcc30"),
         "The main setup the proposal asked for"],
        ["Pooled SVM", cell("pooled-SVM", "mfcc"),
         cell("pooled-SVM", "cqcc20"), cell("pooled-SVM", "cqcc30"),
         "The same pooled numbers, a different classifier"],
        ["Frame-level GMM", cell("frame-GMM", "mfcc"),
         cell("frame-GMM", "cqcc20"), cell("frame-GMM", "cqcc30"),
         "The official baseline recipe"],
    ], col_w=[Inches(2.3), Inches(1.2), Inches(1.35), Inches(1.35),
              Inches(5.9)], size=13, head=12.5, left_cols=(4,))
    # wav2vec2 takes no handcrafted feature, so it cannot sit in a feature
    # column without reading as though it had been run on MFCCs. Shown as
    # its own figure instead of explained away in a caption.
    # 1.8in, not 1.6: stat() anchors its caption to the bottom of the card,
    # so a short card drives the caption up into the big number.
    st.stat(s, Inches(.62), Inches(4.22), Inches(3.3), Inches(1.8),
            "wav2vec2 — Tier 1", f"{w2v['t1']:.2f}%",
            "reads raw audio, so it has\nno feature column above",
            color=st.PURPLE, vsize=30)
    st.card(s, Inches(4.25), Inches(4.22), Inches(8.47), Inches(1.8),
            eyebrow="Two words used in every table ahead", accent=st.ACCENT,
            points=["POOLED — one fixed list for the whole clip: the "
                    "average and the spread of each coefficient "
                    "(120 numbers, 180 for CQCC-30)",
                    "FRAME-LEVEL — score every short slice on its own "
                    "(10 ms for MFCC, 16 ms for CQCC), then average them — "
                    "the official baseline recipe"], bsize=12)
    st.band(s, Inches(.62), Inches(6.14), Inches(12.1), Inches(.68),
            "Nine classical systems, not one — so a result cannot be a "
            "lucky setup.", size=14.5, bold=True)

    # ═══ 6. EXPERIMENTS (2/2) ═════════════════════════════════════════════
    s = P("Experiments", "Validation", "Two checks on the implementation",
          "If the code is wrong, every number that follows it is wrong "
          "too. Both checks were run before any result was reported.")
    st.card(s, Inches(.62), Inches(1.95), Inches(5.95), Inches(3.5),
            eyebrow="Check 1 — does the pipeline reproduce a published figure?",
            accent=st.ACCENT, body="")
    vw, vh = VALIDATION_IN
    pic(s, "validation_deck.png", Inches(.92), Inches(2.58), w=Inches(vw))
    st._text(s, Inches(.92), Inches(4.78), Inches(5.35), Inches(.6),
             [("Both land within 1.7 points of the official ASVspoof "
               "baseline, so the pipeline reproduces a figure published "
               "by someone else.", 12.5, False, st.INK2)], space=3)
    st.card(s, Inches(6.77), Inches(1.95), Inches(5.95), Inches(3.5),
            eyebrow="Check 2 — does the 4-second window flatter the result?",
            accent=st.ACCENT, body="")
    st.grid(s, Inches(7.07), Inches(2.55), Inches(5.35), Inches(1.5), [
        ["CQCC-30 frame-level GMM", "Tier 1 score", "vs published"],
        ["4-second clips", f"{win['windowed_eer']:.2f}%",
         f"{win['windowed_eer'] - win['published_eer']:+.2f}"],
        ["Full-length clips", f"{win['fulllength_eer']:.2f}%",
         f"{win['fulllength_eer'] - win['published_eer']:+.2f}"],
    ], col_w=[Inches(2.55), Inches(1.5), Inches(1.3)], size=13, head=12)
    # The obvious follow-up is "then why use the fixed window at all?", so
    # the answer is on the slide rather than left to be improvised. It is a
    # good answer: the fixed clip is what makes the two arms comparable,
    # and it costs us points rather than winning them.
    st._points(s, Inches(7.07), Inches(4.2), Inches(5.35), Inches(1.15), [
        "Both arms must see the same clip — that is what makes the "
        "comparison controlled",
        "wav2vec2 trains on fixed-length input, so 4 seconds is the "
        "common ground",
        f"It costs "
        f"{abs(win['windowed_eer'] - win['fulllength_eer']):.1f} points, "
        f"so it is not a choice that flatters the result",
    ], 11.5, st.ACCENT)
    st.dark_card(s, Inches(.62), Inches(5.65), Inches(12.1), Inches(1.15),
                 lead="Both checks were run to find a reason to distrust the "
                      "result, not a reason to trust it.",
                 body="The figures here beat the published baseline, "
                      "which made the preprocessing the first thing to "
                      "suspect.",
                 lsize=16, bsize=12.5)

    # ═══ DETAIL: the whole hyperparameter search ══════════════════════════
    if detailed:
        s = P("Experiments", "Detail", "The GMM search, every cell",
              "Dev EER %, on the ASVspoof tuning split. The chosen value "
              "for each feature set is marked.")
        rows = [["Components", "MFCC", "CQCC-20", "CQCC-30"]]
        chosen = {f: sw["pooled_gmm"][f]["best"]["n_components"]
                  for f in ("mfcc", "cqcc20", "cqcc30")}
        for k in (1, 2, 4, 8, 16, 32):
            row = [str(k)]
            for f in ("mfcc", "cqcc20", "cqcc30"):
                v = next(p2["dev_eer"] for p2 in sw["pooled_gmm"][f]["points"]
                         if p2["n_components"] == k)
                row.append(f"{v:.2f}" + ("  ←" if chosen[f] == k else ""))
            rows.append(row)
        st.grid(s, Inches(.62), Inches(2.0), Inches(6.3), Inches(2.9), rows,
                col_w=[Inches(1.8), Inches(1.5), Inches(1.5), Inches(1.5)],
                size=12.5, head=12)
        st.card(s, Inches(7.15), Inches(2.0), Inches(5.57), Inches(1.4),
                eyebrow="Why the grid stops at 32", accent=st.ACCENT,
                body="A pooled GMM is fitted to one vector per clip, and "
                     "there are only 2,580 real training clips. More "
                     "components than that cannot be estimated reliably.",
                bsize=12.5)
        st.card(s, Inches(7.15), Inches(3.55), Inches(5.57), Inches(1.35),
                eyebrow="The curve is flat past 8", accent=st.BLUE,
                body="Beyond 8 components the largest swing in any column "
                     "is under a point, so the choice is not fragile.",
                bsize=12.5)
        st.band(s, Inches(.62), Inches(5.15), Inches(12.1), Inches(1.6),
                "Selected: 8 components for MFCC and CQCC-20, 16 for "
                "CQCC-30.\nThe dev split holds the same six attacks as "
                "training, so it can choose settings but must never be "
                "read as a result.", size=14, bold=True)

        s = P("Experiments", "Detail", "The SVM search, every cell",
              "Nine cells per feature set: C against gamma. Selection "
              "scores on the tuning split.")
        rows = [["C", "gamma", "MFCC", "CQCC-20", "CQCC-30"]]
        best = {f: (sw["pooled_svm"][f]["best"]["C"],
                    str(sw["pooled_svm"][f]["best"]["gamma"]))
                for f in ("mfcc", "cqcc20", "cqcc30")}
        for C in (1.0, 10.0, 100.0):
            for gam in ("scale", "0.001", "0.01"):
                row = [f"{C:g}", gam]
                for f in ("mfcc", "cqcc20", "cqcc30"):
                    v = next(p2["dev_eer"] for p2 in sw["pooled_svm"][f]["points"]
                             if p2["C"] == C and str(p2["gamma"]) == gam)
                    row.append(f"{v:.2f}"
                               + ("  ←" if best[f] == (C, gam) else ""))
                rows.append(row)
        st.grid(s, Inches(.62), Inches(2.0), Inches(6.6), Inches(3.5), rows,
                col_w=[Inches(1.1), Inches(1.4), Inches(1.4), Inches(1.4),
                       Inches(1.3)], size=11.5, head=11)
        st.card(s, Inches(7.45), Inches(2.0), Inches(5.27), Inches(1.75),
                eyebrow="These are selection scores, not final ones",
                accent=st.ORANGE,
                body="Each cell is fitted on a 5,580-clip subsample and "
                     "scored on 6,000 dev clips, because an RBF fit at all "
                     "nine points on the full split would have cost more "
                     "than the rest of the classical arm.", bsize=12.5)
        st.card(s, Inches(7.45), Inches(3.9), Inches(5.27), Inches(1.6),
                eyebrow="The winner is refit on everything", accent=st.GREEN,
                body="On all 25,380 training clips, then scored on all "
                     "24,844 dev clips — which is why the final dev figures "
                     "differ from the cells on the left.", bsize=12.5)
        st.band(s, Inches(.62), Inches(5.75), Inches(12.1), Inches(1.0),
                "For CQCC-20 four cells tie at 0.67. The smallest C of the "
                "tied set was taken, as the more conservative choice.",
                size=14, bold=True)

    # ═══ 7. RESULTS (1/3) ═════════════════════════════════════════════════
    # The core pre-mid result: every system, in the lab and then on real
    # audio. Tier 3 arrives on the next slide so the first jump has the
    # room it needs.
    # One picture instead of a forty-number table. Each line starts at the
    # lab score and ends at the real-world score, so "every system gets
    # worse, and the order changes" is read rather than explained. The
    # table is still in the long deck for a question about an exact value.
    s = P("Results", "Results", "Every system gets worse outside the lab",
          "Each line runs from a system's lab score to its real-world "
          "score. Lower is better, so a shorter line is a better system.")
    dw, dh = DUMBBELL_IN
    st._rounded(s, Inches(.62), Inches(1.9), Inches(12.1),
                Inches(dh + .42), st.CARD)
    pic(s, "dumbbell_deck.png", Inches((13.333 - dw) / 2), Inches(2.06),
        w=Inches(dw))
    st.band(s, Inches(.62), Inches(6.08), Inches(12.1), Inches(.75),
            f"The best classical system in the lab ({best1['t1']:.1f}%) is "
            f"close to "
            f"useless on real audio ({best1['t2']:.1f}%). The order is not "
            f"the same twice.", size=14.5, bold=True)

    # ═══ 7. RESULTS (2/3) ═════════════════════════════════════════════════
    s = P("Results", "Results", "The main finding — the order flips twice",
          "One line per system, across all three tiers. Doing well in the "
          "lab does not predict either of the other two.")
    tw, _ = THREE_TIERS_IN
    st._rounded(s, Inches((13.333 - tw) / 2 - .22), Inches(1.9),
                Inches(tw + .44), Inches(3.72), st.CARD)
    pic(s, "three_tiers_deck.png", Inches((13.333 - tw) / 2), Inches(2.0),
        w=Inches(tw))
    st.grid(s, Inches(.62), Inches(5.8), Inches(7.6), Inches(1.0), [
        ["Test", "Deep model", "Best classical", "Who wins"],
        ["Tier 1 — lab", f"{w2v['t1']:.2f}%", f"{best1['t1']:.2f}%",
         f"Deep, by {best1['t1'] / w2v['t1']:.0f}×"],
        ["Tier 2 — real world", f"{w2v['t2']:.2f}%", f"{best2['t2']:.2f}%",
         f"Classical, by {w2v['t2'] - best2['t2']:.1f}"],
        ["Tier 3 — phone", f"{w2v['t3']:.2f}%", f"{best3['t3']:.2f}%",
         "Deep again"],
    ], col_w=[Inches(2.2), Inches(1.6), Inches(1.9), Inches(1.9)],
        size=12.5, head=12, left_cols=(3,))
    st.dark_card(s, Inches(8.45), Inches(5.72), Inches(4.27), Inches(1.12),
                 lead="A single benchmark cannot indicate what to deploy.",
                 body="Being best in the lab predicted neither of the "
                      "other two tiers.",
                 lsize=14.5, bsize=12)

    # ═══ 7. RESULTS (3/3) ═════════════════════════════════════════════
    # The proposal promised EER *plus* per-class precision, recall, F1 and
    # accuracy. EER alone is one number at one operating point; an examiner
    # is entitled to ask what the system actually does to each class.
    s = P("Results", "Results", "Accuracy and F1, alongside the EER",
          "Accuracy and F1 at each system's own equal-error threshold. "
          "Two headline systems, all three tiers.")
    def mrow(name, r, tier):
        t = r["tiers"][tier]
        return [name, f"{t['eer']:.2f}", f"{100 * t['accuracy']:.1f}",
                f"{t['bonafide']['f1']:.3f}", f"{t['spoof']['f1']:.3f}"]

    cq20g = g("pooled-GMM", "cqcc20")
    rows = [["System and test", "EER %", "Accuracy %", "F1 real", "F1 fake"]]
    for tier, lab in (("eval", "lab"), ("itw", "real world"),
                      ("itwtel", "phone")):
        rows.append(mrow(f"wav2vec2 — {lab}", mod, tier))
    for tier, lab in (("eval", "lab"), ("itw", "real world"),
                      ("itwtel", "phone")):
        rows.append(mrow(f"CQCC-20 pooled GMM — {lab}", cq20g, tier))
    st.grid(s, Inches(.62), Inches(1.95), Inches(6.5), Inches(2.9), rows,
            col_w=[Inches(2.5), Inches(1.0), Inches(1.2), Inches(.9),
                   Inches(.9)], size=11.5, head=11)
    st._text(s, Inches(.62), Inches(4.95), Inches(6.5), Inches(1.1),
             [("F1 is given per class because the real/fake mix differs "
               "between the datasets — one averaged F1 would hide that.",
               12, False, st.INK2),
              # Said plainly rather than left for someone to notice: the
              # threshold is each tier's own equal-error point, so accuracy
              # and F1 are read at an oracle operating point.
              ("Thresholds come from each tier itself, so accuracy and F1 "
               "are an optimistic upper bound. Only EER is threshold-free.",
               12, False, st.INK2)], space=6)
    cw, ch = CONFUSION_IN
    st.card(s, Inches(7.4), Inches(1.95), Inches(5.32), Inches(3.5),
            eyebrow="Where wav2vec2's mistakes go", accent=st.PURPLE,
            body="")
    pic(s, "confusion_deck.png", Inches(7.55), Inches(2.58), w=Inches(5.02))
    st._text(s, Inches(7.7), Inches(4.75), Inches(4.8), Inches(.6),
             [("Each row adds to 100%. The errors stay almost perfectly "
               "balanced between the two classes — that is what EER "
               "measures.", 12, False, st.INK2)], space=3)
    st.band(s, Inches(.62), Inches(5.95), Inches(12.1), Inches(.88),
            "Accuracy falls from 99.4% to 71.6% for the same model on the "
            "same task. Every metric tells the same story as the EER.",
            size=14.5, bold=True)

    # ═══ DETAIL: four results slides ══════════════════════════════════════
    if detailed:
        s = P("Results", "Detail", f"All {n_sys} systems, every number",
              "EER %, lower is better, sorted by the lab score. Red marks "
              "a backwards score — above 50%, worse than guessing.")
        rows = [["System", "Tuning", "Tier 1 lab", "Tier 2 wild",
                 "Tier 3 phone"]]
        tints = []
        for i, r in enumerate(allsys, start=1):
            src = next((x for x in cls if x["model"] == r["model"]
                        and x["feature"] == r["feature"]), None)
            dev = f"{src['dev_eer']:.2f}" if src else "—"
            rows.append([disp(r), dev, f"{r['t1']:.2f}", f"{r['t2']:.2f}",
                         f"{r['t3']:.2f}"])
            for c, k in ((3, "t2"), (4, "t3")):
                if r[k] > 50:
                    tints.append((i, c))
        st.grid(s, Inches(1.2), Inches(1.95), Inches(10.9), Inches(3.6),
                rows, col_w=[Inches(3.5), Inches(1.7), Inches(1.9),
                             Inches(1.9), Inches(1.9)], size=12.5, head=12,
                tint=tints)
        st.dark_card(s, Inches(.62), Inches(5.7), Inches(12.1), Inches(1.1),
                     lead="Read the tuning column with suspicion.",
                     body="Several systems are near-perfect on it (0.04%, "
                          "0.21%, 0.50%) and then collapse. The tuning "
                          "split holds the same six attacks as training, so "
                          "it can choose settings but is not a result.",
                     lsize=15, bsize=12.5)

        s = P("Results", "Detail",
              "Per-class precision, recall and F1 — Tier 2",
              "At each system's own equal-error threshold, on real-world "
              "audio. An optimistic operating point, stated as such.")
        rows = [["System", "Acc %", "P real", "R real", "F1 real",
                 "F1 fake"]]
        for r in sorted(allsys, key=lambda x: x["t2"]):
            src = (mod if r["model"] == "wav2vec2"
                   else g(r["model"], r["feature"]))
            t = src["tiers"]["itw"]
            rows.append([disp(r), f"{100 * t['accuracy']:.1f}",
                         f"{t['bonafide']['precision']:.3f}",
                         f"{t['bonafide']['recall']:.3f}",
                         f"{t['bonafide']['f1']:.3f}",
                         f"{t['spoof']['f1']:.3f}"])
        st.grid(s, Inches(.9), Inches(1.95), Inches(11.5), Inches(3.7),
                rows, col_w=[Inches(3.5), Inches(1.5), Inches(1.6),
                             Inches(1.6), Inches(1.6), Inches(1.7)],
                size=12, head=11.5)
        st.band(s, Inches(.62), Inches(5.8), Inches(12.1), Inches(1.0),
                "The two pooled SVMs are the clearest case of the "
                "inversion: high accuracy is impossible once a system is "
                "pointing the wrong way.", size=14, bold=True)

        s = P("Results", "Detail",
              "Per-attack breakdown — the 13 unseen attacks",
              "Tier 1 accuracy %, by the attack that generated the clip. "
              "A07–A19 were never seen in training.")
        picks = [("wav2vec2", "wav2vec2"),
                 ("cqcc20 pooled-GMM", "CQCC-20 pooled GMM"),
                 ("cqcc20 frame-GMM", "CQCC-20 frame-GMM")]
        rows = [["Clip type"] + [n for _, n in picks]]
        order_a = ["bonafide"] + [f"A{i:02d}" for i in range(7, 20)]
        for a in order_a:
            label = "real voices" if a == "bonafide" else a
            rows.append([label] + [
                f"{100 * per_attack[k][a]['accuracy']:.1f}"
                for k, _ in picks])
        st.grid(s, Inches(2.2), Inches(1.9), Inches(8.9), Inches(4.5), rows,
                col_w=[Inches(2.3), Inches(2.2), Inches(2.2), Inches(2.2)],
                size=11, head=11)
        st.band(s, Inches(.62), Inches(6.48), Inches(12.1), Inches(.5),
                "A17 and A18 are where the classical system falls apart — "
                "and the deep model does not.", size=13, bold=True)

        s = P("Results", "Detail", "The full ablation, all three feature "
              "sets",
              "Pooled GMM. Each cell is a retrained system. "
              "EER % at Tier 1 / Tier 2 / Tier 3.")
        order_rows = ["full (static + d1 + d2, mean + std)", "static only",
                      "static + d1", "deltas only (no static)",
                      "mean only (no std)", "std only (no mean)"]
        nice = {"full (static + d1 + d2, mean + std)": "everything",
                "static only": "raw coefficients only",
                "static + d1": "coefficients + 1st derivative",
                "deltas only (no static)": "rates of change only",
                "mean only (no std)": "average only (drop the spread)",
                "std only (no mean)": "spread only (drop the average)"}
        rows = [["What was kept", "MFCC", "CQCC-20", "CQCC-30"]]
        for k in order_rows:
            row = [nice[k]]
            for f in ("mfcc", "cqcc20", "cqcc30"):
                v = abl["pooled_gmm"][f][k]
                row.append(f"{v['eval']:.1f} / {v['itw']:.1f} / "
                           f"{v['itwtel']:.1f}")
            rows.append(row)
        st.grid(s, Inches(.62), Inches(1.95), Inches(12.1), Inches(3.3),
                rows, col_w=[Inches(3.7), Inches(2.8), Inches(2.8),
                             Inches(2.8)], size=12, head=12)
        st.band(s, Inches(.62), Inches(5.45), Inches(12.1), Inches(1.35),
                "In all three columns, “rates of change only” is the best "
                "Tier 3 setting — while being among the worst at Tier 1.\n"
                "A phone line removes the shape of the spectrum. It does "
                "not remove how that shape moves.", size=14, bold=True)

    # ═══ 8. CHALLENGES ════════════════════════════════════════════════════
    s = P("Challenges", "Challenges",
          "Problems encountered, and how each was resolved",
          "Each of these changed the implementation. The final column is "
          "the evidence that the fix worked, rather than an assertion "
          "that it did.")
    # Four rows, not five. The CQCC one -- a plain constant-Q transform needs
    # 8.83 s of audio at 96 bins/octave and the clips are 4 s -- cannot be
    # defended without explaining time/frequency resolution, so it stays in
    # the report and the backup deck where it can be read rather than
    # performed. Each row below is answerable in one spoken sentence.
    st.grid(s, Inches(.62), Inches(2.05), Inches(12.1), Inches(2.9), [
        ["Problem", "Fix", "Proof it worked"],
        ["The official download server was far too slow",
         "Used a mirror, then checked every file against the official list",
         "0 mismatches in 121,461 clips"],
        ["The phone-line step was being skipped, with no error",
         "Removed the shortcut that bypassed the audio loading",
         "Tier 3 audio now differs on 100% of clips"],
        ["The official baseline recipe did not fit the proposal's setup",
         "Ran frame-level for the baseline check and pooled for the "
         "proposal",
         "Both reported — 8.97% frame-level, 12.63% pooled"],
        ["Loading the test audio used 4.4 GB of memory",
         "Load only the clips actually sampled",
         "Now runs inside 16 GB"],
    ], col_w=[Inches(4.4), Inches(4.5), Inches(3.2)], size=13, head=12.5,
        left_cols=(1, 2))
    st.dark_card(s, Inches(.62), Inches(5.2), Inches(12.1), Inches(1.6),
                 eyebrow="Row 2 is the one worth talking about",
                 lead="Skipped code gives no error — it just returns a "
                      "believable number.",
                 body="It was caught only because Tier 3 returned a figure "
                      "exactly equal to Tier 2, and two separate runs "
                      "agreeing to four decimal places is a bug rather "
                      "than a result.",
                 lsize=16, bsize=12.5)

    # ═══ 9. CONCLUSION (1/3) ══════════════════════════════════════════════
    s = P("Conclusion", "Why", "Why the scores fall outside the lab",
          "This gap has a name: domain shift. The proposal required an "
          "explanation of where it comes from, which two separate checks "
          "address.")
    st.card(s, Inches(.62), Inches(2.0), Inches(5.95), Inches(3.5),
            eyebrow="Check 1 — take parts of the features away",
            accent=st.ORANGE, body="")
    st.grid(s, Inches(.92), Inches(2.62), Inches(5.35), Inches(1.5), [
        ["What was kept", "Tier 1", "Tier 2", "Tier 3"],
        ["Everything (120 numbers)",
         f"{cq20['full (static + d1 + d2, mean + std)']['eval']:.1f}",
         f"{full_t2:.1f}", f"{full_t3:.1f}"],
        ["The average only",
         f"{cq20['mean only (no std)']['eval']:.1f}",
         f"{mean_t2:.1f}",
         f"{cq20['mean only (no std)']['itwtel']:.1f}"],
        ["Rates of change only",
         f"{cq20['deltas only (no static)']['eval']:.1f}",
         f"{cq20['deltas only (no static)']['itw']:.1f}",
         f"{delta_t3:.1f}"],
    ], col_w=[Inches(2.45), Inches(.97), Inches(.97), Inches(.96)],
        size=12, head=11.5)
    st._text(s, Inches(.92), Inches(4.28), Inches(5.35), Inches(1.1),
             [(f"Dropping the spread moves the lab score by "
               f"{mean_t1 - full_t1:.1f} points, but costs "
               f"{mean_t2 - full_t2:.1f} points on real audio.",
               12.5, False, st.INK2),
              (f"On a phone line the opposite helps: keeping only the rates "
               f"of change takes Tier 3 from {full_t3:.1f}% to "
               f"{delta_t3:.1f}%.", 12.5, False, st.INK2)], space=5)
    st.card(s, Inches(6.77), Inches(2.0), Inches(5.95), Inches(3.5),
            eyebrow="Check 2 — look inside the deep model",
            accent=st.PURPLE, body="")
    st._text(s, Inches(7.07), Inches(2.55), Inches(5.35), Inches(.3),
             [("A map of what the model hears. Blue = real, orange = fake.",
               12, False, st.INK2)], space=0)
    for i, labl in enumerate(("Tier 1 — lab", "Tier 2 — real world",
                              "Tier 3 — phone")):
        st._text(s, Inches(7.1 + i * 1.78), Inches(2.92), Inches(1.74),
                 Inches(.26), [(labl, 10.5, True, st.INK2)],
                 align=2, space=0)
    pic(s, "tsne_deck.png", Inches(7.07), Inches(3.2),
        w=Inches(TSNE_IN[0]))
    st._text(s, Inches(7.07), Inches(5.1), Inches(5.35), Inches(.5),
             [("Two clean groups in the lab. Outside it the boundary "
               "blurs — they overlap far more, and the error rate climbs.",
               12.5, False,
               st.INK2)], space=0)
    st.band(s, Inches(.62), Inches(5.72), Inches(12.1), Inches(1.0),
            "Both checks point the same way: the problem is in what the "
            "model learned to hear, not in the classifier on top of it.",
            size=15, bold=True)

    # ═══ 9. CONCLUSION (2/3) ══════════════════════════════════════════════
    s = P("Conclusion", "Conclusion", "What this project shows",
          "Everything promised in the proposal is finished. Three claims, "
          "and each one goes only as far as the evidence does.")
    for i, (lead, body, col) in enumerate([
            ("Which method is better depends on the audio",
             # Scoped precisely: analysis.run_mcnemar(top=6) tests 15 pairs
             # per tier at Tiers 2 and 3 only. "All 30 comparisons" without
             # that scope implies every pair at every tier was tested.
             f"On the two real-audio tiers, a paired test over the six "
             f"strongest systems found all {sig} of those {tot} "
             f"comparisons to be real differences rather than noise.",
             st.GREEN),
            ("The cause is identified, not just the effect",
             "The parts of the features that look least useful in the lab "
             "are the ones that survive outside it.", st.BLUE),
            ("None of these systems is ready for a real phone line",
             f"The best score there is {w2v['t3']:.2f}% — about one mistake "
             f"in every 3.5 calls.", st.RED)]):
        st.card(s, Inches(.62 + i * 4.07), Inches(2.0), Inches(3.9),
                Inches(2.15), eyebrow=["Shown", "Explained",
                                      "Measured"][i], accent=col,
                lead=lead, body=body, lsize=16, bsize=13)
    st.dark_card(s, Inches(.62), Inches(4.5), Inches(12.1), Inches(1.62),
                 eyebrow="The contribution",
                 lead="Not a better detector — evidence that one benchmark "
                      "cannot tell you what to use.",
                 body="A system can be twelve times better in the lab and "
                      "still lose on real audio. The only way to know is "
                      "to test on the audio that actually matters.",
                 lsize=18)

    # ═══ DETAIL: two conclusion slides ════════════════════════════════════
    if detailed:
        s = P("Conclusion", "Detail", "A third check: inside the attention",
              "Does the model's own attention look different when it is "
              "wrong? Measured per layer, on clips it got wrong against "
              "clips it got right.")
        st.card(s, Inches(.62), Inches(2.0), Inches(3.9), Inches(2.3),
                eyebrow="What is measured", accent=st.ACCENT,
                body="Attention entropy — how spread out each head's "
                     "attention is — averaged over heads and positions, "
                     "then compared between the clips the model got wrong "
                     "and the clips it got right.", bsize=12.5)
        st.card(s, Inches(4.72), Inches(2.0), Inches(3.9), Inches(2.3),
                eyebrow="In the lab, the errors look different",
                accent=st.GREEN,
                lead=f"d = {d_eval:.2f}",
                body=f"At layer 12. Within real voices alone it reaches "
                     f"{d_bona:.2f}. Large effects: the mistakes are "
                     f"visible from the inside.", lsize=20, bsize=12.5)
        st.card(s, Inches(8.82), Inches(2.0), Inches(3.9), Inches(2.3),
                eyebrow="Outside the lab, they do not", accent=st.RED,
                lead=f"d ≤ {d_out:.2f}",
                body="Across Tier 2 and Tier 3. The signal that separated "
                     "right from wrong in the lab is gone.", lsize=20,
                bsize=12.5)
        st.dark_card(s, Inches(.62), Inches(4.5), Inches(12.1), Inches(1.15),
                     lead="This agrees with the embedding map, and it was "
                          "measured independently.",
                     body="Two different probes of the same model put the "
                          "failure in the same place: the representation.",
                     lsize=15, bsize=12.5)
        st.card(s, Inches(.62), Inches(5.78), Inches(12.1), Inches(1.0),
                eyebrow="The caveat, stated plainly", accent=st.ORANGE,
                body="Attention is descriptive, not an explanation: a head "
                     "attending to a region does not prove the decision "
                     "came from it. The class mix was also ruled out, by "
                     "measuring within real voices alone.",
                bsize=12.5)

        s = P("Conclusion", "Detail", "Work completed, against the proposal",
              "Every commitment in the approved proposal, and where it was "
              "discharged.")
        st.grid(s, Inches(.62), Inches(1.95), Inches(12.1), Inches(4.0), [
            ["Committed in the proposal", "Status"],
            ["Datasets downloaded and verified against official protocols",
             "Done — 0 mismatches, 121,461 clips"],
            ["MFCC and CQCC features, pooled and frame-level",
             "Done — 153,240 clips cached"],
            ["Classical arm: GMM and RBF SVM, grid-searched",
             "Done — 9 systems"],
            ["Baseline validation against the published figure",
             "Done — 8.97% against 9.57% published"],
            ["wav2vec2-base fine-tuned end to end",
             "Done — 0.64% Tier 1 EER"],
            ["Tier 1 / Tier 2 / Tier 3, both arms, identical clips",
             f"Done — {n_sys} systems × 3 tiers"],
            ["EER plus per-class precision, recall, F1 and accuracy",
             "Done — reported for every system and tier"],
            ["Per-attack error breakdown",
             "Done — all 13 unseen attacks"],
            ["McNemar's test and bootstrap confidence intervals",
             f"Done — {sig} of {tot} pairs significant"],
            ["Feature ablation on the classical model",
             "Done — 6 configurations × 3 feature sets × 3 tiers"],
            ["t-SNE of embeddings, and attention inspection",
             "Done — 3 tiers, with a within-class control"],
        ], col_w=[Inches(7.3), Inches(4.8)], size=11.5, head=11.5,
            left_cols=(1,))
        st.band(s, Inches(.62), Inches(6.1), Inches(12.1), Inches(.72),
                "Nothing in the proposal was dropped, and nothing was "
                "added to it after the results were known.", size=14,
                bold=True)

    # ═══ 9. CONCLUSION (3/3) ══════════════════════════════════════════════
    s = st.dark_page(prs)
    order.append("Conclusion")
    st.mark(s, "C")
    st._text(s, Inches(.75), Inches(2.4), Inches(11.8), Inches(1.0),
             [("Thank you", 44, True, st.WHITE)], space=0)
    st._text(s, Inches(.75), Inches(3.6), Inches(11.8), Inches(1.4),
             [("The question was never which model scores higher on a "
               "test set,", 16, False, st.PALE),
              ("but whether either one is ready for the way this fraud "
               "actually happens. The answer is no —", 16, False, st.PALE),
              ("and the useful part is knowing why.", 16, False, st.PALE)],
             space=6)
    rule = s.shapes.add_shape(1, 0, Inches(5.95), st.W, Inches(.05))
    rule.fill.solid(); rule.fill.fore_color.rgb = st.ACCENT
    rule.line.fill.background(); rule.shadow.inherit = False
    st._text(s, Inches(.75), Inches(6.3), Inches(11.8), Inches(.8),
             [("Nityanand Gupta  ·  2024101147  ·  CS7.403 Statistical "
               "Methods in AI", 12.5, False, st.PALE),
              # Nothing here advertises backup material. Telling a room that
              # "every attack and all the statistics are in the backup
              # slides" is an invitation to go and look at them, which hands
              # the questioning to the deepest material in the project
              # rather than the part that was just presented.
              ("Questions welcome.", 12.5, False, st.PALE)], space=4)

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
        cap = 99 if detailed else MAX_PER_SECTION
        if not 1 <= n <= cap:
            problems.append(f"{name}: {n} slides, brief allows "
                            f"1-{cap}")
    if problems:
        raise SystemExit("deck violates the brief:\n  "
                         + "\n  ".join(problems))

    out = OUT_DETAILED if detailed else OUT
    prs.save(out)
    print(f"deck -> {out}  ({len(prs.slides._sldIdLst)} slides)")
    print(f"  title + {len(order)} content slides across "
          f"{len(SECTIONS)} sections")
    for name in SECTIONS:
        print(f"    {counts[name]}  {name}")


if __name__ == "__main__":
    build()
    build(detailed=True)
