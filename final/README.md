# Final submission — When the Call Is a Clone

Nityanand Gupta · 2024101147 · CS7.403 Statistical Methods in AI, Monsoon 2026

This folder holds the deck to **present from**, and the two documents that go
with it. Every number on every slide is read from
`voice_deepfake_detection/results/*.json` at build time, and checked again
after the build, so the deck cannot drift from the experiments.

| File | What it is |
|---|---|
| `Final_Presentation.pptx` | **The deck to present from** — 17 slides |
| `Final_Presentation.pdf` | Same deck, exported |
| `Detailed_Deck.pptx` / `.pdf` | 30 slides: all 17 above, unchanged, plus 13 detail slides |
| **`SLIDE_GUIDE.md`** | **Read this to understand the project.** Per slide: what is on it, where every number came from, the choice made and what it cost, and the likely follow-up question |
| `SPEAKER_NOTES.md` | What to say out loud, per slide, with timings |
| `make_final_deck.py` | Builds the deck (content only) |
| `style.py` | Draws the slides — palette, cards, bands, tables |
| `deck_figures.py` | Renders the figures at presentation size |
| `verify_deck.py` | Checks both decks: numbers, terms, register, and the lock |
| `deck.lock.json` | **The lock** — a content fingerprint of both decks |

## How the deck is weighted

Roughly **80%** of it is the core comparison — the data, the two methods, the
settings, the full grid, and the Tier 1 and Tier 2 results. Roughly **20%** is
what came after: the phone-line tier and the explanation of why the scores
fall.

An earlier draft gave the phone line a slide of its own while Tiers 1 and 2
had none. To an examiner who does not remember the mid-evaluation, that makes
the newest work look like the whole project.

| # | Section | Slides |
|---|---|---|
| 1 | Motivation | 2–3 |
| 2 | Problem statement | 4 |
| 3 | Hypothesis | 5 |
| 4 | Dataset | 6 |
| 5 | Methodology | 7–9 |
| 6 | Experiments | 10–11 |
| 7 | Results | 12–14 |
| 8 | Challenges | 15 |
| 9 | Conclusion | 16–18 |

`make_final_deck.py` **asserts** this structure before it saves: nine sections
in this order, one to three slides each. A slide added later that pushes a
section past three fails the build rather than quietly breaking the brief.

## The two decks

`Final_Presentation` is the one to stand up with. `Detailed_Deck` is the same
eighteen slides — identical, not rewritten — with twelve more placed in their
own sections:

| Section | Added |
|---|---|
| Dataset | The phone line, step by step |
| Methodology | Why these two feature sets · CQCC needs its variable-Q form · Why EER, and not accuracy |
| Experiments | The GMM search, every cell · The SVM search, every cell |
| Results | All 10 systems, every number · Per-class precision, recall and F1 · Per-attack breakdown, all 13 unseen attacks · The full ablation, all three feature sets |
| Conclusion | A third check: inside the attention · Work completed, against the proposal |

Both come out of `make_final_deck.py`: `build()` and `build(detailed=True)`.
The detail slides sit in `if detailed:` blocks *between* the existing ones,
so the eighteen cannot drift between the two decks — and a text diff against
the previous commit confirms all eighteen are byte-identical.

Use the detailed deck to answer a question by turning to a slide, rather than
by talking around it.

## What is deliberately off the presentation deck

Real, finished work that cannot be defended in one or two spoken sentences:
the attention-pattern analysis, the per-attack breakdown, and the constant-Q
derivation behind the CQCC fix. All of it is on a slide in `Detailed_Deck`,
and in the report, where it can answer a question rather than be presented
cold.

The closing slide does **not** advertise that backup material. Telling a room
that everything is in the backup slides is an invitation to go and look at it.

## Register

The slides describe the work rather than narrate it: "the drop is measured
rather than repaired", not "we measure the damage, we do not repair it". No
first person appears on any slide in either deck, and `verify_deck.py`
enforces that — it is easy to undo by accident in a later edit.

Plain vocabulary, but complete sentences. Simple is not the same as clipped.

## Design

An off-white canvas, a thin accent strip, a small coloured eyebrow over a
large black headline, and content in white cards with a soft shadow.
Emphasis is a soft accent wash with a bar down the left edge — never a dark
slab, which reads as a hole in the page and is heavy on a projector. A
hairline rule and a page number close every slide.

All of that lives in `style.py`. `make_final_deck.py` holds only content, so
a change to the look cannot change a fact and vice versa.

## Why the figures are rendered twice

The shared figures in `supporting_material/figures/` are drawn for a page —
`three_tiers.png` is 11.8in wide, `tsne_embeddings.png` is 16.2in. A slide
gives them a third of that, so python-pptx scales them down and every label
scales with them: an 8.5pt axis label became 5pt, a panel title 2.8pt. That is
decoration, not information.

`deck_figures.py` re-renders them **at the size the slide gives them**, so a
matplotlib fontsize of 11 is 11pt on the slide. Same cached results, same
colours, same ordering:

| Figure | Slide | What changed |
|---|---|---|
| `pipeline_deck.png` | 7 | 11.5pt headings instead of 6.6pt; plain words in the boxes |
| `inversion_deck.png` | 8 | In-figure legend dropped — the slide names the colours |
| `sweep_deck.png` | 9 | GMM panel only; the SVM heat-map needs a spoken caveat |
| `validation_deck.png` | 11 | Larger type |
| `dumbbell_deck.png` | 12 | Feature names spelled as the slides spell them |
| `three_tiers_deck.png` | 13 | Family legend outside the axes, not ten 5pt labels inside |
| `confusion_deck.png` | 14 | wav2vec2 at all three tiers, recomputed from saved scores |
| `tsne_deck.png` | 16 | All in-figure text removed; the slide labels the tiers |

Display sizes live in `deck_figures.py` (`THREE_TIERS_IN`, `TSNE_IN`, …) and
the `pic()` calls read them, so the 1:1 relationship cannot be broken by
editing one side only.

## The deck is locked

`deck.lock.json` holds a SHA-256 fingerprint of every slide's text in both
decks. `verify_deck.py` compares the built decks against it and names any
slide whose wording has changed.

```
Final_Presentation.pptx: matches the lock (17 slides, 1aa585c92c56)
Detailed_Deck.pptx:      matches the lock (30 slides, 8820e46e0cbd)
```

Re-locking is deliberate and explicit:

```bash
python final/verify_deck.py --relock
```

The lock covers what the deck **says**, not how it looks, because that is
what must not change silently once the deck is final.

## Verification

```bash
python final/verify_deck.py
```

Extracts **every number** from the finished `.pptx` and checks it against
`results/*.json`, or against an explicitly listed external source (the FBI
report figures, the published baseline, dataset sizes). Currently **197/197** on the
presentation deck and **597/597** on the detailed deck. It also checks that
no short form is used before the slide that spells it out.

This is not decoration. It caught "each clip becomes 120 numbers" — true for
MFCC and CQCC-20, wrong for CQCC-30, which pools to 180.

## Rebuilding

```bash
python final/make_final_deck.py      # also rebuilds the figures
python final/verify_deck.py          # every number, against the results
python supporting_material/pptx_to_pdf.py \
       final/Final_Presentation.pptx final/Final_Presentation.pdf
```

## The three numbers that carry the talk

```
Tier 1  lab          wav2vec2   0.64%   vs   7.91%   deep wins by 12x
Tier 2  real world   wav2vec2  19.85%   vs  18.85%   classical, by 1.0 point
Tier 3  phone line   wav2vec2  28.48%   vs  33.09%   deep again
```

The ordering flips **twice**, so a lab score predicts neither later tier.
That — not a winner — is the finding.
