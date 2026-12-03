# Final submission — When the Call Is a Clone

Nityanand Gupta · 2024101147 · CS7.403 Statistical Methods in AI, Monsoon 2026

This folder holds the deck to **present from**. Everything in it is generated
from `voice_deepfake_detection/results/*.json`, so it cannot drift from the
experiments.

| File | What it is |
|---|---|
| `Final_Presentation.pptx` | The deck — 16 slides |
| `Final_Presentation.pdf` | Same deck, exported by PowerPoint |
| `SPEAKER_NOTES.md` / `.html` / `.pdf` | What to say, per slide, with timings |
| `make_final_deck.py` | Builds the deck |

## The structure

Nine sections, one to three slides each. Challenges sits after Results rather than before it, so the run into the main finding is not interrupted — the same order the written report uses.

| # | Section | Slides |
|---|---|---|
| 1 | Motivation | 2 |
| 2 | Problem statement | 3 |
| 3 | Hypothesis | 4 |
| 4 | Dataset | 5–6 |
| 5 | Methodology | 7–8 |
| 6 | Experiments | 9–10 |
| 7 | Results | 11–13 |
| 8 | Challenges | 14 |
| 9 | Conclusion | 15–16 |

A ribbon across the top of every slide names the section, so the audience can
always see where they are in the flow.

`make_final_deck.py` **asserts** this structure against the `SECTIONS` list
before it saves. If a slide is ever added that pushes a section past three, or
puts the sections out of order, the build fails rather than quietly producing
a deck that breaks the brief.

Speaking time is about **13m25s**, which leaves room for questions.

## Rebuilding

```bash
python supporting_material/build_figures.py     # if results changed
python final/make_final_deck.py
python supporting_material/pptx_to_pdf.py final/Final_Presentation.pptx final/Final_Presentation.pdf
```

The deck imports its palette and shape helpers from
`supporting_material/make_deck.py` rather than redefining them, so the two
decks cannot drift apart visually — and more importantly, they share `disp()`
and the colour-to-model-family mapping, so they cannot disagree about which
system is which.

## The longer deck

`supporting_material/` holds the 30-slide version. It is the full record and
the backup for any number raised in questions: hyperparameter selection, the
per-attack breakdown across all 13 unseen attacks, the full McNemar matrix,
DET curves, and the score distributions behind the inverted systems.

Also worth having open during questions:

- `supporting_material/final_report.html` — every table and chart, with the
  written analysis
- `supporting_material/VIVA_QUESTIONS.md` — 58 questions with answers
- `supporting_material/THEORY_GUIDE.md` — the concepts, with no code

## The three numbers that carry the talk

```
Tier 1  lab      wav2vec2   0.64%   vs   7.91%   modern wins by 12x
Tier 2  wild     wav2vec2  19.85%   vs  18.85%   classical, by 1.0 point
Tier 3  phone    wav2vec2  28.48%   vs  33.09%   modern again
```

The ordering flips **twice**, so in-domain accuracy predicts neither later
tier. That — not a winner — is the finding.
