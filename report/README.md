# Project report — LaTeX source

**`report.pdf` is the submission.** 7 pages: ~6.5 of body plus references on
the last page, against a limit of 8 excluding references. Single column,
`article` class, 10pt, A4.

| File | What it is |
|---|---|
| `report.tex` | The source |
| `report.pdf` | Compiled output — this is what gets submitted |
| `figures/` | `pipeline.png`, `three_tiers.png`, `tsne_embeddings.png` |

## Structure

| § | Section | Covers the brief's |
|---|---|---|
| 1 | Introduction and objectives | *project objectives* |
| 2 | Data and the three-tier protocol | |
| 3 | Methodology | *methodology* |
| 4 | Implementation and validation | *implementation* |
| 5 | Results | *results* |
| 6 | Challenges encountered | *challenges encountered* |
| 7 | Progress against the approved proposal | *progress achieved to date* |
| 8 | Discussion, limitations and conclusion | |

## Rebuilding

No LaTeX is installed on this machine. Either:

**Overleaf** — upload `report.tex` and the `figures/` folder, set the compiler
to pdfLaTeX, compile. Nothing in the source needs a non-standard package:
`geometry`, `graphicx`, `booktabs`, `amsmath`, `xcolor`, `caption`,
`subcaption`, `hyperref`, `titlesec`, `enumitem`, `microtype`.

**Tectonic** — a single binary that downloads only the packages it needs, which
is what produced the committed PDF:

```bash
# https://github.com/tectonic-typesetting/tectonic/releases
tectonic -X compile report.tex
```

## Verification

Every number in the PDF was checked against
`voice_deepfake_detection/results/*.json` by extracting the PDF text and
searching for each value verbatim — **88/88 found**, including all 30 EERs in
the main table, all 54 ablation cells, the windowing control, and the attention
effect sizes. If you edit a result, re-run that check rather than trusting the
prose.
