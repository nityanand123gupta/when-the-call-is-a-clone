# When the Call Is a Clone

**Classical vs. Deep Learning for Voice-Deepfake Detection, From the Lab to the Phone Line**

Nityanand Gupta · 2024101147 · IIIT Hyderabad
CS7.403 — Statistical Methods in AI, Monsoon 2026 · solo project

---

## The question

Every academic anti-spoofing benchmark is built on clean, lab-generated
synthetic speech. A detector that scores 99% there can still fail on a cloning
tool it has never seen, over a real phone line. This project builds a
**classical** detector and a **modern deep-learning** detector for the same
task, trains both on lab data only, and then pushes both out of that comfort
zone to see which paradigm actually holds up — and why.

## Headline results

The five strongest systems *on the lab benchmark*, and where each one lands on
real-world audio:

| System | Tier 1 — ASVspoof eval<br>(13 *unseen* attacks) | Tier 2 — In-the-Wild<br>(unknown cloning tools) |
|---|---|---|
| **wav2vec2-base** (modern, 70%) | **0.64%** | 19.85% |
| CQCC-20 frame-GMM | 7.91% | 49.21% |
| CQCC-30 frame-GMM *(baseline recipe)* | 8.97% | 54.99% |
| CQCC-30 pooled SVM | 11.51% | 88.90% |
| CQCC-20 pooled GMM *(proposal config)* | 12.27% | **18.85%** |

*Equal Error Rate; lower is better. Ranked by Tier 1, so this really is the lab
top five — including the system that ends up worst in the wild. 10 systems were
evaluated in total; the full table is in the report.*

Three things fall out of this:

1. **Modern ML wins decisively in the lab** — 0.64% against the best classical
   system's 7.91%, about twelve times better.
2. **It does not win in the wild.** wav2vec2 reaches 19.85% [19.41–20.26] where
   the proposal's own pooled GMM reaches 18.85% [18.41–19.31], 95% bootstrap.
   Those intervals only just fail to overlap, and they are marginal intervals
   on the same clips rather than a paired test — so the honest reading is
   **parity**, not a classical win. A paired test on the per-clip decisions
   belongs to a later line of the proposal timeline and is not reported here.
3. **Model family, not lab ranking, predicts behaviour in the wild.** The
   sharpest classical fitters collapse hardest: the two CQCC frame-level GMMs
   fall to chance at 49–55% and two of the three SVMs *invert* at 85–89%, calling
   cloned audio real. Mean Tier 2 EER by family — pooled GMM 24.9%, frame GMM
   46.6%, pooled SVM 74.0%. Treat this as an observed pattern rather than a
   law: across all 10 systems the rank correlation between Tier 1 EER and
   degradation is only ρ = −0.28 (p = 0.43), and wav2vec2 has by far the
   most capacity yet the second-best wild EER.

The cause is a domain cue, not a spoofing cue: in ASVspoof, genuine speech is
clean studio recording and the fakes are synthesiser output, so "clean" is a
near-perfect proxy for "real". In the wild that reverses — real audio is noisy
podcast recording and the fakes are polished TTS.

## Correctness: validated against the published baseline

The classical pipeline is checked against the official ASVspoof 2019 LA
figures, using the official frame-level GMM recipe so the comparison is
like-for-like:

| Feature | This implementation | Published | Gap |
|---|---|---|---|
| **CQCC-30** | **8.97%** | 9.57% | **−0.60 pp** |
| CQCC-20 | 7.91% | 9.57% | −1.66 pp |

CQCC-30 lands within 0.6 points of the published number. This also settles the
coefficient count: 30 (29 + the 0th) tracks the published baseline far more
closely than 20, which is evidence the official B01 system used 30.

A control experiment rules out the 4-second window as an unfair advantage.
Rebuilding the CQCC-30 GMM on **native-length audio** and scoring the same
71,237 clips gives **6.69%** against the windowed **8.97%**. The window *costs*
2.3 points rather than buying them, so it is not what puts this implementation
ahead of the published 9.57%.

*(An earlier version of this control reported the opposite. Its clip-selection
step sorted the whole index array after shuffling it, which cancels the shuffle,
so the native-length model was fit on clips in file order while the windowed
model it was compared against used a random subset — and it only covered 66% of
the eval split. The bug is fixed in `windowing_control.py` and the numbers above
come from a clean re-run on the full split. The conclusion survived; the figures
moved a long way.)*

---

## Running it

```bash
pip install -r requirements.txt          # see the note about CUDA PyTorch
                                         # building the deck/report also needs
                                         # ../supporting_material/requirements.txt
python run_all.py --list                 # show stages and what is cached
python run_all.py                        # reproduce everything, skipping caches
```

`run_all.py` runs each stage as its own subprocess and skips anything already
computed. From scratch it takes roughly 1h 45m on the development machine
(RTX 5060 8 GB, 20 cores, 16 GB RAM) and writes ~18 GB of cached features.

**Datasets download automatically** from public sources — no access request
needed. ASVspoof 2019 LA audio comes from a HuggingFace parquet mirror because
the Edinburgh origin server serves at ~0.08 MB/s; `src/verify_mirror.py`
checks the mirror clip-by-clip against the **official protocol files**
(0 mismatches across 121,461 clips), and labels are always read from those
protocols, never from the mirror.

### Reading it instead

The five notebooks in `notebooks/` are the intended entry point. Run them in
order, or just read them — each explains what it calls and why.

| Notebook | Contents |
|---|---|
| `01_setup_and_data` | environment, dataset verification, waveforms and spectrograms |
| `02_feature_extraction` | why CQCC needs a *variable*-Q transform; the fused-matrix optimisation; MFCC vs CQCC |
| `03_classical_models` | both classical experiments and the baseline validation |
| `04_wav2vec2_finetuning` | fine-tuning, then Tier 1 and Tier 2 scoring |
| `05_results_and_analysis` | the comparison, the collapse, the explanation |

Notebooks 03 and 04 reuse cached models by default (`RERUN` / `RETRAIN` flags
at the top force a fresh run), so reading through all five end-to-end costs
about 20 minutes rather than two hours.

> **Why `src/*.py` exists alongside the notebooks.** Windows offers only the
> `spawn` multiprocessing start method, so parallel workers re-import their
> target function by module path. A function defined in a notebook cell lives
> in the kernel's `__main__` and cannot be imported that way. Feature
> extraction runs 16 worker processes (a 5× speedup, 35 min instead of 2.7 h),
> so its worker code has to live in an importable file. The notebooks are the
> interface; `src/` is the library they call.

---

## Layout

```
├── README.md                     you are here — the only README
├── run_all.py                    one-command reproduction
├── requirements.txt
│
├── notebooks/                    01–05, the intended entry point
│   ├── 01_setup_and_data.ipynb
│   ├── 02_feature_extraction.ipynb
│   ├── 03_classical_models.ipynb
│   ├── 04_wav2vec2_finetuning.ipynb
│   └── 05_results_and_analysis.ipynb
│
├── src/                          the library the notebooks call
│   │   ── nouns: imported, not run ──
│   ├── config.py                 all paths and constants
│   ├── data.py                   audio loading + the shared 4-second window
│   ├── cqcc.py                   Constant-Q Cepstral Coefficients
│   ├── features.py               MFCC / CQCC extraction
│   ├── gmm.py                    Gaussian Mixture Model, EM on the GPU
│   ├── metrics.py                EER + bootstrap confidence intervals
│   │   ── verbs: run in this order ──
│   ├── verify_mirror.py          check downloaded audio against the protocol
│   ├── verify_data.py            check environment + datasets are ready
│   ├── classical.py              the classical 30% arm
│   ├── wav2vec2.py               the modern 70% arm
│   └── windowing_control.py      does the 4-second window flatter us?
│
├── proposal/proposal.pdf         the approved research proposal
├── reference/CQCC/               attribution for the ported CQCC algorithm
├── data/                         datasets + feature cache (gitignored, ~18 GB)
├── checkpoints/                  trained models (gitignored)
└── results/                      per-clip scores and JSON results
```

### The repository has two top-level folders

`ENDSEM/` splits the research from everything built *about* the research:

```
ENDSEM/
├── voice_deepfake_detection/     <- this folder: the project itself
└── supporting_material/          <- scripts and documents built about it
    ├── make_report.py            build final_report.html + final_summary.md
    ├── make_deck.py              build the 30-slide deck
    ├── build_figures.py          regenerate the deck's figures from results/
    ├── pptx_to_pdf.py            export the deck to PDF
    ├── render_docs.py            render the .md documents to HTML + PDF
    ├── build_notebooks.py        regenerate notebooks/ from source
    ├── execute_notebooks.py      run them in place so they carry outputs
    ├── final_presentation.pptx / .pdf
    ├── THEORY_GUIDE.md / VIVA_QUESTIONS.md / .html / .pdf
    ├── PRESENTATION_NOTES.md / .html / .pdf
    ├── APPROVED_REQUIREMENTS.md  the binding scope agreement
    └── proposal_video/           script and slides for the proposal video
```

Nothing in `supporting_material/` is part of the research. It reads from
`voice_deepfake_detection/results/` and writes presentation artefacts. The
project runs without it; `run_all.py` only reaches across for the final
report-building stage.

**Naming rule:** files named after *things* (`config`, `data`, `features`) are
the library — other code imports them. Files named after *actions*
(`verify_`, `run_`, `make_`, `build_`) are scripts you run.

**Start with `supporting_material/final_report.html`** — every tier, the
ablation, the paired tests and the written analysis in one self-contained
page.

The mid-evaluation report it replaces is not kept in the working tree. It was
last regenerated on 2026-11-24, by which point Tier 3, the paired tests, the
ablation, t-SNE and the attention inspection had all been run — so the file
carried a recent date while still listing those five as *Not started*. A stale
document that looks current is worse than no document. The version actually
submitted at the mid-evaluation is in git history:

```bash
git log --oneline -- supporting_material/mid_eval_report.html
git show <commit>:supporting_material/mid_eval_report.html > /tmp/mid_eval.html
```

---

## A tour of `src/`

### The library (nouns)

**`config.py`** — every path and constant in one place: where data lives, where
results go, and the two numbers everything depends on — **16 kHz** sample rate
and a **4-second** clip. Changing the window is a one-line edit here.

**`data.py`** — the most important file for understanding the experiment. It
loads audio from either source (ASVspoof clips are embedded FLAC inside parquet;
In-the-Wild clips are `.wav` on disk) and `fix_length()` forces every clip to
exactly 4 seconds — repeat-padded if short, cropped if long (randomly while
training, centred at evaluation so scores repeat). **That function is why the
comparison is fair:** both arms call it, so they see byte-identical audio. It
also enforces one rule strictly — labels always come from the official ASVspoof
protocol files, never from the audio mirror. A mirror can give us sound; it is
never allowed to give us ground truth.

**`cqcc.py`** — a port of the official EURECOM implementation. The detail that
matters: it is **not** a plain constant-Q transform. It uses a *variable*-Q
transform with a bandwidth offset γ, and without that offset the lowest filter
would be 8.8 seconds long — impossible on a 4-second clip. That one parameter
is what makes CQCC computable here at all.

**`features.py`** — waveforms to feature vectors, extracted in parallel across
CPU cores. Three sets: `mfcc`, `cqcc20`, `cqcc30` — the two CQCC counts exist
because the published baseline write-up and the released code disagree about
which was used. Two shapes per clip: **pooled** (one vector per clip, the
proposal's configuration) and **frames** (one vector per 10 ms, what the
official baseline uses and the only form that reproduces the published number).

**`gmm.py`** — ordinary EM for a diagonal-covariance GMM, in PyTorch so it runs
on the GPU. The baseline needs 512 components over millions of frames: hours in
scikit-learn, seconds here. Same algorithm, different hardware. Run it directly
to watch it recover a known synthetic mixture.

**`metrics.py`** — **EER** implemented exactly as the official ASVspoof package
does, so our numbers are directly comparable to published ones; that
comparability is the whole point. Plus **bootstrap confidence intervals** on
every Tier 2 result, and **McNemar's paired test** for comparing two systems on
the same clips. Run the file directly for its EER sanity checks.

The per-attack breakdown and the paired tests are both run and reported:
`src/analysis.py` writes them to `results/analysis_results.json` — accuracy on
all 13 unseen eval attacks for 10 systems, and McNemar over 15 system pairs at
Tier 2 and again at Tier 3.

### The pipeline (verbs, in order)

1. **`verify_mirror.py`** — we download ASVspoof audio from a mirror because the
   origin server is extremely slow. A mirror is only safe if you check it, so
   this compares **every clip** against the official protocol: file IDs, labels,
   attack IDs. Result: 0 mismatches across 121,461 clips.
2. **`verify_data.py`** — checks environment, GPU, both datasets, the shared
   preprocessing path and the EER metric. If any check fails, stop.
3. **`features.py --extract`** — all four splits (153,240 clips, ~35 min,
   ~18 GB). Safe to re-run; anything cached is skipped.
4. **`classical.py`** — the classical 30% arm, both experiments (see
   *Experimental design* below).
5. **`wav2vec2.py`** — the modern 70% arm. Audio streams in blocks rather than
   loading whole, because one split can be 4.4 GB and will not fit alongside the
   model on a 16 GB machine.
6. **`windowing_control.py`** — a control: both frame-level CQCC GMMs beat their
   published figure, so this rebuilds one on **native-length** audio to test
   whether the 4-second window was flattering us. It wasn't — without the window
   the EER *improves* to 6.69% from 8.97%, so the window is a cost, not a cheat.

The HTML report is built separately by `supporting_material/make_report.py`,
which is not part of the research pipeline.


### Reading order, if you want to understand it properly

`config.py` → `data.py` (the fair-comparison argument lives here) →
`metrics.py` (understand EER before looking at any result) → `cqcc.py` (the most
interesting algorithm here) → `classical.py` → `wav2vec2.py`.

For the theory — what a cepstrum is, why EER rather than accuracy, how EM works,
what shortcut learning means — see `supporting_material/THEORY_GUIDE.md`, written to be
read on its own without code.

---

## Experimental design

Both paradigms consume audio through the *same* `data.fix_length`: 16 kHz
mono, exactly 4 seconds, repeat-padded if short and cropped if long (randomly
during training, centred at evaluation). Byte-identical input is what makes
the central comparison fair rather than merely parallel.

**Classical (30%)** — two experiments, because the proposal asks for two
things that differ:

* *Proposal configuration (primary):* clip-level mean/std pooled MFCC and
  CQCC into a pair of GMMs scored by likelihood ratio, and an RBF SVM tuned
  by grid search.
* *Official baseline recipe (validation):* frame-level features into a pair
  of 512-component diagonal GMMs. This is the system the published numbers
  come from, so it is the only configuration that can honestly validate the
  implementation. 512 components cannot be fitted to 2,580 pooled vectors —
  running only the pooled version would have made a correct implementation
  look like a failed validation.

**Modern (70%)** — `wav2vec2-base` (94.4M parameters) fine-tuned end-to-end,
linear head on mean-pooled hidden states, learning rate 1e-5 with linear
warmup, class-weighted loss for the 9:1 imbalance.

**Metrics** — Equal Error Rate computed with the *official* ASVspoof
algorithm (not scikit-learn's ROC) so the numbers are comparable to published
work; plus per-class precision/recall/F1 and bootstrap confidence intervals
on every Tier 2 and Tier 3 result. **McNemar's paired test** compares two
systems on the clips they both saw, which is the right instrument when the
score sets are not independent; `src/analysis.py` runs it across system pairs
on Tier 2 and Tier 3 and writes the outcome to `results/analysis_results.json`.

A p-value there is never quoted on its own. At n = 31,779 almost any
consistent difference clears p < 0.05, so significance establishes the
*direction* and says nothing about the *size*; both travel together.

## Scope

This repository now covers the **whole approved proposal timeline**: both
datasets verified, MFCC/CQCC extraction, the classical GMM/SVM baseline
validated against the published figure, wav2vec2 fine-tuned, all three
evaluation tiers scored, plus McNemar significance testing, the feature
ablation, t-SNE of the embeddings and attention inspection.

**Tier 3 — the telephone channel.** The same In-the-Wild clips band-limited to
300–3400 Hz, resampled to 8 kHz, put through an 8-bit G.711 mu-law round trip
and returned to 16 kHz, so the only variable against Tier 2 is the channel.
Measured on a real clip the passband survives at −0.3 dB while everything above
4 kHz drops by about 25 dB — and that upper band is where vocoder artifacts
concentrate. The proposal predicted CQCC would suffer most for exactly that
reason, and it does: the two CQCC frame-level GMMs, the strongest classical
systems in the lab, are the worst two at Tier 3.

Read the Tier 3 column with one caution. A system already **inverted** at
Tier 2 can appear to improve when the channel is added — the two CQCC SVMs go
from 85–89% to 33–36%. That is not recovery. An inverted detector is wrong
with confidence, and destroying its signal moves it back toward chance from the
far side. Only a move *toward* a low EER from below 50% is an improvement.

## Credits

* **ASVspoof 2019** — Todisco et al., Interspeech 2019. Audio via the
  [`Bisher/ASVspoof_2019_LA`](https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA)
  mirror, verified against the official protocols.
* **In-the-Wild** — Müller et al., Interspeech 2022.
* **CQCC** — Todisco, Delgado & Evans, Odyssey 2016. `reference/CQCC/` holds
  the official EURECOM implementation this port follows; it is licensed
  CC BY-NC-SA 4.0 and is included for verification and attribution only.
* **wav2vec 2.0** — Baevski et al., NeurIPS 2020.
