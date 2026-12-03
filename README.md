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
task, trains both on lab data only, and then evaluates both unmodified at three
increasing levels of realism — to see which paradigm holds up, and why.

The written analysis is in **`project_report/2024101147_Nityanand_Gupta_Report.pdf`**.
The slides are in **`presentation/`**.

## The three tiers

Both arms are trained only on ASVspoof 2019 LA, then evaluated without
modification on identical clips:

| Tier | What it is | Clips |
|---|---|---|
| **1 — lab** | ASVspoof 2019 LA eval, 13 *unseen* attacks (A07–A19) | 71,237 |
| **2 — wild** | In-the-Wild: real audio, unknown cloning tools | 31,779 |
| **3 — phone** | the same Tier 2 clips through a simulated G.711 line | 31,779 |

Tier 3 differs from Tier 2 by the channel and nothing else — same clips, same
speakers, same cloning tools — so the degradation is attributable.

## Headline result: the ranking reverses twice

| | Tier 1 — lab | Tier 2 — wild | Tier 3 — phone |
|---|---|---|---|
| **wav2vec2-base** | **0.64%** | 19.85% | **28.48%** |
| best classical | 7.91% | **18.85%** | 33.09% |

*Equal Error Rate; lower is better. The best classical system is a different
system at each tier. All ten systems are tabulated in the report.*

1. **Modern ML wins decisively in the lab** — 0.64% against 7.91%, about twelve
   times lower error.
2. **It loses in the wild** — 19.85% [19.41, 20.26] against the pooled CQCC-20
   GMM's 18.85% [18.41, 19.31]. McNemar confirms the classical system is ahead
   (p = 2.4 × 10⁻³), but by only 0.95 accuracy points.
3. **It wins again over the phone line** — 28.48% against 33.09%, while the
   Tier 2 champion collapses to 57.77%, worse than chance.

In-domain accuracy therefore predicts neither out-of-domain tier. That, rather
than a winner, is the finding.

**Why it happens.** A feature ablation supplies the mechanism. For CQCC the
standard-deviation block looks nearly redundant in the lab yet carries the
out-of-domain robustness: removing it costs 3.4 and 1.1 points at Tier 1 but
18.1 and 32.8 at Tier 2. And at Tier 3 the static cepstral coefficients are
actively harmful — keeping only the derivatives takes CQCC-20 from an inverted
57.77% down to 37.90%. Static coefficients encode the spectral envelope, which
is exactly what a band-limited channel destroys.

**Reading the Tier 3 column.** A system already *inverted* at Tier 2 can appear
to improve when the channel is added — the two CQCC SVMs go from 85–89% to
33–36%. That is not recovery. An inverted detector is wrong with confidence,
and destroying its signal walks it back toward chance from the far side. Only a
move toward a low EER from *below* 50% is an improvement.

## Correctness: validated against the published baseline

The classical pipeline is checked against the official ASVspoof 2019 LA
figures, using the official frame-level GMM recipe so the comparison is
like-for-like:

| Feature | This implementation | Published | Gap |
|---|---|---|---|
| **CQCC-30** | **8.97%** | 9.57% | **−0.60 pp** |
| CQCC-20 | 7.91% | 9.57% | −1.66 pp |

A control experiment rules out the 4-second window as an unfair advantage.
Rebuilding the CQCC-30 GMM on **native-length audio** and scoring the same
71,237 clips gives **6.69%** against the windowed **8.97%**. The window *costs*
2.3 points rather than buying them, so it is not what puts this implementation
ahead of the published figure.

---

## Running it

```bash
pip install -r requirements.txt          # see the note about CUDA PyTorch
python run_all.py --list                 # show stages and what is cached
python run_all.py                        # reproduce everything, skipping caches
```

`run_all.py` runs each stage as its own subprocess and skips anything already
computed. From scratch it takes roughly 1h 45m on the development machine
(RTX 5060 8 GB, 20 cores, 16 GB RAM) and writes ~18 GB of cached features.

**Trained checkpoints** are published as the
[`v1.0` release](https://github.com/nityanand123gupta/when-the-call-is-a-clone/releases/tag/v1.0)
rather than committed, because the fine-tuned `wav2vec2` model alone is 360 MB.
Download them into `checkpoints/` to score without retraining. They are not
required to check the report: every per-clip score array is committed under
`results/`, so every statistic in the report recomputes without them.

**Datasets download automatically** from public sources — no access request
needed. ASVspoof 2019 LA audio comes from a HuggingFace parquet mirror because
the Edinburgh origin server serves at ~0.08 MB/s; `src/verify_mirror.py` checks
the mirror clip-by-clip against the **official protocol files** (0 mismatches
across 121,461 clips), and labels are always read from those protocols, never
from the mirror.

### Reading it instead

The five notebooks in `notebooks/` are the intended entry point. Run them in
order, or just read them — each explains what it calls and why.

| Notebook | Contents |
|---|---|
| `01_setup_and_data` | environment, dataset verification, waveforms and spectrograms |
| `02_feature_extraction` | why CQCC needs a *variable*-Q transform; the fused-matrix optimisation; MFCC vs CQCC |
| `03_classical_models` | both classical experiments and the baseline validation |
| `04_wav2vec2_finetuning` | fine-tuning, then scoring every tier |
| `05_results_and_analysis` | the comparison, the reversals, the explanation |

Notebooks 03 and 04 reuse cached models by default (`RERUN` / `RETRAIN` flags at
the top force a fresh run), so reading through all five end-to-end costs about
20 minutes rather than two hours.

> **Why `src/*.py` exists alongside the notebooks.** Windows offers only the
> `spawn` multiprocessing start method, so parallel workers re-import their
> target function by module path. A function defined in a notebook cell lives in
> the kernel's `__main__` and cannot be imported that way. Feature extraction
> runs 16 worker processes (a 5× speedup, 35 min instead of 2.7 h), so its
> worker code has to live in an importable file. The notebooks are the
> interface; `src/` is the library they call.

---

## Layout

```
├── README.md                     you are here
├── run_all.py                    one-command reproduction
├── requirements.txt
│
├── project_report/               the written report
│   ├── 2024101147_Nityanand_Gupta_Report.pdf
│   ├── 2024101147_Nityanand_Gupta_Report.tex
│   └── figures/
│
├── presentation/                 final and mid-evaluation decks
│
├── notebooks/                    01–05, the intended entry point
│
├── src/                          the library the notebooks call
│   │   ── nouns: imported, not run ──
│   ├── config.py                 all paths and constants
│   ├── data.py                   audio loading + the shared 4-second window
│   ├── cqcc.py                   Constant-Q Cepstral Coefficients
│   ├── features.py               MFCC / CQCC extraction
│   ├── gmm.py                    Gaussian Mixture Model, EM on the GPU
│   ├── metrics.py                EER, bootstrap intervals, McNemar
│   │   ── verbs: run in this order ──
│   ├── verify_mirror.py          check downloaded audio against the protocol
│   ├── verify_data.py            check environment + datasets are ready
│   ├── classical.py              the classical arm
│   ├── wav2vec2.py               the modern arm
│   ├── windowing_control.py      does the 4-second window flatter us?
│   ├── telephony.py              the Tier 3 channel simulation
│   ├── hyperparams.py            the dev-set grid searches
│   ├── analysis.py               per-attack breakdown + McNemar
│   ├── ablation.py               feature-block ablation
│   ├── tsne_embeddings.py        t-SNE of the wav2vec2 embeddings
│   └── attention.py              attention entropy on misclassified clips
│
├── project_proposal/proposal.pdf the approved research proposal
├── data/                         datasets + feature cache (gitignored, ~48 GB)
├── checkpoints/                  trained models (not in the tree — see below)
└── results/                      per-clip scores and JSON results
```

**Naming rule:** files named after *things* (`config`, `data`, `features`) are
the library — other code imports them. Files named after *actions* (`verify_`,
`run_`) are scripts you run.

---

## A tour of `src/`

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
would be 8.8 seconds long — impossible on a 4-second clip. That one parameter is
what makes CQCC computable here at all.

**`features.py`** — waveforms to feature vectors, extracted in parallel across
CPU cores. Three sets: `mfcc`, `cqcc20`, `cqcc30` — the two CQCC counts exist
because the published baseline write-up and the released code disagree about
which was used. Two shapes per clip: **pooled** (one vector per clip, the
proposal's configuration) and **frames** (one vector per hop — 10 ms for MFCC,
16 ms for CQCC — which is what the official baseline uses and the only form that
reproduces the published number).

**`gmm.py`** — ordinary EM for a diagonal-covariance GMM, in PyTorch so it runs
on the GPU. The baseline needs 512 components over millions of frames: hours in
scikit-learn, seconds here. Same algorithm, different hardware.

**`metrics.py`** — **EER** implemented exactly as the official ASVspoof package
does, so the numbers are directly comparable to published ones. Plus
**bootstrap confidence intervals** and **McNemar's paired test** for comparing
two systems on the same clips.

**`analysis.py`** — writes `results/analysis_results.json`: accuracy on all 13
unseen eval attacks for 10 systems, and McNemar over 15 system pairs at **each
of the three tiers** — 45 comparisons in total, all significant.

A p-value is never quoted on its own. At n = 71,237 even a 0.36 accuracy-point
gap clears p < 0.001, so significance establishes the *direction* and says
nothing about the *size*; both travel together.

---

## Experimental design

Both paradigms consume audio through the *same* `data.fix_length`: 16 kHz mono,
exactly 4 seconds, repeat-padded if short and cropped if long (randomly during
training, centred at evaluation). Byte-identical input is what makes the central
comparison fair rather than merely parallel.

**Classical** — two experiments, because the proposal asks for two things that
differ:

* *Proposal configuration (primary):* clip-level mean/std pooled MFCC and CQCC
  into a pair of GMMs scored by likelihood ratio, and an RBF SVM tuned by grid
  search on the development split.
* *Official baseline recipe (validation):* frame-level features into a pair of
  512-component diagonal GMMs. This is the system the published numbers come
  from, so it is the only configuration that can honestly validate the
  implementation. 512 components cannot be fitted to 2,580 pooled vectors —
  running only the pooled version would have made a correct implementation look
  like a failed validation.

**Modern** — `wav2vec2-base` (94.4M parameters) fine-tuned as a binary
classifier: a linear head on mean-pooled encoder hidden states, learning rate
1e-5 with linear warmup. As is standard for this model the raw-waveform CNN
front end is held frozen and the transformer encoder and head are trained;
freezing it avoids destabilising generic low-level filters on 25k clips.

**Tier 3 — the telephone channel.** The same In-the-Wild clips band-limited to
300–3400 Hz, resampled to 8 kHz, put through an 8-bit G.711 mu-law round trip
and returned to 16 kHz. Measured on a real clip the passband survives at
−0.3 dB while the 4–8 kHz band drops by 24.8 dB — and that upper band is where
vocoder artifacts concentrate.

## Scope

This repository covers the **whole approved proposal timeline**: both datasets
verified, MFCC/CQCC extraction, the classical GMM/SVM baseline validated against
the published figure, wav2vec2 fine-tuned, all three evaluation tiers scored,
plus McNemar significance testing at every tier, bootstrap confidence intervals,
the per-attack breakdown, the feature ablation, t-SNE of the embeddings and
attention inspection.

## Credits

* **ASVspoof 2019** — Todisco et al., Interspeech 2019. Audio via the
  [`Bisher/ASVspoof_2019_LA`](https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA)
  mirror, verified against the official protocols.
* **In-the-Wild** — Müller et al., Interspeech 2022.
* **CQCC** — `src/cqcc.py` is an independent port of the official CQCC
  implementation shipped with the ASVspoof challenge baselines, by
  **Massimiliano Todisco, Héctor Delgado and Nicholas Evans (EURECOM, France)**,
  released under **CC BY-NC-SA 4.0**. No EURECOM source is redistributed here.
  Source: <https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-CQCC-GMM/python/CQCC>
  Cite: M. Todisco, H. Delgado and N. Evans, "A New Feature for Automatic
  Speaker Verification Anti-Spoofing: Constant Q Cepstral Coefficients,"
  *Proc. Odyssey*, 2016. The three points where this port deviates from the
  reference — `librosa.vqt` in place of the MATLAB CQT toolbox, real spline
  interpolation for the geometric→linear resampling, and fusing the resampling
  and DCT into one matrix — are documented in the `src/cqcc.py` docstring.
* **wav2vec 2.0** — Baevski et al., NeurIPS 2020.
