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

| System | Tier 1 — ASVspoof eval<br>(13 *unseen* attacks) | Tier 2 — In-the-Wild<br>(unknown cloning tools) |
|---|---|---|
| **wav2vec2-base** (modern, 70%) | **0.64%** | 19.85% |
| CQCC-20 frame-GMM | 7.91% | 49.21% |
| CQCC-30 frame-GMM *(baseline recipe)* | 8.97% | 54.99% |
| CQCC-20 pooled GMM *(proposal config)* | 12.27% | **18.85%** |
| CQCC-20 pooled SVM | 12.51% | 85.23% |

*Equal Error Rate; lower is better. 10 systems were evaluated in total.*

Three things fall out of this:

1. **Modern ML wins decisively in the lab** — 0.64% against the best classical
   system's 7.91%, about twelve times better.
2. **It does not win in the wild.** wav2vec2 reaches 19.85% [19.41–20.26] where
   the proposal's own pooled GMM reaches 18.85% [18.41–19.31], 95% bootstrap.
   Those intervals only just fail to overlap, and they are marginal intervals
   on the same clips rather than a paired test — so the honest reading is
   **parity**, not a classical win. A paired test on the per-clip decisions
   (McNemar) is scheduled for the final evaluation.
3. **Model family, not lab ranking, predicts behaviour in the wild.** The
   sharpest classical fitters collapse hardest: the frame-level GMMs fall to
   chance at 49–55% and two of the three SVMs *invert* at 85–89% EER, calling
   cloned audio real. Mean Tier 2 EER by family — pooled GMM 24.9%, frame GMM
   46.6%, pooled SVM 74.0%. Treat this as an observed pattern rather than a
   law: across all 10 systems the rank correlation between in-domain strength
   and degradation is only ρ = −0.28 (p = 0.43), and wav2vec2 has by far the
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
Rebuilding the CQCC-30 GMM on **native-length audio**, scored on identical
clips, gives **15.50%** against the windowed **8.95%** — removing the window
makes results *worse*, so the close match to 9.57% is genuine.

---

## Running it

```bash
pip install -r requirements.txt          # see the note about CUDA PyTorch
python run_all.py --list                 # show stages and what is cached
python run_all.py                        # reproduce everything, skipping caches
```

`run_all.py` runs each stage as its own subprocess and skips anything already
computed. From scratch it takes roughly 1h 45m on the development machine
(RTX 5060 8 GB, 20 cores, 16 GB RAM) and writes ~28 GB of cached features.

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
| `02_features` | why CQCC needs a *variable*-Q transform; the fused-matrix optimisation; MFCC vs CQCC |
| `03_classical` | both classical experiments and the baseline validation |
| `04_modern_wav2vec2` | fine-tuning, then Tier 1 and Tier 2 scoring |
| `05_results` | the comparison, the collapse, the explanation |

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
├── README.md                 you are here
├── run_all.py                one-command reproduction
├── requirements.txt
├── build_notebooks.py        regenerates notebooks/ from source
├── proposal/                 the approved proposal + its binding requirements
├── notebooks/                01–05, the intended entry point
├── src/                      see src/README.md for a guided tour
│   │
│   │   ── the library (nouns) — imported, not run ──
│   ├── config.py                  all paths and constants
│   ├── data.py                    audio loading + the shared 4-second window
│   ├── cqcc.py                    Constant-Q Cepstral Coefficients
│   ├── features.py                MFCC / CQCC extraction
│   ├── gmm.py                     Gaussian Mixture Model, EM on the GPU
│   ├── metrics.py                 EER + bootstrap confidence intervals
│   │
│   │   ── the pipeline (verbs) — run in this order ──
│   ├── verify_mirror.py           check downloaded audio against the protocol
│   ├── verify_data.py             check environment + datasets are ready
│   ├── classical.py               the classical 30% arm
│   ├── wav2vec2.py                the modern 70% arm
│   └── make_report.py             build results/mid_eval_report.html
│
├── viva/                     presentation deck + theory guide
├── reference/CQCC/           attribution for the ported CQCC algorithm
├── data/                     datasets + feature cache (gitignored, ~51 GB)
├── checkpoints/              trained models (gitignored)
└── results/                  scores, JSON results, report, figures
```

**Naming rule:** files named after *things* (`config`, `data`, `features`) are
the library — other code imports them. Files named after *actions*
(`verify_`, `extract_`, `train_`, `run_`, `make_`) are scripts you run.

**Start with `results/mid_eval_report.html`** — tables, charts and the written
analysis in one self-contained page.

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
work; plus per-class precision/recall/F1 and bootstrap
confidence intervals, and McNemar's test between systems on shared clips.

## Still to come

Tier 3 (telephony-codec simulation), attention-pattern inspection on
misclassified clips, and the final write-up.

## Credits

* **ASVspoof 2019** — Todisco et al., Interspeech 2019. Audio via the
  [`Bisher/ASVspoof_2019_LA`](https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA)
  mirror, verified against the official protocols.
* **In-the-Wild** — Müller et al., Interspeech 2022.
* **CQCC** — Todisco, Delgado & Evans, Odyssey 2016. `reference/CQCC/` holds
  the official EURECOM implementation this port follows; it is licensed
  CC BY-NC-SA 4.0 and is included for verification and attribution only.
* **wav2vec 2.0** — Baevski et al., NeurIPS 2020.
