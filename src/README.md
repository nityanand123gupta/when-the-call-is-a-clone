# A guided tour of `src/`

If you are opening this folder for the first time, read this page first. It
says what each file does, which ones you can ignore, and the order things
actually happen in.

## The naming rule

There is one convention and it holds everywhere:

- **Nouns are the library.** `config`, `data`, `features`, `cqcc`, `gmm`,
  `metrics`. These define *things*. Other files import them. You never run them
  directly (except to see their self-tests).
- **Verbs are the scripts.** `verify_...`, `extract_...`, `train_...`,
  `run_...`, `make_...`, `experiment_...`. These *do* something, write output
  to `results/`, and are what `run_all.py` calls.

So if a filename starts with a verb, you can run it. If it starts with a noun,
something else runs it.

---

## The library (nouns)

### `config.py` — every path and constant in one place
Where the data lives, where results go, and the two numbers everything depends
on: **16 kHz** sample rate and a **4-second** clip length. Changing the window
length is a one-line edit here, not a hunt through the codebase.

### `data.py` — loading audio, identically for both models
The most important file for understanding the experiment. It does two jobs:

1. **Loads audio** from either source — ASVspoof clips live inside parquet
   files as embedded FLAC; In-the-Wild clips are `.wav` files on disk. Both
   come out as the same thing: a 16 kHz mono waveform.
2. **`fix_length()`** forces every clip to exactly 4 seconds — repeat-padded if
   short, cropped if long (randomly while training for variety, centred at
   evaluation so scores are repeatable).

That second function is why the comparison is fair. The classical models and
wav2vec2 both call it, so they see **byte-identical audio**. Any difference in
results is the method, not the preprocessing.

It also enforces one rule strictly: **labels always come from the official
ASVspoof protocol files, never from the audio mirror.** A mirror can give us
sound; it is never allowed to give us ground truth.

### `cqcc.py` — Constant-Q Cepstral Coefficients
A port of the official EURECOM implementation. The file docstring explains the
one detail that matters: it is **not** a plain constant-Q transform. It uses a
*variable*-Q transform with a bandwidth offset γ, and without that offset the
lowest filter would be 8.8 seconds long — impossible to apply to a 4-second
clip. That single parameter is what makes CQCC computable here at all.

### `features.py` — MFCC, CQCC and LFCC
Turns waveforms into feature vectors, and runs the extraction in parallel
across CPU cores. Produces two shapes for every clip:

- **pooled** — one vector per clip (mean and standard deviation of each
  coefficient). This is the proposal's configuration.
- **frames** — one vector per 10 ms frame. This is what the official ASVspoof
  baseline uses, and the only form that reproduces the published numbers.

### `gmm.py` — Gaussian Mixture Model, on the GPU
Ordinary EM for a diagonal-covariance GMM, written in PyTorch so it runs on the
graphics card. The official baseline needs 512 components fitted over millions
of frames, which takes hours in scikit-learn and seconds here. Same algorithm,
same maths — just different hardware. Run it directly (`python gmm.py`) to see
it recover a known synthetic mixture.

### `metrics.py` — EER and the statistics
- **EER (Equal Error Rate)** implemented exactly as the official ASVspoof
  evaluation package does, so our numbers are directly comparable to published
  ones. That comparability is the whole point — a slightly different EER
  implementation would make validation meaningless.
- **McNemar's test** — are two models really different, or is the gap noise?
- **Bootstrap confidence intervals** — how much would this number move on a
  different test set of the same size?

Run it directly to see the EER sanity checks (perfectly separable data → 0%,
random data → 50%).

---

## The pipeline (verbs, in order)

### 1. `verify_mirror.py` — is the downloaded audio trustworthy?
We download ASVspoof audio from a mirror because the original server is
extremely slow. A mirror is only safe if you check it, so this compares
**every clip** against the official protocol: file IDs, labels, attack IDs.
Result: 0 mismatches across 121,461 clips.

### 2. `verify_data.py` — is everything ready?
One command that checks the environment (GPU, libraries), both datasets, the
shared preprocessing path, and the EER metric. Prints 20 checks. If any fails,
stop — nothing downstream will be trustworthy.

### 3. `extract_features.py` — compute features for every clip
Runs `features.py` over all four splits (153,240 clips, about 35 minutes,
writes ~28 GB). Safe to re-run: anything already cached is skipped.

### 4. `train_classical.py` — the classical (30%) arm
Runs **two** experiments, because the proposal asks for two things that differ:

- **Pooled GMM + SVM** — the proposal's configuration, the headline classical
  result.
- **Frame-level GMM (512 components)** — the official baseline recipe. This is
  the system the published numbers come from, so it is the only one that can
  honestly validate our implementation.

Running only the pooled version would have made a correct implementation look
like a failed validation, which is exactly why both are here.

### 5. `train_wav2vec2.py` — the modern (70%) arm
Fine-tunes `wav2vec2-base` end to end, then scores Tier 1 and Tier 2. Audio is
streamed in blocks rather than loaded all at once, because a whole split can be
4.4 GB and will not fit alongside the model on a 16 GB machine.

### 6. `run_analysis.py` — is any of this statistically real?
McNemar's test between systems, plus the feature ablation (does the delta part
of the feature vector actually help, and does the answer change out of domain?).

### 7. `make_report.py` — build the results page
Assembles `results/mid_eval_report.html` — every table, chart and the written
analysis in one self-contained file. **This is the best single thing to open
if you want the results rather than the code.**

---

## Extra experiments

### `experiment_windowing.py` — a control experiment
All three of our frame-level GMMs scored *better* than their published
baselines. Three out of three in the same direction is systematic, not luck, so
it needed testing rather than explaining away.

The suspicion was that forcing every clip to 4 seconds flattered the numbers.
This rebuilds the same model on **native-length audio**, changes nothing else,
and scores identical clips. Result: without the window the EER gets *worse*
(15.50% vs 8.95%). The suspicion was wrong, which is the useful outcome — it
means the match to the published figure is genuine.

### `experiment_tsne.py` — what the neural network learned
Projects wav2vec2's internal representation down to 2-D. On the lab benchmark
the real and cloned clips sit in nearly separate regions; on real-world audio
the same model's representation is thoroughly mixed. It shows the failure in
the model's own feature space rather than only in a score.

---

## Reading order, if you want to understand it properly

1. `config.py` — two minutes, gives you the vocabulary
2. `data.py` — the fair-comparison argument lives here
3. `metrics.py` — understand EER before looking at any result
4. `cqcc.py` — the most interesting algorithm in the project
5. `train_classical.py` — why there are two experiments, not one
6. `train_wav2vec2.py` — the modern side
7. `experiment_windowing.py` — how we checked our own good result

For the theory behind all of it — what a cepstrum actually is, why EER instead
of accuracy, how EM works, what shortcut learning means — see
`viva/THEORY_GUIDE.md`. It is written to be read on its own, without code.
