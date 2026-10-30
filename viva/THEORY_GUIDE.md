# Theory Guide — everything behind this project

*Companion to the mid-evaluation deck. No code — concepts, reasoning, and the
decisions we actually faced. Written so that reading this is enough to defend
the project in a viva.*

---

## Part 0 — The one-paragraph summary

We built two voice-deepfake detectors: a **classical** one (hand-designed
acoustic features into a probabilistic model) and a **modern** one (a
self-supervised transformer fine-tuned end to end). Both trained on the same
lab benchmark. We then tested both at three increasing levels of realism: the
benchmark's own held-out attacks, real-world audio collected from the
internet, and that same audio pushed through a simulated phone line.

The answer changes at every tier, which is what makes it interesting. The
modern model is **twelve times better in the lab**. On real-world audio it is
**no better than the simplest classical baseline** — and several classical
systems don't merely degrade but **invert**, confidently calling cloned audio
real. Then on the phone channel the modern model **wins again and clearly**,
28.48% against the best classical 33.09%, while the classical system that had
survived Tier 2 collapses to 57.77%.

Two mechanisms explain that pattern. The benchmark lets both paradigms learn a
shortcut — "clean recording = genuine" — which is perfect in the lab and
backwards in the world. And a phone line **band-limits the audio**, deleting
the high-frequency region where vocoder artifacts live; a low-capacity model
that survived Tier 2 by being too coarse to learn the shortcut has no
remaining advantage once the evidence itself is gone.

---

## Part 1 — The problem domain

### 1.1 What a voice deepfake is

Two families of attack:

- **Text-to-speech (TTS)** — generate speech in a target voice from text.
- **Voice conversion (VC)** — take real speech from speaker A and re-render it
  in speaker B's voice.

Both leave traces. A vocoder reconstructing a waveform from a spectral
representation doesn't reproduce natural phase relationships perfectly, tends
to under-model very high frequencies, and produces unnaturally smooth
trajectories. **Anti-spoofing** (also "countermeasure", CM) is the task of
detecting those traces.

### 1.2 Why this is not ordinary classification

Three things make it unusual, and all three shape the project:

1. **The attacker moves.** A detector is deployed against synthesis methods
   that did not exist at training time. Testing on attacks you trained on
   measures memorisation, not detection.
2. **The classes are wildly imbalanced.** ASVspoof is about 9 spoof clips per
   genuine one, because there are many attack algorithms and one reality.
3. **The decision is a threshold on a score,** not a hard label. In deployment
   you choose where to sit on the security/convenience trade-off.

### 1.3 ASVspoof

The standard benchmark series. We use **ASVspoof 2019 Logical Access (LA)** —
"logical access" meaning synthetic speech injected directly into a system, as
opposed to "physical access" (replay attacks through a speaker).

Its key design feature, and the reason it's the right dataset here:

| Split | Attacks | Purpose |
|---|---|---|
| train | A01–A06 | fit the model |
| dev | A01–A06 | tune |
| **eval** | **A07–A19** | **13 completely different algorithms** |

The generalisation test is *built into the benchmark*. Evaluating on the eval
split already asks "does this work on attacks you've never seen?"

### 1.4 In-the-Wild

A second dataset: genuine and cloned speech of 58 public figures, collected
from the internet rather than generated in a lab. The spoofing tools are
unknown and uncontrolled, and crucially **the recording conditions are
uncontrolled too**. That second property turns out to matter more than the
first — see Part 6.

---

## Part 2 — The evaluation metric

### 2.1 Why not accuracy

With a 9:1 imbalance, calling everything "spoof" scores 90%. Accuracy also
hides *where* you sit on the trade-off between the two error types:

- **False acceptance** — a spoof accepted as genuine (the security failure).
- **False rejection** — a genuine clip rejected (the usability failure).

Moving the threshold trades one for the other. A single accuracy number picks
one arbitrary point on that curve and hides the rest.

### 2.2 Equal Error Rate (EER)

Sweep the threshold across all possible values. At each, compute the false
acceptance rate (FAR) and false rejection rate (FRR). As the threshold rises,
FAR falls and FRR rises; they cross exactly once. **The EER is the rate at
that crossing point.**

Why it's the right metric here:

- **Threshold-free.** It characterises the score's ranking quality, not one
  operating point, so two systems are compared on discriminative power.
- **Insensitive to class priors.** FAR and FRR are each normalised within
  their own class, so the 9:1 imbalance does not bias it.
- **It is the field's convention**, so our numbers are directly comparable to
  published ones — which is what makes validation possible at all.

**Intuition for the values.** 0% = perfect separation. 50% = the score is
uninformative, identical to a coin flip. **Above 50% is the interesting case**:
it means the score is *anti-correlated* with truth — the system has learned the
right structure and attached the wrong sign. You could invert its output and do
better than chance. Several of our classical systems land at 80–89%.

> **Viva question: "why not AUC/ROC?"** EER is a single point on the ROC
> curve (where FAR = FRR). AUC summarises the whole curve. Both are
> threshold-free; EER is simply the anti-spoofing convention, and using the
> convention is what lets us check our implementation against published work.

### 2.3 Secondary metrics, and why each exists

- **Precision / recall / F1 per class** — the proposal flags class imbalance as
  a risk; per-class numbers expose a model that is quietly ignoring the
  minority class.
- **Per-attack accuracy** — a single EER can hide "excellent on 12 attacks,
  useless on the 13th". That breakdown is what makes failure *diagnosable*.
- **Bootstrap confidence intervals** — resample the test set with replacement
  many times, recompute the EER each time, and report the middle 95% of the
  resulting distribution. Answers: "if I'd drawn a different test set of this
  size, how much would this number move?"
- **McNemar's test** — see Part 7.

---

## Part 3 — Classical features: turning audio into vectors

All three feature families follow the same recipe and differ in **one step**:
how the frequency axis is divided up. That makes them a controlled comparison.

### 3.1 The shared pipeline

1. **Frame the signal.** Speech is non-stationary over seconds but roughly
   stationary over ~25 ms. Cut into overlapping short windows.
2. **Spectrum.** Fourier transform each frame; take the power spectrum.
   Phase is discarded.
3. **Filterbank.** Collapse hundreds of frequency bins into a few dozen bands
   by weighted averaging. **This is the step that differs between families.**
4. **Log.** Take the logarithm of each band's energy. Two reasons: human
   loudness perception is roughly logarithmic, and — more importantly — it
   turns multiplication into addition, which sets up the next step.
5. **DCT → cepstrum.** Apply a discrete cosine transform across the frequency
   axis. This is the clever part, explained below.
6. **Deltas.** Append first and second time-derivatives.
7. **Pooling.** Summarise the whole clip as the mean and standard deviation of
   each coefficient over time.

### 3.2 What the cepstrum actually does

A speech spectrum is approximately the product of two things: the **source**
(vocal-fold buzz, which gives fine comb-like structure) and the **filter**
(vocal-tract shape, which gives the slow spectral envelope carrying phoneme
identity).

Taking the log turns that product into a **sum**. The DCT then acts like a
second Fourier transform *over the frequency axis*, separating slowly-varying
components (low "quefrency" — the envelope) from rapidly-varying ones (high
quefrency — the pitch harmonics). Keeping the first ~20 coefficients keeps the
envelope and discards pitch.

Two side benefits that matter practically:

- **Decorrelation.** Adjacent filterbank energies are highly correlated; DCT
  coefficients much less so. This is precisely what makes a **diagonal**
  covariance GMM a reasonable model later — see Part 4.
- **Compression.** ~70 filter energies → 20 numbers.

### 3.3 MFCC — mel-frequency cepstral coefficients

Filterbank spaced on the **mel scale**: roughly linear below 1 kHz,
logarithmic above. This mimics human hearing, which resolves low frequencies
finely and high frequencies coarsely.

MFCCs are the default in speech recognition for exactly that reason — they
keep what humans use for phoneme identity. **For anti-spoofing that's a
liability**: we don't care what was said, we care about synthesis artifacts,
and mel spacing deliberately throws away high-frequency detail where vocoder
artifacts concentrate.

### 3.4 CQCC — constant-Q cepstral coefficients

Designed specifically for anti-spoofing. Built on the **Constant-Q Transform**
rather than the plain STFT.

**Constant Q means constant ratio** Q = centre frequency ÷ bandwidth. Each
filter is a fixed *fraction* of an octave wide. Consequences:

- Frequency resolution is very high at low frequencies and lower at high ones.
- Time resolution is the reverse — short windows at high frequencies.
- Bins are spaced **geometrically** (each a fixed multiplier above the last),
  matching musical pitch and the harmonic structure of voiced speech.

The STFT, by contrast, uses one window length for everything, so resolution is
uniform and a compromise everywhere.

**Why this helps detect spoofing:** vocoders tend to mis-model the very low and
very high ends. The CQT gives much finer resolution down low than the STFT
does, so artifacts there become visible.

#### The step that makes CQCC unusual

The CQT's bins are geometrically spaced, but the DCT assumes **uniform**
spacing. So CQCC inserts a resampling step: the log-power spectrum is
**spline-interpolated from the geometric frequency axis onto a linear one**
before the DCT. Skipping this gives you something that isn't CQCC.

#### The practical trap we hit (good viva material)

Constant-Q has a hard consequence: **low-frequency filters must be long**.
Filter length ≈ Q · sample_rate / frequency. With the standard configuration
(96 bins/octave, lowest frequency 15.6 Hz), Q ≈ 138 and the lowest filter needs
about **141,000 samples — 8.8 seconds of audio**. Our clips are 4 seconds. The
transform is not merely slow; it is undefined.

The resolution is that the official implementation does **not** use a pure
constant-Q transform. It uses a **variable-Q transform (VQT)**, which adds a
constant bandwidth offset γ:

> bandwidth = f / Q + γ

At high frequencies f/Q dominates and behaviour is constant-Q as intended. At
low frequencies γ dominates, putting a floor under the bandwidth and therefore
a **ceiling on the filter length**. With the standard γ ≈ 3.3 Hz, that 8.8-second
filter becomes **0.29 seconds**.

> **This is the single best "what was hard" answer in the project.** The
> parameter looks like an implementation detail and is actually what makes the
> feature computable on short audio at all. We found it by reading the
> reference implementation instead of reconstructing from the paper.

### 3.5 LFCC — linear-frequency cepstral coefficients

Filterbank spaced **uniformly** in Hz. No perceptual weighting at all — every
frequency band gets equal width, so high frequencies keep full resolution. It's
the ASVspoof baseline's other standard feature, and we carry it as an extra
because it provides a *second* published number to validate against.

### 3.6 Deltas, and why they're interesting here

Static coefficients describe one frame. **Deltas** (first derivative) describe
how fast each coefficient is changing; **delta-deltas** (second derivative)
describe acceleration. They capture dynamics — co-articulation, transitions —
that a single frame cannot.

Our ablation found something worth being able to explain: adding deltas
**improved** in-domain accuracy and **hurt** out-of-domain accuracy. The
interpretation is that velocity information partly encodes recording
conditions (reverberation, compression, channel) rather than synthesis
artifacts, so it is exactly the kind of feature that helps on a benchmark and
betrays you off it.

### 3.7 Pooling: clip-level vs frame-level

This distinction drives a whole experimental decision, so it's worth being
precise.

- **Frame-level** — every ~10 ms frame is a separate observation. A 4-second
  clip gives hundreds. The model sees fine temporal detail.
- **Clip-level (pooled)** — collapse all frames into one vector per clip by
  taking the mean and standard deviation of each coefficient. A whole clip
  becomes 120 numbers.

Pooling discards all temporal structure and keeps only "typical value" and
"how much it varies". That's a drastic reduction — and in our results, it is
precisely why the pooled model generalises better (Part 6).

---

## Part 4 — Classical models

### 4.1 Gaussian Mixture Models

A GMM models a probability density as a weighted sum of Gaussians:

> p(x) = Σ wₖ · N(x | μₖ, Σₖ)

with weights summing to 1. With enough components it can approximate any
density, which is what makes it a good generic model for "what does genuine
speech look like in feature space".

**Fitting: Expectation–Maximisation.** A chicken-and-egg problem — knowing
which component generated each point would make fitting trivial, and knowing
the components would make assignment trivial. EM alternates:

- **E-step** — given current parameters, compute each point's *responsibility*
  (soft, probabilistic assignment) to each component.
- **M-step** — given responsibilities, update each component's weight, mean and
  covariance as responsibility-weighted statistics.

Each iteration provably does not decrease the likelihood. It converges to a
local optimum, so initialisation matters.

**Diagonal covariance.** We constrain each Σₖ to be diagonal — modelling each
dimension's variance but no cross-dimension correlation. Justification: it
reduces parameters from O(d²) to O(d) per component, which matters enormously
at 512 components; it avoids singular covariance matrices; and **the DCT in the
feature extractor has already largely decorrelated the dimensions**, so the
correlations we're discarding are small. This is standard in speech.

### 4.2 Scoring by likelihood ratio

Two GMMs are trained separately: one on genuine speech, one on spoofed. For a
test clip, the score is

> score = log p(x | genuine model) − log p(x | spoof model)

A **log-likelihood ratio**. Positive means the genuine model explains the clip
better. This is the Bayes-optimal statistic for deciding between two
hypotheses with equal priors (Neyman–Pearson), which is the principled reason
to use it rather than, say, distance to the nearest mean.

For frame-level features, each frame gets a ratio and the clip score is their
**mean** — equivalent to assuming frames are independent given the class.
That's false (adjacent frames are correlated) but works well, and averaging
over hundreds of frames gives a stable score.

**Why 512 components?** It's the ASVspoof baseline specification. It's feasible
because frame-level training gives millions of observations. **It is not
feasible on pooled features** — 2,580 genuine clips cannot support 512
components (five points per component). This is exactly why we ran both
configurations: the published numbers come from the frame-level system, so
only that system can validate our implementation.

### 4.3 Support Vector Machines

A different philosophy: **discriminative** rather than generative. A GMM models
what each class *looks like*; an SVM models only the *boundary between them*.

The SVM finds the separating hyperplane with the **maximum margin** — the
largest distance to the nearest training point of either class. Large margins
tend to generalise better. Only the points on the margin — the **support
vectors** — determine the solution.

**The kernel trick.** Real data isn't linearly separable. Rather than
explicitly mapping to a higher-dimensional space, a kernel computes inner
products *in* that space directly. The **RBF kernel**

> K(x, y) = exp(−γ‖x − y‖²)

corresponds to an infinite-dimensional space, and behaves like a smooth
similarity measure that decays with distance.

**Two hyperparameters, both about complexity:**

- **C** — penalty for misclassifying training points. Large C means fit the
  training data hard (risking overfitting); small C allows errors for a wider
  margin.
- **γ** — how far a single point's influence reaches. Large γ means tight,
  local decision regions that can wrap around individual points; small γ gives
  smooth, broad boundaries.

We tune both by grid search on the dev set. Note that our SVMs achieved the
*best* dev scores of any classical system — and failed worst in the wild. That
is a very clean illustration of what "overfitting to the domain" means, as
distinct from overfitting to individual training points.

---

## Part 5 — The modern model

### 5.1 Self-supervised pretraining, and why it's the point

Labelled speech is expensive; raw audio is nearly free. **Self-supervised
learning** builds a task out of unlabelled data itself.

**wav2vec 2.0** works like this:

1. A convolutional encoder turns the raw waveform into ~20 ms frame
   representations. (No hand-designed features — it learns its own front end.)
2. Some frames are **masked**.
3. A **transformer** reads the whole (partly masked) sequence and must identify
   the correct representation for each masked position, distinguishing it from
   distractors sampled elsewhere in the clip — a **contrastive** objective.
4. Targets come from a learned, **quantised** codebook of discrete speech units,
   which stops the model from cheating with continuous shortcuts.

To solve this the model must learn phonetic structure, speaker characteristics,
and channel properties — all without a single label. Pretrained on ~960 hours
of unlabelled speech, it arrives at a downstream task already knowing a great
deal about what speech is.

### 5.2 Why transformers suit audio

**Self-attention** lets every position attend to every other position directly,
with weights computed from the content itself. Compared to RNNs: no vanishing
gradient over long sequences, and fully parallel over time. Compared to CNNs:
the receptive field is global at every layer, not grown gradually.

For spoofing detection that matters because artifacts may be **non-local** —
an inconsistency between how one phoneme and a distant one were synthesised.

### 5.3 Fine-tuning for detection

The pretrained model outputs a sequence of vectors. We need one decision per
clip, so:

1. **Mean-pool** the hidden states over time → one 768-dimensional vector.
2. A **linear classification head** maps that to two logits.
3. Train **end to end** — the whole encoder updates, not just the head.

**Mean pooling** assumes the evidence is distributed across the clip rather
than concentrated at one instant, which fits vocoder artifacts well.

**Why a small learning rate (1e-5)?** The pretrained weights are the entire
value of the model. A normal learning rate would take large early steps driven
by a randomly-initialised head and destroy those representations — *catastrophic
forgetting*. **Warmup** (starting near zero and ramping up) protects the early
steps specifically, when gradients from the untrained head are least
meaningful.

**Why freeze the convolutional front end?** It learns generic low-level filters
that are unlikely to improve from 25k clips, and fine-tuning it is a known
source of instability.

**Class weighting.** With 9:1 imbalance, the loss is reweighted inversely to
class frequency so the minority class isn't ignored.

### 5.4 Reading the representation with t-SNE

**t-SNE** projects high-dimensional points to 2-D while preserving *local
neighbourhood structure*: it converts distances into probabilities of being
neighbours and finds a 2-D arrangement matching them.

**Read it carefully.** Cluster *shapes*, *sizes* and *distances between*
clusters are not meaningful — only "which points group together" is. Perplexity
roughly sets how many neighbours count as local.

For us it answers a question EER cannot: *has the model's feature space stopped
being organised by the thing we care about?* On the benchmark, genuine and
cloned occupy nearly disjoint regions. On real-world audio the same weights
produce a heavily intermingled space. The failure is structural, not just a
threshold problem.

---

## Part 6 — The core result and its explanation

### 6.1 What happened

| System | Tier 1 (lab) | Tier 2 (real world) | Tier 3 (phone line) |
|---|---|---|---|
| wav2vec2 | **0.64%** | 19.85% | **28.48%** |
| LFCC frame-GMM | 5.23% | **64.91%** | 56.59% |
| CQCC-20 frame-GMM | 7.91% | 49.21% | **70.24%** |
| CQCC-20 pooled GMM | 12.27% | **18.85%** | 57.77% |
| CQCC-20 pooled SVM | 12.51% | 85.23% | 33.09% |
| MFCC frame-GMM | 13.57% | 35.54% | 42.92% |

Three things to notice.

The modern model wins the lab by a wide margin. The ranking then **inverts at
Tier 2**: systems that were best in the lab are worst in the wild, and the
weakest classical system is the most robust. And it **inverts back at Tier 3**
— the pooled GMM's robustness evaporates (18.85% → 57.77%) while wav2vec2
becomes the clear best system.

CQCC degrades hardest of all on the phone channel (70.24%), which is exactly
what the theory predicts: CQCC's advantage is resolving high-frequency
artifacts, and that is precisely the band a telephone deletes. MFCC, which was
the *weakest* classical feature in the lab, holds up best at 42.92%.

**Reading the SVM row needs care.** CQCC-20's pooled SVM goes 85.23% → 33.09%,
which looks like the phone channel helping. It is not. A system at 85% is
confidently backwards; degrading its input towards noise pulls it back towards
chance, not towards competence. The honest description is an inversion
partially unwinding.

### 6.2 Shortcut learning

The explanation is a single idea with a name in the literature: **shortcut
learning** (or "Clever Hans" behaviour). A model learns a feature that is
perfectly predictive *on the training distribution* but is not the causal
mechanism you intended.

Here the shortcut is **recording condition**:

- In ASVspoof, genuine speech is clean studio recording; spoofed speech is
  synthesiser output. "Clean and well-recorded" therefore predicts "genuine"
  almost perfectly.
- In the wild, genuine audio is noisy podcast and interview recordings, while
  the fakes are polished TTS. **The cue reverses.**

A model that learned the shortcut doesn't degrade to chance — it confidently
produces the *opposite* answer. That is exactly what an EER of 85% means, and
why we verified the labels before believing it.

### 6.3 Why capacity predicts fragility

This is the part worth being able to argue:

- A **512-component GMM** and an **RBF SVM** both have enough flexibility to
  carve out the recording-condition structure in fine detail. They model the
  shortcut well, so they fail hard when it inverts.
- The **pooled GMM** sees 120 numbers per clip — means and standard deviations,
  no temporal structure, 8 components. It is too coarse to represent the
  shortcut sharply, so it leans on cruder, more transferable cues.

The usual framing of overfitting is memorising training *examples*; here the
model generalises perfectly to 71,237 unseen clips and 13 unseen attacks while
still having overfit to the *domain*. **Held-out test performance does not
measure robustness to distribution shift** — you need genuinely different data,
which is what Tier 2 is for.

### 6.4 The honest comparison

Modern ML wins the lab decisively, **ties** the simplest classical baseline on
real-world audio (19.85% vs 18.85%, with McNemar putting that small difference
in the *classical* model's favour at p ≈ 0.002), and then **wins again** on
the phone channel (28.48% vs 33.09%).

That three-part pattern is the actual finding, and it is more useful than
either simple answer:

> **Benchmark performance is not evidence of deployment readiness.** The gap
> between them is larger for higher-capacity models — but low capacity is not
> a substitute for robustness either. The pooled GMM's advantage at Tier 2
> came from being too coarse to learn the shortcut, and that advantage
> disappears the moment the channel removes the evidence rather than merely
> changing its correlation with the label.

Put differently: Tier 2 punishes models for learning the *wrong* cue, and
Tier 3 punishes them for having nothing left to learn from. They are different
failure modes, and a system has to survive both.

---

## Part 7 — Statistical validation

### 7.1 Why significance testing at all

Two systems scoring 19.85% and 18.85% on the same test set — is that a real
difference or sampling noise? With ~31,000 clips, small EER differences can
easily be noise. Reporting a ranking without testing it is an overclaim.

### 7.2 McNemar's test

The right test for **two classifiers on the same test set** — exactly our
situation, so we can use *paired* comparison, which is far more powerful than
treating the results as independent.

Build a 2×2 table of agreement:

|  | B correct | B wrong |
|---|---|---|
| **A correct** | a | **b** |
| **A wrong** | **c** | d |

The cells where both agree (a and d) carry **no information** about which is
better. Only the **discordant** cells matter: b (only A right) and c (only B
right). Under the null hypothesis that the systems are equally good, each
discordant case is a coin flip, so b and c should be about equal.

The statistic (with continuity correction):

> χ² = (|b − c| − 1)² / (b + c),  df = 1

For few discordant pairs (< ~25) the chi-square approximation is unreliable and
an exact binomial test is used instead.

**Our subtlety:** McNemar needs hard decisions, but EER is threshold-free. We
threshold each system at **its own** equal-error point — the operating point the
EER describes — so each is evaluated where its own metric says it should be.

### 7.3 Bootstrap confidence intervals

Resample the test set with replacement, recompute the EER, repeat ~500–1000
times, and report the 2.5th–97.5th percentiles. This estimates sampling
variability without any distributional assumption — useful because the EER has
no clean closed-form standard error.

---

## Part 8 — Experimental design decisions

These are the "why did you do it that way" questions.

### 8.1 Identical input for both paradigms

Both models consume audio through the same path: 16 kHz mono, exactly 4
seconds, repeat-padded if short and cropped if long (randomly during training
for augmentation, centred at evaluation for determinism). If the classical arm
saw whole utterances and the neural arm saw 4-second crops, any difference
would be confounded by preprocessing. **Byte-identical input is what makes it a
controlled experiment.**

### 8.2 Why repeat-pad rather than zero-pad

Silence is not neutral. A model can learn "this clip has a silent tail" as a
cue, which is an artifact of our preprocessing, not of the audio. Repeating the
content avoids introducing a signal that wasn't there.

### 8.3 Verifying the data

We needed the ASVspoof audio from a mirror (the origin server was serving at
0.08 MB/s — a 25-hour download). A mirror is only trustworthy if checked, so we
compared **every clip** against the official protocol files on file ID, label
and attack ID: 0 mismatches across 121,461 clips. And labels are always read
from the official protocols, never the mirror — so even a corrupted mirror
could only ever supply bad *audio*, never bad *ground truth*.

### 8.4 Running two classical configurations

The proposal specified pooled features *and* "the exact ASVspoof baseline
recipe". Those conflict: the real baseline is frame-level, and 512 components
cannot be fitted to 2,580 pooled vectors. Rather than silently pick one, we ran
both. The frame-level system validates the implementation against published
numbers; the pooled system is the proposal's own configuration and the headline
classical result. The comparison between them then became genuine evidence for
the capacity argument (6.3).

### 8.5 The control experiment

All three frame-level GMMs beat their published baselines. Three out of three
in the same direction is **systematic, not noise** — so it needed testing, not
an explanation. Hypothesis: the 4-second window flatters the numbers. Test:
rebuild on native-length audio, change nothing else, score identical clips.

Result: native-length gives **15.50%** against the windowed **8.95%** —
*worse*. The hypothesis was wrong, which is the useful outcome. Short clips
cannot support CQCC's long constant-Q filters; repeat-padding fixes that. The
close match to the published figure is genuine, and the windowing choice is now
evidence-backed rather than asserted.

---

## Part 9 — Difficulties, and the alternatives we chose between

### 9.1 CQCC on short audio

**Problem.** A plain constant-Q filter at the standard lowest frequency needs
8.8 seconds; clips are 4.

**Alternatives considered.** (a) Raise the lowest frequency, abandoning the
low-frequency resolution that motivates CQCC. (b) Substitute LFCC, which is
easier — but it's a different feature and the proposal specified CQCC. (c) Find
out what the official implementation actually does.

**Chosen: (c).** It uses a variable-Q transform with a γ bandwidth offset,
which caps filter length at 0.29 s. The right answer was to read the reference
rather than reconstruct from the paper.

### 9.2 Feature extraction too slow

**Problem.** 16 parallel workers gave only 16 clips/s — far below single-process
expectations.

**Diagnosis.** NumPy spawns its own BLAS thread pool inside *each* worker.
Sixteen processes × multiple threads each, on 20 cores: the CPU showed 99%
utilisation while actually thrashing on context switches.

**Chosen.** Pin each worker to one thread, so parallelism happens at exactly
one level. 16 → 85 clips/s; 2.7 hours → 35 minutes.

**Transferable lesson:** high CPU utilisation is not evidence of efficiency.

### 9.3 The 512-component GMM

**Problem.** The official recipe fits over millions of frames and scores ~18
million on the eval split — hours per feature family in scikit-learn.

**Alternatives.** (a) Fewer components, abandoning the baseline spec and the
ability to validate. (b) Subsample aggressively, weakening the fit. (c)
Reimplement EM on the GPU.

**Chosen: (c).** EM is matrix arithmetic and maps well to a GPU. 512 components
over 300k frames: 10 iterations in 0.9 seconds. Same algorithm, same component
count, same scoring — only the hardware changed, so the methodology is
untouched.

### 9.4 Processes dying silently

**Problem.** Long runs terminated with no traceback.

**Diagnosis.** 16 GB RAM with 28 GB of cached features in the OS page cache;
loading an entire split's audio (up to 4.4 GB) pushed it over.

**Chosen.** Stream audio from parquet in blocks rather than loading whole
splits, and isolate each experiment in its own process so memory is released
between stages.

### 9.5 Charts that lied

**Problem.** A draft figure was labelled "cloned clips score higher" while
plotting a system whose means ran the *correct* way — the caption contradicted
its own data.

**Cause.** The caption was hard-coded while the data was selected separately.

**Chosen.** Derive the caption from the data, and select the illustrated system
by *computing* which one inverts hardest rather than naming one by hand. A
figure should not be able to assert something its own numbers contradict.

---

## Part 10 — What remains, and the limitations to state honestly

### 10.1 Tier 3 — the telephony channel (done)

The project's distinguishing contribution, and now complete. Real
voice-cloning fraud arrives over a phone line, which applies **G.711
companding** (8-bit logarithmic amplitude compression) and **narrowband
filtering** (roughly 300–3400 Hz), at an 8 kHz sample rate.

The prediction was that band-limiting would matter a great deal, because it
**destroys exactly the high-frequency region where vocoder artifacts live**.
That prediction held, and sharply: measured on a real clip the passband
survives at −0.3 dB while everything above 4 kHz drops by about 25 dB. CQCC,
whose advantage is resolving those high-frequency artifacts, degrades hardest
of all the classical features (70.24%), while MFCC — the *weakest* classical
feature in the lab — holds up best (42.92%).

### 10.2 Known limitations

- **The channel is simulated, not a real call.** It omits packet loss, jitter,
  acoustic echo and handset response. Those would make matters worse, so the
  honest reading is that Tier 3 is an *optimistic* estimate of telephony
  performance.
- **In-the-Wild confounds two variables** — unseen cloning tools *and* unseen
  recording conditions. Our evidence points at recording conditions, but the
  dataset cannot fully separate them. Tier 3 helps, because it changes the
  channel while holding the cloning tools fixed.
- **The control experiment used 66% of the eval split** (memory limits stopped
  extraction early). Both configurations were scored on identical clips and the
  subset is representative — 8.6:1 class ratio vs 8.7:1 overall, all 13 attacks
  present — but it should be stated rather than glossed.
- **One pretrained model, one seed.** No variance estimate over training runs.
- **Attention-pattern inspection** was promised and is not done.

---

## Part 11 — Likely viva questions

**"Why is an EER above 50% worse than useless?"**
It means the score is anti-correlated with truth. Inverting the decision would
beat chance. The model learned real structure and attached the wrong sign —
which is strictly more dangerous than a model that knows nothing, because it is
*confidently* wrong.

**"Your classical model beat the published baseline. Did you make a mistake?"**
We tested exactly that rather than assuming. The suspected cause was our fixed
4-second window; rebuilding on native-length audio made results *worse*, so the
window isn't inflating anything. The match to published is genuine, and CQCC-30
sits within 0.6 points.

**"Why both a pooled and a frame-level GMM?"**
The proposal asked for pooled features and for the official baseline recipe,
which are different systems. Only the frame-level one produces the published
numbers, so only it can validate the implementation; the pooled one is the
proposal's configuration. The contrast between them also became evidence for
the capacity argument.

**"Isn't the deep model just better?"**
In the lab, decisively — twelve times lower error. Outside it, no: 19.85%
against the pooled GMM's 18.85%, with McNemar at p ≈ 0.002 favouring the
classical model. The interesting result is that the *advantage* is
benchmark-specific.

**"How do you know the In-the-Wild result isn't a label bug?"**
Checked first. Counts match the published split exactly (19,963 genuine /
11,816 cloned), and the score distributions are cleanly separated — just
inverted. A label bug would scramble them, not reverse them.

**"What would you do differently?"**
Train with recording-condition augmentation (codecs, noise, reverberation) so
"clean" stops being predictive of "genuine", and the model is pushed toward
artifact-based cues. The shortcut exists because the benchmark permits it.

**"Why 4 seconds?"**
It bounds memory and compute, matches what the proposal specified for the
neural model, and gives both paradigms identical input. The control experiment
shows it is also the better choice for CQCC, since short clips cannot support
the long constant-Q filters.

---

## Appendix — Glossary

| Term | Meaning |
|---|---|
| **Bonafide** | Genuine human speech (ASVspoof terminology) |
| **Spoof** | Synthetic or converted speech |
| **CM** | Countermeasure — a spoofing detector |
| **LA** | Logical Access — synthetic speech injected directly |
| **EER** | Equal Error Rate — where false accepts = false rejects |
| **FAR / FRR** | False Acceptance / False Rejection Rate |
| **TTS / VC** | Text-to-Speech / Voice Conversion |
| **Vocoder** | Reconstructs a waveform from a spectral representation |
| **Cepstrum** | DCT of the log spectrum; separates source from filter |
| **Quefrency** | The cepstrum's x-axis (time-like, from a frequency transform) |
| **Q factor** | Centre frequency ÷ bandwidth |
| **VQT** | Variable-Q Transform — constant-Q with a bandwidth offset γ |
| **GMM** | Gaussian Mixture Model |
| **EM** | Expectation–Maximisation |
| **LLR** | Log-Likelihood Ratio |
| **RBF** | Radial Basis Function kernel |
| **SSL** | Self-Supervised Learning |
| **Shortcut learning** | Learning a predictive-but-non-causal cue |
| **Domain shift** | Test distribution differs from training distribution |
