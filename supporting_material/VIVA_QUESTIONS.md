# 50 Viva Questions, with answers

**When the Call Is a Clone** — Nityanand Gupta · 2024101147 · CS7.403 SMAI

Read straight through and you have the whole project: why it exists, what was
built, why each choice was made, what the numbers are, and where the limits
are. Every figure here is from `results/*.json` or measured.

---

## Part 1 — The project and why it exists

### 1. In one sentence, what is this project?

A controlled comparison of one classical and one deep-learning voice-deepfake
detector, trained only on lab data, then evaluated unmodified on real-world
audio — to see which paradigm survives the move out of the benchmark, and why.

### 2. What is the research question, precisely?

Not "which model scores higher". It is: **does benchmark performance predict
real-world performance**, and if it does not, what mechanism explains the gap.
A score table alone would not be a result; the explanation is the deliverable.

### 3. Why does this matter?

Every academic anti-spoofing benchmark is built on clean studio recordings and
a fixed, known set of synthesis algorithms. A detector can score 99% there and
still fail on a cloning tool it has never heard, over a phone line. If that is
true, benchmark numbers are not evidence of deployment readiness — and the
field reports benchmark numbers.

### 4. What is the 70/30 split?

The course requires a modern method and a classical one. wav2vec2-base is the
70% arm; MFCC/CQCC into GMMs and an RBF SVM is the 30% arm.

### 5. What makes this an experiment rather than two models side by side?

Both arms train on identical data and see **byte-identical audio** — 16 kHz
mono, exactly 4 seconds, through the same windowing function. Nothing is
retrained or re-tuned per evaluation tier. So any difference is attributable
to the paradigm, not to preprocessing or tuning.

---

## Part 2 — Data

### 6. Which datasets, and why those?

**ASVspoof 2019 LA** because it is the field's reference benchmark, so
published baselines exist to validate against — without one, an implementation
is unfalsifiable. **In-the-Wild** because a generalisation test has to be a
different corpus, not a held-out slice of the same one.

### 7. Give the exact splits and class counts.

| Split | Role | Genuine | Spoof | Balance |
|---|---|---|---|---|
| LA train | fit | 2,580 | 22,800 | 1 : 8.8 |
| LA dev | tune | 2,548 | 22,296 | 1 : 8.8 |
| LA eval (Tier 1) | test | 7,355 | 63,882 | 1 : 8.7 |
| In-the-Wild (Tier 2) | test | 19,963 | 11,816 | **1.7 : 1** |

### 8. Why is the In-the-Wild balance worth pointing out?

Because it **inverts**. ASVspoof has about nine spoofed clips per genuine one;
In-the-Wild has more genuine than spoofed. Any metric that depends on the class
prior measures a different thing on each tier. The majority-class baseline is
89.68% on Tier 1 and 62.82% on Tier 2 — the same accuracy figure means very
different things.

### 9. Is Tier 1 really "in-domain" if the attacks are unseen?

It is in-domain in *recording conditions*, which is the axis under study. The
attacks are not shared at all: training uses A01–A06, Tier 1 uses A07–A19.
So even the in-domain number is already an unseen-attack number over 71,237
clips.

### 10. Where did the audio come from, and can it be trusted?

The Edinburgh origin server was serving at about 0.08 MB/s, so audio came from
a HuggingFace parquet mirror. A mirror is only safe if it is checked: every
clip was verified against the official protocol — file IDs, labels, attack IDs
— giving **0 mismatches across 121,461 clips**. Labels are always read from the
protocol files, never from the mirror's own label column. A mirror can give you
bad audio; it is never allowed to give you bad ground truth.

### 11. Why not just train on In-the-Wild?

That defeats the experiment. The question is whether a *lab-trained* detector
transfers; training on the real-world set leaves nothing to test transfer with.
It is the right *augmentation* instinct, and it is the natural follow-up.

---

## Part 3 — Preprocessing

### 12. What preprocessing is applied?

Decode to mono float32, resample to 16 kHz, force every clip to exactly 4.0 s
(64,000 samples). Short clips are repeat-padded; long clips are randomly
cropped during training and centre-cropped at evaluation.

### 13. Why repeat-pad instead of padding with silence?

A silent tail correlates with the original clip length, so silence padding
hands the model a cue **manufactured by my own pipeline**. A repeat seam is
less learnable than a block of digital silence. It is also the ASVspoof
convention.

### 14. Why random crop in training but centre crop at evaluation?

Random cropping is free augmentation — the model sees different windows of the
same clip across epochs. Centre cropping at evaluation makes a score
reproducible: the same clip must always produce the same number.

### 15. Why 4 seconds specifically?

It is one constant in `config.py`. It must be fixed so both paradigms see
identical input. 4 s sits just above the ~3.5 s mean clip, so most clips are
cropped rather than padded.

### 16. Why no pre-emphasis, VAD, or cepstral mean normalisation?

**This is deliberate and it is the one to defend.** The project is about
recording conditions. CMVN subtracts the per-utterance mean, which is exactly
the channel offset under study — normalising it away would erase the
phenomenon being measured, not control for it. And any transform is a confound
unless both arms receive it identically.

---

## Part 4 — Features

### 17. Which features, and why those two?

MFCC because it is the universal baseline — including it is what makes "CQCC
is better here" a measurement rather than an assertion. CQCC because the
approved proposal commits to it and it is the ASVspoof baseline feature.

### 18. What is the mechanism by which CQCC beats MFCC here?

Mel spacing is designed for human hearing, so it deliberately compresses the
high-frequency band — and vocoder artifacts concentrate exactly there. CQCC's
geometric spacing does not discard it. Frame-level Tier 1: **CQCC-20 7.91%
against MFCC 13.57%**, with classifier, audio and window held fixed.

### 19. So constant-Q is the key ingredient?

Be careful — that overclaims. What helps is **not discarding the high band**.
Constant-Q achieves that, but it is not the only way to, and this experiment
does not isolate constant-Q as the cause.

### 20. Why both 20 and 30 CQCC coefficients?

Because the sources disagree. The B01 write-up describes 29 coefficients plus
the 0th; the released code ships 19 plus the 0th. Running both settles it
empirically: **30 lands 0.60 pp from the published figure, 20 lands 1.66 pp
off.**

### 21. Did you hand-pick individual cepstral coefficients?

No. `librosa.feature.mfcc(n_mfcc=20)` returns coefficients 0–19, a contiguous
prefix; CQCC takes `dct(M)[:n_keep]`. Truncating to the low-order prefix is
**low-pass filtering the spectral envelope** — low orders carry vocal tract and
channel, high orders carry pitch fine structure.

### 22. Did you keep the 0th coefficient?

Yes, in both features. The 0th is frame log-energy, i.e. loudness. That is
worth being upfront about: it is the most direct encoding of recording level in
the vector, and keeping it is what the ASVspoof baseline does — dropping it
would break the like-for-like comparison. If anything it *strengthens* the
shortcut argument. Whether dropping C0 reduces the collapse is a clean
experiment and belongs to the feature ablation.

### 23. Why deltas and delta-deltas?

A single frame cannot see transitions. Vocoder artifacts are often *temporal* —
frame-to-frame discontinuity at synthesis boundaries — and are invisible to
static coefficients. Static + Δ + ΔΔ gives 60 dimensions per frame for a
20-coefficient feature, 90 for a 30-coefficient one.

### 24. Give the exact extraction parameters.

| | MFCC | CQCC-20 | CQCC-30 |
|---|---|---|---|
| Transform | STFT → mel | variable-Q | variable-Q |
| Window / hop | 25 ms / 10 ms | — / 16 ms | — / 16 ms |
| Filterbank | 70 mel, 20 Hz–8 kHz | 96 bins/octave × 9 | 96 bins/octave × 9 |
| Static cepstra | 20 | 20 | 30 |
| Dims per frame | 60 | 60 | 90 |
| Frames per 4 s | 401 | 251 | 251 |
| Pooled vector | 120 | 120 | 180 |

### 25. What is "pooling" here?

Mean and standard deviation of each coefficient over the clip's frames. A
20-coefficient feature with deltas is 60 dims per frame, so mean+std gives 120
numbers per clip. It throws away all temporal ordering — which is exactly why
it is interesting that it generalises best.

---

## Part 5 — Inside CQCC

### 26. Why is CQCC not simply a constant-Q transform?

Because a plain constant-Q transform **cannot be applied to these clips at
all**. At B = 96, Q = 138, and the filter at fmin = 15.625 Hz has length
Q·fs/f = 141,312 samples = **8.83 seconds**. The clips are 4 seconds.

### 27. So how is it made to work?

The reference implementation passes a **bandwidth offset γ** into the
filterbank, making it a *variable*-Q transform:

> bandwidth = f / Q + γ,  so  L(f) = Q·fs / (f + Q·γ)

With γ = 3.3026 Hz the lowest filter becomes 4,684 samples = **0.29 s**, which
fits comfortably. The paper says what the method is; the reference code carries
the detail that makes it computable.

### 28. How were γ and Q chosen?

**Neither was chosen.** Both follow from B = 96, the official configuration:

> α = 2^(1/B) − 1 = 0.007246  →  Q = 1/α = **138.0**
> γ = 228.7 · (2^(1/B) − 2^(−1/B)) = **3.3026 Hz**

228.7 is the Glasberg–Moore ERB constant, so γ makes the bandwidths
auditory-filter-like. Using the same γ as the reference is what reproduces its
filterbank.

### 29. Why B = 96?

It is the published CQCC configuration, kept deliberately — the classical arm's
job is to reproduce a published number, and B determines the whole filterbank,
so varying it means validating against nothing. It gives 96/12 = **8 bins per
semitone** (⅛-semitone resolution) and 864 bins over 9 octaves. B also fixes Q,
and so filter length: at B = 192 the lowest filter would be 0.59 s instead of
0.29 s.

### 30. What is the fused-matrix optimisation?

The naive path interpolates 864 geometric bins up to 8,118 uniform points, runs
a full DCT at that length, then keeps 20 coefficients — computing 8,118 values
to keep 20. Both steps are linear, so they compose into one precomputed 20×864
matrix. **Measured at about 20× faster (68.1 ms → 3.3 ms per clip), and exact:
the two paths agree to 1.2e-14.** Reproduce it with `python src/cqcc.py`.

---

## Part 6 — The classical models

### 31. How does the GMM detector work?

Two models, not one. Fit a GMM on genuine training clips and a second on
spoofed ones, each modelling its own class density. Score a clip by the
**log-likelihood ratio**:

> s(x) = log p(x | bonafide) − log p(x | spoof)

Positive means more genuine. Higher = more bonafide is the convention
everywhere in the project.

### 32. How is the GMM fitted?

Expectation–Maximisation. E-step computes responsibilities
γ(n,k) = π_k·N(x_n | μ_k, Σ_k) / Σ_j π_j·N(x_n | μ_j, Σ_j); M-step updates
μ_k, σ²_k and π_k as responsibility-weighted moments. Diagonal covariance,
implemented in PyTorch so it runs on the GPU.

### 33. Why diagonal covariance?

The DCT in the cepstrum has already largely decorrelated the filterbank
energies — that is what the DCT buys. Practically: at 512 components over
90-dimensional frames, full covariance is ~2.1 M parameters per model against
46,000 diagonal, and full covariances go singular on sparsely-occupied
components. It is also what the baseline being reproduced uses.

### 34. How does the SVM score a clip?

RBF kernel, f(x) = Σ α_i y_i K(x_i, x) + b with K(x,x') = exp(−γ‖x−x'‖²). The
code takes **−decision_function(X)**, because sklearn puts class 1 (spoof)
positive and the project convention is higher = bonafide. That sign flip is
deliberate — the inversions reported later are real behaviour, not a sign bug.

### 35. Why run both pooled and frame-level configurations?

They answer different questions. Pooled mean/std is what the proposal
specifies. Frame-level with 512 components is the official baseline recipe and
**the only configuration that can reproduce a published number** — 512
components cannot be fitted to 2,580 pooled vectors. Running only the pooled
version would have made a correct implementation look like a failed validation.

### 36. How does a frame-level GMM produce one score per clip?

Score every frame, then average: s_clip = (1/T)·Σ_t [log p(x_t|bona) −
log p(x_t|spoof)]. The mean — not the sum — so clips of different length stay
comparable. That averaging is why clip length matters and why the windowing
control exists.

### 37. How were the hyperparameters chosen?

All on the **dev** split, which holds the same six attacks as training, so it
can choose but must never be reported. Pooled GMM components swept over
{1,2,4,8,16,32} → 8 for MFCC and CQCC-20, 16 for CQCC-30. SVM over C ∈ {1,10,
100} × γ ∈ {scale, 1e-3, 1e-2} → **C=10/γ=scale for both CQCC SVMs, C=1/γ=0.01
for MFCC**. 512 for frame-level GMMs is not tuned at all — it is the
baseline's spec.

### 38. Why does the SVM grid show 0.67% when the table says 0.59%?

Because they are two different steps, not a disagreement.

**Step 1, search.** Each of the nine grid cells is fit on a 5,580-clip
stratified subsample of train and scored on 6,000 dev clips. An RBF SVM is
roughly quadratic in training size, so nine full-train fits would have cost
more than the rest of the classical arm put together. These scores exist only
to *rank* the nine candidates.

**Step 2, refit.** The winning (C, γ) is retrained on all 25,380 training
clips and scored on all 24,844 dev clips. For CQCC-20 that gives **0.59%**;
CQCC-30 gives 0.50%; MFCC gives 10.94%. Those are the numbers in the table
and the ones to quote.

The refit sees about 4.5× the training data, so it lands below the grid score.
The pooled GMM sweep needs no subsample, which is why its curve and the table
agree to the digit while the SVM's do not. Either way the *selection* is
unchanged: C=10, γ=scale.

**And is the choice sensitive?** No, which is the reassuring part. The CQCC GMM
curves fall steeply to about four components then flatten — 8 versus 32 is a
tenth of a point. In the **CQCC-20** SVM grid 4 of 9 cells tie exactly; CQCC-30
ties 3. With several settings equally good, no reported result can depend on
picking the right one. The scan runs C ascending, so the tie resolves to the
smallest C among the tied cells — the least complex of the equally good models.

---

## Part 7 — The modern model

### 39. What is the modern arm?

`facebook/wav2vec2-base` — 94.4 M parameters, self-supervised contrastive
pretraining on 960 h of unlabelled speech — fine-tuned end to end with a linear
head over mean-pooled hidden states.

### 40. Why base rather than XLS-R or large?

Everything runs on one laptop with an 8 GB GPU; base fits and XLS-R does not.
More importantly the argument *predicts* that extra capacity would push Tier 1
lower without helping Tier 2, which is the claim actually worth testing.

### 41. What is frozen, and why?

The convolutional feature extractor (`feature_extractor._freeze_parameters()`).
The raw-waveform CNN learns generic low-level filters; fine-tuning it on 25,380
clips risks destroying pretrained structure for no gain. The transformer layers
do update.

### 42. Why learning rate 1e-5 with warmup?

A high learning rate on a pretrained transformer causes catastrophic forgetting
of exactly the representations you are paying for. 1e-5 with 10% linear warmup
is the conservative fine-tuning recipe. Three epochs; the best checkpoint was
epoch 2.

### 43. Why a plain mean-pool and a linear head?

Deliberately minimal. A sophisticated head would make the comparison about head
design rather than about paradigm. 4 seconds at 16 kHz gives 199 transformer
frames (total conv stride 320, ≈20 ms), mean-pooled to a 768-dim vector.

---

## Part 8 — Metrics and statistics

### 44. Why EER and not accuracy?

At 9:1 imbalance, "always say cloned" scores **89.68%** on Tier 1 — a useless
detector with a flattering number. EER needs no chosen threshold, so it
measures how well scores *rank* clips, and it is computed within each class, so
it does not move when the class prior inverts between tiers.

### 45. How is EER computed, and where does the threshold come from?

Sweep the threshold across every score. FRR(τ) is the fraction of genuine clips
below it, FAR(τ) the fraction of spoofed clips above it. They cross exactly
once; EER is the rate at that crossing. **The threshold is an output, not an
input** — it is recovered afterwards only to report accuracy and F1.

### 46. Why the official ASVspoof implementation rather than sklearn's ROC?

Because the whole point of the classical arm is comparability with a published
9.57%. A slightly different EER definition would make that validation
meaningless.

### 47. Your accuracy and F1 numbers — what is the caveat?

They are read at **each system's own equal-error threshold on the tier being
reported**, which is an oracle operating point chosen with the test labels in
hand. They are an optimistic upper bound. EER itself is threshold-free and
unaffected, which is why it is the headline metric. Whether a dev-chosen
threshold survives the domain shift is untested and is the obvious next step.

### 48. What does McNemar's test add that the confidence intervals do not?

The bootstrap intervals are **marginal** intervals on two estimates computed
from the *same* 31,779 clips, so they are correlated — non-overlap is not a
significance test. McNemar asks the right question: among clips where the two
systems disagree, is the split further from 50/50 than chance allows? Result:
9,861 discordant clips, 5,082 favouring the pooled GMM against 4,779 favouring
wav2vec2, **p = 0.0024**.

---

## Part 9 — Results and the explanation

### 49. State the headline result.

In the lab, modern wins decisively: **0.64% against 7.91%** for the best
classical system, about twelve times better. On real-world audio it does not
win: **19.85% [19.41–20.26] against the pooled CQCC-20 GMM's 18.85%
[18.41–19.31]**, and McNemar says the classical system is genuinely ahead at
p = 0.0024. But the effect is **0.95 accuracy points**, and at n = 31,779 all
fifteen tested pairs are significant — so quote the effect size with the
p-value, always. The finding is the **collapse of a twelve-fold advantage**,
not a classical victory.

### 50. Why does it happen, and how confident are you?

**Shortcut learning.** In ASVspoof, genuine speech is clean studio recording
and spoofed speech is synthesiser output, so "clean and well-recorded" is a
near-perfect proxy for "real". In the wild the cue *reverses* — genuine audio
is noisy podcast and interview recording, the fakes are polished TTS — so a
model that learned it lands confidently on the wrong answer. That is what an
85% EER means: not a weak detector, a backwards one.

Stated carefully: **model family predicts wild-domain behaviour better than lab
rank does** — mean Tier 2 EER is 24.90% for pooled GMMs, 46.58% for frame-level
GMMs, 74.02% for SVMs. It is a tendency, not a law: across all ten systems the
rank correlation between Tier 1 EER and degradation is only ρ = −0.28
(p = 0.43), and wav2vec2 has the most capacity *and* the second-best wild EER.

---

## The five numbers to know cold

| | |
|---|---|
| **0.64 / 19.85** | modern, lab then wild |
| **7.91** | best classical in the lab — the 12× denominator |
| **8.97 vs 9.57** | the validation against the published baseline |
| **18.85** | best system in the wild, and it is classical |
| **p = 0.0024, 0.95 points** | McNemar — always say both |

## If you only get one sentence

> Modern ML is about twelve times better in the lab and no better in the wild —
> because the benchmark lets both paradigms learn "clean recording = genuine",
> and that cue reverses in the real world.
