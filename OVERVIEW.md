# OVERVIEW — the whole project, explained

**When the Call Is a Clone: Classical vs. Deep Learning for Voice-Deepfake
Detection, From the Lab to the Phone Line**

Nityanand Gupta · 2024101147 · IIIT Hyderabad · CS7.403 SMAI, Monsoon 2026

Read this end to end and you will understand what was built, **why each choice
was made**, what the numbers are, and how to defend all of it. Every figure
here is read from `voice_deepfake_detection/results/*.json` — nothing is
rounded from memory.

---

## 1. The one-paragraph version

Voice-cloning fraud arrives as a **phone call**, from a cloning tool nobody has
catalogued. Every academic benchmark, though, is clean studio audio from a
fixed, known list of algorithms — where deep models report under 1% error. I
built one classical detector and one deep-learning detector for the same task,
trained **both on lab data only**, then tested both **unmodified** at three
increasing levels of realism. The ranking of the two paradigms **flips twice**.
That is the result: in-domain accuracy predicts neither out-of-domain tier, so
a single benchmark cannot tell you what to deploy.

---

## 2. Why these datasets

### ASVspoof 2019 LA — the training and in-domain corpus

| Reason | Detail |
|---|---|
| **It has published baselines** | The official CQCC-GMM baseline (B01) scores **9.57% EER**. Without a published number to reproduce, I cannot prove my pipeline is correct — and everything downstream is worthless if it isn't. |
| **Generalisation is built into it** | Train has 6 attacks (A01–A06). Eval has **13 completely different attacks** (A07–A19). So even Tier 1 is already a mild generalisation test. |
| **Per-attack labels** | Every spoofed clip is tagged with which algorithm made it, which is what makes the per-attack error breakdown possible. |
| **Free and standard** | ~7 GB, no access request. It is *the* reference corpus in this field, so results are comparable to the literature. |

### In-the-Wild — the real-world corpus

| Reason | Detail |
|---|---|
| **Not lab-generated** | 31,779 clips of 58 public figures, genuine and cloned, collected from the internet. The cloning tools are **unknown and uncontrolled** — exactly the "unseen tool" scenario the project is about. |
| **The class balance flips** | ASVspoof is ~1 genuine : 9 cloned. In-the-Wild is **1.7 genuine : 1 cloned**. That flip is what forces a balance-free metric and makes the metric choice defensible rather than arbitrary. |
| **Reliable labels** | Published with the dataset (Müller et al., Interspeech 2022), so the ground truth isn't my guess. |
| **Free** | ~8 GB, no access request. |

> **"Why not just train on In-the-Wild?"** Then there is no experiment. The
> question is how a **lab-trained** detector behaves outside the lab. Training
> on the test domain answers a different and much easier question.

### Tier 3 — why it is simulated, not collected

There is **no public corpus** of cloned speech over real phone lines with
reliable labels. And a real-phone corpus would change the speakers, the cloning
tools *and* the channel all at once — nothing could be attributed to any of
them. Simulating the channel keeps Tier 2 and Tier 3 differing by **the channel
and nothing else**: same 31,779 clips, same speakers, same tools.

---

## 3. Why these models

### Classical arm (30% of the project)

**Why MFCC *and* CQCC, not one of them:**

- **MFCC** is the default speech feature — mel-spaced filters, which mimic human
  hearing and therefore pack resolution into *low* frequencies.
- **CQCC** is constant-Q, purpose-built for spoofing detection. Its resolution
  is geometric, so it keeps fine detail at **high** frequencies — which is
  where vocoder artifacts live.
- The contrast is the point. It makes the Tier 3 prediction **testable**: if a
  phone line deletes everything above 4 kHz, CQCC should lose more than MFCC.
  Without both features, that prediction can't be checked.

**Why GMM *and* SVM:**

- The **GMM with a likelihood-ratio score is the official ASVspoof baseline
  recipe.** Running it is what gives me a published number to validate against.
- The **RBF SVM** is the discriminative counterpart on the *identical* feature
  vector. Having both separates "this is a feature effect" from "this is a
  classifier effect."

**Why a 3 × 3 grid and not one classical system:** one configuration that
collapsed out of domain would prove nothing — it could be that model, that
feature set, or one unlucky hyperparameter. Nine systems test whether a pattern
holds *across* families.

### Modern arm (70%)

**Why wav2vec2-base specifically:**

| Reason | Detail |
|---|---|
| **Self-supervised pretraining is the paradigm** | It is pretrained on **960 hours of unlabelled speech**, so it brings a learned representation of speech rather than starting from scratch. That is exactly the modern approach the course asks to compare against a classical one. |
| **It fits the hardware** | 94.4M parameters fits comfortably in 8 GB VRAM. `large` and XLS-R do not. |
| **It is the most reproduced SSL speech model** | So the result is comparable to published work rather than being about an exotic variant. |
| **The comparison is paradigm vs paradigm** | Not "biggest model wins". Using `large` would confound "deep learning generalises differently" with "this particular model is bigger". |

**Why a linear head on mean-pooled states, and lr 1e-5 with warmup:** a linear
head keeps the comparison about the *representation*, not about a fancy
classifier bolted on top. A high learning rate is well known to destroy
pretrained representations, so a small rate with linear warmup is the standard
safe recipe.

---

## 4. The pipeline, step by step

```
ASVspoof 2019 LA train (25,380 clips, attacks A01–A06)
        │
        ├─► CLASSICAL ARM ──────────────────────────────┐
        │   MFCC-20 / CQCC-20 / CQCC-30                  │
        │   + Δ + ΔΔ  → mean & std pooling → 120-dim     │
        │   → GMM (likelihood ratio)  +  RBF SVM         │
        │   → also the official 512-component frame GMM  │
        │                                                 │
        └─► MODERN ARM ─────────────────────────────────┤
            wav2vec2-base, fine-tuned end to end         │
            linear head on mean-pooled hidden states     │
                                                          ▼
                                     Evaluate UNMODIFIED at 3 tiers
                                     on identical clips
```

**Every clip from every dataset is forced to 16 kHz and exactly 4.0 seconds**
(`config.py`: `SAMPLE_RATE=16000`, `CLIP_SECONDS=4.0`). Shorter clips are
repeat-padded, longer ones randomly cropped in training and centre-cropped at
evaluation. This is what makes the comparison *fair* rather than merely
parallel — both arms literally see the same waveform.

**Feature parameters** (`features.py`): 512-point FFT (32 ms), 25 ms window,
10 ms hop. MFCC uses 20 coefficients, CQCC uses 20 or 30. Each gets first and
second deltas, then mean and standard deviation over frames →
`[mean(static) | mean(Δ) | mean(ΔΔ) | std(static) | std(Δ) | std(ΔΔ)]`, which
is 6 × n_ceps dimensions (120 for the 20-coefficient features).

**Hyperparameters were chosen on the dev split only** — dev holds the *same six*
attacks as train, so it can select but must never be reported as a result:

| System | Selected |
|---|---|
| Pooled GMM, MFCC | k = 8 (dev EER 15.39%) |
| Pooled GMM, CQCC-20 | k = 8 (dev 3.41%) |
| Pooled GMM, CQCC-30 | k = 16 (dev 1.22%) |
| Pooled SVM, MFCC | C = 1, γ = 0.01 (dev 11.27%) |
| Pooled SVM, CQCC-20 | C = 10, γ = scale (dev 0.67%) |
| Pooled SVM, CQCC-30 | C = 10, γ = scale (dev 0.97%) |

---

## 5. The three tiers

| Tier | Dataset | What it tests | Genuine | Cloned | Total |
|---|---|---|---|---|---|
| Train | ASVspoof LA train | 6 known attacks | 2,580 | 22,800 | 25,380 |
| Tuning | ASVspoof LA dev | Same 6 — thresholds only | 2,548 | 22,296 | 24,844 |
| **1 — lab** | ASVspoof LA eval | **13 unseen** attacks | 7,355 | 63,882 | 71,237 |
| **2 — wild** | In-the-Wild | Unknown cloning tools | 19,963 | 11,816 | 31,779 |
| **3 — phone** | In-the-Wild + G.711 | Same clips, phone channel | 19,963 | 11,816 | 31,779 |

**How Tier 3 is made** (`src/telephony.py`): band-pass 300–3400 Hz (4th-order
Butterworth, zero-phase) → resample to 8 kHz (everything above 4 kHz is gone)
→ 8-bit G.711 mu-law companding round trip → back to 16 kHz so both models see
their expected input format.

Measured on a real clip: the passband survives at **−0.3 dB**; the 4–8 kHz band
drops **24.8 dB**. That upper band is where vocoder artifacts concentrate.

---

## 6. How performance is measured, and why

**EER (Equal Error Rate)** is the primary metric — the operating point where
the false-accept rate equals the false-reject rate.

- **Why not accuracy?** The class balance flips between tiers (1:9 → 1.7:1).
  Accuracy would reward a model for matching the prior, not for detecting
  anything. EER is computed within each class, so the flip cannot move it.
- **Why the official ASVspoof implementation, not sklearn's ROC?** So my 8.97%
  is directly comparable to their published 9.57%. A different EER definition
  would make the validation meaningless.
- **An EER above 50% is not "bad" — it is INVERTED.** The detector calls cloned
  audio real *more confidently* than it calls real audio real. It learned real
  structure and attached the wrong sign. **8 of the 10 systems cross 50% at
  some tier.** This one fact explains most of the result tables.

**Also reported:** per-class precision / recall / F1 and accuracy at every tier,
and per-attack accuracy across all 13 unseen attacks.

**Statistics:**
- **McNemar's test** compares two systems on the clips where they *disagree* —
  the only clips carrying information about which is better. 15 pairs at Tier 2
  and 15 at Tier 3; **30 of 30 significant**.
- **Bootstrap 95% CIs** on every Tier 2 and Tier 3 EER.

> With 31,779 paired clips, significance is almost guaranteed — so always quote
> the **effect size** with the p-value. The Tier 2 gap between the best
> classical system and wav2vec2 is real (p = 0.0024) and only **0.95 accuracy
> points**, which is far too small to choose a deployment on.

---

## 7. Two checks run against my own pipeline, before any claim

**Check 1 — reproduce a published number.**

| Frame-level GMM | Ours | Published | Gap |
|---|---|---|---|
| CQCC-30 | **8.97%** | 9.57% | −0.60 |
| CQCC-20 | 7.91% | 9.57% | −1.66 |

CQCC-30 lands within 0.6 points of the official B01 baseline. The pipeline
reproduces someone else's number, so the rest can be trusted.

**Check 2 — did my 4-second window flatter me?** Both frame GMMs came in
*better* than published, and two out of two in the same direction is
systematic, so I tested it rather than explaining it away. CQCC-30 was rebuilt
on **native-length audio**, changing nothing else:

| Configuration | Tier 1 EER |
|---|---|
| 4-second window | 8.97% |
| Native length | **6.69%** |

The window **costs 2.3 points** rather than buying them. It is *not* what beats
the baseline. This check reversed a number I had already presented.

---

## 8. The results

### All ten systems, all three tiers (EER %)

| System | Dev | Tier 1 lab | Tier 2 wild | Tier 3 phone |
|---|---|---|---|---|
| **wav2vec2-base** | 0.13 | **0.64** | 19.85 | **28.48** |
| CQCC-20 frame-GMM | 0.21 | 7.91 | 49.21 | 70.24 ⚠ |
| CQCC-30 frame-GMM | 0.04 | 8.97 | 54.99 ⚠ | 70.93 ⚠ |
| CQCC-30 pooled SVM | 0.50 | 11.51 | 88.90 ⚠ | 36.30 |
| CQCC-20 pooled GMM | 3.41 | 12.27 | **18.85** | 57.77 ⚠ |
| CQCC-20 pooled SVM | 0.59 | 12.51 | 85.23 ⚠ | 33.09 |
| CQCC-30 pooled GMM | 1.22 | 12.63 | 21.62 | 52.76 ⚠ |
| MFCC frame-GMM | 8.60 | 13.57 | 35.54 | 42.92 |
| MFCC pooled SVM | 10.94 | 14.97 | 47.94 | 51.37 ⚠ |
| MFCC pooled GMM | 15.39 | 17.13 | 34.23 | 55.66 ⚠ |

⚠ = inverted (worse than chance).

### The main finding: the ordering flips twice

```
Tier 1  lab     wav2vec2  0.64%  vs   7.91%   →  modern wins by 12×
Tier 2  wild    wav2vec2 19.85%  vs  18.85%   →  classical, by 1.0 point
Tier 3  phone   wav2vec2 28.48%  vs  33.09%   →  modern again
```

Note that **"best classical" is a different system at every tier** — CQCC-20
frame-GMM, then CQCC-20 pooled GMM, then CQCC-20 pooled SVM. No single
classical system is consistently good.

**Read across a row, not down a column.** The best lab system (7.91%) is the
**worst** on a phone line (70.24%). The Tier 2 champion (18.85%) is **inverted**
there (57.77%).

> ### ⚠ The trap: the CQCC SVMs "improve" by 52 points at Tier 3
>
> 85–89% → 33–36% is **not recovery**. They were **inverted** at Tier 2.
> Destroying an inverted detector's signal walks it back toward chance *from the
> far side*. Only movement toward a low EER from **below** 50% is an
> improvement. Say this before anyone asks.

### wav2vec2's class-level performance

| Tier | Accuracy | Bonafide F1 | Spoof F1 |
|---|---|---|---|
| 1 — lab | 99% | 0.970 | 0.996 |
| 2 — wild | 80% | 0.836 | 0.750 |
| 3 — phone | 72% | 0.761 | 0.652 |

### Per-attack: what a single EER hides

| Attack | wav2vec2 | CQCC-20 pooled GMM |
|---|---|---|
| A07–A09 | 100% | 100% |
| A10 | 97.0% | 92.5% |
| A12 | 100% | 88.7% |
| **A17** | 99.9% | **36.9%** |
| **A18** | 96.1% | **38.5%** |
| A19 | 99.6% | 95.2% |

**A17 is the standout.** It is a waveform-filtering voice conversion that
leaves no vocoder signature, and it defeats most classical systems — it is the
worst attack for 6 of the 9 classical systems (as low as **24.4%** for the
CQCC-30 SVM) while the rest of the eval set is near-solved. A headline EER
averages over attacks that are nowhere near equally hard.

---

## 9. Why it happens — two independent lines of evidence

### Evidence 1: the feature ablation (the mechanism)

Remove one block of the pooled vector at a time, refit the GMM, measure at
every tier. EER % as **T1 / T2 / T3**:

| Blocks kept | MFCC | CQCC-20 | CQCC-30 |
|---|---|---|---|
| full vector | 17.13 / 34.23 / 55.66 | 12.27 / 18.85 / 57.77 | 12.63 / 21.62 / 52.76 |
| static only | 18.91 / 34.74 / 56.40 | 14.68 / 23.40 / 54.57 | 16.60 / 20.49 / 48.28 |
| **deltas only** | 21.50 / 39.04 / **36.88** | 20.99 / 26.01 / **37.90** | 17.73 / 21.56 / **35.39** |
| **mean only (no std)** | 20.14 / **34.01** / 57.29 | 15.70 / **36.95** / 67.27 | 13.77 / **54.39** / 64.69 |

**Two findings, both counter-intuitive:**

1. **For CQCC, the std half looks nearly redundant in the lab and carries the
   real-world robustness.** Dropping it costs only 3.4 and 1.1 points at
   Tier 1 — nothing. At Tier 2 it costs **+18.1 (CQCC-20) and +32.8
   (CQCC-30)**. If you had pruned that block on benchmark evidence you would
   have destroyed the generalisation and Tier 1 would never have told you.

   *Be precise about the scope:* this holds for the two CQCC families. For
   MFCC, dropping std is neutral at Tier 2 (−0.2) — and it is instead the
   **mean** block that MFCC depends on there (+11.5 when removed). So the
   lesson is "the benchmark cannot tell you which block to keep", not "std is
   always the important one".
2. **At Tier 3 the static coefficients are *actively harmful* for CQCC.**
   Keeping only the deltas takes CQCC-20 from **57.77% (inverted) → 37.90%**,
   and CQCC-30 from 52.76% → 35.39%. Static carries the spectral envelope,
   which is exactly what the channel mangles. Deltas carry change over time,
   which survives band-limiting.

That second one is the **cause** behind the Tier 3 prediction holding, not just
a confirmation of it.

*Stated limitation:* the component count is held at whatever dev selected for
that family rather than re-tuned per configuration, because re-tuning would
confound "this block carries information" with "this block suited a different
k". The `full` row reproduces the main run exactly for all three families,
which is the check that the ablation is ablating the real system.

### Evidence 2: inside the modern model

**t-SNE of the embeddings** — same model, same layer, 3,000 class-balanced
clips per tier. The classes separate cleanly in the lab, smear together on
real-world audio, and more so through the phone line. The generalisation
failure is visible **in the representation itself**, not only inferred from an
EER.

**Attention entropy** — measured per layer for clips the model gets right
versus wrong, at each tier's own EER threshold:

| Tier | max \|Cohen's d\| | within bonafide | within spoof |
|---|---|---|---|
| 1 — lab | **2.58** (layer 12) | **4.02** | 2.29 |
| 2 — wild | 0.25 | 0.83 | 0.61 |
| 3 — phone | 0.27 | 0.81 | 0.80 |

In the lab, the clips the model gets **wrong** carry visibly more *peaked*
attention in the top layers. Out of domain that collapses to |d| ≤ 0.83. **The
model's errors are legible from the inside in the lab and stop being legible
exactly where the classes stop separating** — the same domain split, measured a
second, independent way.

*The confound, checked:* at Tier 1 the model makes so few errors that only
**46 misclassified bonafide clips exist in the whole eval split**, so the wrong
group is 46 bonafide / 60 spoof against the correct group's 60/60. A class
difference in entropy could masquerade as an error effect. Comparing *within*
a single class does not weaken it — it strengthens it to d = 4.02.

*What this is not:* attention weights are **not** a faithful account of a
decision. This is a description of internal behaviour that tracks the failure.
It does not establish a cause.

### The underlying explanation: shortcut learning

In ASVspoof, genuine speech is clean studio recording and the fakes are
synthesiser output — so **"clean and well-recorded" is a near-perfect proxy for
"real"**. In the wild the cue *reverses*: genuine audio is noisy podcast and
interview recording, while the fakes are polished text-to-speech. A model that
learned the shortcut applies the same rule and lands confidently on the wrong
answer. That is what an 85% EER means — not a weak detector, a **backwards**
one.

---

## 10. Problems hit during implementation, and how each was fixed

| Problem | Fix | Evidence it worked |
|---|---|---|
| CQCC at 96 bins/octave needs **8.83 s** of audio under a plain constant-Q transform; clips are 4 s | Used the **variable-Q** form with the γ bandwidth offset — what the reference implementation actually does, not what the paper spells out | Requirement drops to **0.29 s** |
| ASVspoof origin server served at 0.08 MB/s | Pulled from a HuggingFace mirror, then verified every clip and label against the official protocol files | **0 mismatches across 121,461 clips** |
| **The telephony codec was silently skipped** — Tier 3 returned *exactly* the Tier 2 number | Found a branch bypassing the dataset's own `read()`; every tier now goes through one code path | Tier 3 audio differs on **100% of clips** |
| A 512-component GMM cannot be fitted to 2,580 bonafide pooled vectors | Ran the official recipe **frame-level** for the baseline check, and the proposal's **pooled** configuration separately | Both reported — 8.97% vs 9.57% published |
| Loading the eval audio column peaked at 4.4 GB RAM | Load only the rows actually sampled, remap the indices | Runs inside 16 GB with the GPU busy |

**The third row is the one worth telling properly.** A bypassed codec does not
raise an error — it returns a perfectly plausible number. It was caught because
Tier 3 came back *exactly* equal to Tier 2, which is a **signature, not a
result**. Two independent pipelines agreeing to four decimal places is not
something to celebrate.

---

## 11. What the project establishes — and what it does not

**Established: the ranking depends on the domain.** Measured on identical clips
at three tiers, with 30 of 30 paired McNemar tests significant and bootstrap
CIs throughout. One benchmark number cannot tell you which paradigm to deploy.

**Established: a mechanism, from the ablation.** The vector blocks that look
cheapest on the benchmark carry the real-world robustness, and at Tier 3 the
static coefficients are actively harmful for CQCC.

**Claimed precisely: attention describes the failure; it does not explain it.**
Errors are legible inside the model in the lab and not outside it. I do not
claim that as the cause.

**The practical answer:** no system here is deployable on a phone line.
**28.48% EER is roughly one error in every 3.5 calls.**

**Honest limits, to state if asked rather than volunteer:**
- The EER threshold is read on the **test set** — standard ASVspoof protocol,
  and what makes 8.97 comparable to 9.57, but a deployed detector would not get
  it. Every number here is a ceiling. It does not affect the *comparison*,
  because all ten systems get the same treatment.
- **One pretrained checkpoint, one fine-tuning run, one seed.** The bootstrap
  CIs quantify test-set sampling noise, not training noise.
- **Tier 3 is a simulation.** It omits packet loss, jitter, echo and handset
  response — all of which make detection *harder*, so it is an optimistic
  estimate.

---

## 12. The hard questions, with answers

### ⭐ "wav2vec2 is pretrained on huge data — doesn't it need much more training data than 25,380 clips?"

**This is the question you were asked last time. Answer it in four moves.**

**Move 1 — the evidence says it is not undertrained.** wav2vec2 reached
**0.13% EER on dev and 0.64% on Tier 1**, a **12× margin** over the best
classical system, converging by epoch 2. A model starved of data does not do
that. In-domain there is essentially **no headroom left** — you cannot improve
much on 0.64%.

**Move 2 — needing little fine-tuning data is the entire point of
pretraining.** The 960 hours of unlabelled speech is where the representation
was learned. Fine-tuning only has to teach it a *binary decision* on top of an
already-learned representation of speech, which is why a few tens of thousands
of clips is a normal and sufficient budget. If wav2vec2 had needed hundreds of
hours of *labelled* spoofing data, that would be an argument against
self-supervised pretraining, not for it.

**Move 3 — more of the same data cannot fix this failure, because the failure
is not underfitting.** The model does not fail at Tier 2 and Tier 3 because it
saw too few examples. It fails because of **domain shift**: it learned
"clean recording = genuine", which is true in ASVspoof and *reverses* in the
wild. Adding more ASVspoof clips would make it better at ASVspoof — that is,
**better at the shortcut**. The ablation and the t-SNE both show this is a
representation/domain problem, not a sample-size problem.

**Move 4 — concede what is genuinely true, and name it precisely.** More
**diverse** training data — multiple corpora, codec and noise augmentation —
very likely *would* improve out-of-domain robustness, and that is a known
result in the literature. Two honest points about it:

- It would be a **different experiment**. The protocol here is that both arms
  train on **exactly the same clips**. Giving wav2vec2 extra data breaks the
  like-for-like comparison, which is the thing the course asked for.
- It was **deliberately out of scope in the approved proposal**, which noted
  ASVspoof5 as optional additional training diversity and explicitly did not
  promise it.

**One-sentence version if you only get one:**
> "It isn't data-starved — it hits 0.64% in-domain with a 12× margin. The
> failure out of domain isn't underfitting, it's domain shift: more ASVspoof
> data would only make it better at the shortcut. More *diverse* data would
> help, but that breaks the equal-data protocol this comparison depends on."

---

### "So which model is better?"

The trap is answering it. The ordering **flips twice**, so the question is
malformed: in-domain accuracy predicts neither out-of-domain tier. If pressed
for a practical answer: wav2vec2 is the best system on a phone line, which is
the condition that matters, and it is still **not usable** at 28.48%.

### "Your classical baseline beats the published one — did you do something wrong?"

I thought so too, which is why I tested it. The 4-second window turned out to
**cost** 2.3 points, not buy them (8.97% windowed vs 6.69% native). So the
window is not the explanation. The remaining differences are implementation
details — feature library, exact CQCC parameterisation — and the gap is 0.6
points on CQCC-30, which is within the range of such differences.

### "Where does the EER threshold come from?"

It equalises the two error rates **on the test set itself**. That is the
standard ASVspoof protocol and it is what makes my 8.97% comparable to their
9.57%. But be straight: a deployed detector picks a threshold in advance, so
every number here is a best case. It does not affect the comparison — all ten
systems get identical treatment.

### "Only one seed?"

Yes — one pretrained checkpoint, one fine-tuning run. The bootstrap CIs cover
test-set sampling noise, not training noise. With a 12× gap at Tier 1 and a 2×
gap at Tier 3, the ordering is not seed-sensitive. The **1-point Tier 2 gap
might be**, which is exactly why I quote the effect size there rather than just
the p-value.

### "Isn't the whole thing just that your model overfit to ASVspoof?"

Yes — and that was **hypothesis H2, written in the proposal before anything
ran**. The later tiers exist to expose and measure that, not to hide it. A
detector that collapses out of domain *is* the finding.

### "Did attention explain why wav2vec2 holds up better?"

No, and I won't claim it did. It shows the errors are legible from the inside
in the lab and not outside it — a description that tracks the failure. A causal
claim would need an intervention: ablate the heads carrying the effect and show
the errors move. I did not run that.

### "Why 4-second clips?"

Three reasons: it's the standard window in the anti-spoofing literature; it
makes both arms see *literally identical* input, which is what makes the
comparison fair; and it bounds memory. And it was **tested** rather than
assumed — see Check 2.

### "Why didn't you use a bigger model like wav2vec2-large or XLS-R?"

8 GB of laptop VRAM, and more importantly the comparison is **paradigm vs
paradigm**. A larger model would confound "deep learning generalises
differently" with "this particular model is bigger".

---

## 13. Where everything lives

```
ENDSEM/
├── OVERVIEW.md                    ← this file
├── COMMANDS.txt                   every command, verified
├── final/                         ← the submission deck
│   ├── Final_Presentation.pptx/.pdf   16 slides
│   ├── SPEAKER_NOTES.md/.pdf          what to say, per slide
│   └── make_final_deck.py
├── supporting_material/
│   ├── final_report.html          every table + chart + analysis
│   ├── VIVA_QUESTIONS.md          58 Q&A
│   ├── THEORY_GUIDE.md            the concepts, no code
│   ├── final_presentation.pptx    the 30-slide full record
│   └── figures/                   14 PNGs
└── voice_deepfake_detection/
    ├── src/
    │   ├── config.py              every path and constant
    │   ├── data.py                datasets + fix_length
    │   ├── features.py            MFCC / CQCC extraction
    │   ├── telephony.py           the Tier 3 channel
    │   ├── classical.py           GMM + SVM, all tiers
    │   ├── wav2vec2.py            the modern arm
    │   ├── ablation.py            the feature ablation
    │   ├── attention.py           attention on errors
    │   ├── tsne_embeddings.py     the representation plot
    │   ├── analysis.py            McNemar + per-attack
    │   └── metrics.py             EER, CIs, McNemar
    ├── notebooks/                 01–05, executed with outputs
    ├── results/                   every number, as JSON + .npy scores
    └── run_all.py                 the pipeline driver
```

**To rerun anything:** `COMMANDS.txt` has every command, and each was actually
executed before being written down. `python run_all.py` drives the whole
pipeline and skips stages whose outputs are already cached.

---

## 14. The five numbers to know cold

| | |
|---|---|
| **0.64 / 19.85 / 28.48** | wav2vec2 across the three tiers |
| **7.91 / 18.85 / 33.09** | best classical at each tier — a *different* system each time |
| **8.97 vs 9.57** | the validation against the published baseline |
| **18.85 → 57.77** | the Tier 2 champion collapsing on the phone line |
| **>50% = INVERTED** | not merely bad — 8 of the 10 systems cross it |

**If you get one sentence:**

> Deep learning is twelve times better in the lab, *loses* on real-world audio
> and wins again over a phone line — so in-domain accuracy predicts neither
> out-of-domain tier, and a single benchmark cannot tell you what to deploy.

**If you get a second:**

> The ablation says why: the parts of the feature vector that look cheapest on
> the benchmark are the ones carrying real-world robustness, and over a phone
> line the static coefficients are not merely useless but actively harmful.
