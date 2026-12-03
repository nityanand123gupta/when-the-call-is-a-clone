# Speaker notes — 15-slide submission deck

**When the Call Is a Clone** · Nityanand Gupta · 2024101147 · CS7.403 SMAI

Timed for **~13 minutes** of speaking, leaving room for questions. The
30-slide deck in `supporting_material/` is the full record and the backup for
any number you are challenged on; this is the one to present from.

The flow is the eight sections the brief asked for, and the ribbon at the top
of every slide tells the audience which one they are in.

| Section | Slides | Time |
|---|---|---|
| Motivation | 2 | 50s |
| Problem statement | 3 | 55s |
| Hypothesis | 4 | 60s |
| Dataset | 5–6 | 1m40s |
| Methodology | 7–8 | 1m40s |
| Experiments | 9–10 | 1m35s |
| Results | 11–13 | 3m10s |
| Challenges | 14 | 55s |
| Conclusion | 15–16 | 1m30s |

---

## Slide 1 — Title *(~10s)*

Name, roll number, solo project. Don't linger.

---

## Slide 2 — Motivation *(~50s)*

**Say:** $893 million lost to AI-enabled fraud in a single year, across 22,364
complaints — and researchers estimate fewer than 5% of victims ever report it,
so the real number is higher. Voice-cloning "relative-in-distress" calls are
part of that.

Against that, every academic benchmark reports deep models under 1% EER. Those
two facts sit badly together, and the reason is the third box: the benchmark is
built on clean, lab-generated speech from a fixed, known set of algorithms.

Real fraud arrives as a phone call, from a cloning tool nobody catalogued. A
detector can be 99% accurate in the first setting and fail completely in the
second. That gap is the project.

**If asked:** *Is the gap already known?* Partly — several 2024–2026 papers
show lab-trained detectors degrade on real-world audio. The telephony channel
specifically is much less tested, which is where this adds something.

---

## Slide 3 — Problem statement *(~55s)*

**Say:** Read the box aloud, it is the whole project in one sentence.

The four bullets are what makes it an experiment rather than two models side by
side. Train both **only** on lab data — neither ever sees real-world or
telephone audio. Test both **unmodified**, three times. Measure the **drop**
across tiers, not the peak. And explain the outcome with an ablation, not a
ranking.

That last one is the success criterion I set in the proposal: an
evidence-backed explanation, not a leaderboard position.

---

## Slide 4 — Hypothesis *(~60s)*

**Say:** Three predictions, all written in the proposal before anything ran.
Stating them up front is what makes the results evidence rather than
description.

Keep the language plain here — nobody in the room has met the datasets, the
features or the metric yet, so say it the way the slide does:

**H1:** in the laboratory, the deep model wins clearly. **H2:** both degrade
badly once the audio is real, because both learn the laboratory's quirks.
**H3:** a phone line hurts the features built for high-frequency detail the
most.

All three held. **But** — and this is the honest part — none of them predicted
what actually happened. All three are about how *much* each side loses. None
says the two approaches trade places and then trade back.

On the right: H2 predicting its own failure is not a problem. The later tiers
exist to expose and measure overfitting, not to hide it. A detector that
collapses out of domain is the finding.

**If asked** *— "why no numbers in the outcome column?"* — Because the metric
is not defined until slide 8 and the systems until slide 7. The numbers are on
slide 11; here I only want the audience to know the predictions were made in
advance and all three held.

---

## Slide 5 — Dataset: three tiers *(~55s)*

**Say:** Two public corpora. ASVspoof 2019 LA for training — 25,380 clips, six
known attack algorithms. Its eval split is already a generalisation test: 13
**different, unseen** attacks. In-the-Wild supplies the real-world tier: 31,779
clips of 58 public figures, collected from the internet, so the cloning tools
are unknown and uncontrolled. Tier 3 reuses those clips with a phone channel,
so it needs no new data.

The callout is the one to slow down for. ASVspoof runs about **1 genuine to 9
cloned**. In-the-Wild runs the **other way**, 1.7 to 1. A model tuned to either
prior would be measured unfairly on the other — which is exactly why EER is the
primary metric. It is computed within each class, so the balance cannot move
it.

Labels were verified against the official protocol files: zero mismatches
across 121,461 clips.

---

## Slide 6 — Dataset: the phone line *(~45s)*

**Say:** Four steps: band-pass 300 to 3400 Hz, resample to 8 kHz so everything
above 4 kHz is gone, 8-bit G.711 mu-law, then back to 16 kHz so both models see
their expected input.

The two numbers are measured on a real clip by `src/telephony.py`, not
asserted. Passband survives at −0.3 dB; the 4–8 kHz band drops 24.8 dB. That
upper band is where vocoder artifacts concentrate — so the channel deletes much
of the evidence a detector relies on.

Say the left panel without being asked: there is no public corpus of cloned
speech over real phone lines with reliable labels, and a real-phone corpus
would change speakers, tools and channel all at once — nothing could be
attributed.

The right panel says what the simulation covers. State it as scope, not as an
apology: band-limiting, 8 kHz sampling and 8-bit companding are what *define*
a narrowband telephone channel, and holding everything else fixed is what
isolates the codec as the variable.

**If asked** *— "isn't a real phone line worse than this?"* — answer yes,
directly. Packet loss, jitter, echo and handset response would all make
detection harder, so Tier 3 is an optimistic estimate and a real line would
degrade these systems further. That strengthens the finding rather than
weakening it: the systems already fail at the optimistic end.

---

## Slide 7 — Methodology: two arms *(~50s)*

**Say:** The proposal fixes the split at 70% modern, 30% classical. Expand
the acronyms out loud as you go — the slide spells them out because the
examiner is meeting this project for the first time.

Classical: MFCC-20 and CQCC at 20 and 30 coefficients, each with deltas and
delta-deltas, pooled per clip by mean and standard deviation into a 120-dim
vector. Into a GMM scored by likelihood ratio, and an RBF SVM with a
grid-searched C and gamma. Plus the official 512-component frame-level GMM
recipe — that one exists to give me a published number to check against.

Modern: wav2vec2-base, 94.4 million parameters, pretrained on 960 hours of
unlabelled speech. Fine-tuned end to end, linear head on mean-pooled hidden
states, learning rate 1e-5 with linear warmup — a high rate would destroy the
pretrained representations.

Both arms see the identical 4-second input.

---

## Slide 8 — Methodology: keeping it honest *(~50s)*

**Say:** A comparison is worth only as much as the things held constant.

All ten systems score the same clips at every tier. Neither arm is ever
retrained or adapted — degradation is measured, not mitigated. EER comes from
the official ASVspoof implementation rather than sklearn's ROC, so the numbers
are comparable to published baselines. And differences are tested with McNemar
on the clips where two systems disagree, plus bootstrap confidence intervals.

Define the metric here, since this is where the slide does: the **Equal Error
Rate** is the operating point where false accepts equal false rejects. One
number, immune to the class-balance flip.

Then two things to say before anyone asks. An EER **above 50%** is not merely
poor — it is **inverted**: the detector calls cloned audio real more
confidently than it calls real audio real. It learned real structure and
attached the wrong sign.

**If asked** — and these are the three that are most likely to come, so know
them cold rather than volunteering them:

- *Where does the EER threshold come from?* It equalises the two error rates
  **on the test set itself**. That is the standard ASVspoof protocol and it is
  how the published baselines are computed, which is what makes my 8.97%
  comparable to their 9.57%. But be straight about what it means: a deployed
  detector would have to pick a threshold in advance, so every number here is
  a best case. It does not affect the *comparison*, because all ten systems
  get the same treatment.
- *One seed?* Yes — one pretrained checkpoint, one fine-tuning run, so there
  is no variance estimate over training runs. The bootstrap CIs quantify
  sampling noise in the test set, not training noise. With a 12× gap at Tier 1
  and a 2× gap at Tier 3 the ordering is not seed-sensitive; the 1-point
  Tier 2 gap might be, which is exactly why I quote the effect size there
  rather than just the p-value.
- *Why not retrain on In-the-Wild?* Because then there is no experiment. The
  question is how a lab-trained detector behaves out of domain. Adapting it
  answers a different and easier question.

---

## Slide 9 — Experiments: the grid *(~45s)*

**Say:** Three feature families across three model configurations — nine
classical systems — plus wav2vec2. Ten systems, three tiers each. Nothing is
sampled; every cell is run.

Why a grid rather than one classical system? Because a single configuration
that collapsed out of domain would prove nothing — it could be that one model,
that one feature set, or one unlucky hyperparameter.

The grid is also what exposed that the pattern does **not** hold universally:
the ranking reverses inside the pooled-GMM family too. That is why I claim a
tendency and not a law.

---

## Slide 10 — Experiments: two self-checks *(~50s)*

**Say:** Everything downstream is worthless if the implementation is wrong, so
both checks run before any result is reported.

Check 1: reproduce a published number. The official ASVspoof 2019 LA baseline
B01 reports 9.57% EER for the CQCC-GMM. Mine lands at 8.97% — within 0.6
points. The pipeline reproduces someone else's number, so the rest can be
trusted.

Check 2 is the one I am more pleased with. Both frame GMMs came in *better*
than published, and two out of two in the same direction is systematic — so I
tested it rather than explaining it away. I rebuilt CQCC-30 on native-length
audio. The window **costs** 2.3 points rather than buying them. It is not what
beats the baseline.

That second check reversed a number I had already presented. That is the point
of running it.

---

## Slide 11 — Results: the table *(~60s)*

**Say:** All ten systems, all three tiers, sorted by the lab benchmark. Red
cells are inverted systems.

Don't read it out. Give them the one instruction: **read across a row, not down
a column.**

The best lab system — CQCC-20 frame GMM at 7.91% — is the **worst** on a phone
line at 70.24%. The best wild system — CQCC-20 pooled GMM at 18.85% — is
**inverted** there at 57.77%. No column predicts the next one.

---

## Slide 12 — Results: the main finding *(~70s)* ⭐

**Say:** This is the slide the project is for. Each line is one system across
the three tiers. Colour is the model family — the key is on the right — and
the thick purple line is wav2vec2, the modern arm.

In the lab, modern wins decisively: 0.64% against 7.91%, about twelve times
better. On real-world audio it **loses** — 19.85% against the pooled CQCC-20
GMM's 18.85%. McNemar says that gap is real at p = 0.0024, but the effect is
0.95 accuracy points, so quote both. Then on the phone line it wins **again**,
28.48% against 33.09%.

**The ordering flips twice.** So the claim is not "classical generalises
better" — it is the narrower and more useful one: in-domain accuracy predicts
**neither** out-of-domain tier. A single benchmark cannot tell you what to
deploy.

Then the trap, before anyone spots it. The two CQCC SVMs appear to improve by
52 points. They were **inverted** at Tier 2. Destroying an inverted detector's
signal walks it back toward chance from the far side. They did not get better;
they got less wrong by getting less informative.

---

## Slide 13 — Results: why *(~60s)* ⭐

**Say:** The proposal asked for an explanation grounded in ablation and error
analysis. Two independent lines of evidence, and they agree.

**The ablation.** Remove one block of the pooled vector at a time and refit.
Two findings. First, the standard-deviation half looks nearly redundant in the
lab — dropping it costs 1 to 3 points — but at Tier 2 it costs +18.1 and
+32.8 across the three families. Pruning it on benchmark evidence would have
destroyed the generalisation invisibly.

Second, and this is the mechanism: at Tier 3 the **static coefficients are
actively harmful** for CQCC. Deltas alone take CQCC-20 from 57.77% — inverted —
down to 37.90%. Static carries the spectral envelope, which is what the channel
mangles. Deltas carry change over time, which survives band-limiting. So the
Tier 3 prediction has a cause, not just a confirmation.

**Inside the model.** The t-SNE shows the classes separating cleanly in the lab
and smearing together outside it. The attention measurement says the same thing
independently: errors are separable from the inside in the lab — Cohen's d of
2.58, and 4.02 looking only at bonafide clips — and not out of domain, where
the largest effect is 0.83.

Be precise here: attention **describes** the failure. It does not prove a
cause.

---

## Slide 14 — Challenges: problems hit, and the fixes *(~55s)*

**Say:** The evaluation asks what went wrong during implementation. Five things
did, and each one changed the code.

Don't read the table. Pick the third row and tell it properly, because it is
the one that shows judgement rather than effort:

**The telephony codec was silently skipped.** Tier 3 came back with *exactly*
the Tier 2 number. Not close to it — identical. A bypassed codec does not raise
an error; it returns a perfectly plausible result. The cause was a branch that
read the audio directly instead of going through the dataset's own `read()`,
so the degradation never got applied. Every tier now goes through one code
path, and I check it rather than trust it: Tier 3 audio differs from Tier 2 on
100% of clips.

If there is time, the first row is the other good one: CQCC at 96 bins per
octave needs 8.83 seconds of audio under a plain constant-Q transform, and the
clips are 4 seconds. The variable-Q form with the gamma bandwidth offset — what
the reference implementation actually does, rather than what the paper spells
out — brings the requirement down to 0.29 seconds.

**If asked:**
- *How did you find the codec bug?* The equality. Two independent pipelines
  agreeing to the fourth decimal is not a result, it is a signature.
- *Did any of these change your conclusions?* The windowing control did — see
  the previous slide. The others were correctness problems, not result
  problems.

---

## Slide 15 — Conclusion: what the project establishes *(~50s)*

**Say:** Three claims, each stated at the precision the evidence supports.

**One: the ranking depends on the domain.** Measured on identical clips at
three tiers, 30 of 30 paired McNemar tests significant, bootstrap CIs
throughout. A single benchmark number cannot tell you which paradigm to deploy.

**Two: a mechanism, from the ablation.** The vector blocks that look cheapest
on the benchmark are the ones carrying the real-world robustness, and at Tier 3
the static coefficients are actively harmful for CQCC.

**Three: the attention result is a description and I report it as one.** It
shows wav2vec2's errors are legible from the inside in the lab and not outside
it, with the class-mix confound controlled for. It does not claim to be the
cause — attention weights are not a faithful account of a decision. Say that as
a statement of precision, not as an apology. Drawing the line in the right
place is part of the result.

Then the red bar: **no system here is deployable on a phone line.** 28.48% EER
is roughly one error in every 3.5 calls.

**If asked** *— "so you don't know why wav2vec2 holds up better?"* — Not
causally, and I won't claim it. I can tell you what I measured and what I'd do
next: ablate the attention heads carrying the effect and show the errors move.
What I can say with evidence is the hypothesis — wav2vec2 saw 960 hours of
varied speech in pretraining and may have encountered band-limited audio; the
classical features were only ever exposed to clean studio recordings.

---

## Slide 16 — Conclusion: the answer *(~40s)*

**Say:** Slow down. This is the close.

The question wasn't which model scores higher on a benchmark. It was whether
either is ready for the way this fraud actually happens — a cloned voice, from
a tool nobody catalogued, over a phone line.

I now have that exact measurement, and the answer is **no**.

The contribution is not a better detector. It is evidence that in-domain
accuracy predicts neither out-of-domain tier — so a single benchmark cannot
tell you what to deploy — together with a mechanism for why.

Thank you.

---

## Numbers to know cold

| | |
|---|---|
| **0.64 / 19.85 / 28.48** | wav2vec2 across the three tiers |
| **7.91 / 18.85 / 33.09** | best classical at each tier — a *different* system each time |
| **8.97 vs 9.57** | validation against the published baseline |
| **18.85 → 57.77** | the Tier 2 champion collapsing on the phone line |
| **70.24 / 70.93** | the lab's two best classical systems, worst on a phone line |
| **p = 0.0024, 0.95 points** | McNemar on Tier 2 — always say both |

**>50% EER means inverted, not merely bad.** That single fact explains the SVM
"improvement" trap and half the table.

## If you get one sentence

> Deep learning is twelve times better in the lab, *loses* on real-world audio
> and wins again over a phone line — so in-domain accuracy predicts neither
> out-of-domain tier, and a single benchmark cannot tell you what to deploy.

## Backup

`supporting_material/final_report.html` has every table and chart, and
`supporting_material/VIVA_QUESTIONS.md` has 58 questions with answers. The
30-slide deck covers hyperparameter selection, the per-attack breakdown, the
full McNemar matrix and the DET curves if any of those come up.
