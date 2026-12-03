# Slide guide — everything behind each slide

**When the Call Is a Clone** · Nityanand Gupta · 2024101147 · CS7.403 SMAI

This is the study document. For every slide it gives you: what is on it, what
to say, **where every number came from**, the choice that was made and what it
cost, and the question most likely to follow.

Read it once end to end, then use the per-slide "If asked" lines as flashcards.

- The deck itself: `Final_Presentation.pptx` (18 slides)
- The detailed version: `Detailed_Deck.pptx` (30 slides — the same 18, plus
  12 detail slides covering everything in Appendix D below)
- What to say out loud, timed: `SPEAKER_NOTES.md`
- Deeper backup: `../supporting_material/VIVA_QUESTIONS.md` (58 Q&A)

---

## The whole project in one paragraph

A voice-deepfake detector is trained on a standard lab benchmark (ASVspoof
2019). It is then tested three times without retraining: on that benchmark's
own held-out set (**Tier 1**), on real cloned speech from the internet
(**Tier 2**, In-the-Wild), and on those same real clips pushed through a
simulated phone line (**Tier 3**). Ten systems run this gauntlet — nine
classical ones (hand-made features + GMM/SVM) and one deep one (wav2vec2).
The finding is that the ranking **changes between tiers**: the deep model is
12× better in the lab, loses on real audio, and wins again on the phone line.
So a single benchmark score does not tell you what to deploy. The ablation and
the embedding map explain where the failure sits: in the representation, not
in the classifier.

---

## Vocabulary — say these in plain words

| Term | Say it like this |
|---|---|
| **EER** (Equal Error Rate) | "The point where the two kinds of mistake happen equally often. Lower is better." |
| **Above 50% EER** | "Backwards. The system is more sure about the fakes than the real voices." |
| **MFCC** | "Mel-frequency cepstral coefficients — a standard summary of the shape of a sound, spaced the way human hearing is." |
| **CQCC** | "Constant-Q cepstral coefficients — same idea, but with finer detail at low pitches. The standard choice for spoof detection." |
| **CQCC-20 / CQCC-30** | "20 or 30 coefficients kept." |
| **GMM** | "Gaussian mixture model — it learns what 'real' sounds like and what 'fake' sounds like, then asks which is more likely." |
| **SVM** | "Support vector machine — it draws the boundary between the two classes directly." |
| **POOLED** | "One fixed list of numbers for the whole clip: the average and the spread of each coefficient." |
| **FRAME-LEVEL** | "Score every short slice on its own — 10 ms for MFCC, 16 ms for CQCC — then average them. This is the official baseline recipe." |
| **wav2vec2** | "A speech model already trained on 960 hours of audio. We fine-tune it for this task." |
| **Domain shift** | "The audio at test time is not the kind of audio the model learned from." |
| **Tuning / dev split** | "A separate slice used only to choose settings. Never reported as a result." |

---

# Slide by slide

## Slide 1 — Title

Nothing to defend. One line: *"This project asks whether a detector that looks
almost perfect in a lab still works on a real phone call."*

---

## Slide 2 — Fake voices are already stealing real money

**On it:** three numbers, then the "so why is this still happening" card.

| Number | Where it comes from |
|---|---|
| $893M | FBI IC3 2025 report — losses to AI-enabled fraud in one year |
| 22,364 | FBI IC3 2025 report — complaints filed |
| under 1% | Our own Tier 1 result: wav2vec2 scores **0.64% EER** |

**The move:** set up a contradiction. Huge losses, yet the models claim to be
over 99% right. Something is wrong with how we test them.

**If asked "is the <1% your number or a citation?"** — it is *our* number.
wav2vec2 scores 0.64% on the lab benchmark. The published literature reports
the same order of magnitude.

---

## Slide 3 — Why a good lab score is not enough

**On it:** two cards (lab vs real fraud), then the band naming the three tiers.

**The move:** this is the backbone of the talk. Make sure they leave this slide
knowing there are three tests and what each one is.

**The trade-off here:** we could have made one harder test instead of three.
Three tiers were chosen because **each step changes exactly one thing** —
Tier 1→2 changes the recording conditions and the attack tools; Tier 2→3
changes *only* the channel, on the same clips. That isolation is what lets us
attribute a drop to a cause.

---

## Slide 4 — The question this project answers

**On it:** the question card, four things a useful answer must give you, and
one closing band.

**The four, and what each maps to later:**

| What the answer must give | Where the deck delivers it |
|---|---|
| Which one holds up | Slides 12–13 — the dumbbell and the double flip |
| By how much | Slide 13's table, and slide 14's full metrics |
| Why | Slide 16 — the ablation and the embedding map |
| Whether either is usable | Slide 17 — 28.48%, about one error in 3.5 calls |

**These are deliberately not the experimental controls.** Same clips, trained
once, one score, paired tests — all of that is slide 8. An earlier draft put
them here too, which made slides 4 and 8 read as the same slide twice. A
problem statement says what is being asked; the methodology says how it was
kept fair.

---

## Slide 5 — Three predictions, stated before any result existed

**On it:** H1, H2, H3 with "Yes" badges, and the band.

| | Prediction | Outcome |
|---|---|---|
| H1 | Deep model wins easily in the lab | Held — 0.64% vs 7.91%, ~12× |
| H2 | Both get much worse on real audio | Held — every one of the 10 systems degrades |
| H3 | A phone line hurts the high-pitch features most | Held — CQCC frame-GMMs are worst at Tier 3 (70.24%, 70.93%) |

**The honest point to make:** all three are predictions about **how much each
side loses** — the easy direction to get right. The thing I did *not* predict
is the double swap, and that is the actual contribution.

**If asked "isn't it suspicious all three held?"** — use exactly that answer.

---

## Slide 6 — Two public datasets, three kinds of test audio

| Used for | Dataset | Clips | What it is |
|---|---|---|---|
| Training | ASVspoof 2019 LA train | 25,380 | 6 attack tools (A01–A06) |
| Tuning | ASVspoof 2019 LA dev | 24,844 | same 6 tools, settings only |
| Tier 1 | ASVspoof 2019 LA eval | 71,237 | 13 **unseen** tools (A07–A19) |
| Tier 2 | In-the-Wild | 31,779 | real recordings, unknown tools |
| Tier 3 | In-the-Wild + phone line | 31,779 | the same clips, narrowband |

**Class balance:** ASVspoof is about **1 real : 9 fake**. In-the-Wild is
**1.7 real : 1 fake**. EER is computed within each class, so the flip cannot
move it — this is the reason EER is the headline metric and not accuracy.

**The phone line, exactly:** 300–3400 Hz band-pass → resample to 8 kHz →
8-bit G.711 mu-law → back to 16 kHz. Measured on a real clip: the passband
loses **0.3 dB**, the 4–8 kHz band loses **24.8 dB**.

**Why simulated and not recorded:** no public corpus of cloned speech over
real phone lines exists. A real one would change the speaker, the cloning tool
*and* the channel at once, and then no drop could be attributed to the
channel.

**Trade-off we accepted:** the simulation covers the three effects that define
a narrowband channel. It does **not** cover packet loss, jitter or handset
response. Say this if pushed — it is a scope limit, not a flaw.

---

## Slide 7 — The two methods under comparison

**The split (fixed by the approved proposal): 70% deep learning, 30%
classical.**

**Classical arm:**
- Features: MFCC (20 coefficients), CQCC-20 (20), CQCC-30 (30), each plus its
  1st and 2nd time derivatives.
- Pooled vector = mean and standard deviation of static + Δ + ΔΔ
  = **6 × n_ceps** → **120 numbers** for MFCC and CQCC-20, **180** for CQCC-30.
- Classifiers: GMM (likelihood ratio between a real-model and a fake-model)
  and RBF SVM.

**Deep arm:**
- `wav2vec2-base`, 94.4M parameters, pretrained on 960 hours of unlabelled
  speech.
- A linear classifier on top, and the model keeps training on our data.
  The CNN feature extractor at the very front is frozen — standard
  practice. **Say it as:** "we add a small classifier on top and keep
  training it very slowly; its first layers stay frozen."
- 3 epochs, batch 16 × gradient accumulation 2 (effective batch 32), AdamW,
  **lr 1e-5**, OneCycle schedule with 10% linear warmup, fp16.
- Best checkpoint: **epoch 2**.

**Why the low learning rate:** a high one destroys what pretraining learned.
That is the whole value of starting from a pretrained model.

**Shared across both arms:** the same 4-second clip, 16 kHz, the same clip
lists at every tier, and the same scoring code.

---

## Slide 8 — What was held constant

Four controls, then the inversion histogram.

| Control | The detail |
|---|---|
| Same clips | 71,237 / 31,779 / 31,779 at Tiers 1/2/3, for all ten systems |
| Trained once | No model is refit for Tier 2 or Tier 3 |
| One score, EER | Immune to the real/fake balance flip between datasets |
| Gaps are tested | McNemar's test on the same clips, plus 95% intervals |

**The histogram is the most valuable picture in the deck.** Blue = clips that
really are real voices. Orange = clips that really are fakes. The orange hump
sits to the **right**, on the "sounds real" side. That is what above-50% means.

**Which system is it?** CQCC-30 pooled SVM on Tier 2 — at 88.90% EER it is the
single most extreme case in the project, and the slide says so. Note that only
3 of the 8 backwards systems invert at Tier 2; the other 5 invert only at
Tier 3, which this picture does not show.

**8 of the 10 systems go backwards on real audio or down a phone line.** This is not hidden — it is
part of the finding: most of these systems are not merely weak outside the lab,
they are anti-correlated.

---

## Slide 9 — How the settings were chosen

**Rule: every setting was chosen on the ASVspoof dev (tuning) split. The test
tiers were scored once, at the end.**

### GMM component sweep — dev EER %, chosen value in bold

| Parts | MFCC | CQCC-20 | CQCC-30 |
|---:|---:|---:|---:|
| 1 | 18.18 | 13.85 | 10.48 |
| 2 | 16.48 | 7.69 | 5.61 |
| 4 | 18.13 | 5.22 | 3.30 |
| 8 | **15.39** | **3.41** | 1.72 |
| 16 | 16.13 | 3.96 | **1.22** |
| 32 | 16.09 | 3.49 | 1.73 |

**Chosen: 8 parts for MFCC and CQCC-20, 16 for CQCC-30.**

**Why the grid stops at 32:** only 2,580 bonafide training clips exist, and a
pooled GMM is fitted to one vector per clip. More components than that cannot
be estimated reliably.

**The trade-off to state out loud:** the curve is **flat past 8**. The largest
swing beyond 8 components, across all three feature sets, is **0.74 points**
(MFCC; CQCC-20 is 0.55 and CQCC-30 is 0.51). So the result does not balance
on picking exactly the right number — which is also the honest reason not to
over-claim the specific value.

**Both searches are now on slide 9**, side by side: the GMM as a curve
because its one setting is ordered, the SVM as a 9x3 heat map because its two
settings are not. The heat map is per-column shaded — MFCC sits around 12%
and CQCC around 1%, so one shared colour scale would paint the whole CQCC
half flat.

### SVM grid — dev EER % on the search subsample

| | MFCC | CQCC-20 | CQCC-30 |
|---|---|---|---|
| Chosen | **C=1, γ=0.01** | **C=10, γ=scale** | **C=10, γ=scale** |
| Its score | 11.27 | 0.666 | 0.967 |
| Range over the 9 cells | 11.27–12.77 | 0.666–1.77 | 0.967–1.17 |

Grid: C ∈ {1, 10, 100} × γ ∈ {scale, 0.001, 0.01} — 9 cells per feature.

**Two honest details, if asked:**
1. The SVM search was run on a **6,000-clip subsample**, because fitting an
   RBF SVM at all nine points on the full training set would have dominated
   the runtime of the whole classical arm. The winner was then refit on the
   full training set — which is why the final dev EERs (0.59 / 0.50 / 10.94)
   differ from the search scores above.
2. For CQCC-20, **four cells tie** at 0.666. We took the smallest C of the
   tied set, which is the more conservative (less overfit) choice.

### Frame-level GMM
**512 components, not searched** — that number is fixed by the official
ASVspoof baseline recipe. Using the official value is the whole point: it is
what makes the published-number comparison on slide 11 meaningful.

---

## Slide 10 — The full experimental grid, Tier 1 results

3 feature sets × 3 setups = **9 classical systems**, + wav2vec2 = **10**.
Each tested at all three tiers. Tier 1 EER %:

| Setup | MFCC | CQCC-20 | CQCC-30 |
|---|---:|---:|---:|
| Pooled GMM | 17.13 | 12.27 | 12.63 |
| Pooled SVM | 14.97 | 12.51 | 11.51 |
| Frame-level GMM | 13.57 | 7.91 | 8.97 |

wav2vec2 has no feature column — it reads raw audio. It scores **0.64%**.

**Why nine and not one:** one system's behaviour could be luck. Nine moving
the same way is a pattern.

---

## Slide 11 — Two checks on the implementation

**Check 1 — reproducing a published number.**
Official ASVspoof 2019 LA baseline (B01, CQCC-GMM): **9.57% EER**.
Ours: CQCC-30 frame-GMM **8.97%** (−0.60), CQCC-20 frame-GMM **7.91%**
(−1.66). So the pipeline reproduces someone else's published figure.

**Check 2 — did 4-second clips flatter me?**
Both of ours *beat* the published number, so rather than assume we had been
clever we tested the obvious suspect: clip length.

| CQCC-30 frame-GMM | Tier 1 EER | vs published |
|---|---:|---:|
| 4-second clips | 8.97% | −0.60 |
| Full-length clips | 6.69% | −2.88 |

Full-length is **2.3 points better**. So the 4-second window **costs** us — it
is not what makes us look good. (Mean frames: 251 windowed vs 195 full.)

**Why 4 seconds at all — the question this check invites, now answered on
the slide itself:**

1. **Both arms must see the same clip.** Otherwise the two systems differ in
   their input as well as their method, and nothing can be attributed to the
   method. This is the same control the pipeline diagram states.
2. **wav2vec2 trains on fixed-length input**, batched as a dense tensor, so
   4 seconds is the common ground between the two arms.
3. **It costs us.** 8.97% windowed against 6.69% full-length. A preprocessing
   choice that makes your own numbers worse is not one you picked to flatter
   yourself.

*If pushed — "so your classical numbers could be better?"* Yes: 6.69%. It
would not change the finding, because the finding is about what happens
**between tiers**, and every tier uses the same 4-second clip.

**The line to land:** "Both checks were looking for a reason to distrust my
own result. The second one overturned a number I had already shown."

---

## Slide 12 — Every system gets worse outside the lab

The dumbbell chart. Each line runs from the Tier 1 score to the Tier 2 score.
Tier 3 is deliberately **not** on this chart: for the two pooled SVMs it sits
far to the left of Tier 2, which made "shorter is better" point at the wrong
conclusion. Tier 3 arrives on the next slide, where the whole trajectory is
the point.

| System | Tier 1 | Tier 2 | Tier 3 |
|---|---:|---:|---:|
| wav2vec2-base | 0.64 | 19.85 | 28.48 |
| CQCC-20 frame-GMM | 7.91 | 49.21 | 70.24 |
| CQCC-30 frame-GMM | 8.97 | 54.99 | 70.93 |
| CQCC-30 pooled SVM | 11.51 | 88.90 | 36.30 |
| CQCC-20 pooled GMM | 12.27 | 18.85 | 57.77 |
| CQCC-20 pooled SVM | 12.51 | 85.23 | 33.09 |
| CQCC-30 pooled GMM | 12.63 | 21.62 | 52.76 |
| MFCC frame-GMM | 13.57 | 35.54 | 42.92 |
| MFCC pooled SVM | 14.97 | 47.94 | 51.37 |
| MFCC pooled GMM | 17.13 | 34.23 | 55.66 |

**Every single system degrades.** The best in the lab (7.91%) lands at 49.21%
on real audio — a coin flip.

---

## Slide 13 — The main finding: the order flips twice ⭐

| Test | Deep model | Best classical | Who wins |
|---|---:|---:|---|
| Tier 1 — lab | 0.64% | 7.91% (CQCC-20 frame-GMM) | Deep, by ~12× |
| Tier 2 — real world | 19.85% | 18.85% (CQCC-20 pooled GMM) | Classical, by 1.0 |
| Tier 3 — phone | 28.48% | 33.09% (CQCC-20 pooled SVM) | Deep again |

**The claim is deliberately narrow.** Not "classical generalises better" — the
Tier 2 gap is one point and we would never call that a win. The claim is:
**being best in the lab predicted neither of the other two tiers.**

**If asked "one point is nothing, is it even real?"** — McNemar on the shared
clips gives p = 0.0024, so the difference is not noise; but the effect is
about one accuracy point, so quote both. What matters is that the *ordering*
changed at all.

**The trap on this slide:** the CQCC pooled SVMs look like they *improve* from
Tier 2 to Tier 3 (85.23 → 33.09). They were **backwards** at Tier 2. That is
lost signal, not recovery.

---

## Slide 14 — Accuracy and F1, alongside the EER

All at each system's own equal-error threshold.

| System and test | EER % | Accuracy % | F1 real | F1 fake |
|---|---:|---:|---:|---:|
| wav2vec2 — lab | 0.64 | 99.4 | 0.970 | 0.996 |
| wav2vec2 — real world | 19.85 | 80.2 | 0.836 | 0.750 |
| wav2vec2 — phone | 28.48 | 71.6 | 0.761 | 0.652 |
| CQCC-20 pooled GMM — lab | 12.27 | 87.7 | 0.596 | 0.928 |
| CQCC-20 pooled GMM — real world | 18.85 | 81.1 | 0.844 | 0.762 |
| CQCC-20 pooled GMM — phone | 57.77 | 42.2 | 0.479 | 0.352 |

**Why F1 per class and not one averaged F1:** the real/fake mix flips between
the two datasets (1:9 vs 1.7:1). A single averaged F1 would move with the mix
rather than with the system.

**The caveat the slide now states:** every threshold is each tier's own
equal-error point, read off the tier being reported. So the accuracy and F1
here are an **optimistic upper bound** — a deployed system would have to pick
a threshold in advance. Only the EER is threshold-free. (`classical.summarise`
and `wav2vec2.summarise` both carry this note in the source.)

**Why accuracy is not the headline:** at Tier 1 a model could score 90%
accuracy by calling everything fake, because 90% of the clips *are* fake. EER
cannot be gamed that way.

**The confusion matrices** are wav2vec2 at each tier, recomputed from the
saved per-clip scores at that tier's own equal-error threshold. Rows sum to
100%. The two error rates stay nearly equal across tiers — that is exactly
what operating at the equal-error point means.

---

## Slide 15 — Problems encountered, and how each was resolved

| Problem | Fix | Proof |
|---|---|---|
| Official download server too slow | Mirror, then verify every file against the official protocol lists | 0 mismatches in 121,461 clips |
| Phone-line step silently skipped | Removed the shortcut that bypassed the dataset's own audio loading | Tier 3 audio now differs from Tier 2 on 100% of clips |
| Official baseline recipe did not fit our setup | Ran it frame-level for the check, pooled for the proposal | Both reported — 8.97% the official way, 12.63% ours (9.57% is the *published* figure, not one of ours) |
| Test audio used 4.4 GB of RAM | Load only the clips actually sampled | Runs inside 16 GB |

**Row 2 is the one to dwell on.** Skipped code raises no exception — it
returns a plausible number. It was caught only because Tier 3 came back
*exactly* equal to Tier 2, and two independent runs agreeing to four decimal
places is a signature of a bug, not a result.

**Not on the slide, but in the report — be ready for it:** at 96 bins/octave a
plain constant-Q transform needs 8.83 s of audio and our clips are 4 s. We
used the **variable-Q** formulation with the γ bandwidth offset (what the
reference implementation actually does, as opposed to what the paper states),
which drops the required filter length to **0.29 s**.
*Short answer:* "CQCC needs a long window to resolve low frequencies. The
standard implementation has a variant that doesn't, and that's the one I
used."

---

## Slide 16 — Why the scores fall outside the lab

Two independent checks that agree.

### Check 1 — feature ablation (CQCC-20 pooled GMM, EER %)

| What we kept | Tier 1 | Tier 2 | Tier 3 |
|---|---:|---:|---:|
| Everything (120 numbers) | 12.27 | 18.85 | 57.77 |
| The average only (drop the spread) | 15.70 | 36.95 | 67.27 |
| Rates of change only (drop the raw coefficients) | 20.99 | 26.01 | 37.90 |

**Two readings:**
1. Drop the spread: Tier 1 moves 3.4 points, Tier 2 gets **18.1 points
   worse**. The block that looks nearly free in the lab is carrying the
   real-world performance.
2. On a phone line, dropping the raw coefficients **helps**: 57.77 → 37.90.
   The coefficients describe the shape of the spectrum, which the phone line
   destroys; the rates of change survive it.

### Check 2 — t-SNE of the deep model's embeddings
3,000 clips per tier, balanced. Blue = real, orange = fake. Two clean groups
at Tier 1; outside the lab the boundary blurs and they overlap far more.

**Do not say "it can no longer tell them apart."** Slide 14 shows the same
model is still 80.2% accurate at Tier 2 and 71.6% at Tier 3. The separation
degrades; it does not vanish.

**The conclusion both support:** the failure is in the **representation** —
what the model learned to hear — not in the classifier on top of it.

---

## Slide 17 — What this project shows

Three claims, each pegged to its evidence:

1. **Shown** — which method is better depends on the audio. All **30 of 30**
   paired comparisons came out significant — 15 pairs at Tier 2 and 15 at
   Tier 3, over the six systems with the best Tier 2 scores
   (`analysis.run_mcnemar(..., top=6)`). **Tier 1 was not significance-tested,
   and the Tier 3 winner pair is not among the 30**, because the pooled SVMs
   were filtered out on their Tier 2 ranking. Say that if pushed — the slide
   is scoped to match.
2. **Explained** — the blocks that look least useful in the lab carry the
   real-world robustness.
3. **Measured** — none of these systems is deployable on a phone line. The
   best is 28.48% EER, about **one mistake in every 3.5 calls**.

**Say the third one plainly.** A negative deployment result that is honestly
measured is a result. Softening it is what would look weak.

---

## Slide 18 — Thank you

One sentence, then questions.

---

# Appendix A — every system, every number

| System | Setting chosen | Dev EER | Tier 1 | Tier 2 | Tier 3 |
|---|---|---:|---:|---:|---:|
| MFCC pooled GMM | 8 components | 15.39 | 17.13 | 34.23 | 55.66 |
| CQCC-20 pooled GMM | 8 components | 3.41 | 12.27 | 18.85 | 57.77 |
| CQCC-30 pooled GMM | 16 components | 1.22 | 12.63 | 21.62 | 52.76 |
| MFCC pooled SVM | C=1, γ=0.01 | 10.94 | 14.97 | 47.94 | 51.37 |
| CQCC-20 pooled SVM | C=10, γ=scale | 0.59 | 12.51 | 85.23 | 33.09 |
| CQCC-30 pooled SVM | C=10, γ=scale | 0.50 | 11.51 | 88.90 | 36.30 |
| MFCC frame-GMM | 512 (official) | 8.60 | 13.57 | 35.54 | 42.92 |
| CQCC-20 frame-GMM | 512 (official) | 0.21 | 7.91 | 49.21 | 70.24 |
| CQCC-30 frame-GMM | 512 (official) | 0.04 | 8.97 | 54.99 | 70.93 |
| wav2vec2-base | lr 1e-5, 3 epochs | — | 0.64 | 19.85 | 28.48 |

**Note the dev column.** Several systems are near-perfect on dev (0.04%,
0.21%, 0.50%) and then collapse. Dev holds the *same six attacks as training*,
so it can choose settings but must never be read as a result. This is a good
thing to volunteer — it shows you know what the split is for.

---

# Appendix B — full ablation (all three feature sets)

Pooled GMM. EER %, Tier 1 / Tier 2 / Tier 3.

| Kept | MFCC | CQCC-20 | CQCC-30 |
|---|---|---|---|
| full (static + Δ + ΔΔ, mean + std) | 17.13 / 34.23 / 55.66 | 12.27 / 18.85 / 57.77 | 12.63 / 21.62 / 52.76 |
| static only | 18.91 / 34.74 / 56.40 | 14.68 / 23.40 / 54.57 | 16.60 / 20.49 / 48.28 |
| static + Δ | 18.35 / 30.69 / 58.17 | 12.48 / 31.49 / 70.29 | 14.21 / 18.21 / 53.17 |
| deltas only (no static) | 21.50 / 39.04 / 36.88 | 20.99 / 26.01 / 37.90 | 17.73 / 21.56 / 35.39 |
| mean only (no std) | 20.14 / 34.01 / 57.29 | 15.70 / 36.95 / 67.27 | 13.77 / 54.39 / 64.69 |
| std only (no mean) | 21.86 / 45.76 / 42.95 | 22.34 / 24.11 / 46.95 | 20.03 / 19.42 / 40.86 |

**The pattern that holds across all three:** "deltas only" is the best Tier 3
configuration every time (36.88 / 37.90 / 35.39) while being the worst or
near-worst at Tier 1. A phone line removes the spectral shape; it does not
remove how that shape changes.

---

# Appendix C — configuration constants

| | Value |
|---|---|
| Sample rate | 16 kHz |
| Clip length | 4.0 s (64,000 samples) |
| MFCC | 20 coefficients, 401 frames |
| CQCC-20 / CQCC-30 | 20 / 30 coefficients, 251 frames |
| Frame hop | 10 ms |
| Pooled vector | 6 × n_ceps → 120 (MFCC, CQCC-20), 180 (CQCC-30) |
| Random seed | 1337 |
| wav2vec2 | 3 epochs, batch 16 × accum 2, AdamW lr 1e-5, 10% warmup, fp16 |

---

# Appendix D — what is deliberately NOT on the slides

Real, finished work, kept off the slides because it cannot be defended in one
or two spoken sentences. It is in the report and the 30-slide backup deck, and
it is there to **answer** a question, not to be presented cold.

| Work | Where it lives | One-line answer if asked |
|---|---|---|
| Attention-pattern analysis across tiers | report §5, `supporting_material/` | "A third check inside the model: in the lab its mistakes are distinguishable from the inside; outside the lab they are not." |
| Per-attack breakdown, all 13 unseen attacks | report, backup deck | "A07–A19 individually — the hardest are the waveform-concatenation attacks." |
| Bootstrap 95% confidence intervals | `results/*.json`, report | "Reported at Tiers 2 and 3; wav2vec2's Tier 2 interval is 19.41–20.26." |
| Variable-Q / γ derivation behind CQCC | report §6 | See slide 15 above. |
| DET curves, score distributions, full McNemar matrix | backup deck | "Every operating point, not just the EER." |

---

# Appendix E — rebuilding any of this

```bash
python final/deck_figures.py      # the 8 presentation-sized figures
python final/make_final_deck.py   # the deck (calls the above itself)
python final/verify_deck.py       # checks every number against results/*.json
python supporting_material/pptx_to_pdf.py \
       final/Final_Presentation.pptx final/Final_Presentation.pdf
```

`verify_deck.py` is the one that matters: it extracts **every number** from the
finished deck and checks it against `voice_deepfake_detection/results/*.json`,
or against an explicitly listed external source. If you change a result, run
it — it will tell you which slide went stale.
