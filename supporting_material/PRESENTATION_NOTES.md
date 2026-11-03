# Presentation Notes — what to say, slide by slide

**Deck:** `mid_eval_presentation.pptx` — 16 slides, 16 pages in the PDF.
**Target:** 10–12 minutes of speaking, leaving room for questions.
The per-slide timings below sum to **11m40s**, which sits inside that target with
a margin for pauses.

If you get cut short, **slides 7, 8, 10 and 11 are the ones that must survive** —
validation, results, the finding, and the explanation. Everything else is
framing you can compress or skip.

---

## What the TA asked the presentation to cover

| What was asked | Where it lands |
|---|---|
| Work completed so far | Slides 4–9, 14 |
| Algorithms, models, techniques, implementation | Slides 5–7 |
| Challenges faced and how they were addressed | Slide 13 |
| Remaining work, future plans, expected outcomes | Slides 14–15 |

If the examiner works down that list, you can point at a slide for each.

---

## The one sentence to land

> *Modern ML is roughly an order of magnitude better in the lab and no better
> than the simplest classical baseline in the wild — because the benchmark lets
> both learn "clean recording = genuine", and that cue reverses in the real
> world.*

Everything else is support for that.

---

## ⚠ Read this before you rehearse — one claim in the deck needs care

**"In-domain strength predicts out-of-domain fragility" is weaker than it
sounds — do not state it as a law.** I tested it on your own 10 systems:

| Test | Result |
|---|---|
| Spearman ρ(Tier 1 EER, degradation), all 10 | **−0.28, p = 0.43** — not significant |
| Classical only (9) | −0.45, p = 0.22 — not significant |
| Within pooled-GMM family | ρ = **+1.00** — the trend *reverses* |
| Within frame-GMM family | ρ = −0.50 — weakly holds |
| Within pooled-SVM family | ρ = −1.00 — holds |

And the sharpest counterexample is your own headline model: **wav2vec2 has by
far the most capacity (94.4 M parameters) and ranks 2nd of 10 in the wild.**

What you *can* defend: **model family predicts wild-domain behaviour far better
than in-domain rank does.** Mean Tier 2 EER — pooled-GMM 24.90%, frame-GMM
46.58%, pooled-SVM 74.02%. The sharp in-domain fitters among the *classical*
systems collapse hardest; the blunt 120-number summary is the most robust thing
you built. State it as an observed pattern with a named exception, not a law.

*(The "12× better in the lab" figure is fine as stated: 7.91 ÷ 0.64 = 12.4,
against the best classical Tier 1 system. Say it plainly.)*

---

## Slide 1 — When the Call Is a Clone *(~15s)*

**Say:** I'm Nityanand Gupta, 2024101147, this is my mid-evaluation for CS7.403.
Solo project, so both arms of the comparison are mine. I build one classical
detector and one deep-learning detector for the same task, train them both only
on lab data, then push them out of that comfort zone to see which holds up.
About eleven minutes: problem, question, data, a validation check, then results
and the explanation. Don't linger — fifteen seconds and move on.

**If asked:**
- *Group project?* No, solo.
- *What's 70/30?* The course's required split between a modern and a classical
  method. wav2vec2 is the 70% arm; MFCC/CQCC with GMMs and an SVM is the 30%.
- *What was required by today?* A working, baseline-validated classical model
  plus *preliminary* in-domain modern results. I'll show at the end I'm past it.

## Slide 2 — The problem *(~40s)*

*(Source for the slide's figures: the FBI's Internet Crime Complaint Center —
IC3 — Internet Crime Report, 2025 edition. Cite it by name if asked. IC3 does
not publish a standalone "AI-enabled fraud" loss category, so don't present
$893M as one; it's the scale of the fraud categories this kind of call sits
inside.)*

**Say:** The FBI's IC3 logs $893 million of losses in one year across 22,364
complaints in the fraud categories this sits inside, and estimates fewer than
5% of victims report at all — so that's a floor. What I want you to picture
isn't a dataset, it's a phone call: a cloned voice of a relative in distress,
over a narrowband line. Then the tension the project exists for — every
benchmark in this field is built in a lab, on clean studio genuine speech and
synthetic speech from a fixed, known set of algorithms. A detector can score 99%
there and still fail on a cloning tool it has never seen, over a real phone
line. My worry isn't that the benchmarks are badly made; it's that they may be
measuring something that doesn't survive deployment.

**If asked:**
- *Where's that number from?* FBI IC3, Internet Crime Report 2025. Name the
  source, don't paraphrase it as a statistic you computed.
- *Is all $893M voice cloning?* No. IC3 doesn't break out a voice-only figure,
  and it doesn't publish an AI-specific loss category either — I use the number
  to size the fraud problem these calls sit inside, nothing narrower.
- *Isn't this just motivation?* It's motivation I then test. "Benchmark score ≠
  deployment readiness" is exactly what Tier 2 measures.

## Slide 3 — The question *(~35s)*

**Say:** Which paradigm actually survives the jump from lab to real world, and
why. The "why" matters as much as the "which" — a score table alone isn't a
result. Classical arm, 30%: MFCC and CQCC into GMMs scored by likelihood ratio,
plus an RBF SVM. Hand-designed, low capacity. Modern arm, 70%: wav2vec2-base,
94.4 million parameters, self-supervised pretraining, fine-tuned end to end.
The sentence to hold on to: **both arms train on identical data and see
byte-identical audio** — 16 kHz mono, exactly 4 seconds, 64,000 samples, through
the same windowing function. So any difference is the paradigm, not the
preprocessing. That's what makes this a controlled experiment rather than two
models reported side by side.

**If asked:**
- *Why MFCC and CQCC?* CQCC is the ASVspoof baseline feature and what my
  approved proposal commits to; MFCC is the standard reference. CQCC is run at
  both 20 and 30 coefficients because the published baseline write-up and the
  released code disagree about which it used — slide 7.
- *Why wav2vec2-base, not large?* Everything runs on a laptop with an 8 GB GPU.
  The question is about paradigms, not topping a leaderboard.

## Slide 4 — Approach *(~35s)*

**Say:** The whole experiment on one diagram, left to right. Input is ASVspoof
2019 LA train — 25,380 clips, six attacks, A01–A06. That single input feeds both
arms, then both go to evaluation, and out comes a real-versus-cloned decision
plus the generalisation verdict. The line to take: **train once on lab data,
then evaluate both models, unmodified, at increasing realism.** Nothing is
retrained per tier, nothing tuned on later tiers. If I retrained per tier I'd be
measuring my own tuning, not the model's transfer.

**If asked:**
- *The box lists three tiers but you report two.* Deliberate. Tier 3, the
  telephony codec, is the immediate next step — I scoped it out of this
  checkpoint rather than rush it. Inference-only on already-trained models.
- *Did anything get fitted on In-the-Wild?* No. No training, no threshold
  tuning, no hyperparameter selection. Fully held out.

## Slide 5 — Data and the evaluation tiers *(~45s)*

**Say:** This is the slide that makes the generalisation test credible. Training:
25,380 clips, six known attacks. Tier 1 is the official eval split — 71,237
clips, thirteen attacks A07–A19, **none** in training, so even my "in-domain"
number is already an unseen-attack number. Tier 2 is In-the-Wild: 31,779 clips,
real recordings and clones from tools nobody catalogued. The point is that the
generalisation test is **built into the data**, not bolted on. Then one line on
rigour: labels always come from the official ASVspoof protocol files, never from
the audio mirror's own label column, and I verified the mirror clip-by-clip —
zero mismatches across all 121,461 clips. A convenient download can give me bad
audio; it can never silently give me bad ground truth.

**If asked:**
- *Why a mirror at all?* The Edinburgh origin server served at ~0.08 MB/s. The
  mirror supplies sound only, verified against the protocols.
- *Doesn't a 4-second window flatter you?* I ran that control. Rebuilding the
  CQCC-30 frame GMM on native-length audio, scoring identical clips, gives
  **15.50% against 8.95% windowed** — removing the window makes things *worse*,
  so it isn't an unfair advantage. Short clips are repeat-padded, not
  silence-padded, because a silent tail is itself learnable; long clips are
  randomly cropped in training and centre-cropped at eval so scores reproduce.
  *(The control's result file is in the repo if they want to see it:
  `voice_deepfake_detection/results/fulllength_check_cqcc30.json`)*
- *Why 8.95 here and 8.97 on slide 7?* Two different denominators. 8.95% is on
  the 47,360-clip matched subset the control uses; 8.97% is the full eval split.
  Know this — it looks like an inconsistency otherwise.
- *How is EER computed?* The official ASVspoof algorithm, not scikit-learn's
  ROC, so the numbers are directly comparable to published work.

## Slide 6 — Methods and implementation *(~55s)*

**Say:** The whole experiment in one view. Left, the classical arm: MFCC and
CQCC, twenty cepstra plus delta and delta-delta, in two representations —
mean/std pooled to 120 numbers per clip, which my proposal specified, and
frame-level, which the official ASVspoof recipe uses. Those feed paired GMMs
scored as a bonafide-minus-spoof log-likelihood ratio, and an RBF SVM with C and
gamma grid-searched on dev. Right, wav2vec2-base, mean-pooled hidden states into
a linear head, lr 1e-5 with linear warmup over three epochs.

Three implementation details worth calling out. **First, CQCC is not a plain
constant-Q transform.** The reference passes a gamma bandwidth offset of about
3.3 Hz into the filterbank, and that is what makes the feature computable at
all: without it the lowest filter at 15.6 Hz is 8.8 seconds long and my clips
are 4 seconds. With it, 0.29 seconds. **Second**, the spline resampling from
geometric to linear frequency and the DCT are both linear, so I fuse them into
one precomputed matrix — 864 bins straight to 30 coefficients in a single
matmul, instead of interpolating to ~8,100 points and running an 8,000-point DCT
per frame. Identical output, and on an operation count I'd expect something on
the order of a hundredfold saving — that's an estimate from the shapes involved,
not a benchmark I've run. **Third**, both arms
read audio through the same 4-second window, so any difference is the method.

**If asked:**
- *Why diagonal covariance? Speech features are correlated.* Because the DCT in
  the cepstrum has already largely decorrelated the filterbank energies — that's
  what the DCT buys you. Practically: at 512 components over 90-dim frames, full
  covariance is ~2.1 M parameters per model against 46,000 diagonal, and full
  covariances go singular on sparsely-occupied components. It's the standard
  choice in speech and what the baseline I'm validating against uses.
- *Why is CQCC better than MFCC here?* Mel spacing is designed for phoneme
  perception, so it deliberately compresses the high band — and vocoder
  artifacts concentrate exactly there. CQCC-20 frame GMM is 7.91% in-domain,
  MFCC 13.57%. The honest reading is that what helps is *not discarding the
  high band*, which constant-Q spacing achieves but doesn't have a monopoly on.
- *Why 512 components?* The ASVspoof baseline spec, feasible at frame level
  because I fit on up to two million frames per class. Not feasible on pooled
  features — only 2,580 bonafide clips — so there I swept 1–32 on dev and let
  dev pick per feature: 8 components for CQCC-20 and for MFCC, 16 for CQCC-30.

## Slide 7 — Is the implementation correct? *(~60s)* ⭐

**Say:** Before claiming anything about generalisation I have to show my code
does what it says, and the way to do that is reproduce a published number.
ASVspoof 2019 LA baseline B01 reports 9.57% EER for the CQCC-GMM on eval; I get
**8.97%**, a gap of 0.6 points. That's the validation.

Getting there answered something I'd been unsure about. The B01 write-up
describes 29 coefficients plus the zeroth, but the code releases people actually
use ship 19 plus the zeroth. So I extracted both. The 30-coefficient version
lands 0.6 points from published; the 20-coefficient version is 1.66 points away.
30 is the configuration the published number came from.

This slide also encodes why I ran two classical configurations. My proposal
specified pooled features; the published baseline is frame-level with 512
components, and 512 components cannot be fitted to 2,580 pooled vectors. If I'd
only run pooled, my CQCC number would have been 12.27% against a published
9.57%, and I'd have concluded my implementation was broken when it wasn't.

**If asked:**
- *Both your numbers beat published. Did you leak something?* Two out of two in
  the same direction, so I treated it as a problem, not a result. My suspicion
  was the fixed window acting as free length normalisation, so I ran the
  native-length control — it got *worse*. Labels come from protocol files;
  train, dev and eval never mix. 0.6 points is within what I'd expect from
  librosa's VQT versus the MATLAB toolbox.
- *Isn't one number just luck?* It's consistency, not proof. What convinces me
  is that the *right* configuration lands close and the *wrong* one lands
  further away, in the direction the write-up predicts.

## Slide 8 — Results: 10 systems, two tiers *(~60s)* ⭐

Let the chart breathe for a moment before talking.

**Say:** Ten systems: nine classical — three features across three model
configurations — plus wav2vec2. Hollow markers are Tier 1, the lab. Filled are
Tier 2, real-world audio. The dashed line is 50%, chance.

The structure is what to read. In the lab the spread runs 0.64% to 17.13% and
everything looks like a working detector. In the wild it runs 18.85% to 88.90%.
Every system moves right. Three of the nine classical systems land *past* chance
— 54.99%, 85.23% and 88.90%, two of those past 80% — which means they aren't
failing, they're answering backwards. And a fourth sits at 49.2%, a hair on the
right side of a coin flip.

One detail inside the numbers rather than across them: the three pooled GMMs —
the proposal's own configuration — are mid-table or worse in the lab at 12.27%,
12.63% and 17.13%, 5th, 7th and 10th of ten. In the wild they take first, third
and fourth. Nothing else in the grid reorders like that.

**If asked:**
- *Did you tune anything on the test sets?* No, and I was most careful about
  this. Every hyperparameter — GMM components, SVM C and gamma, which wav2vec2
  epoch to keep — was chosen on the ASVspoof dev split, which contains only
  A01–A06. Tier 1 and Tier 2 were each scored once per system. In-the-Wild was
  never used for selection. If it had been, I wouldn't be showing you SVMs at 85%.
- *How confident are the Tier 2 numbers?* 95% bootstrap CIs on every Tier 2
  result, 500 resamples, all 1.3 points wide or narrower — wav2vec2 is 19.85%
  [19.41, 20.26] and the pooled CQCC-20 GMM is 18.85% [18.41, 19.31]. 31,779
  clips, so sampling noise isn't driving any of this.
- *Why is pooled worse than frame in the lab?* Pooling throws away temporal
  structure. Pooled CQCC-20 is 12.27%, frame-level 7.91% — expected direction.
  What *isn't* expected is what happens to those two in the wild. Next slide.

## Slide 9 — The same 10 systems, numerically *(~35s)*

**Say:** The same data as numbers, because the chart shows the shape and this
shows the values. Sorted by Tier 1 — so the lab ranking runs top to bottom,
and the Tier 2 column deliberately does **not** follow it. That mismatch is
the whole finding in one column.

The three shaded rows are the systems that end above 50%. Those are not weak
detectors, they are backwards ones. And read the Dev column against Tier 2:
the two sharpest dev fitters, the frame-level GMMs at 0.04% and 0.21%, are
two of the worst in the wild. Every Tier 2 figure carries a 95% bootstrap
interval, all 1.3 points wide or narrower, so none of these gaps is sampling
noise.

Don't read the table aloud. Put it up, name the three shaded rows, point at
the Dev-versus-Tier-2 contrast, and move on.

**If asked:**
- *Why is wav2vec2's Dev cell "n/a"?* The per-epoch history wasn't retained
  with the checkpoint, so I won't quote a number I can't show. Tier 1 at 0.64%
  is the honest in-domain figure and it's measured on 71,237 clips.
- *Why sort by Tier 1 rather than Tier 2?* Because the question is whether lab
  rank predicts real-world rank. Sorting by Tier 1 lets the examiner see for
  themselves that it doesn't — sorting by Tier 2 would hide exactly that.
- *Is 18.85 vs 19.85 a real difference?* The intervals are [18.41, 19.31] and
  [19.41, 20.26]; they fail to overlap by about a tenth of a point. But both
  are marginal intervals on the same clips, so the right instrument is a
  paired test, and that is scheduled rather than done. I'm calling it parity.

## Slide 10 — The main finding *(~70s)* ⭐

**Say:** In the lab the modern model wins decisively — 0.64% against 7.91% for
the strongest classical system, a factor of twelve. In the wild it doesn't win:
**19.85% against 18.85%** for the pooled CQCC-20 GMM. That's a 120-number
summary per clip fed into eight Gaussians.

And the lab leaders don't slip, they collapse. CQCC-20 frame GMM goes 7.91% →
49.21%, which is chance; CQCC-30 frame GMM — the system that reproduced the
published baseline — goes 8.97% → 54.99%, past it. The two CQCC SVMs, at about
half a percent on dev — second only to the frame-level GMMs at 0.04% and 0.21%
— end up at 85.2% and 88.9%.

Be careful about the claim. **A one-point difference is not me saying classical
beats modern** — I don't believe that and the data doesn't support it. The
finding is the *collapse of the advantage*: a model roughly an order of
magnitude better in the lab is at parity with the simplest thing I built once
the audio stops being lab audio.

**If asked:**
- *Twelve times against what, exactly?* Against the best classical system in the
  lab — the CQCC-20 frame GMM at 7.91%, and 7.91 ÷ 0.64 = 12.4. That's the
  conservative end: against the weakest classical system, 17.13%, it's 27×. I
  quote the smallest honest ratio.
- *Is a one-point gap significant?* The bootstrap intervals are 19.41–20.26 and
  18.41–19.31, so they just barely fail to overlap — by about a tenth of a
  point. But both are computed on the same 31,779 clips, so the estimates are
  correlated and comparing marginal intervals isn't the right test. The proper
  instrument is a paired test, McNemar, scheduled for the next block. **And even
  if it comes out significant I would not call one point a win** — what I'm
  claiming is parity after an order-of-magnitude lab advantage.
- *Did you overfit the eval set?* Eval contains thirteen attack algorithms
  appearing nowhere in training, and nothing was selected on it. The sharper
  version: wav2vec2 generalises essentially perfectly to 71,237 unseen clips
  from thirteen unseen algorithms, and *still* sits at 19.85% in the wild.
  Held-out performance inside a benchmark is not robustness to distribution shift.
- *Is wav2vec2 undertrained?* Three epochs, best checkpoint at epoch 2 — the
  third epoch didn't improve on it, which reads as saturated rather than
  undertrained. (Don't quote a dev EER for this model: the per-epoch history
  wasn't retained, and the summary table prints that cell as `nan%`. Say so if
  asked.) A larger model like XLS-R would
  probably push Tier 1 lower; my argument predicts that wouldn't help Tier 2.
  Limitation stated plainly: one pretrained model, one seed, no variance estimate.

## Slide 11 — Why it happens: a domain cue, not a spoof cue *(~70s)* ⭐

**Say:** My explanation is shortcut learning. In ASVspoof, genuine speech is
clean studio recording and spoofed speech is synthesiser output, so "clean and
well-recorded" is a near-perfect proxy for "real". A model that learns that cue
scores beautifully and has learned nothing about synthesis. In the wild, genuine
audio is noisy podcast and interview recordings and the fakes are polished TTS.
The cue doesn't weaken — **it reverses**. The model applies the same rule and
confidently lands on the wrong answer, which is what an EER of 85% means.

The cleanest evidence is within a single feature family. Take CQCC-20 — same
audio, same features, three models. Pooled GMM, eight components over 120
dimensions: 3.41% dev, 18.85% wild. Frame-level GMM, 512 components: 0.21% dev,
49.21% wild. RBF SVM: 0.59% dev, 85.23% wild. Features held constant, so it
isn't the features — it's how sharply the model can carve the training
distribution.

**If asked:**
- *Aren't you using "capacity" loosely? wav2vec2 has 94 M parameters and isn't
  the worst.* **Yes, and that's a real objection — concede it.** I mean the
  flexibility of the decision function, not raw parameter count. Within a fixed
  feature set, 512 Gaussians over frames and an RBF SVM at C=10 carve finer
  regions than 8 Gaussians over a clip summary. I'd defend the ordering *within
  the frame-GMM and SVM families, where I measured it* — not as a general law.
  In fact across all ten systems the rank correlation between in-domain
  strength and degradation is −0.28 with p = 0.43, so it is **not** statistically
  supported as a universal claim, and within the pooled-GMM family it reverses.
  What survives is that model family predicts wild behaviour: pooled-GMM averages
  24.9%, frame-GMM 46.6%, SVM 74.0%.
- *Then why doesn't wav2vec2 invert?* My reading is that pretraining on 960
  hours of varied unlabelled speech gives representations that aren't purely
  ASVspoof's channel, so it degrades to 19.85% instead of reversing. Partial
  protection — not enough to beat 120 numbers.
- *How do you know it's recording condition, not just unseen attacks?*
  In-the-Wild confounds both and I can't fully separate them with this data —
  I'll say that plainly. Two things point at the channel. Unseen attacks should
  push you toward chance, not *past* it; only a reversed cue gets you to 85%.
  And Tier 1 already has thirteen unseen algorithms with wav2vec2 at 0.64%, so
  unseen attacks alone clearly aren't enough to break it. Tier 3 is designed to
  settle this: it changes the channel while holding the cloning tools fixed.
- *Couldn't you just invert the SVM and get 15%?* Only if you knew in advance
  the cue had reversed — which is exactly what you don't know at deployment.
- *What would you do about it?* Train with recording-condition augmentation —
  codecs, noise, reverberation — so "clean" stops predicting "genuine". I
  haven't shown that works; it's the stated next direction, not a result.

## Slide 12 — Evidence: the scores invert *(~35s)*

**Say:** This is the evidence that the collapse is a real effect and not me
mis-reading a number. One system — the pooled SVM on CQCC-30, the worst of the
ten at 88.9% — scored on In-the-Wild audio. X-axis is the model's own
score, higher meaning "I believe this is real". Blue is genuinely real, orange
genuinely cloned. The two distributions are **cleanly separated, and the wrong
way round**: cloned clips sit systematically on the "sounds real" side.

I show this rather than quoting the EER because an EER above 50% is a
qualitatively different failure. Below 50% means weak. Above 50% means the
detector is carrying real information and attaching the **wrong sign** to it —
a cue that reversed between domains. If the distributions were smeared on top of
each other I'd say the model learned nothing transferable. They are not smeared.
That's what makes the shortcut explanation testable rather than a story.

I checked the obvious objection first: class counts match the published
In-the-Wild split exactly — 19,963 real, 11,816 cloned.

**If asked:**
- *How do you know it isn't a sign error or label bug?* Three checks. Counts
  match the published split exactly. The same code, same scoring, same EER
  implementation produces 0.64% on Tier 1 — a global sign flip would have shown
  up there as 99%. And a label bug *scrambles* distributions, it doesn't cleanly
  reverse them; a shuffled-label control would give roughly 50%, not 88%.
- *Could you just invert the SVM and ship it?* No, and that's the honest
  limitation. I only know the sign is wrong because I have the In-the-Wild
  labels. In deployment you don't, and Tier 1 would tell you the model was
  excellent. **The failure is invisible from inside the benchmark.**
- *Why show the worst system?* It shows the mechanism most clearly. **Two of the
  three SVMs invert — 85.2% and 88.9%** — so it isn't one outlier. Be precise
  here: the MFCC SVM is at 47.9%, just *under* chance, so it does not invert.
  Three of the ten systems invert in total — the two CQCC SVMs and the CQCC-30
  frame GMM at 55.0%.

## Slide 13 — Difficulties, and what they taught us *(~40s)*

**Say:** Four on the slide; I'll take the first properly because it's the one I
learned most from. **CQCC looked impossible.** A plain constant-Q filter at the
lowest frequency, 15.6 Hz, needs an 8.8-second window. My clips are 4 seconds. I
spent a while assuming I had the parameters wrong, then went to the official
EURECOM implementation and found it isn't a constant-Q transform at all — it's a
*variable*-Q transform with a gamma bandwidth offset that shortens that filter
to 0.29 seconds. The lesson was blunt: reading the reference implementation beat
re-deriving from the paper. The paper says what the method is; the code says
what makes it work.

The other three are engineering but changed how I work. Extraction ran at 16
clips/s because every one of 16 workers spawned its own BLAS thread pool and
oversubscribed 20 cores — pinning each worker to one thread *before* importing
numpy took it to 85 clips/s, 2.7 hours down to 35 minutes. The GMM baseline needs
512 components over millions of frames, hours in scikit-learn, so I reimplemented
EM in PyTorch on the GPU: ten iterations in 0.9 seconds, same algorithm.
And runs kept dying silently because the feature cache — tens of gigabytes,
18 GB even now that the scope is trimmed — wouldn't coexist with 16 GB of RAM;
fixed by streaming from parquet in blocks rather than loading whole splits.

**If asked:**
- *What was the hardest bug?* One I nearly missed. Two different evaluation
  conditions returned EERs agreeing to two decimal places. The dataset class was
  branching on an attribute instead of delegating the read to the source object,
  so a transform was never applied. Nothing crashed. What gave it away was that
  the answer was **too neat** — two different conditions shouldn't agree to the
  decimal. The lesson I actually took from this project: a result that looks too
  clean deserves more suspicion than one that looks bad.
- *Why a src/ folder if notebooks are the deliverable?* Windows only offers
  'spawn' multiprocessing, so workers re-import their target by module path. A
  function defined in a notebook cell lives in `__main__` and can't be imported
  that way. Parallel extraction is a 5× speedup, so worker code has to live in
  importable .py files. The notebooks are the interface; src/ is the library.
- *Did any fix change the result?* No. All four are speed, memory, or
  correctness-of-input. The GPU EM is the same algorithm as scikit-learn's, and
  I validated it against the published baseline on slide 7.

## Slide 14 — Work completed *(~45s)* ⭐

**Say:** The checkpoint promise against what's actually done. The promise for
mid-eval was a working, baseline-validated classical model plus *preliminary*
in-domain modern results, with no cross-domain claims promised yet.

Both datasets downloaded and verified — zero mismatches across 121,461 clips.
The classical arm is complete: MFCC and CQCC, pooled and frame-level, into GMMs
and RBF SVMs, nine systems. Baseline validation done, within 0.6 points. The
modern arm is fine-tuned and scored. Tier 1 done for all ten systems. And
Tier 2 done as well.

Two things to be precise about. The modern results are **final rather than
preliminary** — I promised preliminary and delivered complete scored numbers.
And Tier 2 wasn't due until 10–18 October in my own timeline and is finished,
so the in-domain versus real-world gap is already measured for all ten
systems. I'd rather be judged on whether the measurements are trustworthy than
on how many there are, which is why slide 7 comes before any results.

**If asked:**
- *Is nine classical systems padding?* No — it's a grid: three feature sets
  across GMM and SVM backends, pooled and frame-level. The grid is what lets me
  check whether a pattern holds across every family rather than in one lucky
  configuration. It's also what exposed that it *doesn't* hold universally.
- *Why two classical experiments?* The proposal specifies pooled features, my
  headline configuration. But published baseline numbers come from the official
  frame-level recipe with 512 components, which can't be fitted to 2,580 pooled
  vectors. Only running pooled would have made a correct implementation look
  like a failed validation.
- *Why two CQCC coefficient counts?* Because the published baseline is ambiguous
  — the write-up says 29+0th, the released code ships 19+0th. Running both is
  what let me say which configuration the published number came from, rather
  than guessing (slide 7).

## Slide 15 — Remaining work and expected outcomes *(~40s)* ⭐

**Name the next step yourself** rather than waiting to be asked.

**Say:** Four things remain, and they're the second half of my own proposal
timeline rather than a wish list. **Tier 3**, the telephony channel: G.711
companding and band-limiting to 300–3400 Hz applied to the same In-the-Wild
clips, so the channel is the only variable between Tier 2 and Tier 3. The
prediction I'll be held to is that CQCC suffers most, because its advantage is
detecting artifacts in the high band and the channel deletes that band. If CQCC
survives the codec intact, my slide 10 explanation is wrong — and I'd rather say
that now than after the fact. Inference-only, no retraining.

Then **paired significance testing and the feature ablation**, which matter for
how strongly I'm allowed to state the finding. The headline real-world
comparison is 19.85% against 18.85%. That's one point. The bootstrap intervals
are already in and only just fail to overlap, but both are computed on the same
clips, so the right instrument is a paired test — McNemar — and until it runs
I'm deliberately not claiming the classical model wins. Today I'll only say it's
a tie. Finally **t-SNE of the embeddings**, which
shows the failure in the model's own representation rather than only in a score.

**If asked:**
- *Why did you drop Tier 3?* I didn't drop it, I scheduled it. My timeline puts
  Tier 2 at 10–18 October and Tier 3 after, and the mid-eval bar was a
  baseline-validated classical model plus preliminary modern results. I scoped
  the checkpoint to exactly what was agreed rather than bring a half-run tier.
  The code is preserved in git at tag `full-project-v1`.
- *How confident is the Tier 3 prediction?* Moderately — it's a prediction, not
  a result. The mechanism is clear from what the filter is designed to do:
  band-limiting to 300–3400 Hz should leave the passband essentially intact
  while heavily attenuating everything above it. I haven't measured the actual
  attenuation on real clips yet — that's part of running Tier 3 — and which
  system suffers most is an empirical question on top of that.
- *What would change your conclusion?* Three things. If McNemar says the
  one-point gap is noise, the claim weakens from "classical matches modern" to
  "neither is usable in the wild". If Tier 3 reverses the ranking, the capacity
  argument narrows further. And if the inversion traced to a labelling artefact,
  slide 10 falls entirely — which is why I checked the counts first.

## Slide 16 — Closing *(~20s)*

**Say:** The question I set out with wasn't which model scores higher on a
benchmark. It was whether either is ready for the way this fraud actually
happens — a cloned voice, from a tool nobody catalogued, over a phone line. On
the evidence so far the honest answer is no. Modern deep learning is roughly an
order of magnitude better than the best classical system in the lab. On
real-world audio that advantage disappears: 19.85% against 18.85%, which I treat
as a tie until significance testing says otherwise. And several systems that
looked strong on the benchmark fail hardest, inverting past 80% — confidently
calling cloned audio real.

The uncomfortable part is that none of this is visible from inside the
benchmark. A system at 0.5% EER on ASVspoof looks finished. The only reason I
can see the failure is that I held out a domain the model never saw. So the
takeaway I'd stand behind is narrow but firm: **benchmark performance is not
deployment readiness.** If you intend to deploy on phone audio, test on phone
audio — which is the tier I run next.

Then stop and invite questions.

---

## Handling the hard questions

**"Why is your classical model beating the published baseline?"**
The frame-level CQCC-30 GMM — the configuration that matches the official recipe
— lands at 8.97% against a published 9.57%. It isn't beating it, it's
reproducing it to within 0.6 points. The pooled systems are a different
configuration the proposal asked for separately, never claimed as comparable.

**"Isn't 0.64% suspiciously good?"**
In-domain, on a benchmark, with a 94 M-parameter pretrained model — in line with
the literature. The point of the project is that **this number is not evidence
of deployment readiness**, which Tier 2 demonstrates.

**"Your dev EER is near zero. Overfitting?"**
Dev contains the same six attack algorithms as training, so near-perfect dev
performance is expected and uninformative. Tier 1 is the honest in-domain
number, because all thirteen attacks there are unseen.

**"Is a 1-point gap in the wild really a result?"**
On its own, no — don't claim it is. The result is not *"classical wins"*; it's
that an order-of-magnitude advantage disappears. The collapse is the finding,
not the ordering of the last point.

**"Your capacity argument has a counterexample in your own table."**
Correct, and concede it immediately — wav2vec2 has the most capacity and ranks
2nd of 10 in the wild. Across all ten systems the correlation between
in-domain strength and degradation is ρ = −0.28, p = 0.43: not significant. What
holds is that *model family* predicts wild behaviour — pooled-GMM 24.9% mean,
frame-GMM 46.6%, SVM 74.0% — and that the sharpest in-domain fitters among the
classical systems collapse hardest. State it as an observed pattern with a named
exception, never as a law.

**"Why not just train on In-the-Wild?"**
That defeats the experiment — the question is whether a lab-trained detector
transfers, and training on it leaves nothing to test on. It's the right
*augmentation* instinct, and the natural follow-up.

**"Why did you stop at Tier 2?"**
Because that's where the agreed mid-evaluation timeline ends. Tier 3 and the
statistical work are scheduled for the final evaluation, not abandoned; the code
is preserved at tag `full-project-v1`. A scoped checkpoint delivered in full is
stronger than a half-finished sprawl.

**"What's the biggest limitation as it stands?"**
Two tiers of three, no significance testing yet, one training set, one seed. I
can't separate "this is a property of capacity" from "this is a property of
ASVspoof" without a second training corpus.

---

## Before you walk in

- Open `supporting_material/mid_eval_report.html` in a browser tab — every table and chart,
  backup for any number you're asked about.
- Know these cold: **0.64 / 19.85** (modern, lab then wild), **7.91** (best
  classical in the lab, and the 12× denominator), **8.97 vs 9.57** (the
  validation), **18.85** (best classical in the wild), **88.9** (worst
  inversion), **3 of 10** systems invert, **2 of 3** SVMs invert.
- Have the one sentence ready. If you only get thirty seconds, say that.
- Rehearse the concession — the capacity counterexample is your own headline
  model. Conceding a limit you found yourself reads far better than being
  caught by it.
- If asked something you genuinely don't know, say so and say what you'd run to
  find out.
