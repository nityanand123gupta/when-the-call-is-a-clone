# Presentation Notes — what to say, slide by slide

**Deck:** `final_presentation.pptx` — 30 slides, 30 pages in the PDF.
**Target:** a 30-minute slot. About 26 minutes of speaking, leaving 4 minutes
for questions. The per-slide timings below add up to **26m10s**. That is tight —
if the slot is strict, drop slides 26 and 27 (the distributions and the
confusion matrices) first; both restate what slides 20 and 22 already
establish, and that buys back about a minute and a half.

If you get cut short, **slides 14, 16, 20, 22 and 30 are the ones that must
survive** — validation, results, the finding, the phone line, and what it does
and does not establish. Slide 23, the ablation, is the first thing to add back
after those five: it is the only slide that offers a mechanism rather than a
measurement. Everything else is framing. Compress it or skip it.

---

## What the TA asked the presentation to cover

| What was asked | Where it lands |
|---|---|
| Work completed so far | Slides **14–24** — the validation, the control, and every result — plus **26**, the checkpoint promise against what is actually done |
| Algorithms, models, techniques, implementation | Slides **6–13** — design, preprocessing, features, CQCC, classifiers, what was tried, hyperparameters, metric |
| Challenges faced and how they were addressed | Slide **9** (CQCC needs a variable-Q transform), slide **11** (the decision log), slide **15** (the windowing control, and the bug in it), slide **25** (the four engineering ones, plus the data download) |
| Remaining work, future plans, expected outcomes | Slide **27** — the timeline and the close |

If the examiner works down that list, you can point at a slide for each. The
challenges row genuinely spans four slides, and slide 28 carries a subtitle that
says so.

---

## The one sentence to land

> *Modern ML is about an order of magnitude better in the lab. In the wild it is
> no better than the simplest classical baseline. The reason: the benchmark lets
> both learn "clean recording = genuine", and that cue reverses in the real
> world.*

Everything else is support for that.

---

## ⚠ Read this before you rehearse — two claims need care

**Never quote the direction of the one-point gap without its size.** The two
bootstrap intervals in the wild — **[18.41, 19.31]** for the CQCC-20 pooled GMM
and **[19.41, 20.26]** for wav2vec2 — do not overlap, so the direction is not an
artefact of which clips landed in the test set. But the effect is **1.00 EER
point**, and under **one accuracy point** (81.15% vs 80.19%). A real direction is
not a large gap. Say both in the same breath, every time. The honest headline is
**parity, with a small real edge to the classical system** — not a classical
victory.

---

## ⚠ And the capacity claim is a tendency, not a law

**"In-domain strength predicts out-of-domain fragility" is weaker than it
sounds. Do not state it as a law.** I tested it on your own 10 systems:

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
46.58%, pooled-SVM 74.02%. Among the *classical* systems, the sharp in-domain
fitters collapse hardest. The blunt 120-number summary is the most robust thing
you built. Say it as a pattern you observed, with a named exception. Not a law.

*(The "12× better in the lab" figure is fine as stated: 7.91 ÷ 0.64 = 12.4,
against the best classical Tier 1 system. Say it plainly.)*

---

## Slide 1 — When the Call Is a Clone *(~15s)*

**Say:** I'm Nityanand Gupta, 2024101147. This is my final evaluation for
CS7.403. It's a solo project, so both arms of the comparison are mine. I build
one classical detector and one deep-learning detector for the same task. Both
train only on lab data. Then I push them out of that comfort zone, twice, and
see which holds up. About twenty-six minutes: problem, question, data, the
design choices, two self-checks on my own pipeline, then results across three
tiers, a paired significance test, an ablation, and the explanation. Don't
linger. Fifteen seconds and move on.

**If asked:**
- *Group project?* No, solo.
- *What's 70/30?* The course's required split between a modern and a classical
  method. wav2vec2 is the 70% arm; MFCC/CQCC with GMMs and an SVM is the 30%.
- *What was required by today?* A working, baseline-validated classical model
  plus *preliminary* in-domain modern results. I'll show at the end I'm past it.

## Slide 2 — The problem *(~30s)*

*(Source for the slide's figures: the FBI's Internet Crime Complaint Center —
IC3 — Internet Crime Report, 2025 edition. Cite it by name if asked. IC3 does
not publish a standalone "AI-enabled fraud" loss category, so don't present
$893M as one; it's the scale of the fraud categories this kind of call sits
inside.)*

**Say:** The FBI's IC3 logs $893 million of losses in one year, across 22,364
complaints, in the fraud categories this sits inside. It also estimates that
fewer than 5% of victims report at all. So that number is a floor.

Don't picture a dataset. Picture a phone call: a cloned voice of a relative in
distress, over a narrowband line.

Then the tension this project exists for. Every benchmark in this field is built
in a lab. Clean studio speech on the genuine side, and synthetic speech from a
fixed, known set of algorithms. A detector can score 99% there and still fail on
a cloning tool it has never seen, over a real phone line. My worry isn't that
the benchmarks are badly made. It's that they may be measuring something that
doesn't survive deployment.

**If asked:**
- *Where's that number from?* FBI IC3, Internet Crime Report 2025. Name the
  source, don't paraphrase it as a statistic you computed.
- *Is all $893M voice cloning?* No. IC3 doesn't break out a voice-only figure,
  and it doesn't publish an AI-specific loss category either — I use the number
  to size the fraud problem these calls sit inside, nothing narrower.
- *Isn't this just motivation?* It's motivation I then test. "Benchmark score ≠
  deployment readiness" is exactly what Tier 2 measures.

## Slide 3 — The question *(~35s)*

**Say:** Which paradigm survives the jump from lab to real world, and why. The
"why" matters as much as the "which". A score table on its own isn't a result.

Classical arm, 30% of the project: MFCC and CQCC into GMMs, scored by likelihood
ratio, plus an RBF SVM. Hand-designed, low capacity. Modern arm, 70%:
wav2vec2-base, 94.4 million parameters, self-supervised pretraining, fine-tuned
end to end.

The sentence to hold on to: **both arms train on the same data and see
byte-identical audio.** 16 kHz mono, exactly 4 seconds, 64,000 samples, through
the same windowing function. So any difference is the paradigm, not the
preprocessing. That is what makes this a controlled experiment instead of two
models reported side by side.

**If asked:**
- *Why MFCC and CQCC?* CQCC is the ASVspoof baseline feature and what my
  approved proposal commits to; MFCC is the standard reference. CQCC is run at
  both 20 and 30 coefficients because the published baseline write-up and the
  released code disagree about which it used — slide 14 settles it. The
  filterbank argument itself is slide 8.
- *Why wav2vec2-base, not large?* Everything runs on a laptop with an 8 GB GPU.
  The question is about paradigms, not topping a leaderboard — slide 11 lists
  what I tried and what settled each choice.

## Slide 4 — Approach *(~30s)*

**Say:** The whole experiment on one diagram, left to right. The input is
ASVspoof 2019 LA train: 25,380 clips, six attacks, A01 to A06. That one input
feeds both arms. Both arms then go to evaluation, and out comes a
real-versus-cloned decision plus the generalisation verdict.

The line to take: **train once on lab data, then evaluate both models,
unmodified, at increasing realism.** Nothing is retrained per tier. Nothing is
tuned on later tiers. If I retrained per tier, I'd be measuring my own tuning
instead of the model's transfer.

**If asked:**
- *The box lists three tiers but you report two.* Deliberate. Tier 3, the
  telephony codec, is the immediate next step — I scoped it out of this
  checkpoint rather than rush it. Inference-only on already-trained models.
- *Did anything get fitted on In-the-Wild?* No. No training, no threshold
  tuning, no hyperparameter selection. Fully held out.

## Slide 5 — Data and the evaluation tiers *(~40s)*

**Say:** This is the slide that makes the generalisation test credible. Training
is 25,380 clips over six known attacks. Dev is another 24,844 with the same six,
used only to pick thresholds and hyperparameters. Tier 1 is the official eval
split: 71,237 clips, thirteen attacks, A07 to A19, **none** of them in training.
So even my "in-domain" number is already an unseen-attack number. Tier 2 is
In-the-Wild: 31,779 clips, real recordings and clones from tools nobody
catalogued.

Point at the two class columns. They are the reason the next few slides pick the
metric they do. **ASVspoof runs about one genuine clip to nine spoofed.
In-the-Wild runs the other way — 19,963 genuine against 11,816 spoofed, roughly
1.7 to 1.** The balance doesn't just differ. It inverts. Any metric that depends
on the class prior would be measuring a different thing on each tier. EER is
computed within each class separately, so it isn't affected. That's slide 13.

Don't make the mirror-verification point here — it has its own item on slide 28,
where the download problem is the subject. If someone asks about data integrity
now, give the short version below and say the detail is coming.

**If asked:**
- *Why show dev at all if you don't report on it?* Because every hyperparameter
  came from it — GMM component counts, SVM C and gamma, which wav2vec2 epoch to
  keep. Showing it is how I evidence that nothing was tuned on a test tier.
- *Doesn't the reversed balance make the two tiers incomparable?* Not for EER,
  which is a within-class quantity. It would wreck a comparison on accuracy:
  the majority-class baseline is 89.68% on Tier 1 and only 62.8% on Tier 2, so
  the same accuracy number means very different things on the two tiers.
- *Why a mirror at all?* The Edinburgh origin server served at ~0.08 MB/s. The
  mirror supplies sound only, verified against the protocols.
- *Doesn't a 4-second window flatter you?* I ran that control and it has its own
  slide — 15. Rebuilding the CQCC-30 frame GMM on native-length audio and scoring
  the full eval split gives **6.69% against 8.97% windowed**. The window is not
  flattering anything — it *costs* about 2.3 points, and without it I beat the
  published 9.57% by even more. Short clips are repeat-padded, not
  silence-padded, because a silent tail is itself learnable; long clips are
  randomly cropped in training and centre-cropped at eval so scores reproduce.
  *(The control's result file is in the repo if they want to see it:
  `voice_deepfake_detection/results/fulllength_check_cqcc30.json`)*
- *How is EER computed?* The official ASVspoof algorithm, not scikit-learn's
  ROC, so the numbers are directly comparable to published work.

## Slide 6 — The experimental design: every cell is run *(~35s)*

**Say:** Before any numbers, the shape of the experiment. Three feature
families: MFCC, CQCC at twenty coefficients, and CQCC at thirty. Each one is
crossed with three model configurations — the pooled GMM and pooled SVM my
proposal specifies, and the frame-level GMM the official baseline recipe uses.
Every cell is filled. That's nine classical systems. Nothing is sampled,
nothing is skipped. So when I say a pattern holds across feature families, I
mean it literally. wav2vec2 is the tenth. It sits outside the grid because it
has no hand-designed feature at all — it learns its own.

Why fill every cell rather than sample? Because a comparison has to hold one
factor fixed and move the other. MFCC against CQCC under the same classifier
isolates the filterbank. Three classifiers on identical features isolate the
decision rule. Neither reading survives a partial grid.

Then point at the two boxes at the bottom and keep it brief — they answer the
two questions this grid always gets, so say them rather than wait to be asked.
**No MFCC-30**, because the two CQCC counts exist to settle which one the
published baseline used, and MFCC has no published figure here to disagree
with. **No frame-level SVM**, because a kernel SVM is quadratic in training
points and frame level means about two million of them.

**If asked:**
- *Isn't the missing frame-level SVM a hole in the grid?* It's three
  configurations, not a 2×2 with a corner left out. Beyond the cost, there's
  no natural way to pool per-frame SVM distances into a clip score — averaging
  log-likelihood ratios is principled, averaging distances to a hyperplane
  isn't. And it's in neither the proposal nor the published baseline.
- *Could MFCC-30 close the gap to CQCC?* I don't know, and I'd say so. More
  coefficients mean finer spectral detail, so some of the 5.66-point gap might
  be coefficient count rather than filterbank. My comparison is at matched
  count, so it isn't confounded — but that specific question is what the
  feature ablation is for.
- *Why both pooled and frame-level for the GMM?* They answer different
  questions. Pooled is my proposal's configuration; frame-level with 512
  components is the official recipe and the only one that can validate against
  a published number — 512 components cannot be fitted to 2,580 pooled
  vectors. Slide 14 is that validation.
- *Did the dev split ever touch the reported numbers?* Only through choices:
  component counts, C and gamma, which epoch to keep. Tier 1 and Tier 2 were
  each scored once per system, and In-the-Wild was never used for any
  selection at all.
- *Why is CQCC run at two coefficient counts?* The published baseline write-up
  describes 29 plus the zeroth; the released code ships 19 plus the zeroth. I
  ran both rather than guess, and slide 14 shows which one reproduces.

## Slide 7 — Preprocessing and the exact recipe *(~45s)*

**Say:** Everything above the line is shared. Decode to mono, resample to
16 kHz, force every clip to exactly four seconds. Short clips are repeat-padded,
not silence-padded. A silent tail is itself a pattern a model can learn. Pad with
silence and you have handed it a cue that tracks clip length. Long clips are
randomly cropped during training, which is free augmentation, and centre-cropped
at evaluation so a score is reproducible.

Then the part I want to defend on purpose: **what I do not do.** No
pre-emphasis, no voice-activity detection, no loudness or channel
normalisation. That looks like an omission. It's a choice. This project is about
recording conditions. That's the whole hypothesis on slide 25. If I normalise the
channel away, I erase the exact thing I'm trying to measure. And any transform is
a confound unless both arms get it identically.

The bottom table is the recipe. Point at one thing: only one row really differs,
the filterbank. Same window, same clip, same pooling. Swap mel for variable-Q and
change nothing else. That is what the next slide measures.

**If asked:**
- *No CMVN? That's standard in speech.* It is, for speaker and speech
  recognition, where channel is nuisance. Here channel is the signal. CMVN
  would remove the shortcut I am trying to demonstrate, and then Tier 2 could
  not show what it shows.
- *Doesn't repeat-padding create artificial periodicity?* It can, and it is
  the ASVspoof convention precisely because the alternative is worse — a
  silent tail is a cleaner and more learnable artefact than a repeat seam.
- *Why 4 seconds specifically?* It is one constant in `config.py`. It has to
  be fixed so both paradigms see identical input; 4 s is slightly above the
  ~3.5 s mean clip so most clips are cropped rather than padded.
- *wav2vec2 gets no features at all?* Correct — it takes the raw waveform
  through the same 4-second window and learns its own front end. That is the
  contrast the project is built on.

## Slide 8 — Why these features — hearing vs. artifacts *(~45s)*

**Say:** Before any classifier, the classical arm has to pick a filterbank. That
one choice decides which part of the spectrum survives into the model at all.

MFCC uses a mel filterbank. Roughly linear below a kilohertz, logarithmic above,
because that's how human hearing resolves pitch. It was built to preserve *what
was said*. For anti-spoofing that's a liability: mel spacing deliberately
compresses the high band. CQCC uses a constant-Q filterbank. The bins are spaced
geometrically, each a fixed fraction of an octave wide. That matches the harmonic
structure of voiced speech, gives very fine resolution low down, and — the part
that matters — does not throw the high band away. It was designed for
anti-spoofing, not for recognition.

That matters because **vocoder artifacts concentrate in exactly the band mel
spacing discards.** The table is as controlled as I can make it. Same classifier,
same 512 components, same audio, same 4-second window. Only the filterbank
changes. CQCC-20 at 7.91%, CQCC-30 at 8.97%, MFCC at 13.57%. A 5.66-point gap
from the filterbank alone.

Be careful with the reading. The claim is not "constant-Q wins". It's that *not
discarding the high band* is what helps. Constant-Q spacing does that. It doesn't
have a monopoly on it.

**If asked:**
- *Why not a linear filterbank, or a plain spectrogram?* Those also keep the high
  band — which is exactly my point, and why I state the claim as "don't discard
  the high band" rather than "constant-Q is uniquely right". I didn't run a
  linear-filterbank arm; it would sharpen the claim and it's a fair ask.
- *Is 5.66 points really the filterbank?* It's the only thing that differs
  between those three rows — same 512-component frame GMM, same audio, same
  window, same scoring code.
- *Then why is MFCC in the study at all?* It's the standard reference feature, so
  it's what anyone would compare against, and it gives me a second feature family
  to check whether a pattern holds generally rather than in one configuration.
- *Does the high-band advantage survive a phone line?* That's precisely what Tier
  3 tests — band-limiting to 300–3400 Hz deletes the band the advantage lives in.
  If CQCC comes through unharmed, this slide's story is wrong, and I'd rather have
  said so in advance.

## Slide 9 — CQCC is not a constant-Q transform *(~45s)*

**Say:** This is the detail that made the classical arm possible, and it isn't in
the paper.

Constant-Q means Q — centre frequency divided by bandwidth — is held fixed. So a
filter's length is Q times the sample rate, divided by its centre frequency. At
the standard configuration, 96 bins per octave and a lowest frequency of 15.6 Hz,
Q is about 138. The lowest filter then needs roughly 141,000 samples. That is
**8.8 seconds**. My clips are 4 seconds. So it isn't slow. It's undefined. I
spent a while assuming I had the parameters wrong.

What the official EURECOM implementation actually does is a *variable*-Q
transform. Bandwidth is f over Q, **plus a gamma offset of about 3.3 Hz**. At
high frequencies f/Q dominates, so it behaves as constant-Q, as intended. At low
frequencies gamma dominates. It puts a floor under the bandwidth, and so a
ceiling on the filter length. The 8.8-second filter becomes **0.29 seconds**.
That is what makes the feature computable on short audio at all. This is
load-bearing, not a footnote. Without gamma, nothing in the classical arm runs.

There's a second non-obvious step of the same kind. The transform's bins are
geometric, and the DCT assumes uniform spacing. So the log-power spectrum has to
be spline-resampled onto a linear axis first. Skip that and the output is not
CQCC.

**If asked:**
- *Couldn't you just raise fmin and dodge the problem?* You could, and you'd no
  longer be computing the published baseline's feature — so the 9.57% validation
  on slide 14 would mean nothing. Matching the reference is what gives me a
  number I can be wrong against.
- *How did you find it?* By reading the reference implementation once the maths
  refused to work. The paper says what the method is; the code carries the thing
  that makes it run. That's the lesson on slide 28.
- *Does gamma change the feature's character?* At high frequencies essentially
  not at all, because f/Q dominates there. It only bites at the bottom of the
  range — which is where the filters were impossible. The reference uses it, and
  with it the published number reproduces.
- *What did the resampling cost?* Naively, interpolating to about 8,100 points
  and running an 8,000-point DCT per frame. Both steps are linear, so I fused
  them into one precomputed matrix — 864 bins straight to 30 coefficients in a
  single matmul. Timed at 68.1 ms against 3.3 ms per clip, about 20×, with the
  two paths agreeing to 1e-14. It's an exact refactor, not an approximation.

## Slide 10 — Why these classifiers *(~45s)*

**Say:** Three classifiers, each answering a different question.

The **GMM is generative**. One density per class, and the score is the
log-likelihood ratio between them. It's in the study because it *is* the ASVspoof
baseline, so a published number exists to validate my implementation against. The
**RBF SVM is discriminative**. One boundary between the classes, and no density
at all. Running it on the same features isolates generative versus discriminative
with the inputs held fixed. And **wav2vec2** is the modern arm. No hand-designed
feature anywhere in the path. The representation itself is learned from the raw
waveform, fine-tuned end to end, 94.4 million parameters.

The part worth dwelling on is why there are two GMM configurations. My proposal
specifies pooled mean/std clip vectors — 120-dimensional for MFCC and CQCC-20,
180 for CQCC-30 — and the proposal is binding. But the official recipe is
frame-level with 512 components, and **512 components cannot be fitted to 2,580
bonafide pooled vectors**. The data simply isn't there. So only the frame-level
arm can reproduce the published number. If I'd run pooled alone, my CQCC result
would have been 12.27% against a published 9.57%. I'd have concluded my
implementation was broken when it wasn't. Pooled component counts were swept 1 to
32 on the dev split and chosen there: 8 for CQCC-20 and MFCC, 16 for CQCC-30.

**If asked:**
- *Why not one classifier, done well?* Because the question is about paradigms,
  not about a single best system. Three decision rules over the same features is
  what lets me say the collapse in the wild tracks model *family* rather than one
  unlucky model.
- *Why diagonal covariance? Speech features are correlated.* Because the DCT in
  the cepstrum has already largely decorrelated the filterbank energies — that's
  what the DCT buys you. Practically: at 512 components over 90-dim frames, full
  covariance is ~2.1 M parameters per model against 46,000 diagonal, and full
  covariances go singular on sparsely-occupied components. It's the standard
  choice in speech and what the baseline I'm validating against uses.
- *Isn't the pooled GMM just a worse frame GMM?* In the lab, yes — 12.27% against
  7.91%, because pooling throws away temporal structure. In the wild it reverses,
  18.85% against 49.21%. That reversal is the finding.
- *Why 512 components specifically?* The ASVspoof baseline spec. It's feasible at
  frame level because I fit on up to two million frames per class.
- *How were the SVM hyperparameters chosen?* C and gamma grid-searched on the
  ASVspoof dev split only. Nothing was selected on Tier 1 or Tier 2.

## Slide 11 — What was tried, and what each attempt settled *(~45s)*

**Say:** Every row here is something I actually ran, plus the measurement that
settled it. I'd rather show the decisions than let them look like defaults I
inherited.

Four rows. Don't read them all. Pick two and move on.

The first one I'd pick is the constant-Q row. That one isn't a preference at
all. A plain constant-Q filter at the lowest frequency is 8.8 seconds long. My
clips are four seconds. So it can't be evaluated, full stop.

The second is the clip-length row, because that is the one that went against me.
I had assumed the fixed four-second window was helping. Run as a control over
all 71,237 clips, native-length audio reaches **6.69%** against **8.97%**
windowed — so the window costs about 2.3 points rather than buying them. I kept
the window anyway, because every system has to see the same input, and I report
the control.

If anyone wants a third, the filterbank row is the cleanest comparison in the
project: same classifier, same audio, only the filterbank changes — CQCC-20 at
7.91% against MFCC at 13.57%.

**If asked:**
- *Isn't "both kept" just indecision?* No — the proposal asks for two
  classical configurations and they answer different questions. Pooled is the
  configuration it specifies; frame-level with 512 components is the only one
  that can reproduce a published number, because 512 components cannot be
  fitted to 2,580 pooled vectors.
- *Did you try anything that failed outright?* Yes, and the clearest is on
  this slide: plain constant-Q. It is not that it scored badly, it is that the
  lowest filter is longer than the clip, so it produces nothing to score. That
  sent me to the reference implementation, which is where the gamma offset
  turned up.
- *Why not try more classifiers?* Scope. The proposal frames this as one
  classical family against one modern one; adding a third changes the question
  rather than answering it. Slide 10 is where that choice is argued.
- *Why diagonal covariance on the GMM?* The DCT has already decorrelated the
  filterbank energies, so the off-diagonal terms buy little. Full covariance
  would be about 2.1 M parameters per model against 46,000, and it goes
  singular on sparsely-occupied components.
- *Two other decisions aren't on this table* — padding is argued on slides 7
  and 15, and the threading fix is on slide 28. Point there rather than
  re-opening them here.

## Slide 12 — Hyperparameters: what was chosen, and what it cost *(~40s)*

**Say:** Every hyperparameter in this project was chosen on the ASVspoof dev
split. Dev holds the same six attack algorithms as training. So a good dev
number means the fit worked, and nothing more. The point of dev is to choose,
not to report. Tier 1 and Tier 2 were each scored exactly once per system, after
all the choosing was finished.

There are two steps here, and keeping them apart matters.

**Step 1 — search.** Left: the pooled GMM component sweep, fit on full train and
scored on full dev. The CQCC curves fall steeply to about four components, then
flatten; the ringed points are what dev selected. Eight against thirty-two is
about a tenth of a point. Right: the CQCC-20 SVM grid, where four of the nine
cells tie exactly. For the SVM, each cell is fit on a 5,580-clip subsample and
scored on 6,000 dev clips — a full-train RBF fit at all nine points would have
dominated the runtime of the whole classical arm. These cells are only used to
*rank* the nine candidates.

**Step 2 — refit.** The winner is retrained on all 25,380 training clips and
scored on all 24,844 dev clips. That is the "Step 2 dev EER" column in the
table, and it is the number I'd quote.

So the grid shows 0.67 and the table shows 0.59 for the same system. Those are
two different steps, not a disagreement — the refit sees about four and a half
times the training data, so it lands lower. The selected hyperparameters are
identical either way: **C = 10, gamma = scale** for both CQCC SVMs, and
**C = 1, gamma = 0.01** for MFCC.

I'm showing the flatness on purpose. It means **no result in this talk balances
on a knife-edge hyperparameter choice.** Pick the neighbouring value and the
story is the same. The one number that isn't tuned at all is 512 components for
the frame-level GMMs. That's the published baseline's own specification, held
fixed so the validation on the next slides stays like-for-like.

**If asked:**
- *Why cap the pooled GMM at 32 components?* There are only 2,580 bonafide
  clips. Past about 32 components you are fitting a mixture with more
  parameters than you have clips to constrain it.
- *The MFCC curve is not monotone — why?* It wanders between 15 and 18
  percent. That is the feature being weak rather than the search misbehaving;
  there is less structure for extra components to capture.
- *Did you tune anything on Tier 1 or Tier 2?* No. That is the point of this
  slide. In-the-Wild was never used for any selection at all.
- *Why is dev EER so much better than Tier 1?* Dev shares the six training
  attacks; Tier 1 has thirteen unseen ones. The gap between those two columns
  is the first sign of how much of the performance is attack-specific.
- *Why subsample for the SVM grid but not the GMM?* An RBF SVM is roughly
  quadratic in the number of training clips, so nine full-train fits would
  have cost more than the rest of the classical arm put together. The GMM
  sweep is cheap enough to run on everything, which is why its curve and the
  table agree exactly and the SVM's do not.
- *Four cells tie — doesn't that make the choice arbitrary?* The tie is the
  reassuring part: four equally good settings means the result does not
  depend on picking the right one. The scan runs C ascending, so it takes the
  smallest C among the tied cells — the least complex of the equally good
  models. The grid is boxed on that cell.

## Slide 13 — Why EER, and not accuracy *(~40s)*

**Say:** One metric slide, because the choice of metric is doing real work here.

A detector that always says "cloned" scores **89.68% accuracy on Tier 1**. It has
learned nothing. The class ratio there is 1 to 8.7, so accuracy rewards doing
nothing. On Tier 2 the imbalance runs the other way, 1.7 to 1 toward genuine, and
always saying "genuine" gets 62.82%. Accuracy also moves whenever a system's
threshold moves. So ten systems aren't comparable unless I pick an operating
point for each one.

EER is the one threshold where false acceptances equal false rejections. Three
reasons it's the right instrument here. It's **threshold-free**, so one number
per system makes ten systems directly comparable. It's **imbalance-proof**,
because it's built from the two error rates separately, so an 8.7-to-1 class
ratio can't inflate it. And it's **what the anti-spoofing literature reports**.
That last one is the only reason validating against a published 9.57% means
anything at all.

Accuracy, precision, recall and F1 do show up later, on slide 18, because they
say *where* the errors fall. They're read at a chosen threshold, and they're
labelled as such.

**If asked:**
- *Why not AUC, or the t-DCF the ASVspoof challenge uses?* AUC is also
  threshold-free and would tell a similar story. I have DET curves for all ten
  systems on both tiers — `supporting_material/figures/det.png` — and they show
  the same ranking at every threshold, not just at the equal-error point. They
  didn't make the final cut for the deck, so offer the figure rather than
  pointing at a slide. I report EER because it's the number published baselines
  report, which is what makes slide 14 mean something. The t-DCF is a joint
  ASV-plus-countermeasure cost and needs an ASV system I don't have.
- *Isn't EER itself an oracle threshold?* The EER is a property of the score
  ranking, not of an operating point you choose, so no. The accuracy and
  confusion numbers on slides 18 and 23 *are* oracle, and I say so on both.
- *Does 89.68% appear in your results anywhere?* No — it's the majority-class
  baseline, computed from the class counts to show what accuracy is worth here.
  Every system on slide 17 beats it on Tier 1, and that still tells you almost
  nothing.
- *So why report accuracy at all?* Because an examiner is entitled to ask where
  the errors land, and EER won't say. The answer is slides 18 and 23, with the
  oracle-threshold caveat attached.

## Slide 14 — First question: is the implementation correct? *(~105s)* ⭐

**Say:** Before I claim anything about generalisation, I have to show my code
does what it says. The way to do that is reproduce a published number.

ASVspoof 2019 LA baseline B01 reports 9.57% EER for the CQCC-GMM on eval. I get
**8.97%**. A gap of 0.6 points. That's the validation, and it's the reason
anything later in this talk is worth hearing.

Getting there also answered something I'd been unsure about. The B01 write-up
describes 29 coefficients plus the zeroth. The code releases people actually use
ship 19 plus the zeroth. The two disagree, so I extracted both and let the
numbers decide. The 30-coefficient version lands 0.6 points from published. The
20-coefficient version is 1.66 points away. So 30 is the configuration the
published number came from. I didn't have to guess.

This slide also closes the loop on slide 10. This is *why* I ran two classical
configurations. If I'd only run the proposal's pooled features, my CQCC number
would have been 12.27% against a published 9.57%. I'd have concluded my
implementation was broken. It wasn't — I'd just have been comparing the wrong
configuration against the published recipe. That is a failure mode worth naming
out loud, because it looks exactly like a bug.

One more thing, and don't skip it. Both frame-level numbers land *below*
published. I treated that as a problem, not a result. A number that beats the
baseline it is validating against deserves more suspicion, not less. The next
slide is that investigation.

**If asked:**
- *Both your numbers beat published. Did you leak something?* Two out of two in
  the same direction, so I treated it as a problem, not a result. My suspicion
  was the fixed window acting as free length normalisation, so I ran the
  native-length control — and the window turns out to *cost* me about 2.3
  points, not buy them. That's slide 15. Labels come from protocol files;
  train, dev and eval never mix. 0.6 points is within what I'd expect from
  librosa's VQT versus the MATLAB toolbox.
- *Isn't one number just luck?* It's consistency, not proof. What convinces me
  is that the *right* configuration lands close and the *wrong* one lands
  further away, in the direction the write-up predicts.

## Slide 15 — A control: is the 4-second window flattering the result? *(~50s)*

> ⚠ **The slide tile must be rebuilt before you present.** These are the
> corrected numbers from the re-run on the full eval split; the deck still shows
> the old 8.95 / 15.50 / "6.6 points worse" figures from a run with a
> clip-selection bug in it. Say the numbers below, not the ones on the screen.

**Say:** Both frame-level GMMs land *below* the published 9.57% — 8.97% and
7.91%. So I went looking for the cheat. The obvious suspect is the window. Every
clip here is cropped or padded to exactly 4 seconds, and the published system
isn't. So the window could be acting as free length normalisation.

The control: rebuild the CQCC-30 frame GMM on native-length audio, same recipe,
and score the whole eval split — all 71,237 clips. Windowed: **8.97%**.
Native-length: **6.69%**. So removing the window makes the result **2.29 points
better**, not worse. The window isn't buying me anything. It's costing me about
2.3 points.

That settles the question I asked. The fixed window does not explain beating the
published baseline. If anything it works against me, because the full-length
system reaches 6.69% against a published 9.57%. The likely reason is just
information. Native-length clips average about 195 frames against 251 under the
window — but they're the *right* frames for each clip, not a fixed four-second
crop.

If you have time, say the next bit. It's the better story. The first version of
this control had a subtle bug. The clip selection shuffled an index array and
then sorted it, which silently undid the shuffle. So the native-length model was
fitted on whatever came first in parquet order, while the system it was compared
against used a proper random subset. It also only covered 66% of the split. I
found it, fixed it, and re-ran on the full split. **The numbers moved a long way
and the conclusion survived.** That's a stronger answer to "how do you know your
pipeline is right?" than a number that was right first time.

**If asked:**
- *Why only CQCC-30?* Because that's the configuration being validated against
  the published number, so it's where the suspicion actually matters.
  Re-extracting native-length features for all nine classical systems is a few
  more hours of compute — it's on the list, not a result.
- *If native-length is better, why not use it everywhere?* Because the 4-second
  window is what makes the two arms comparable — wav2vec2 and the classical
  systems read byte-identical audio, which is the whole basis for calling this a
  controlled experiment. I'd rather pay 2.3 points for a clean comparison than
  take a better number from an uncontrolled one.
- *How do you pad short clips?* Repeat-padding, not silence. A silent tail is
  itself a learnable artifact, and padding the two classes differently would be
  a genuine leak. Long clips are randomly cropped in training and centre-cropped
  at eval so scores reproduce.
- *You said the numbers changed. Should I trust these?* More than the first ones,
  yes — these are on the full 71,237-clip split with the selection bug fixed, and
  the result file is in the repo:
  `voice_deepfake_detection/results/fulllength_check_cqcc30.json`. The direction
  reversed; the conclusion the control was run to test did not.

## Slide 16 — Results — 10 systems, three tiers *(~115s)* ⭐

Let the chart breathe for a moment before talking.

**Say:** Ten systems. Nine classical — three features across three model
configurations — plus wav2vec2. Hollow markers are Tier 1, the lab. Filled
markers are Tier 2, real-world audio. **Diamonds are Tier 3, the phone line.**
The dashed line is 50%, chance.

Read the Tier 1-to-Tier 2 bar first and come back to the diamonds — slide 22
is where Tier 3 gets its own treatment, so don't try to tell both stories here.

Read the structure, not the individual dots.

In the lab the spread runs 0.64% to 17.13%. Everything on this chart looks like
a working detector. In the wild it runs 18.85% to 88.90%. Every single system
moves right. Nothing improves.

Then the part that matters. Three of the nine classical systems land *past*
chance — 54.99%, 85.23% and 88.90%. Two of those are past 80%. Past chance means
they aren't failing. They're answering backwards. A fourth sits at 49.2%, a hair
on the right side of a coin flip. So four of nine are at or beyond useless, and
nothing in the hollow markers warned you.

One detail inside the numbers rather than across them. The three pooled GMMs —
the proposal's own configuration — are mid-table or worse in the lab, at 12.27%,
12.63% and 17.13%. That's 5th, 7th and 10th of ten. In the wild they take first,
third and fourth. Nothing else in the grid reorders like that. Hold that thought;
it's where the main finding comes from.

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

## Slide 17 — The same 10 systems, numerically *(~35s)*

**Say:** The same data as numbers. The chart shows the shape; this shows the
values. It's sorted by Tier 1, so the lab ranking runs top to bottom. The Tier 2
column deliberately does **not** follow it. That mismatch is the whole finding,
in one column.

The three shaded rows are the systems that end above 50%. Those aren't weak
detectors. They're backwards ones. Now read the Dev column against Tier 2. The
two sharpest dev fitters are the frame-level GMMs, at 0.04% and 0.21%. They are
two of the worst in the wild. Every Tier 2 figure carries a 95% bootstrap
interval, all 1.3 points wide or narrower. So none of these gaps is sampling
noise.

Don't read the table aloud. Put it up, name the three shaded rows, point at the
Dev-versus-Tier-2 contrast, and move on.

**If asked:**
- *Why is wav2vec2's Dev cell "n/a"?* The per-epoch history wasn't retained
  with the checkpoint, so I won't quote a number I can't show. Tier 1 at 0.64%
  is the honest in-domain figure and it's measured on 71,237 clips.
- *Why sort by Tier 1 rather than Tier 2?* Because the question is whether lab
  rank predicts real-world rank. Sorting by Tier 1 lets the examiner see for
  themselves that it doesn't — sorting by Tier 2 would hide exactly that.
- *Is 18.85 vs 19.85 a real difference?* The 95% bootstrap intervals are
  [18.41, 19.31] and [19.41, 20.26]; they do not overlap. So the direction is
  real, and the size is one EER point and under one accuracy point. Say both
  halves together.

## Slide 18 — Tier 1, the lab: accuracy, precision, recall and F1 *(~40s)*

**Say:** An EER tells you how well a system *ranks* clips. It doesn't tell you
where the errors land. So here are the per-class numbers, one tier at a time,
with just the best and the worst system on each so the spread is visible.

Start with the top strip, because it governs everything below it. Tier 1 is
**8.7 to 1 toward cloned clips** — 63,882 spoof against 7,355 genuine. So a
system that answers "spoof" every single time, and detects nothing whatsoever,
is already **89.7% accurate**. Seven of my ten systems score below that line.
Several of them are genuinely useful detectors.

That is the whole argument for EER in one number. EER is the point where wrong
accepts and wrong rejects are equal. There's no threshold to pick, and the mix
of clips isn't inside it — so it means the same thing on both tiers, which is
what lets me put the lab and the wild on one axis.

One column is labelled **"acc = recall"**, and that isn't a typo. At the
equal-error threshold the false-accept and false-reject rates are equal by
construction, so accuracy, spoof recall and bonafide recall all collapse to the
same number — 100 minus the EER. I checked all twenty system-tier pairs: they
agree to within 0.02 points everywhere except wav2vec2 on Tier 2, where the
threshold being discrete puts them 0.16 apart. Showing them as three columns
would imply three measurements where there is one.

Note the worst system here. MFCC pooled GMM: **82.9% accuracy, 89.7% spoof
F1**. Those look like a working detector. They are the weakest thing I built.

**If asked:**
- *Why only two systems?* Because the ten-row version restated the EER table.
  Best and worst bound the range; everything else sits between them, and slide
  17 has all ten if anyone wants them.
- *Why is spoof precision above 97% for everything?* Same imbalance. Almost
  anything you flag really is a clone, so precision is nearly free here. Watch
  what it does on the next slide.
- *Why did you merge accuracy and recall?* They are the same quantity at this
  threshold. Four of the seven columns on the earlier version of this slide
  were all 100 − EER.

## Slide 19 — Tier 2, the wild: accuracy, precision, recall and F1 *(~40s)*

**Say:** Same ten systems, same thresholds, real audio — and the top strip has
flipped. Genuine clips are now the **majority**, 19,963 against 11,816. So
"always say bonafide" scores **62.8%**, and five of the ten systems fall below
even that.

Now watch precision. In the lab it was above 97% for all ten. Here the *best*
system manages **71.8%**. Nothing about the detectors changed — not a weight,
not a threshold recipe. Only the mix of clips they were shown. That is what
precision measures, and it is why I don't report it on its own.

The worst system is the CQCC-30 pooled SVM: **11.1%** accuracy, **6.9%**
precision, **8.5%** F1. Since that first column is recall too, it is catching
roughly one cloned clip in nine. That isn't a weak detector. It is inverted —
it has learned the right signal with the sign reversed.

And the best system here is not the best system there. In the lab it was
wav2vec2. Here it is the CQCC-20 pooled GMM. That swap is the next slide.

**If asked:**
- *Why is the SVM so much worse than everything else?* The two CQCC SVMs are
  the systems that fitted the lab most sharply short of the frame-level GMMs.
  That is the pattern the project is about, and slide 25 explains the
  mechanism.
- *Are these numbers trustworthy at the oracle threshold?* They are an
  optimistic upper bound, and that caveat applies to both tiers. Each is read
  at that system's own equal-error threshold on the tier being reported, which
  uses the test labels. A deployed detector has to fix a threshold in advance.
  EER is threshold-free and unaffected; these columns are not.
- *Why not a threshold chosen on dev?* That would be the honest deployment
  number and I don't have it yet. Whether a dev threshold survives a domain
  shift is a real open question and one of the limits I keep ready.

## Slide 20 — The main finding *(~120s)* ⭐

**Say:** In the lab the modern model wins, and it isn't close. 0.64% against
7.91% for the strongest classical system. A factor of twelve.

In the wild it doesn't win. **19.85% against 18.85%** for the pooled CQCC-20
GMM. And look at what that system is: 120 numbers summarising a clip, fed into
eight Gaussians. That's the whole model. It is the simplest thing I built.

The two bootstrap intervals are **[19.41–20.26]** and **[18.41–19.31]**. They
do not overlap. So the direction isn't an artefact of which clips happened to
land in the test set.

Now the part people miss. The lab leaders don't slip. They collapse.

CQCC-20 frame GMM goes 7.91% → 49.21%. That's chance. CQCC-30 frame GMM — the
system that reproduced the published baseline, my most trustworthy classical
result — goes 8.97% → 54.99%. That's past chance. The two CQCC SVMs sat at about
half a percent on dev, second only to the frame-level GMMs at 0.04% and 0.21%.
They end up at 85.2% and 88.9%.

So the ranking doesn't just loosen. It inverts for part of the grid.

Be careful about the claim, and say this part slowly. **A one-point difference is
not me saying classical beats modern.** I don't believe that, and the data
doesn't support it. The finding is the *collapse of the advantage*. A model
roughly an order of magnitude better in the lab ends up level with the simplest
thing I built, as soon as the audio stops being lab audio.

**And then it flips back.** At Tier 3 wav2vec2 is **28.48%** and the best
classical system is **33.09%** — while the Tier 2 champion collapses to 57.77%.
So the ordering reverses twice across three tiers.

That is what makes the claim precise, and it is stronger than "classical
generalises better" would have been. In-domain accuracy predicts neither
real-world nor telephony behaviour. There is no single benchmark that would have
told you which system to deploy, because the answer is different in each domain.

The one thing true at every tier: the best system on a phone line still errs
about once in every 3.5 calls. **Nothing here is deployable.** If you only take
one line from this talk, take that one.

**If asked:**
- *Twelve times against what, exactly?* Against the best classical system in the
  lab — the CQCC-20 frame GMM at 7.91%, and 7.91 ÷ 0.64 = 12.4. That's the
  conservative end: against the weakest classical system, 17.13%, it's 27×. I
  quote the smallest honest ratio.
- *Is a one-point gap meaningful?* Two separate questions, and keep them apart.
  Is the direction real — yes, the 95% intervals don't overlap. Is the gap
  large — no. It is **1.00 EER point** and under **one accuracy point**. So
  what I claim is **parity after an order-of-magnitude lab advantage**, with a
  small real edge to the classical system. Not a classical victory.
  *(The per-clip paired test sits on the proposal's later line with the feature
  ablation — slide 30. If someone asks outright whether you have run one, answer
  honestly; just don't claim more on the slide than the intervals show.)*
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

## Slide 21 — Tier 3: the same clips, through a phone line *(~50s)*

**Say:** This is the tier the whole project was named for. Voice-cloning fraud
arrives as a phone call, and a phone line does three things to speech: it keeps
only about 300 to 3400 Hz, it throws away everything above 4 kHz by sampling at
8 kHz, and it quantises to 8 bits through G.711 mu-law companding. I apply all
three and come back to 16 kHz, so both models see their expected input format.

The table is measured on a real clip, not asserted — run `src/telephony.py` and
it prints exactly those numbers. The passband survives at **−0.3 dB**. Above
4 kHz drops by about **25 dB**.

That upper band is where vocoder artifacts concentrate. So the channel deletes
much of the evidence a spoofing detector relies on. The proposal predicted CQCC
would suffer most, because CQCC's whole advantage is high-frequency resolution.
It does, and I'll show that on the next slide.

One thing to be straight about: this is a **simulation**. It leaves out packet
loss, jitter, acoustic echo and handset response. Every one of those would make
detection harder, not easier. So Tier 3 is an **optimistic** estimate of
telephony performance — a real phone line is worse than what I report.

**If asked:**
- *Why not use real telephone recordings?* There is no public corpus of cloned
  speech over real phone lines with reliable labels. Simulating the channel is
  what keeps Tier 2 and Tier 3 differing by the channel and nothing else — the
  same 31,779 clips, same speakers, same cloning tools.
- *Does the codec get applied correctly?* Verified per clip: Tier 3 audio
  differs from Tier 2 on 100% of clips, and the pooled features move by 37% for
  MFCC and about 61% for CQCC relative. There was a bug once where the codec
  was silently bypassed and Tier 3 returned exactly the Tier 2 number, so I
  check this rather than assume it.
- *Why mu-law and not A-law?* Mu-law is the North American standard; A-law is
  the European one. The two differ slightly in companding curve and not at all
  in the thing that matters here, which is 8-bit quantisation plus band-limiting.

## Slide 22 — What the phone line does to each system *(~60s)* ⭐

**Say:** Read the Tier 3 column, and then read the change column carefully,
because it contains a trap.

The honest headline first: **wav2vec2 degrades gracefully and is the best
system here.** 19.85% to 28.48%. The classical arm's Tier 2 advantage does not
survive the channel at all — the CQCC-20 pooled GMM, which beat wav2vec2 on
Tier 2, goes from 18.85% to **57.77%**. It is past chance.

And the two CQCC frame-level GMMs, my strongest classical systems in the lab at
7.91% and 8.97%, are the **worst two systems here**, at 70.24% and 70.93%.
Exactly as the high-frequency argument predicts.

Now the trap, and say it before anyone spots it. The two CQCC SVMs show a
−52 point "improvement", 85–89% down to 33–36%. **That is not recovery.** They
were *inverted* at Tier 2 — an EER above 50% means the system is confidently
calling cloned audio real. Destroying an inverted detector's signal walks it
back toward chance from the far side. Only a move toward a low EER from *below*
50% is an improvement. Those two systems did not get better; they got less
wrong by getting less informative.

**If asked:**
- *So is the classical arm just worse?* At Tier 1 no, at Tier 2 marginally
  better, at Tier 3 clearly worse. That is the point: the ranking is not stable
  across domains, so a single benchmark cannot tell you which to deploy.
- *Why does wav2vec2 hold up?* I can describe what happens but not why. Slide
  24 shows its errors are legible from the inside in the lab and not outside
  it, which tracks the failure without causing it. The honest answer is that
  the mechanism is a hypothesis I did not test: wav2vec2 was pretrained on 960
  hours of varied speech, so it may have seen band-limited audio; the classical
  features were never exposed to anything but clean studio recordings.
- *Does any system stay usable?* No. 28.48% EER is roughly one error in every
  3.5 calls. That is the finding, not a footnote.

## Slide 23 — Feature ablation: which part of the vector earns its place *(~55s)*

**Say:** The proposal asked for an explanation grounded in ablation, not just a
score table. So: remove one block of the pooled vector at a time, refit, and
see what it cost. The vector is mean and standard deviation over frames, of the
static coefficients plus the first and second deltas — six blocks.

Two results, and both are more interesting than I expected.

**First: the std half looks nearly redundant in the lab and carries the
real-world robustness.** Dropping it costs between 1 and 3 points at Tier 1 —
nothing. At Tier 2 it costs **+11.5, +18.1 and +32.8** points across the three
families. If you had pruned that block on benchmark evidence, you would have
destroyed the generalisation and never known from Tier 1.

**Second, and this is the mechanism for the phone-line result: at Tier 3 the
static coefficients are actively harmful for CQCC.** Keeping only the deltas
takes CQCC-20 from 57.77% — inverted — to **37.90%**, and CQCC-30 from 52.76%
to 35.39%. The static coefficients carry the spectral envelope, which is what
the channel mangles. The deltas carry change over time, which survives
band-limiting. So the prediction has a cause, not just a confirmation.

**If asked:**
- *Did you re-tune for each ablation?* No, deliberately. The component count is
  held at whatever dev selected for that family, because re-tuning would
  confound "this block carries information" with "this block suited a different
  k". It is a stated limitation: a block that looks weak here might do better
  with its own k.
- *Why the GMM and not the SVM?* A GMM fit is seconds, an RBF full fit is
  minutes, and this grid is six configurations times three families times three
  tiers. The GMM is also the proposal's baseline recipe, so it is the
  configuration the comparison is specified against.
- *How do you know the ablation is ablating the real system?* The "full" row
  reproduces the main run exactly for all three families — 17.13/34.23/55.66,
  12.27/18.85/57.77, 12.63/21.62/52.76. That check is why I trust the rest.

## Slide 24 — Inside the modern model: embeddings and attention *(~50s)*

**Say:** Two things the proposal asked for specifically, and they tell the same
story from two directions.

**The t-SNE works.** Same model, same embedding layer, three tiers. On the lab
tier the two classes separate cleanly. On real-world audio they smear together,
and through the phone line more so. The generalisation failure is visible in
the representation itself, not only inferred from an EER. 3,000 clips per
panel, class-balanced so the majority class cannot dominate the picture.

**The attention measurement lines up with it.** I measured normalised attention
entropy — how spread out each head's attention is — for clips the model gets
right against clips it gets wrong, across all twelve layers, at each tier's own
EER threshold.

In the **lab**, the two groups genuinely separate. In the top layers the clips
the model gets *wrong* carry visibly more **peaked** attention — Cohen's d of
**2.6** pooled at layer 12, and **4.0** looking only at bonafide clips at
layer 11. Out of domain that collapses: the largest effect anywhere at Tier 2
or Tier 3 is **|d| ≤ 0.85**.

So the model's own errors are legible from the inside in the lab, and stop
being legible exactly where the classes stop separating in the embedding. Two
independent probes, same conclusion.

**If asked:**
- *Why Cohen's d and not the raw difference?* Because the raw difference is
  tiny either way — 0.026 in entropy units. What decides whether that means
  anything is how it compares to the spread between clips inside each group,
  and the within-group standard deviation at that layer is 0.010. The figure
  shows ±1 sd bands for exactly this reason: at Tier 1 the bands pull apart in
  the top layers, at Tiers 2 and 3 they sit on top of each other.
- *Could that just be the class mix?* I checked, and this is why. At Tier 1 the
  model makes so few errors that only 46 misclassified bonafide clips exist in
  the whole eval split, so the wrong group is 46 bonafide / 60 spoof against
  the correct group's 60/60. If the effect were really a bonafide-vs-spoof
  difference it would vanish once I compare within a single class. It does the
  opposite — within bonafide alone the effect is *larger*, d = 4.0.
- *Does this explain why wav2vec2 generalises better?* No, and I am not
  claiming it does. It describes internal behaviour that tracks the failure; it
  does not establish a cause. Attention weights are not a faithful explanation
  of a decision — that caveat is in the module docstring and I will not step
  past it.
- *What would make it an explanation?* An intervention, not an observation.
  Ablating the heads that carry the effect and showing the errors move. I did
  not run that.

## Slide 25 — Why it happens — a domain cue, not a spoof cue *(~125s)* ⭐

**Say:** My explanation is shortcut learning. Take it in two halves.

First, what the benchmark teaches. In ASVspoof, genuine speech is clean studio
recording. Spoofed speech is synthesiser output. So "clean and well-recorded" is
a near-perfect proxy for "real". A model that learns that cue scores beautifully.
It has learned nothing about synthesis. It has learned about microphones.

Second, what the real world does to that cue. In the wild, genuine audio is noisy
podcast and interview recordings. The fakes are polished TTS. So the cue doesn't
weaken. **It reverses.** The model applies the same rule it always applied, and
lands confidently on the wrong answer. That is what an EER of 85% means. Not a
confused model — a confident one, pointed the wrong way.

Now the evidence, and the cleanest version of it is within a single feature
family. Take CQCC-20. Same audio, same features, three models.

Pooled GMM, eight components over 120 dimensions: 3.41% dev, 18.85% wild.
Frame-level GMM, 512 components: 0.21% dev, 49.21% wild. RBF SVM: 0.59% dev,
85.23% wild.

The features are held constant across all three. So it isn't the features. It's
how sharply each model can carve up the training distribution. The sharper the
carve, the harder the fall.

One honest qualifier before anyone supplies it for you. Across all ten systems
the rank correlation between in-domain strength and degradation is **rho =
−0.28, p = 0.43**. That's not significant. So this is a tendency, not a law — and
wav2vec2 is the counterexample sitting in my own table.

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

## Slide 26 — The scores invert — best and worst, side by side *(~40s)*

**Say:** The same 31,779 In-the-Wild clips. Two systems. Score histograms, with
the class means dashed.

On the left, the CQCC-20 pooled GMM — the *best* real-world system. Genuine clips
sit to the right of cloned ones. That's the intended order, with heavy overlap.
That is what an 18.8% EER looks like. Worth seeing, because "best in the wild" is
not the same thing as "good".

On the right, the CQCC-30 pooled SVM. The worst. Look at the separation first:
the two classes are **more** separated than on the left. Now look at the order.
Cloned clips score as "sounds real".

So an 88.9% EER is not a weak detector. It's a **confident detector wired
backwards**. That's a different failure, and a worse one. A weak detector hedges.
This one is sure, and wrong.

**If asked:**
- *Doesn't more separation mean it learned more?* It learned something real and
  transferable — that's exactly what the separation shows. What it learned was
  recording condition, and that cue's sign flips between domains. Separation plus
  the wrong sign is the signature of a shortcut, which is why this picture is
  worth more than the EER on its own.
- *Could this be a plotting or sign-convention error?* The same plotting code and
  the same score convention produce the left panel in the correct order, from the
  same run. A convention error would have flipped both panels.
- *How do you know it isn't a sign error or label bug in the scores themselves?*
  Three checks. The class counts match the published In-the-Wild split exactly —
  19,963 real, 11,816 cloned. The same code, same scoring, same EER
  implementation produces 0.64% on Tier 1; a global sign flip would have shown up
  there as 99%. And a label bug *scrambles* distributions, it doesn't cleanly
  reverse them — a shuffled-label control would give roughly 50%, not 88%.
- *Is it just this one system?* No, and be precise. **Three of the ten systems
  invert**: the two CQCC SVMs at 85.2% and 88.9%, and the CQCC-30 frame GMM at
  55.0%. So **two of the three SVMs invert**. The MFCC SVM is at 47.9% — just
  *under* chance, so it does not invert.
- *Why compare best against worst rather than best against wav2vec2?* Because the
  contrast I want here is the failure *mode*, not the ranking. Best against
  wav2vec2 is slide 20, and there it is intervals and numbers rather than a
  picture.

## Slide 27 — Where the errors fall, counted in clips *(~45s)*

**Say:** Histograms show shape. This is the same thing counted in clips, which is
what a security reviewer would ask for. Three confusion matrices on In-the-Wild,
each read at that system's own equal-error operating point.

The number to say out loud: the CQCC-30 pooled SVM **accepts 10,505 of the 11,816
cloned clips as real**. That's 88.9% of all attacks, straight through. And in the
lab that same system ranked **4th of 10**. That's the security failure in one
number, and nothing in the Tier 1 column predicts it.

The other two are more ordinary, and worth saying for calibration. The pooled GMM
misses 2,228 clones and wav2vec2 misses 2,363, so both catch roughly four clones
in five — and both turn away about one genuine caller in five. At the equal-error
point there is no free side; you only choose which error you'd rather make.

**If asked:**
- *Is the operating point doing the damage?* Partly, and I flag it — these are
  oracle thresholds, chosen with the test labels in hand. But that system's EER
  is 88.9%, which is threshold-free, so no operating point rescues it. If they
  push on it, the DET curves in `supporting_material/figures/det.png` show the
  same thing at every threshold. That figure isn't in the deck any more, but it
  exists and I can pull it up.
- *What would a deployed system actually choose?* Not the equal-error point. For
  fraud you'd want a low false-acceptance rate, accept rejecting more genuine
  callers, and put a human in the loop. I report EER because it's comparable
  across ten systems, not because it's the right deployment setting.
- *One genuine caller in five rejected — is that usable?* Not on its own. That is
  roughly my answer to the whole project: neither paradigm is deployment-ready on
  real-world audio.
- *Why these three systems?* Best in the wild, worst in the wild, and the modern
  arm. It's the same three-way contrast as slides 18 and 20, counted in clips.

## Slide 28 — Difficulties, and what they taught us *(~40s)*

**Say:** Five on the slide. The subtitle points at two more that already have
slides of their own — the variable-Q transform on slide 9, and the windowing
control on slide 15. So challenges run across four slides in total, not one.

The first one you've already made in full on slide 9. Here, just name it and
draw the lesson. **CQCC looked impossible on 4-second clips.** 8.8-second
filters. Fixed by the variable-Q gamma offset, which I found by reading the
EURECOM reference instead of re-deriving from the paper. The paper says what the
method is. The code says what makes it work.

The rest are engineering, but they changed how I work.

Extraction ran at 16 clips a second. Every one of 16 workers spawned its own BLAS
thread pool and oversubscribed 20 cores. Pinning each worker to one thread
*before* importing numpy took it to 85 clips a second. 2.7 hours down to 35
minutes.

The GMM baseline needs 512 components over millions of frames. That's hours in
scikit-learn. So I reimplemented EM in PyTorch on the GPU: ten iterations in 0.9
seconds, same algorithm.

And runs kept dying silently. The feature cache is tens of gigabytes — 18 GB even
now that the scope is trimmed — and it wouldn't coexist with 16 GB of RAM. Fixed
by streaming from parquet in blocks instead of loading whole splits.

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
- *Did any fix change the result?* No. They are speed, memory, or
  correctness-of-input. The GPU EM is the same algorithm as scikit-learn's, and
  I validated it against the published baseline on slide 14.
- *Why trust a HuggingFace mirror at all?* Because I never trusted its labels.
  Audio came from the mirror only because the Edinburgh origin served at
  ~0.08 MB/s; every clip's file ID, label and attack ID was checked against the
  official protocol files, 0 mismatches across 121,461 clips. A mirror can give
  me bad audio. It can never silently give me bad ground truth.

## Slide 29 — Work completed *(~40s)* ⭐

**Say:** The approved proposal, against what's actually done. **Every row is
complete**, so this slide is quick — don't read it out line by line, let them
scan it and pull out the three that matter.

Both datasets downloaded and verified: zero mismatches across 121,461 clips.
The classical arm is complete — MFCC and CQCC, pooled and frame-level, into
GMMs and RBF SVMs. Nine systems. Baseline validation within 0.6 points. The
windowing control is re-run on the full split and it exonerated the window,
which turns out to *cost* 2.3 points rather than buy them. The modern arm is
fine-tuned and scored.

The three worth naming out loud: **all three tiers are run for all ten systems
on identical clips**, which is what makes the comparison fair. The **ablation**
covers six configurations across three families at every tier. And the
**paired tests** are fifteen system pairs at Tier 2 and fifteen again at
Tier 3.

Nothing here is estimated or partial. If a row says done, there is a file in
`results/` behind it.

I'd rather be judged on whether the measurements are trustworthy than on how many
there are. That's why slides 14 and 15 — the validation and the control — come
before any results.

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
  than guessing (slide 14).
- *Is anything here rushed?* No. The additions beyond the agreed rows — the
  windowing control and the bootstrap intervals — were computed from scores
  already on disk, with no new training and no new extraction. They are the
  cheapest honest checks available, which is why they are done and Tier 3
  isn't.

## Slide 30 — What this establishes, and what it does not *(~70s)* ⭐

**Volunteer the limits** rather than waiting to be asked. This slide carries
them *and* the closing line, so don't rush off it.

**Say:** Every row of the proposal timeline is done. So instead of a schedule,
here is what I think the evidence supports and what it does not.

**Established, first: the ranking depends on the domain.** Modern wins the lab
by a factor of twelve, loses Tier 2 by a point, and wins Tier 3 by five. The
ordering reverses twice. So in-domain accuracy predicts neither real-world nor
telephony behaviour, and the strongest classical systems in the lab — the two
CQCC frame GMMs at 7.91% and 8.97% — are the worst two on a phone line, at
70.24% and 70.93%.

**Established, second: the ablation gives a mechanism, not just a
confirmation.** The blocks that look cheap on the benchmark carry the
robustness. And at Tier 3 the static coefficients are actively harmful for CQCC
— keeping only the deltas takes CQCC-20 from 57.77%, which is inverted, to
37.90%. Static carries the spectral envelope the channel mangles; the deltas
carry change over time, which survives band-limiting.

**Not established: why wav2vec2 degrades more gracefully.** The attention
measurement shows its errors are legible from the inside in the lab and not
outside it, which is a description of the failure, not a cause of it. Turning
that into an explanation would need an intervention — ablate the heads carrying
the effect and show the errors move — and I did not run that. There is also one
pretrained model, one seed, no variance estimate. Tier 3 omits packet loss and
handset response, so it flatters every system. And no threshold in this project
was ever chosen without test labels.

Then close. This is the part to slow down for.

The question I set out with wasn't which model scores higher on a benchmark. It
was whether either one is ready for the way this fraud actually happens: a cloned
voice, from a tool nobody catalogued, over a phone line. I now have that exact
measurement, and the answer is **no**.

Modern deep learning is roughly an order of magnitude better than the best
classical system in the lab. On real-world audio that advantage disappears
entirely. Put the same audio through a phone line and the modern model is best
again — at **28.48% EER**, which is one error in every three and a half calls.
Several systems that looked strong on the benchmark invert outright, confidently
calling cloned audio real.

The uncomfortable part is that none of this is visible from inside the benchmark.
A system at 0.5% EER on ASVspoof looks finished. The only reason I can see the
failure is that I held out two domains the model never saw.

So the takeaway I'd stand behind is narrow, but firm. **Benchmark performance is
not deployment readiness.** If you intend to deploy on phone audio, test on phone
audio — and when I did, nothing I built was good enough to deploy.

Then stop and invite questions.

**If asked:**
- *Was Tier 3 an afterthought?* No — it is the tier the project is named for. My timeline put
  Tier 2 at 10–18 October and Tier 3 after; at the mid-evaluation checkpoint I
  reported only what was agreed rather than bring a half-run tier. It is now
  run for all ten systems.
- *Did the Tier 3 prediction hold?* Yes, and say that it was a prediction made
  in advance. The mechanism was clear from what the filter is designed to do —
  band-limiting should leave the passband intact and gut everything above it —
  and measurement confirmed both halves: **−0.3 dB** in the passband,
  **−24.8 dB** above 4 kHz, and the two CQCC frame GMMs ending as the worst two
  systems. If CQCC had survived the codec intact, the slide 25 explanation
  would have been wrong, and I said so before running it.
- *What would change your conclusion?* The one-point Tier 2 gap is real in
  direction but under an accuracy point, so it never upgraded "parity" to
  "classical wins" — and Tier 3 then reversed it anyway, which is why the
  conclusion is about domain-dependence rather than about either paradigm
  winning. If the inversion traced to a labelling artefact, slide 25 falls
  entirely, which is why I checked the counts first. The full list of limits is
  in these notes, under "Handling the hard questions".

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
It's a real one, and still a small one — say both. The 95% bootstrap intervals
on 31,779 In-the-Wild clips are **[18.41, 19.31]** and **[19.41, 20.26]**: they
do not overlap, so the direction isn't an accident of sampling. But the effect is
**1.00 EER point** and under **one accuracy point**. The result is not
*"classical wins"*; it's that an order-of-magnitude advantage disappears. The
collapse is the finding, not the ordering of the last point.

**"You quoted a p-value. What's the effect size?"**
0.95 accuracy points — 81.15% against 80.19% — and 1.00 EER point. Have this
ready before they ask; volunteering it is the whole difference between using the
test and abusing it.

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

**"Which tier should I believe?"**
All three, for different questions. Tier 1 answers "is the implementation
correct" — it is what validates against the published 9.57%. Tier 2 answers
"does it transfer to audio nobody curated". Tier 3 answers the question the
project was actually about: does it work on a phone call. If someone wants one
number, it is **28.48%** — the best system, on the most realistic tier. And it
is not good enough.

**"What's the biggest limitation as it stands?" — know all four**

> ⚠ There used to be a "What would change my mind" slide listing these. It was
> cut from the deck. **These four now live only here and in
> `VIVA_QUESTIONS.md`**, so learn them — volunteer them rather than being caught
> by them.

1. **One seed, one checkpoint.** wav2vec2 was fine-tuned once. So the Tier 1
   figure has no error bar of its own, and I have **no variance estimate**. The
   Tier 2 gap is 19 points wide and won't be seed noise, but I can't prove that
   from a single run.
2. **One training corpus.** This is the one I'd hold against the project
   hardest. All ten systems train on ASVspoof 2019 LA. So I **cannot separate**
   "this is a property of model capacity" from "this is a property of ASVspoof's
   recording conditions" — the two are confounded. Retraining the same ten
   systems on a second, differently-recorded corpus is the experiment that
   settles it, and I haven't run it. If they ask which single experiment would
   most change my conclusion, this is it.
3. **The ranking correlation isn't significant.** Spearman rho between Tier 1
   EER and degradation is **−0.28, p = 0.43** across ten systems. That's a
   tendency, not a law. There's little power either way at n = 10, and there's a
   **counterexample sitting in my own data: wav2vec2 has the most capacity and
   the 2nd-best wild EER.**
4. **The thresholds are oracle thresholds.** Every accuracy, F1 and confusion
   matrix is read at the equal-error point of the tier being reported — chosen
   with the test labels in hand. So they are an **upper bound**, not a
   deployment number. Whether a dev-set threshold survives a domain shift is
   untested here. EER itself is threshold-free and is unaffected.

And if they ask what survives all that: the collapse itself. A twelve-fold lab
advantage going to parity, three systems inverting past chance, and two
non-overlapping intervals behind the direction of the one-point gap. None of that
depends on the capacity story being a law.

**"Why is accuracy not your headline metric?"**
Because "always say cloned" scores **89.68%** on Tier 1 and has learned nothing.
Tier 1 is 8.7-to-1 spoof-heavy. EER is threshold-free and built from the two
error rates separately, so imbalance can't inflate it — and it's the number the
published baselines report, which is what makes the 9.57% comparison meaningful.
Slide 13.

**"Your per-system EERs look fine. Are any of them broken on specific attacks?"**
Yes, and I show it rather than hide it. **7 of the 9 classical systems fall below
50% on at least one Tier 1 attack** — worst, the CQCC-30 pooled SVM at 24.4% on
A17. A17, A18 and A19 are voice-conversion attacks that are waveform-filtered
rather than vocoded, so there's much less synthesis signature to find. wav2vec2
is the only one of the ten systems that stays robust across all thirteen attacks;
its weakest is A18 at 96.1%. Slide 19.

---

## Before you walk in

- ⚠ **Check slide 15 has been rebuilt.** The windowing control was re-run on the
  full eval split after a clip-selection bug was found, and the numbers changed:
  it is now **8.97% windowed vs 6.69% native-length on 71,237 clips**, not
  8.95 / 15.50 on 47,360. If the slide still shows the old figures, it has to be
  regenerated before you present.
- Open `supporting_material/final_report.html` in a browser tab — every table and chart,
  backup for any number you're asked about.
- Know these cold: **0.64 / 19.85 / 28.48** (modern, across the three tiers),
  **7.91** (best classical in the lab, and the 12× denominator), **18.85** (best
  classical in the wild), **33.09** (best classical on a phone line), **8.97 vs
  9.57** (the validation), **8.97 vs 6.69** (the windowing control — the window
  *costs* 2.3 points, so it is not what beats the baseline), **88.9** (worst
  Tier 2 inversion), **70.9** (worst Tier 3), **57.77** (the Tier 2 champion
  collapsing at Tier 3).
- And the two facts that always travel together: the wild intervals
  **[18.41, 19.31]** and **[19.41, 20.26]** do not overlap, *and* the gap they
  separate is only **1.00 EER point** and under **one accuracy point**. Never say
  the first without the second.
- Two more worth having ready: **89.68%** ("always say cloned" on Tier 1 — why
  EER, not accuracy) and **10,505 of 11,816** cloned clips accepted as real by
  the CQCC-30 pooled SVM, a system that ranked 4th of 10 in the lab.
- Have the one sentence ready. If you only get thirty seconds, say that.
- Rehearse the concession — the capacity counterexample is your own headline
  model. Conceding a limit you found yourself reads far better than being
  caught by it.
- If asked something you genuinely don't know, say so and say what you'd run to
  find out.
