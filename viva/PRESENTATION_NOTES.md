# Presentation Notes — what to say, slide by slide

**Deck:** `mid_eval_presentation.pptx` (17 slides)
**Target:** 10–12 minutes, leaving room for questions.

Slides 1–9 are the spine. If you are cut short, **slides 6, 8, 9 and 10 are
the ones that must survive** — correctness, results, finding, explanation.

---

## The one sentence to land

> *Modern ML is twelve times better in the lab, ties the simplest classical
> baseline on real-world audio, and wins again over a phone line — because the
> benchmark lets both learn "clean recording = genuine", that cue reverses in
> the world, and the phone channel then deletes the evidence entirely.*

Everything else is support for that.

---

## Slide 1 — Title *(~15s)*
Name, project, that it's the mid-evaluation. Don't linger.

## Slide 2 — The problem *(~60s)*
Lead with the $893M figure, then immediately make it concrete: this is a phone
call with a cloned relative's voice, not a lab artifact. Then the pivot that
sets up the whole project — **every benchmark in this field is built on clean
studio audio, which may not be what deployment looks like.**

## Slide 3 — The question *(~45s)*
State the question, then the two paradigms. The sentence that matters:
*"both train on identical data and see byte-identical audio, so any difference
is the paradigm, not the preprocessing."* That's what makes it an experiment
rather than two models side by side.

## Slide 4 — Approach *(~45s)*
Walk the diagram left to right. Emphasise: **train once on lab data, then
evaluate both unmodified at increasing realism.** Nothing is retrained per
tier — that's what makes degradation meaningful.

## Slide 5 — Data and tiers *(~60s)*
The point to make: **the generalisation test is built into the data.** Training
sees 6 attack algorithms; Tier 1 uses 13 completely different ones; Tier 2 uses
tools nobody catalogued.

Mention the verification in one line — *"the audio mirror was checked
clip-by-clip against the official protocols, zero mismatches"* — then move on.
It signals rigour without spending time.

## Slide 6 — Is the implementation correct? *(~75s)* ⭐
**Do not skip this.** Everything downstream is worthless if the pipeline is
wrong, and this is success criterion #1.

CQCC-30 at 8.97% against a published 9.57% — within 0.6 points. Then the bonus:
this also answered an open question about whether the baseline used 20 or 30
coefficients. 30 tracks it far more closely.

If asked why two configurations: the proposal asked for pooled features *and*
the official baseline recipe, and those are different systems. Only the
frame-level one produces the published numbers, so only it can validate.

## Slide 7 — Are we beating it unfairly? *(~75s)* ⭐
This is the slide that distinguishes a careful project from a lucky one.

Three out of three results beat published. **Three out of three in the same
direction is systematic, not noise** — so we tested it rather than explaining
it away. Hypothesis: the 4-second window flatters the numbers. Result:
removing the window made things *worse*, 15.50% vs 8.95%.

Say plainly: **"the hypothesis was wrong, which is the useful outcome."**
Examiners respond well to a student who tested their own favourable result.

## Slide 8 — Results *(~75s)* ⭐
Let the chart breathe for a moment before talking.

Walk the three markers: hollow = lab, filled = real world, diamond = phone
line. Rows are sorted by phone-line performance, so **the best system under the
most realistic condition is at the bottom** — and it is wav2vec2.

Then the observation: the systems clustered best on the left (lowest lab EER)
end up scattered far right. Point at the SVMs past 80% at Tier 2.

## Slide 9 — The main finding *(~90s)* ⭐
The headline: **the answer changes at every tier.**

Four beats:
1. Modern wins the lab — 0.64% vs 5.23%, twelve times better.
2. It does **not** win on real-world audio — 19.85% vs the pooled GMM's
   18.85%, with McNemar favouring the classical model at p ≈ 0.002.
3. The lab leaders collapse there; the SVMs invert entirely past 80%.
4. Through a phone line it **wins again, clearly** — 28.48% vs the best
   classical 33.09%, while the pooled GMM that had survived Tier 2 falls to
   57.77%.

The line worth pausing on: *a 94-million-parameter transformer does not beat a
120-dimensional summary once the recording conditions change — but it does
once the channel starts deleting the evidence.*

## Slide 10 — Why it happens *(~90s)* ⭐
The explanation, and the part that shows understanding rather than reporting.

In ASVspoof: genuine = clean studio, fake = synthesiser. So **"clean" predicts
"genuine" almost perfectly** — a shortcut, and both paradigms take it. In the
wild it reverses: genuine audio is noisy podcasts, the fakes are polished TTS.

Then the capacity argument: a 512-component GMM and an RBF SVM can both fit
that shortcut in fine detail, so both collapse. The pooled GMM sees 120 numbers
and cannot represent it sharply, so it degrades gracefully.

**The weakest in-domain model generalises best at Tier 2** — but not at
Tier 3. Being too coarse to learn the shortcut protects you from a cue that
reverses; it does not help when the channel removes the evidence outright.
Those are two different failure modes and a system has to survive both.

## Slide 11 — Evidence 1, score inversion *(~45s)*
An EER above 50% isn't just poor — the detector is systematically wrong. The
distributions are cleanly separated, the wrong way round.

Pre-empt the obvious challenge: *"we checked the labels against the published
split first — exact match."*

## Slide 12 — Evidence 2, t-SNE *(~45s)*
Same model, same weights, two domains. Nearly disjoint on the benchmark;
heavily intermingled in the wild.

The sentence: **"the model hasn't just lost accuracy — its feature space has
stopped being organised by the thing we care about."**

## Slide 13 — Evidence 3, McNemar *(~45s)*
Why test at all: 19.85% vs 18.85% could be noise on 31,000 clips. McNemar
compares per-clip decisions on the same data, so it's a paired test.

The result: p ≈ 0.002 — real, and **in the classical model's favour.**

## Slide 14 — Evidence 4, ablation *(~45s)*
The interesting bit isn't which feature wins, it's that **adding the first
derivative helps in the lab and hurts in the wild.** Velocity partly encodes
recording conditions. Same inversion across filterbanks: LFCC best in the lab,
worst in the wild; MFCC the reverse.

## Slide 15 — Difficulties *(~60s)*
Don't read all four. Pick the CQCC one — it's the most interesting and shows
you read the reference implementation instead of guessing:

> *A plain constant-Q filter at 15.6 Hz needs 8.8 seconds of audio. Our clips
> are 4. The official implementation uses a variable-Q transform with a
> bandwidth offset that shortens it to 0.29 seconds. That parameter looks like
> a detail and is actually what makes the feature computable at all.*

Offer the others if asked.

## Slide 16 — Status *(~60s)* ⭐
**All three tiers are done** — Tier 3 included, which your timeline had at
18–27 October. Name the one remaining proposal item yourself: attention
inspection on misclassified clips.

Then the frame: the mid-eval promise was a baseline-validated classical model
plus *preliminary* in-domain modern results. Delivered that, plus all three
evaluation tiers, a control experiment, significance testing and the feature
ablation — none of which was promised yet.

Naming it first is much stronger than being asked.

## Slide 17 — Close *(~20s)*
Read the line, then stop and invite questions.

---

## Handling the hard questions

**"Why is your classical model beating the published baseline?"**
Best question they can ask, and you tested it. Go to slide 7.

**"Isn't 0.64% suspiciously good?"**
In-domain, on a benchmark, with a 94M-parameter pretrained model — it's in
line with the literature. The point of the project is that **this number is not
evidence of deployment readiness**, which Tier 2 demonstrates.

**"Your dev EER is 0.13%. Overfitting?"**
Dev contains the same six attack algorithms as training, so near-perfect dev
performance is expected and not informative. Tier 1 is the honest in-domain
number because all 13 attacks there are unseen.

**"Why not just train on In-the-Wild?"**
That would defeat the experiment — the question is whether a lab-trained
detector transfers. Training on it would also leave nothing to test on. It's
the right *augmentation* idea though, and that's the natural next step:
augment with codecs and noise so "clean" stops predicting "genuine".

**"Is the ranking inversion just noise?"**
No — McNemar on paired per-clip decisions, p < 0.001 for every headline gap and
p ≈ 0.002 for the closest one. Slide 13.

**"What's the practical takeaway?"**
Benchmark performance is not deployment readiness. If you're deploying on
phone audio, test on phone audio — and our Tier 3 says the deep model is the
one to use there, which is the opposite of what Tier 2 alone would suggest.

**"The SVM improves at Tier 3 — does the codec help?"**
No, and this is worth getting right. A system at 85% EER is confidently
backwards. Degrading its input towards noise pulls it back towards chance, not
towards competence. It is an inversion partially unwinding.

---

## Before you walk in

- Open `results/mid_eval_report.html` in a tab — every table and chart, backup
  for any number you're asked about.
- Know these six cold: **0.64 / 19.85** (modern), **8.97 vs 9.57** (validation),
  **18.85** (best classical in the wild), **88.9** (worst inversion).
- Have the one sentence ready. If you only get thirty seconds, say that.
