# Speaker notes — When the Call Is a Clone

17 slides, about **12 minutes**, leaving room for questions.

The slides are written in the ordinary academic voice. What you *say* can be
more direct than what is printed — these lines are written the way you would
speak them.

**The one sentence to land, if nothing else:**
> A system can be twelve times better in the lab and still lose on real
> audio. One benchmark cannot tell us which model to deploy.

| Section | Slides | Time |
|---|---|---|
| Motivation | 2–3 | 1m35s |
| Problem statement | 4 | 45s |
| Hypothesis | 5 | 45s |
| Dataset | 6 | 1m |
| Methodology | 7–9 | 2m40s |
| Experiments | 10–11 | 1m45s |
| Results | 12–14 | 2m55s |
| Challenges | 15 | 50s |
| Conclusion | 16–17 | 1m15s |

Deeper detail for every slide — where each number came from, what each choice
cost — is in **`SLIDE_GUIDE.md`**. Read that first; this is the performance.

---

## 1 — Title *(~15s)*

**Say:** "This project studies whether voice-deepfake detection systems can
identify AI-generated voices under real-world conditions — in particular,
when the audio reaches a real phone call."

Don't linger.

---

## 2 — Fake voices are already causing real financial losses *(~45s)*

**Say:** Eight hundred and ninety-three million dollars lost to AI-driven
fraud in one year — that's the FBI's 2025 report. Twenty-two thousand cases
reported, and many are never reported at all.

Point at the third card: "And yet our own deep model makes under 1% errors on
the standard laboratory test — an equal error rate of 0.64%."

**Then the card:** "If detection models perform this well in the lab, why are
they not stopping real-world fraud? Because clean laboratory recordings are
very different from real phone calls."

---

## 3 — Why a good lab score is not enough *(~50s)*

**Say:** A lab test gives the model clean studio recordings, fakes made by
tools that are already documented, all recorded the same way. Real fraud is a
phone call, from a cloning tool the model may never have seen, with any
speaker and any microphone.

Then read the three conditions off the band — lab, real world, phone line.

**This is the backbone of the talk. Make sure they have it.**

---

## 4 — What this project aims to answer *(~45s)*

**Say:** We compare two approaches — hand-designed audio features, and a
pretrained speech model.

Read the research question, then the four objectives: which model is more
reliable, how much performance drops, why it drops, and whether either can be
used in real calls.

*The experimental controls are slide 8. Don't pre-empt them here.*

---

## 5 — Three predictions made before the experiments *(~45s)*

**Say:** All three were written into the proposal before any experiment ran.

Read them. All three were supported.

**The last line matters:** "What we did not predict is that the ranking of the
two approaches would change twice across the three conditions. That became
one of the main findings."

*If asked "isn't it convenient they all held?"* — they're all predictions
about **how much each side loses**, which is the easy direction to get right.
The interesting result is the one we did not predict.

---

## 6 — Two public datasets, three kinds of test audio *(~60s)*

**Say:** We train on ASVspoof 2019 — six fake-voice tools the model is allowed
to learn. A separate tuning split, the same six tools, used only to pick
settings.

Then the three tests: Tier 1 is ASVspoof's own test set, thirteen tools never
heard in training. Tier 2 is In-the-Wild — real recordings, cloning tools
nobody has listed. Tier 3 is those same clips sent down a phone line.

**Left card:** the real/fake balance flips between the datasets, so we use EER,
which measures errors in each class separately.

**Right card:** the phone line is made in software — four steps. Everything
above 4 kHz is gone.

*If asked "why not record real phone calls?"* — no public dataset of cloned
speech over real phone lines exists, and a real one would change the speaker,
the tool and the line all at once. Then we couldn't say what caused the drop.

---

## 7 — The two methods under comparison *(~60s)*

**Say:** The proposal set the split: 70% deep learning, 30% classical. Both
arms use the same training split and the same scoring code.

**Classical:** MFCC and CQCC, plus how fast each changes. Each clip becomes a
fixed list of numbers — 120, or 180 for CQCC-30 — read by a GMM or an SVM.

**Deep:** wav2vec2-base, pretrained on 960 hours of audio, 94.4 million
settings. A small classifier on top, training continues very slowly so what
it already learned is preserved. Its first layers stay frozen.

*If asked which layers* — the convolutional front end, about 4 million of the
94 million. Freezing it is standard when fine-tuning wav2vec2.

---

## 8 — What was kept the same *(~55s)*

Three controls, quickly: the same test clips for every system; trained only
once, never retrained; one main metric, EER.

**On EER:** "The point where false acceptance and false rejection happen
equally often. Lower is better."

**Then spend your time on the picture.** "Blue is clips that really are real
voices, orange is clips that really are fakes. Look where the orange sits — on
the *sounds real* side. This system is more confident about the fakes than
about the real voices. That's what an EER above 50% means: not weak,
**backwards**. Eight of our ten systems do this at some point."

**This slide buys you the whole results section.** Don't rush it.

---

## 9 — How the settings were chosen *(~55s)*

**Say:** All settings were chosen on the tuning dataset. The test sets were
never used to pick anything.

**Left — the GMM.** "One setting: how many components. We tried 1, 2, 4, 8, 16
and 32. The rings are what we chose."

**Right — the SVM.** "Two settings, so it's a grid rather than a curve. Nine
combinations per feature set. Every cell is a tuning-set EER, and the red
boxes are what we took."

**Then the trade-off card — this is the part worth explaining:**

> "Too few GMM components underfit. Too many can't be estimated from only
> 2,580 real training clips, so past the best value the curve drifts back up.
> Gamma too small leaves the boundary too smooth — 0.001 is the weakest
> setting for MFCC and CQCC-20. And a larger C fits the training data harder:
> it costs MFCC, helps CQCC slightly, then makes no difference."

*If asked about the SVM subsample* — each cell was fitted on a 5,580-clip
subsample to keep the runtime manageable, and the winner was refitted on the
full training set.

---

## 10 — The full experimental grid, Tier 1 *(~50s)*

**Say:** Three feature sets times three classical setups is nine systems, plus
wav2vec2 makes ten. All ten tested under all three conditions.

"These are Tier 1 — the laboratory scores. Every column is an EER, lower is
better."

Point at the purple card: "wav2vec2 isn't in the table because it reads raw
audio — there's no feature column for it. It scores 0.64% on the same clips."

**The point:** nine classical systems rather than one, so a result can't be a
lucky setup.

---

## 11 — Two checks on our implementation *(~55s)*

**Say:** Both checks were run to find reasons to question our own results.

**Check 1:** the official ASVspoof baseline is 9.57%. Both our frame-level
systems land close to it, which supports the correctness of the code.

**Check 2 is the one to be pleased with.** Both of ours *beat* the published
number, so rather than assume we'd been clever we asked whether 4-second clips
were flattering us. They're not — full-length audio is 2.3 points better.

**Then answer the obvious follow-up before it comes** — the bullets are on the
slide:

> "So why use the fixed window at all? Because both methods have to process
> the same fixed-length clips for a fair comparison, and wav2vec2 is trained
> on fixed-length input. And notice which way it goes — the 4-second limit
> *reduces* our performance. If we'd been picking settings to flatter
> ourselves, we'd have used full length."

---

## 12 — Every system gets worse outside the lab *(~55s)* ⭐

**Say:** Each line runs from a system's laboratory score to its real-world
score. Lower is better, so a shorter line is a better system.

"Every single line goes to the right. Every system gets worse."

Then the key one: "The best classical system reached 7.91% in the lab — and
49.21% outside it. Close to random guessing."

Let the picture do the work. Don't read numbers out.

---

## 13 — The ranking changes twice *(~70s)* ⭐⭐

**This is the slide the project is for.**

**Say:** In the lab the deep model wins easily — 0.64% against 7.91%, about
twelve times better. On real audio it **loses**, 19.85% against 18.85%. Then
on phone audio it wins **again**, 28.48% against 33.09%.

**The ranking changes twice.** So the claim is not "classical generalises
better". It's the narrower, more useful one: **being best in the laboratory
does not predict which model performs best on real-world or phone audio.**

*If asked "one point is tiny — is that real?"* — it is one point, and it isn't
a win for classical. What matters is that the *ordering* changed at all: the
model that was twelve times better is now behind.

*If someone spots the SVM jump* — the CQCC SVMs look like they improve from
Tier 2 to Tier 3. They were backwards at Tier 2. That's lost signal, not
recovery.

---

## 14 — Accuracy and F1 alongside EER *(~50s)*

**Say:** EER is one number at one operating point, so here is everything else
— accuracy and F1 for the two most important systems, at all three tiers.

"Accuracy for the same model on the same task falls from 99.4% in the lab to
71.6% on phone audio. Every metric tells the same story the EER does."

**On the confusion matrices:** "These are wav2vec2's mistakes at each tier.
Each row adds to 100%. Notice the two error rates stay almost equal — that's
what the equal-error operating point means."

*If asked why macro F1* — it's the unweighted mean of the two classes, so the
class with more clips doesn't dominate it. The per-class figures are in the
detailed deck.

*If asked why not just accuracy* — at Tier 1 about 90% of the clips are fake,
so a model that answers "fake" to everything scores 90% while detecting
nothing.

---

## 15 — Problems encountered and how we fixed them *(~50s)*

Walk the table quickly. **Then stop on row 2** — the phone-line bug.

**Say:** "The phone-line step was being skipped, and it produced no error. It
just returned a believable number. We only caught it because Tier 2 and Tier 3
returned *exactly* the same results. That's why the output of an experiment
has to be checked, not just whether the code runs."

*If asked about CQCC and short clips (it is in the report):* CQCC needs a long
window to resolve low frequencies — longer than our 4-second clips. The
standard implementation has a variant that doesn't, and that's the one we
used. It needs only 0.29 seconds.

---

## 16 — What this project shows *(~50s)*

Three findings, read them as written.

**On the third — say it plainly, don't soften it:** "Neither system is ready
for real phone calls. The best phone EER is still 28.48%."

**Then the contribution:** "We did not create a perfect detector. We showed
why testing only on laboratory audio is not enough."

*If asked for the evidence behind "we investigated why"* — the feature
ablation and the embedding map, both in the detailed deck. Dropping the spread
costs 3.4 points in the lab but 18.1 on real audio; and the genuine and fake
groups overlap far more outside the laboratory.

---

## 17 — Thank you *(~15s)*

**Say:** "The main question was not simply which model gets the highest score
on a test set. It was whether either model is ready for the way voice fraud
happens in real phone calls. Our answer is: not yet — but this project shows
where these systems fail, and why. Happy to take questions."

---

# Questions you should expect

**"wav2vec2 is trained on huge data — don't you just need more data?"**
Four moves, in order:
1. More data would help — we're not arguing it wouldn't.
2. But this isn't a data-volume failure, it's a **domain** failure. wav2vec2
   already saw 960 hours of speech. What it never saw was *this kind* of
   speech.
3. The ablation shows the same thing from the classical side, where there is
   no pretraining at all. Both arms fail in the same direction.
4. And the embedding map shows the groups separating in the lab and
   overlapping outside it — that's the representation, not a shortage of
   examples.

**"Why these two datasets?"**
ASVspoof 2019 is the standard benchmark everyone publishes on, so our numbers
are comparable. In-the-Wild is the opposite: real recordings, unknown tools,
no shared recipe. Together they're the cleanest lab-versus-real pair
available.

**"Why these models?"**
The proposal fixed them. The classical arm is the official baseline family,
which is what lets us check our own code against a published number.
wav2vec2-base is the standard pretrained speech model and fits the compute we
had.

**"Is 50% really the worst possible?"**
No — that's the point. 50% is random guessing. Above it the system is
anti-correlated: it picks the wrong answer more often than chance.

**"What would you do next?"**
*(Only if asked — this is the final evaluation, so don't volunteer it.)*
Train on more than one domain and test whether the flip disappears.

---

# If a question goes deeper than the slides

Have these open, but **do not offer them** — let the question come first.

- **`Detailed_Deck.pdf` — your first stop.** The same 17 slides, plus 13
  detail slides: the phone line step by step, why these features, the CQCC
  variable-Q fix, why EER rather than accuracy, the full GMM and SVM searches,
  every system's numbers, per-class precision/recall/F1, the per-attack
  breakdown, the full ablation and the embedding map, the attention check, and
  the proposal checklist.
- `../supporting_material/final_report.html` — every table and chart.
- `../supporting_material/VIVA_QUESTIONS.md` — 58 questions with answers.
- `../report/report.pdf` — the submitted report.

Everything kept off the presentation deck has its own slide in
`Detailed_Deck`. If a question goes there, turn to the slide rather than
talking around it. One-line answers are in `SLIDE_GUIDE.md`, Appendix D.
