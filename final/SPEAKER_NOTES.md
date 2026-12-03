# Speaker notes — When the Call Is a Clone

18 slides, about **13 minutes**, leaving room for questions.

The slides are written in an impersonal register — the work is
described, not narrated. What you *say* out loud can be first person;
that is natural in a viva. Everything here is written to be **said**,
not read. Short sentences. If a
line feels awkward in your mouth, change it — the slide is what the examiner
reads; this is just for you.

**The one sentence to land, if nothing else:**
> A system can be twelve times better in the lab and still lose on real
> audio. One benchmark cannot tell you what to deploy.

| Section | Slides | Time |
|---|---|---|
| Motivation | 2–3 | 1m35s |
| Problem statement | 4 | 40s |
| Hypothesis | 5 | 40s |
| Dataset | 6 | 1m |
| Methodology | 7–9 | 2m45s |
| Experiments | 10–11 | 1m45s |
| Results | 12–14 | 3m05s |
| Challenges | 15 | 50s |
| Conclusion | 16–18 | 2m |

Deeper detail for every slide — where each number came from, what each choice
cost — is in **`SLIDE_GUIDE.md`**. Read that first; this is the performance.

---

## 1 — Title *(~15s)*

**Say:** "This project asks whether a voice-deepfake detector that looks
almost perfect in a lab still works on a real phone call."

Don't linger.

---

## 2 — Fake voices are already stealing real money *(~45s)*

**Say:** Eight hundred and ninety-three million dollars lost to AI-driven
fraud in one year — that's the FBI's 2025 report. Twenty-two thousand cases
reported, and most victims never report it at all.

Point at the third card: "And yet deep models make under 1% mistakes on the
standard lab test. That's our own number — 0.64%."

**Then the card at the bottom:** "If they're over 99% right, this should be
easy to stop. It isn't. That gap is what I measured."

---

## 3 — Why a good lab score is not enough *(~50s)*

**Say:** A lab test gives the model clean studio recordings, fakes made by
tools we already have, all recorded the same way. Real fraud is a phone call,
from a cloning tool nobody has seen, with any speaker and any microphone.

"So I test every system three times, not once." Read the three tiers off the
band — lab, real world, phone line.

**This is the backbone of the whole talk. Make sure they have it.**

---

## 4 — The question *(~40s)*

**Say:** Two ways to catch a fake voice — hand-made sound features, or a
large speech model. Which one keeps working when the audio stops being clean
lab audio, and why?

Then the four cards — these are what a useful answer has to give you, not
how the experiment was run. "Which one holds up, by how much, why, and whether
either is actually usable."

**End on the band:** "If the answer turns out to be 'neither is ready', that's
still an answer — and it's the one I got." Signalling the conclusion this
early makes the rest of the talk easier to follow.

*The experimental controls — same clips, trained once, one score — are slide 8.
Don't pre-empt them here.*

---

## 5 — Three predictions, stated before any result *(~40s)*

**Say:** I wrote all three in the proposal, before I had a single result.

Read them. All three came out right.

**The last line matters:** "But none of them predicted that the two
approaches would swap places — and then swap back. That's the part I didn't
see coming."

*If asked "isn't it convenient they all held?"* — they're all predictions
about **how much each side loses**, which is the easy direction to get right.
The interesting result is the one I did not predict.

---

## 6 — The data *(~60s)*

**Say:** Two public datasets. I train on ASVspoof 2019 — six fake-voice tools
the model is allowed to learn. A separate tuning set, same six tools, used
only to pick settings.

Then the three tests: Tier 1 is ASVspoof's own test set, thirteen tools the
model has never heard. Tier 2 is In-the-Wild — real recordings off the
internet, cloning tools nobody has catalogued. Tier 3 is those same clips
sent down a phone line.

**Left card:** the real/fake mix flips between the datasets, so I use a score
that looks at each group on its own.

**Right card:** the phone line is made in software, so only the channel
changes. Everything above 4 kHz is gone.

*If asked "why not record real phone calls?"* — no public dataset of cloned
speech over real phone lines exists, and a real one would change the speaker,
the tool and the line all at once. Then I couldn't say what caused the drop.

---

## 7 — The two methods *(~60s)*

**Say:** The proposal set the split: 70% deep learning, 30% classical.

**Classical:** two sets of hand-made sound features — MFCC and CQCC — plus
how fast each one changes. Each clip becomes a fixed list of numbers, read by
a GMM or an SVM.

**Deep:** wav2vec2-base, a speech model already trained on 960 hours of
audio. I add a small classifier on top and keep training it very slowly, so
it does not forget what it already learned. Its first layers stay frozen.

*If asked which layers:* the convolutional front end — about 4 million of the
94 million settings. Freezing it is standard practice when you fine-tune
wav2vec2.

Point at the diagram: same input, two arms, same three tests, same scoring.

---

## 8 — What was held constant *(~60s)*

Four cards, quickly: same clips for every system; trained once, never
retrained; one score, EER; and gaps are tested, not eyeballed.

**On EER:** "Equal Error Rate — the point where the two kinds of mistake
happen equally often. Lower is better."

**Then spend your time on the picture.** "Blue is really a real voice, orange
is really a fake one. Look where the orange sits — on the *sounds real* side.
This system is more confident about the fakes than about the real voices.
That's what a score above 50% means: not weak, **backwards**. Eight of my ten
systems do this at some point."

**This slide buys you the whole results section.** Don't rush it.

---

## 9 — How the settings were chosen *(~45s)*

**Say:** Every setting was picked on the tuning set, never on a test set.
Both searches are on the slide.

**Left — the GMM.** "One setting: how many parts. I tried 1, 2, 4, 8, 16 and
32. The rings are what I chose — 8 for MFCC and CQCC-20, 16 for CQCC-30."

**Right — the SVM.** "Two settings, so it's a grid instead of a curve. Nine
combinations per feature set, red box is the one I took."

**Then the point:** "The GMM curve is flat past 8, and four of the CQCC-20
SVM cells tie — so neither choice is balanced on a knife edge." 

*If asked "did you tune on the test set?"* — no. The test tiers were scored
once, at the end.

*If asked about the SVM search specifically* — it was run over a 6,000-clip
subsample to keep the runtime manageable, then the winner was refit on the
full training set. That's why its final dev number differs from the search
score.

---

## 10 — The full experimental grid, Tier 1 *(~50s)*

**Say:** Three feature sets times three classical setups is nine systems,
plus wav2vec2 makes ten. Every one tested on all three tiers.

"These are Tier 1 — the lab scores. Every column says EER, lower is better."

Point at the purple card: "wav2vec2 isn't in the table because it reads raw
audio — there's no feature column for it. It scores 0.64% on the same clips."

**The point:** nine classical systems, not one. So a result can't be a lucky
setup.

**Define the two words here:** POOLED is one fixed list of numbers for the
whole clip; FRAME-LEVEL scores every short slice on its own — 10 ms for
MFCC, 16 ms for CQCC — and averages them.

---

## 11 — Two checks on the implementation *(~55s)*

**Say:** If the code is wrong, every number after it is wrong too.

**Check 1:** both of my frame-level systems land close to the published
ASVspoof baseline — within 1.7 points — so the code reproduces somebody
else's number.

**Check 2 is the one I'm pleased with.** Both of mine *beat* the published
number. Rather than assume I'd been clever, I asked whether cutting clips to
4 seconds was flattering me. It isn't — the short clips actually **cost** 2.3
points.

**The follow-up is obvious, so answer it before it is asked** — the three
bullets are on the slide, say them:

> "Then why use the fixed window at all? Because both arms have to see the
> same clip — that's what makes it a controlled comparison rather than two
> different experiments. wav2vec2 trains on fixed-length input, so 4 seconds
> is the common ground. And notice which way it goes: the fixed window costs
> me 2.3 points. If I'd been picking settings to flatter myself, I'd have
> used full length."

*If pushed further — "so your classical numbers could be better?"* — yes, and
that is in the deck: 6.69% instead of 8.97%. It would not change the finding,
because the finding is about what happens between tiers, and every tier uses
the same 4-second clip.

**Then:** "Both checks were looking for a reason to distrust my own result.
The second one overturned a number I'd already shown."

---

## 12 — Every system gets worse outside the lab *(~60s)* ⭐

**Say:** One line per system. It starts at the lab score and ends at the
real-world score. Lower is better, so a short line is a good system.
Tier 3 is not on this chart — it arrives on the next slide.

"Every single line goes to the right. Every system gets worse."

Then the key one: "The best system in the lab is this one at 7.9%" — point —
"and on real audio it's at 49.2%. Essentially a coin flip."

Let the picture do the work. Don't read numbers out.

---

## 13 — The main finding: the order flips twice *(~70s)* ⭐⭐

**This is the slide the project is for.**

**Say:** In the lab the deep model wins easily — 0.64% against 7.91%, about
twelve times better. On real audio it **loses**, 19.85% against 18.85%. Then
on a phone line it wins **again**, 28.48% against 33.09%.

**The ordering flips twice.** So the claim is not "classical generalises
better". It's the narrower, more useful one: **doing well in the lab predicts
neither of the other two tests.**

*If asked "19.85 vs 18.85 is tiny — is that real?"* — good question. It's one
point, and I'd never call it a win for classical. What matters is that the
**ordering** changed at all: the model that was twelve times better is now
behind.

---

## 14 — Accuracy and F1, alongside the EER *(~55s)*

**Say:** EER is one number at one operating point, so here is everything
else — accuracy and F1 for both classes, for the two headline systems, at all
three tiers.

"Accuracy for the same model on the same task falls from 99.4% in the lab to
71.6% on a phone line. Every metric tells the same story the EER does."

**On the confusion matrices:** "These are wav2vec2's mistakes at each tier.
Each row adds to 100%. Notice the two error rates stay almost equal — that's
what operating at the equal-error point means."

*If asked "why not just report accuracy?"* — at Tier 1, 90% of the clips are
fake, so a model that calls everything fake scores 90% accuracy. EER can't be
gamed that way.

*If asked "why F1 per class instead of one averaged F1?"* — the real/fake mix
flips between the two datasets, so an averaged F1 would move with the mix
rather than with the system.

---

## 15 — Problems encountered, and how each was resolved *(~50s)*

Walk the table quickly. **Then stop on row 2** — the phone-line bug.

**Say:** "The phone-line step was being skipped, and it raised no error. It
just returned a believable number. I only caught it because Tier 3 came back
*exactly* equal to Tier 2 — and two separate runs agreeing to four decimal
places is a bug, not a result."

*If asked about CQCC and short clips (it is in the report):* CQCC needs a
long window to resolve low frequencies — longer than our 4-second clips. The
reference implementation has a variant that doesn't, and that's the one I
used. It needs only 0.29 seconds.

---

## 16 — Why the scores fall *(~60s)*

**Say:** This gap has a name — domain shift. The proposal asked me to explain
where it comes from, so I ran two checks.

**Check 1:** I took blocks of the features away and retrained. Drop the
spread and the lab moves 3.4 points — but real audio gets **18 points**
worse. So the part that looks nearly free in the lab is the part carrying the
real-world performance.

And on a phone line the opposite helps: keeping only the rates of change
takes Tier 3 from 57.8% to 37.9%.

**Check 2:** a map of what the deep model hears. Blue is real, orange is
fake. "Two clean groups in the lab. Outside it the boundary blurs — they
overlap far more, and the error rate climbs."

*Do not say "it can no longer tell them apart"* — slide 14 shows the same
model is still 80.2% and 71.6% accurate. It separates them worse, not not
at all.

**Both point the same way:** the problem is in what the model learned to
hear, not in the classifier on top.

---

## 17 — What this project shows *(~50s)*

Three claims, read them as written.

**On the first:** "On the two real-audio tiers I ran a paired test over the
six strongest systems, and all 30 of those comparisons came out as real
differences, not noise."

*If asked what the 30 covers:* 15 pairs at Tier 2 and 15 at Tier 3, over the
six systems with the best Tier 2 scores. Tier 1 was not significance-tested,
and the Tier 3 winner pair is not among the 30 — say so if pushed rather
than letting "all 30" imply full coverage.

**On the third — say it plainly, don't soften it:** "None of these systems is
ready for a real phone line. 28.48% is about one mistake in every 3.5 calls."

**Then the contribution:** not a better detector — evidence that one
benchmark cannot tell you what to use.

---

## 18 — Thank you *(~15s)*

**Say:** "The question I started with wasn't which model scores higher. It
was whether either one is ready for how this fraud really happens. The answer
is no — and the useful part is knowing why. Happy to take questions."

---

# Questions you should expect

**"wav2vec2 is trained on huge data — don't you just need more data?"**
Four moves, in order:
1. More data would help — I'm not arguing it wouldn't.
2. But this isn't a data-volume failure, it's a **domain** failure. wav2vec2
   already saw 960 hours of speech. What it never saw was *this kind* of
   speech.
3. The ablation shows the same thing from the classical side, where there is
   no pretraining at all. Both arms fail in the same direction.
4. And the embedding map shows the classes separating in the lab and smearing
   outside it — that's the representation, not a shortage of examples.

**"Why these two datasets?"**
ASVspoof 2019 is the standard benchmark everyone publishes on, so my numbers
are comparable to published ones. In-the-Wild is the opposite: real
recordings, unknown tools, no shared recipe. Together they're the cleanest
lab-versus-real pair available.

**"Why these models?"**
The proposal fixed them. The classical arm is the official baseline family,
which is what lets me check my own code against a published number.
wav2vec2-base is the standard pretrained speech model and fits the compute I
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

- **`Detailed_Deck.pdf` — your first stop.** Same 18 slides you just
  presented, plus 12 detail slides: the phone line step by step, why these
  features, the CQCC variable-Q fix, why EER not accuracy, the full GMM and
  SVM searches, every system's numbers, per-class precision/recall/F1, the
  per-attack breakdown, the full ablation, the attention check, and the
  proposal checklist. Open it before you start.
- `../supporting_material/Presentation.pptx` — the older long deck: DET
  curves, the full McNemar matrix, score distributions.
- `../supporting_material/final_report.html` — every table and chart.
- `../supporting_material/VIVA_QUESTIONS.md` — 58 questions with answers.
- `../report/report.pdf` — the submitted report.

Everything deliberately kept off the presentation deck — the attention
analysis, the per-attack breakdown, the constant-Q derivation — now has its
own slide in `Detailed_Deck`. If a question goes there, turn to the slide
rather than talking around it. One-line answers are also in `SLIDE_GUIDE.md`,
Appendix D.
