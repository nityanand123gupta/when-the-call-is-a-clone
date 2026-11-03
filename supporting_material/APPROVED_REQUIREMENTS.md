# Approved Proposal — reference copy (do not edit)

"When the Call Is a Clone: Classical vs. Deep Learning for Voice-Deepfake
Detection, From the Lab to the Phone Line"
Nityanand Gupta · 2024101147 · CS7.403 SMAI Monsoon 2026 · solo project · TA: Amritha

Accepted 2 October 2026. Mid-evaluation 2–4 November 2026. Final evaluation
first week of December 2026.

| File | What it is |
|---|---|
| `voice_deepfake_detection/proposal/proposal.pdf` | **The approved 3-page proposal.** The binding document. |
| `supporting_material/proposal_video/video_slides.pdf` | 8-slide deck for the submitted video |
| `supporting_material/proposal_video/video_script.html` | Narration script for the video |

All three verified byte-identical to the originals in `Desktop/proposal/`
(`proposal.pdf` is also identical to `Downloads/proposal (6).pdf`). Other
source files — the HTML/pptx/md sources and the slide-build scratch folder —
stay in `Desktop/proposal/` and were deliberately not copied here.

---

## Binding commitments

Nothing below gets changed, dropped, or swapped for an easier alternative.
Additions are fine; substitutions are not. If something genuinely cannot be
done as written, explain why and **ask before proceeding**.

### Split of work — 70% modern / 30% classical

**Modern (70%)** — `wav2vec2-base` fine-tuned end-to-end as a binary
bonafide/spoof classifier:
- trained on ASVspoof 2019 LA (25,380 utterances, 6 attack algorithms)
- 16 kHz, fixed 4-second window, pad or random crop
- linear classification head on mean-pooled hidden states
- small learning rate (~1e-5) with linear warmup
- attention-pattern inspection on misclassified clips
- t-SNE of pooled embeddings, including on real-world audio

**Classical (30%)** — **MFCC and CQCC**, mean/std pooled per clip, into:
- SVM, RBF kernel, tuned by grid search
- GMM — separate models for bonafide and spoof, likelihood-ratio score,
  following the ASVspoof baseline recipe
- validated against the published baseline (proposal cites GMM ≈ 8% EER)

> LFCC is **not** a replacement for CQCC. It may be carried as an extra third
> feature family for the ablation only.

### Three evaluation tiers — both models, unmodified, on identical clips

1. **In-domain** — ASVspoof 2019 LA eval split (13 unseen attacks, A07–A19)
2. **Real-world** — In-the-Wild (unknown cloning tools)
3. **Telephony-channel** — the same In-the-Wild clips through a simulated
   G.711 / narrowband codec

### Metrics

- **Primary: EER**, reported at all three tiers; the drop across tiers is the
  key comparative number
- Secondary: precision, recall, F1, accuracy broken down by attack type
- **McNemar's test** between the two models on shared test clips
- Bootstrap confidence intervals on the In-the-Wild tier

### Success criteria (from the proposal)

1. Both pipelines fully trained, and the classical in-domain EER within a
   reasonable margin of the published official baseline
2. Both models evaluated at all three tiers on identical test clips
3. An evidence-backed explanation — grounded in feature ablation and
   per-attack-type error analysis, not just a score table — of which approach
   degrades less and why

### Risks the proposal already commits to handling

| Risk | Committed mitigation |
|---|---|
| Class imbalance skews EER/accuracy | Report per-class P/R/F1 alongside EER; never rely on accuracy alone |
| In-the-Wild small enough to be noisy | Bootstrap CIs; McNemar rather than eyeballing differences |
| wav2vec2 overfits ASVspoof artifacts | Expected — the Tier 2/3 design exists to measure it, not hide it |
| Codec-simulation edge cases (very short clips) | Prototype on a small sample before the full test set |

### Compute

Personal laptop: Intel Core Ultra 7 255HX, 16 GB RAM, RTX 5060 Laptop GPU
(8 GB VRAM). Classical pipeline runs on CPU; wav2vec2-base fine-tuning fits in
8 GB. **No dependency on shared institute compute (Ada).** Colab free tier is
the stated fallback. ASVspoof5 was named as an optional stretch only and is
explicitly *not* part of the committed plan.

### Mid-evaluation promise (the 5%-penalty bar)

> "working, baseline-validated classical model + preliminary in-domain modern
> results — **no cross-domain claims promised yet**"

Anything from Tier 2 at mid-eval is ahead of what was promised, not required.
