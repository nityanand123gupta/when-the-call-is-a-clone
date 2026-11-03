"""How we measure success: Equal Error Rate, and the statistics around it.

**Why not accuracy?** The data is about 9 spoof clips per genuine one, so a
model that labels everything "spoof" already scores 90% while being completely
useless. Accuracy also hides the trade-off we actually care about: letting a
fake through (a security failure) versus rejecting a real person (an annoyance).
Moving the decision threshold trades one against the other, and a single
accuracy number silently picks one arbitrary point on that curve.

**What EER is.** Sweep the threshold across every possible value. At each one,
measure how often fakes get accepted and how often real clips get rejected. As
the threshold rises one goes down and the other goes up, so they cross exactly
once. The rate at that crossing point is the Equal Error Rate.

It is the right metric here for three reasons: it needs no chosen threshold, so
it measures how well the scores *rank* clips; it is not affected by the class
imbalance, because each error rate is measured within its own class; and it is
what the anti-spoofing literature reports, so our numbers can be compared to
published ones.

Reading the numbers: 0% is perfect, 50% is a coin flip. **Above 50% is the
interesting case** — it means the scores are backwards. The model has learned
real structure and attached the wrong sign to it, so flipping its answer would
beat guessing. Several of our classical systems do exactly that on real-world
audio.

This is implemented the same way the official ASVspoof evaluation package does
it rather than using sklearn's ROC. That is deliberate: the entire point of the
classical baseline is to check our number against the published one, so the
metric has to be computed the way theirs was.

Score convention everywhere in this project: **higher score = more likely to be
genuine**. Genuine clips are the "target" class, spoofed clips "non-target".
"""
import numpy as np


def compute_det_curve(target_scores, nontarget_scores):
    """FRR/FAR curves over every possible threshold (official implementation)."""
    target_scores = np.asarray(target_scores, dtype=np.float64)
    nontarget_scores = np.asarray(nontarget_scores, dtype=np.float64)
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size),
                             np.zeros(nontarget_scores.size)))

    # stable sort so ties are handled deterministically
    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = (nontarget_scores.size
                            - (np.arange(1, n_scores + 1) - tar_trial_sums))

    # false rejection rate: targets below threshold
    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    # false acceptance rate: non-targets above threshold
    far = np.concatenate((np.atleast_1d(1),
                          nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001),
                                 all_scores[indices]))
    return frr, far, thresholds


def eer_from_scores(target_scores, nontarget_scores):
    """EER (as a fraction) and the threshold where FRR crosses FAR."""
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    idx = np.argmin(np.abs(frr - far))
    return float(np.mean((frr[idx], far[idx]))), float(thresholds[idx])


def compute_eer(scores, labels):
    """EER given flat arrays. labels: 0=bonafide(target), 1=spoof(nontarget).

    `scores` must follow the project convention: higher = more bonafide.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    return eer_from_scores(scores[labels == 0], scores[labels == 1])


def classification_report_at(scores, labels, threshold):
    """Precision/recall/F1 per class at a fixed threshold, plus accuracy.

    Predicts bonafide when score >= threshold.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    pred = np.where(scores >= threshold, 0, 1)  # 0=bonafide, 1=spoof

    out = {"accuracy": float((pred == labels).mean()), "threshold": float(threshold)}
    for cls, name in ((0, "bonafide"), (1, "spoof")):
        tp = int(((pred == cls) & (labels == cls)).sum())
        fp = int(((pred == cls) & (labels != cls)).sum())
        fn = int(((pred != cls) & (labels == cls)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[name] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return out


def mcnemar(scores_a, scores_b, labels, thr_a=None, thr_b=None):
    """McNemar's test between two detectors on the SAME clips.

    The proposal promises this: an EER difference between two systems is only
    meaningful if their *per-clip* decisions actually differ beyond chance.
    EER itself is threshold-free, so each system is thresholded at its own
    equal-error point, which is the operating point the EER describes.

    Returns the discordant counts and a p-value. Uses the exact binomial test
    when discordant pairs are few (the chi-square approximation is unreliable
    below ~25) and the continuity-corrected chi-square otherwise.
    """
    from scipy import stats

    labels = np.asarray(labels)
    if thr_a is None:
        _, thr_a = compute_eer(scores_a, labels)
    if thr_b is None:
        _, thr_b = compute_eer(scores_b, labels)

    # 0 = bonafide, 1 = spoof; score >= threshold means "bonafide"
    ok_a = (np.where(np.asarray(scores_a) >= thr_a, 0, 1) == labels)
    ok_b = (np.where(np.asarray(scores_b) >= thr_b, 0, 1) == labels)

    b = int(np.sum(ok_a & ~ok_b))     # only A right
    c = int(np.sum(~ok_a & ok_b))     # only B right
    n = b + c

    if n == 0:
        return dict(only_a=0, only_b=0, n_discordant=0, statistic=0.0,
                    p_value=1.0, test="none (identical decisions)",
                    acc_a=float(ok_a.mean()), acc_b=float(ok_b.mean()))

    if n < 25:
        p = float(stats.binomtest(b, n, 0.5).pvalue)
        stat, test = float(min(b, c)), "exact binomial"
    else:
        stat = (abs(b - c) - 1) ** 2 / n
        p = float(stats.chi2.sf(stat, 1))
        test = "chi-square (continuity corrected)"

    return dict(only_a=b, only_b=c, n_discordant=n, statistic=float(stat),
                p_value=p, test=test,
                acc_a=float(ok_a.mean()), acc_b=float(ok_b.mean()))


def bootstrap_eer_ci(scores, labels, n_boot=1000, alpha=0.05, seed=1337):
    """Percentile bootstrap CI for EER.

    An EER quoted on its own hides how much of it is sampling noise, and the
    Tier 1 vs Tier 2 gap is the whole point of the project — so the Tier 2
    numbers carry an interval. Resample the genuine and spoofed clips
    separately (each class keeps its own size), recompute the EER, and take
    the middle 95% of the resulting spread.

    Paired significance testing between two systems is `mcnemar` above.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    tar_idx = np.flatnonzero(labels == 0)
    non_idx = np.flatnonzero(labels == 1)
    eers = np.empty(n_boot)
    for b in range(n_boot):
        t = scores[rng.choice(tar_idx, tar_idx.size, replace=True)]
        n = scores[rng.choice(non_idx, non_idx.size, replace=True)]
        eers[b], _ = eer_from_scores(t, n)
    lo, hi = np.quantile(eers, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Perfectly separable -> EER must be 0
    e, _ = compute_eer(np.r_[np.ones(100) * 5, np.zeros(100)],
                       np.r_[np.zeros(100, int), np.ones(100, int)])
    print(f"separable      EER = {e:.4f}  (expect 0.0000)")

    # Pure noise, no signal -> EER must sit near 0.5
    e, _ = compute_eer(rng.normal(size=4000), rng.integers(0, 2, 4000))
    print(f"random         EER = {e:.4f}  (expect ~0.50)")

    # Two gaussians 2 sigma apart -> EER = Phi(-d/2) = Phi(-1) = 0.1587
    tar, non = rng.normal(2, 1, 60000), rng.normal(0, 1, 60000)
    e, _ = eer_from_scores(tar, non)
    print(f"gauss d'=2     EER = {e:.4f}  (expect ~0.1587)")

    # Imbalanced like ASVspoof (9:1) must not bias EER
    tar, non = rng.normal(2, 1, 7355), rng.normal(0, 1, 63882)
    e, thr = eer_from_scores(tar, non)
    print(f"gauss 9:1 imb  EER = {e:.4f}  (expect ~0.1587) thr={thr:.3f}")
