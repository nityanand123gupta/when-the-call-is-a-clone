"""Re-run the hyperparameter searches and keep the whole curve, not the winner.

    python src/hyperparams.py

`classical.py` sweeps GMM component counts and the SVM C/gamma grid, picks the
best point on dev, and records only that point. That is enough to reproduce the
models but not enough to *justify* them: "8 components" says nothing about
whether 4 or 16 would have done as well, or whether the dev curve was flat.

This re-runs both searches with the same seed, the same grids and the same
subsampling as `classical.py`, and writes every point. Nothing here changes a
reported result — the winners come out identical, which is itself the check
that this reproduces the original search.

Selection is on **dev** throughout. Dev holds the same six attack algorithms as
train, so good dev numbers are expected and are not evidence of anything except
that the fit succeeded; the point of dev is to choose, not to report.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import json                                                    # noqa: E402
import time                                                    # noqa: E402
import warnings                                                # noqa: E402

import numpy as np                                             # noqa: E402
import torch                                                   # noqa: E402
from sklearn.preprocessing import StandardScaler               # noqa: E402
from sklearn.svm import SVC                                    # noqa: E402

from config import RESULTS, SEED, BONAFIDE, SPOOF              # noqa: E402
from features import load_pooled, SPECS                        # noqa: E402
from gmm import DiagGMM                                        # noqa: E402
from metrics import compute_eer                                # noqa: E402
from classical import tiers, POOLED_K, free_gpu                # noqa: E402

warnings.filterwarnings("ignore")

KINDS = ("mfcc", "cqcc20", "cqcc30")
SVM_C = (1.0, 10.0, 100.0)
SVM_GAMMA = ("scale", 1e-3, 1e-2)


def eer_pct(scores, labels):
    e, _ = compute_eer(scores, labels)
    return 100.0 * e


def gmm_sweep(kind, T):
    """Dev EER at every component count in the sweep."""
    Xtr = load_pooled("asv", "train", kind)
    Xdev = load_pooled("asv", "dev", kind)
    ytr, ydev = T["train"]["labels"], T["dev"]["labels"]
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xdev_s = sc.transform(Xtr), sc.transform(Xdev)

    out = []
    for k in POOLED_K:
        gb = DiagGMM(k, n_iter=200, seed=SEED).fit(Xtr_s[ytr == BONAFIDE])
        gs = DiagGMM(k, n_iter=200, seed=SEED).fit(Xtr_s[ytr == SPOOF])
        e = eer_pct(gb.score_samples(Xdev_s) - gs.score_samples(Xdev_s), ydev)
        out.append(dict(n_components=k, dev_eer=e))
        print(f"      k={k:3d}  dev EER {e:6.2f}%", flush=True)
        free_gpu(gb, gs)
    best = min(out, key=lambda r: r["dev_eer"])
    return dict(points=out, best=best)


def svm_grid(kind, T, grid_n=6000):
    """SELECTION score at every (C, gamma) point — not the final dev EER.

    This reproduces step 1 of classical.pooled_svm only: each cell is fit on a
    5,580-clip stratified subsample (capped by the 2,580 bonafide clips) and
    scored on 6,000 of the 24,844 dev clips, because an RBF SVM is roughly
    quadratic in training size and nine full-train fits would cost more than
    the rest of the classical arm together.

    classical.py then does step 2, which this function does NOT: it refits the
    winner on all 25,380 train clips and scores it on all of dev. That refit is
    the `dev_eer` in classical_results.json, and it is lower -- 0.59% against
    0.67% here for CQCC-20 -- because it sees ~4.5x the training data.

    Both numbers are correct and they are different quantities. They were once
    shown side by side on one slide under a single "dev EER" heading and read
    as a contradiction. The pooled GMM sweep needs no subsample, which is why
    its points reproduce classical_results.json exactly and these do not.
    """
    Xtr = load_pooled("asv", "train", kind)
    Xdev = load_pooled("asv", "dev", kind)
    ytr, ydev = T["train"]["labels"], T["dev"]["labels"]
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xdev_s = sc.transform(Xtr), sc.transform(Xdev)

    rng = np.random.default_rng(SEED)
    sub = np.concatenate([
        rng.choice(np.flatnonzero(ytr == c),
                   min(grid_n // 2, int((ytr == c).sum())), replace=False)
        for c in (BONAFIDE, SPOOF)])
    dev_sub = rng.choice(len(ydev), min(6000, len(ydev)), replace=False)

    out = []
    for C in SVM_C:
        for g in SVM_GAMMA:
            t = time.time()
            m = SVC(C=C, gamma=g, kernel="rbf", class_weight="balanced",
                    cache_size=200).fit(Xtr_s[sub], ytr[sub])
            e = eer_pct(-m.decision_function(Xdev_s[dev_sub]), ydev[dev_sub])
            out.append(dict(C=C, gamma=str(g), dev_eer=e))
            print(f"      C={C:<6g} gamma={str(g):<6s} dev EER {e:6.2f}%"
                  f"  ({time.time()-t:.0f}s)", flush=True)
    best = min(out, key=lambda r: r["dev_eer"])
    return dict(points=out, best=best)


def main():
    T = tiers()
    res = {"pooled_gmm": {}, "pooled_svm": {},
           "notes": {
               "selection_split": "ASVspoof 2019 LA dev",
               "why_dev": "dev holds the same six attacks as train, so it can "
                          "choose but must not be reported as a result",
               "gmm_grid": list(POOLED_K),
               "gmm_cap_reason": "2,580 bonafide clips cap the usable component "
                                 "count for a pooled GMM",
               "svm_grid_C": list(SVM_C),
               "svm_grid_gamma": [str(g) for g in SVM_GAMMA],
               "svm_subsample": 6000}}

    for kind in KINDS:
        print(f"\n{'='*64}\n{kind.upper()} — pooled GMM component sweep\n{'='*64}")
        res["pooled_gmm"][kind] = gmm_sweep(kind, T)
        print(f"\n{'='*64}\n{kind.upper()} — pooled SVM grid\n{'='*64}")
        res["pooled_svm"][kind] = svm_grid(kind, T)

    out = RESULTS / "hyperparam_sweep.json"
    json.dump(res, open(out, "w"), indent=2)
    print(f"\nwrote {out}")

    print("\nchosen points (should match classical_results.json):")
    for kind in KINDS:
        g = res["pooled_gmm"][kind]["best"]
        s = res["pooled_svm"][kind]["best"]
        print(f"  {kind:7s} GMM k={g['n_components']:<3d} ({g['dev_eer']:.2f}%)"
              f"   SVM C={s['C']:<5g} gamma={s['gamma']:<6s} ({s['dev_eer']:.2f}%)")


if __name__ == "__main__":
    main()
