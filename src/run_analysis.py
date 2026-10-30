"""Significance testing and feature ablation.

Two things the proposal promises that the main experiment scripts do not
cover:

1. **McNemar's test** between systems on shared test clips — an EER gap only
   means something if the per-clip decisions differ beyond chance.
2. **Feature ablation** — which parts of the classical feature vector carry
   the discriminative power, and does that change out of domain?

The ablation reuses the cached frame-level features, slicing out the static /
delta / delta-delta blocks and re-pooling, so nothing is re-extracted.

    python src/run_analysis.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import json                                                    # noqa: E402
import argparse                                                # noqa: E402
import warnings                                                # noqa: E402

import numpy as np                                             # noqa: E402
from sklearn.preprocessing import StandardScaler               # noqa: E402

from config import RESULTS, SEED, BONAFIDE, SPOOF              # noqa: E402
from data import ASVspoofSplit, InTheWild                      # noqa: E402
from features import load_frames, SPECS                        # noqa: E402
from gmm import DiagGMM                                        # noqa: E402
from metrics import compute_eer, mcnemar                       # noqa: E402

warnings.filterwarnings("ignore")

# score files written by train_classical.py / train_wav2vec2.py
SYSTEMS = {
    "wav2vec2":            "scores_w2v2_{tier}.npy",
    "frame-GMM cqcc20":    "scores_framegmm_cqcc20_{tier}.npy",
    "frame-GMM cqcc30":    "scores_framegmm_cqcc30_{tier}.npy",
    "frame-GMM lfcc":      "scores_framegmm_lfcc_{tier}.npy",
    "pooled-GMM cqcc20":   "scores_pooledgmm_cqcc20_{tier}.npy",
    "pooled-SVM cqcc20":   "scores_pooledsvm_cqcc20_{tier}.npy",
}

# the comparisons that actually carry an argument
PAIRS = [
    ("wav2vec2", "frame-GMM cqcc20"),    # modern vs best classical in-domain
    ("wav2vec2", "pooled-GMM cqcc20"),   # modern vs the proposal's own config
    ("frame-GMM cqcc20", "pooled-GMM cqcc20"),   # capacity vs coarseness
    ("frame-GMM cqcc20", "pooled-SVM cqcc20"),   # same features, two backends
    ("frame-GMM cqcc20", "frame-GMM cqcc30"),    # 20 vs 30 coefficients
]


def load_scores(name, tier):
    p = RESULTS / SYSTEMS[name].format(tier=tier)
    return np.load(p) if p.exists() else None


def labels_for(tier):
    if tier == "itw":
        return InTheWild().labels
    return ASVspoofSplit("eval", lazy=True).labels


# --------------------------------------------------------------------------
def run_mcnemar(out):
    print(f"\n{'='*76}\nMcNEMAR'S TEST — do these systems really differ?\n{'='*76}")
    rows = []
    for tier, tname in (("eval", "Tier 1 (ASVspoof eval)"),
                        ("itw", "Tier 2 (In-the-Wild)")):
        y = labels_for(tier)
        print(f"\n{tname}")
        print(f"  {'system A':<20s} {'system B':<20s} {'accA':>6s} {'accB':>6s} "
              f"{'disc.':>7s} {'p':>11s}")
        for a, b in PAIRS:
            sa, sb = load_scores(a, tier), load_scores(b, tier)
            if sa is None or sb is None or len(sa) != len(y) or len(sb) != len(y):
                continue
            r = mcnemar(sa, sb, y)
            sig = ("***" if r["p_value"] < 1e-3 else
                   "**" if r["p_value"] < 1e-2 else
                   "*" if r["p_value"] < 0.05 else "ns")
            print(f"  {a:<20s} {b:<20s} {r['acc_a']:6.3f} {r['acc_b']:6.3f} "
                  f"{r['n_discordant']:7d} {r['p_value']:10.2e} {sig}")
            rows.append(dict(tier=tier, system_a=a, system_b=b,
                             significant=bool(r["p_value"] < 0.05), **r))
    print("\n  *** p<0.001   ** p<0.01   * p<0.05   ns = not significant")
    print("  Each system is thresholded at its own equal-error point.")
    out["mcnemar"] = rows


# --------------------------------------------------------------------------
def _pooled_from_frames(dataset, split, kind, n_keep, block=2048):
    """Re-pool cached frames keeping only the first n_keep coefficient rows.

    Rows are ordered [static | delta | delta-delta], so n_keep selects which
    blocks survive. Done in blocks because the frame arrays are multi-GB.
    """
    mm = load_frames(dataset, split, kind)
    n = mm.shape[0]
    out = np.empty((n, 2 * n_keep), dtype=np.float32)
    for s in range(0, n, block):
        part = np.asarray(mm[s:s + block, :n_keep, :], dtype=np.float32)
        out[s:s + part.shape[0]] = np.concatenate(
            [part.mean(axis=2), part.std(axis=2)], axis=1)
    return out


def run_ablation(out, kind="cqcc20", components=8):
    nc = SPECS[kind]["n_ceps"]
    blocks = [("static only", nc),
              ("+ delta", 2 * nc),
              ("+ delta-delta (full)", 3 * nc)]

    print(f"\n{'='*76}\nFEATURE ABLATION — {kind}, pooled GMM "
          f"({components} components)\n{'='*76}")
    print("  Which part of the feature vector carries the discrimination,")
    print("  and does the answer change once the domain shifts?\n")
    print(f"  {'configuration':<24s} {'dim':>5s} {'Tier 1':>8s} {'Tier 2':>8s} "
          f"{'degradation':>12s}")

    ytr = ASVspoofSplit("train", lazy=True).labels
    yev = ASVspoofSplit("eval", lazy=True).labels
    yitw = InTheWild().labels
    rows = []

    for name, n_keep in blocks:
        Xtr = _pooled_from_frames("asv", "train", kind, n_keep)
        sc = StandardScaler().fit(Xtr)
        Xtr_s = sc.transform(Xtr)
        gb = DiagGMM(components, n_iter=200, seed=SEED).fit(Xtr_s[ytr == BONAFIDE])
        gs = DiagGMM(components, n_iter=200, seed=SEED).fit(Xtr_s[ytr == SPOOF])
        del Xtr, Xtr_s

        res = {}
        for tier, ds, sp, y in (("eval", "asv", "eval", yev),
                                ("itw", "itw", "all", yitw)):
            X = sc.transform(_pooled_from_frames(ds, sp, kind, n_keep))
            s = gb.score_samples(X) - gs.score_samples(X)
            res[tier] = 100 * compute_eer(s, y)[0]
            del X
        gb.free(); gs.free()

        print(f"  {name:<24s} {2*n_keep:5d} {res['eval']:7.2f}% "
              f"{res['itw']:7.2f}% {res['itw']/res['eval']:11.1f}x")
        rows.append(dict(config=name, dim=2 * n_keep, kind=kind,
                         eval_eer=res["eval"], itw_eer=res["itw"]))

    out["ablation"] = rows


# --------------------------------------------------------------------------
def run_family_comparison(out):
    """Filterbank ablation: same backend, different feature family."""
    p = RESULTS / "classical_results.json"
    if not p.exists():
        return
    res = json.load(open(p))
    print(f"\n{'='*76}\nFILTERBANK ABLATION — same backend, different features"
          f"\n{'='*76}")
    for model in ("frame-GMM", "pooled-GMM", "pooled-SVM"):
        rows = sorted([r for r in res if r["model"] == model],
                      key=lambda r: r["tiers"]["eval"]["eer"])
        if not rows:
            continue
        print(f"\n  {model}")
        for r in rows:
            print(f"    {r['feature']:<8s} Tier 1 {r['tiers']['eval']['eer']:6.2f}%"
                  f"   Tier 2 {r['tiers']['itw']['eer']:6.2f}%")
    out["family_comparison"] = [
        dict(model=r["model"], feature=r["feature"],
             eval_eer=r["tiers"]["eval"]["eer"],
             itw_eer=r["tiers"]["itw"]["eer"]) for r in res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    out = {}
    run_mcnemar(out)
    run_family_comparison(out)
    if not args.skip_ablation:
        run_ablation(out)

    with open(RESULTS / "analysis.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {RESULTS/'analysis.json'}")


if __name__ == "__main__":
    main()
