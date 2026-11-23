"""Feature ablation — what each part of the pooled vector actually contributes.

The proposal asks for an explanation "grounded in feature ablation", not just a
score table. A score table says CQCC beats MFCC; it does not say *which part*
of CQCC is doing the work. This answers that by removing one block at a time
and refitting.

The pooled clip vector is built by `features._pool(_with_deltas(static))`, so
for a family with C cepstral coefficients the 6C dimensions are laid out as

    [ mean(static) | mean(d1) | mean(d2) | std(static) | std(d1) | std(d2) ]
      0..C           C..2C      2C..3C     3C..4C        4C..5C    5C..6C

which makes every block a contiguous slice. The slices here are derived from C
rather than hard-coded, and `_check_layout` asserts the arithmetic against the
real cached arrays before anything is fitted.

**Hyperparameters are held fixed** at whatever the main run selected for that
family (k from classical_results.json). Re-tuning per ablation would confound
"this block carries information" with "this block happened to suit a different
component count", and the question here is the former. Stated as a limitation
rather than hidden: a block that looks weak might do better with its own k.

The classifier is the pooled GMM, not the SVM. A GMM fit is seconds and an RBF
SVM full fit is minutes, and running the grid over six ablations x three
families x three tiers with the SVM would cost more than the rest of the
classical arm. The GMM is the proposal's baseline recipe, so this is the
configuration the comparison is specified against anyway.

    python ablation.py              # all three families, all three tiers
    python ablation.py --kind cqcc20
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                     # noqa: E402
import json                                                    # noqa: E402
import time                                                    # noqa: E402
import argparse                                                # noqa: E402
import warnings                                                # noqa: E402

import numpy as np                                             # noqa: E402
from sklearn.preprocessing import StandardScaler               # noqa: E402

from config import RESULTS, SEED, BONAFIDE, SPOOF              # noqa: E402
from features import load_pooled, pooled_path, SPECS           # noqa: E402
from gmm import DiagGMM                                        # noqa: E402
from classical import tiers, eer_pct, free_gpu                 # noqa: E402

KINDS = ("mfcc", "cqcc20", "cqcc30")
TIERS = ("eval", "itw", "itwtel")
TIER_NAME = {"eval": "Tier 1", "itw": "Tier 2", "itwtel": "Tier 3"}


def blocks(kind):
    """The six contiguous blocks of the pooled vector, as slices."""
    c = SPECS[kind]["n_ceps"]
    return {
        "mean_static": slice(0 * c, 1 * c),
        "mean_d1":     slice(1 * c, 2 * c),
        "mean_d2":     slice(2 * c, 3 * c),
        "std_static":  slice(3 * c, 4 * c),
        "std_d1":      slice(4 * c, 5 * c),
        "std_d2":      slice(5 * c, 6 * c),
    }


def configs(kind):
    """Ablations, as the list of blocks each one keeps.

    'full' is the configuration the project actually reports, and is the
    reference every other row is compared against.
    """
    b = blocks(kind)
    keep = {
        "full (static + d1 + d2, mean + std)":
            ["mean_static", "mean_d1", "mean_d2",
             "std_static", "std_d1", "std_d2"],
        "static only":              ["mean_static", "std_static"],
        "static + d1":              ["mean_static", "mean_d1",
                                     "std_static", "std_d1"],
        "deltas only (no static)":  ["mean_d1", "mean_d2",
                                     "std_d1", "std_d2"],
        "mean only (no std)":       ["mean_static", "mean_d1", "mean_d2"],
        "std only (no mean)":       ["std_static", "std_d1", "std_d2"],
    }
    return {name: [b[k] for k in ks] for name, ks in keep.items()}


def take(X, slices):
    return np.concatenate([X[:, s] for s in slices], axis=1)


def _check_layout(kind):
    """The slice arithmetic must match the cached array, not just the docstring."""
    c = SPECS[kind]["n_ceps"]
    X = load_pooled("asv", "train", kind)
    assert X.shape[1] == 6 * c, (
        f"{kind}: cached pooled dim {X.shape[1]} != 6*{c}")
    bs = blocks(kind)
    covered = sorted(i for s in bs.values() for i in range(*s.indices(6 * c)))
    assert covered == list(range(6 * c)), f"{kind}: blocks do not tile the vector"
    return X


def selected_k(kind):
    """The component count the main run chose for this family, on dev."""
    path = RESULTS / "classical_results.json"
    for r in json.load(open(path)):
        if r["model"] == "pooled-GMM" and r["feature"] == kind:
            return r["n_components"]
    raise SystemExit(f"no pooled-GMM entry for {kind} in {path.name} — "
                     "run classical.py first")


def run_kind(kind, T, out):
    k = selected_k(kind)
    Xtr_full = _check_layout(kind)
    ytr = T["train"]["labels"]
    print(f"\n{'='*74}\n{kind.upper()}  —  pooled GMM, k = {k} "
          f"(as selected on dev), {Xtr_full.shape[1]} dims full\n{'='*74}")

    # load each tier's pooled features once, not once per ablation
    Xte = {t: load_pooled(T[t]["dataset"], T[t]["split"], kind) for t in TIERS}

    rows = {}
    for name, slices in configs(kind).items():
        t0 = time.time()
        Xtr = take(Xtr_full, slices)
        sc_ = StandardScaler().fit(Xtr)
        Xtr_s = sc_.transform(Xtr)

        gb = DiagGMM(k, n_iter=200, seed=SEED).fit(Xtr_s[ytr == BONAFIDE])
        gs = DiagGMM(k, n_iter=200, seed=SEED).fit(Xtr_s[ytr == SPOOF])

        eers = {}
        for t in TIERS:
            Xt = sc_.transform(take(Xte[t], slices))
            s = gb.score_samples(Xt) - gs.score_samples(Xt)
            eers[t], _ = eer_pct(s, T[t]["labels"])
        free_gpu(gb, gs)

        rows[name] = dict(dims=Xtr.shape[1], **{t: eers[t] for t in TIERS})
        print(f"  {name:38s} {Xtr.shape[1]:4d}d  " +
              "  ".join(f"{TIER_NAME[t]} {eers[t]:6.2f}%" for t in TIERS) +
              f"   ({time.time()-t0:.0f}s)", flush=True)

    out[kind] = rows
    return rows


def report(res):
    """Print each ablation as a delta against that family's full vector."""
    print(f"\n\n{'='*74}\nCHANGE IN EER WHEN A BLOCK IS REMOVED "
          f"(+ = worse than the full vector)\n{'='*74}")
    for kind, rows in res.items():
        full = next(iter(rows.values()))     # 'full' is inserted first
        print(f"\n{kind}:")
        for name, r in rows.items():
            if name.startswith("full"):
                print(f"  {name:38s} {r['dims']:4d}d  " +
                      "  ".join(f"{TIER_NAME[t]} {r[t]:6.2f}%" for t in TIERS)
                      + "   <- reference")
                continue
            print(f"  {name:38s} {r['dims']:4d}d  " +
                  "  ".join(f"{TIER_NAME[t]} {r[t]-full[t]:+6.2f}"
                            for t in TIERS))


def main():
    global TIERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=KINDS, help="just one family")
    ap.add_argument("--tiers", default=",".join(TIERS),
                    help="comma-separated subset of eval,itw,itwtel")
    a = ap.parse_args()

    warnings.filterwarnings("ignore")
    T = tiers()

    # Only run tiers whose pooled cache actually exists. Asking for a tier
    # that was never extracted should say so, not fail partway through the
    # first fit with a FileNotFoundError.
    want = [t.strip() for t in a.tiers.split(",") if t.strip()]
    kinds = [a.kind] if a.kind else list(KINDS)
    ready = [t for t in want if t in T
             and all(pooled_path(T[t]["dataset"], T[t]["split"], k).exists()
                     for k in kinds)]
    skipped = [t for t in want if t not in ready]
    if skipped:
        print(f"skipping {skipped} — no pooled cache yet "
              f"(run features.py --extract)")
    if not ready:
        raise SystemExit("no tiers available to ablate")
    TIERS = tuple(ready)

    res = {}
    t0 = time.time()
    for kind in kinds:
        run_kind(kind, T, res)
    report(res)

    path = RESULTS / "ablation_results.json"
    with open(path, "w") as f:
        json.dump({"pooled_gmm": res,
                   "notes": {
                       "classifier": "pooled GMM, likelihood-ratio score",
                       "k": "held at the value selected on dev in the main run",
                       "why_fixed_k": "re-tuning per ablation would confound "
                                      "feature contribution with component "
                                      "count; a weak-looking block might do "
                                      "better with its own k",
                       "layout": "[mean(static)|mean(d1)|mean(d2)|"
                                 "std(static)|std(d1)|std(d2)]",
                       "tiers": {t: TIER_NAME[t] for t in TIERS},
                   }}, f, indent=2)
    print(f"\n{len(res)} families in {(time.time()-t0)/60:.1f} min -> {path}")


if __name__ == "__main__":
    sys.exit(main())
