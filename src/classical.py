"""The classical (30%) arm — two experiments, run on identical features.

EXPERIMENT 1 — the proposal's configuration (primary)
    Clip-level mean/std pooled MFCC and CQCC vectors into
      (a) a pair of GMMs, bonafide and spoof, scored by likelihood ratio
      (b) an RBF SVM tuned by grid search
    This is what the proposal specifies and is the headline classical result.

EXPERIMENT 2 — the official ASVspoof baseline recipe (validation)
    Frame-level features into a pair of 512-component diagonal GMMs, scored
    by the mean per-frame log-likelihood ratio. This is the system the
    published numbers come from, so it is the only configuration that can
    honestly validate the implementation against them:
        CQCC-GMM  9.57% EER   (ASVspoof 2019 LA eval, baseline B01)

Both experiments are fit on train, tuned on dev, and reported on the eval
split (Tier 1) and In-the-Wild (Tier 2).

    python src/classical.py [--kinds mfcc,cqcc20] [--skip-frame] [--skip-svm]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import json                                                    # noqa: E402
import time                                                    # noqa: E402
import argparse                                                # noqa: E402
import warnings                                                # noqa: E402

import numpy as np                                             # noqa: E402
import torch                                                   # noqa: E402
from sklearn.preprocessing import StandardScaler               # noqa: E402
from sklearn.svm import SVC                                    # noqa: E402

from config import RESULTS, CHECKPOINTS, SEED, BONAFIDE, SPOOF  # noqa: E402
from data import ASVspoofSplit, InTheWild                      # noqa: E402
from features import load_pooled, load_frames                  # noqa: E402
from gmm import DiagGMM                                        # noqa: E402
from metrics import (compute_eer, classification_report_at,    # noqa: E402
                     bootstrap_eer_ci)

warnings.filterwarnings("ignore")

# published ASVspoof 2019 LA eval baselines, for the frame-level experiment
PUBLISHED = {"cqcc20": 9.57, "cqcc30": 9.57, "mfcc": None}

# pooled-GMM component counts to sweep (2,580 bonafide clips caps this)
POOLED_K = (1, 2, 4, 8, 16, 32)
# official baseline component count
FRAME_K = 512
# cap on frames used to fit one class, to bound GPU memory
MAX_FIT_FRAMES = 2_000_000


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def tiers():
    """The evaluation sets, loaded once (labels/attacks only — no audio)."""
    out = {}
    for name, split in (("train", "train"), ("dev", "dev"), ("eval", "eval")):
        d = ASVspoofSplit(split, lazy=True)
        out[name] = dict(dataset="asv", split=split, labels=d.labels,
                         attacks=d.attacks, keys=d.keys)
    itw = InTheWild()
    out["itw"] = dict(dataset="itw", split="all", labels=itw.labels,
                      attacks=itw.attacks, keys=itw.keys)
    # Tier 3 reuses Tier 2's clips and labels; only the channel differs.
    out["itwtel"] = dict(dataset="itwtel", split="all", labels=itw.labels,
                         attacks=itw.attacks, keys=itw.keys)
    return out


def free_gpu(*models):
    """Release GPU tensors between experiments.

    Each feature family runs three experiments back to back in one process;
    without this the cached allocator holds every intermediate GMM and the
    401-frame families run the 8 GB card out of memory partway through
    frame-level scoring.
    """
    for m in models:
        if m is not None and hasattr(m, "free"):
            m.free()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eer_pct(scores, labels):
    e, thr = compute_eer(scores, labels)
    return 100.0 * e, thr


def summarise(name, scores, labels, threshold=None, boot=False):
    e, thr = eer_pct(scores, labels)
    thr = threshold if threshold is not None else thr
    # NOTE: thr is this system's own equal-error point on the tier being
    # reported, so the accuracy / precision / recall / F1 below are read at an
    # oracle operating point and are an optimistic upper bound. EER itself is
    # threshold-free and unaffected, which is why EER is the headline metric
    # everywhere in this project. Choosing the threshold on dev instead is
    # left for the final evaluation; it would change these secondary numbers
    # but not the EER comparison the conclusions rest on.
    rep = classification_report_at(scores, labels, thr)
    out = dict(eer=e, threshold=float(thr), accuracy=rep["accuracy"],
               bonafide=rep["bonafide"], spoof=rep["spoof"])
    if boot:
        lo, hi = bootstrap_eer_ci(scores, labels, n_boot=500, seed=SEED)
        out["eer_ci95"] = [100 * lo, 100 * hi]
    print(f"      {name:22s} EER {e:6.2f}%"
          + (f"  CI95 [{100*lo:.2f}, {100*hi:.2f}]" if boot else "")
          + f"   F1(spoof) {rep['spoof']['f1']:.3f}")
    return out


# --------------------------------------------------------------------------
# EXPERIMENT 1 — proposal configuration: pooled features
# --------------------------------------------------------------------------
def pooled_gmm(kind, T, results):
    print(f"    [pooled GMM] sweeping components {list(POOLED_K)}")
    Xtr = load_pooled("asv", "train", kind)
    ytr = T["train"]["labels"]
    Xdev = load_pooled("asv", "dev", kind)
    ydev = T["dev"]["labels"]

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xdev_s = scaler.transform(Xtr), scaler.transform(Xdev)

    best = None
    for k in POOLED_K:
        gb = DiagGMM(k, n_iter=200, seed=SEED).fit(Xtr_s[ytr == BONAFIDE])
        gs = DiagGMM(k, n_iter=200, seed=SEED).fit(Xtr_s[ytr == SPOOF])
        dev_scores = gb.score_samples(Xdev_s) - gs.score_samples(Xdev_s)
        e, _ = eer_pct(dev_scores, ydev)
        print(f"      k={k:3d}  dev EER {e:6.2f}%", flush=True)
        if best is None or e < best[0]:
            if best is not None:
                free_gpu(best[2], best[3])
            best = (e, k, gb, gs)
        else:
            free_gpu(gb, gs)

    dev_eer, k, gb, gs = best
    print(f"    [pooled GMM] best k={k} (dev EER {dev_eer:.2f}%)")

    out = dict(model="pooled-GMM", feature=kind, n_components=k,
               dev_eer=dev_eer, tiers={})
    for tier in ("eval", "itw", "itwtel"):
        X = scaler.transform(load_pooled(T[tier]["dataset"],
                                         T[tier]["split"], kind))
        sc = gb.score_samples(X) - gs.score_samples(X)
        out["tiers"][tier] = summarise(f"{tier}", sc, T[tier]["labels"],
                                       boot=(tier != "eval"))
        np.save(RESULTS / f"scores_pooledgmm_{kind}_{tier}.npy", sc)
    free_gpu(gb, gs)
    results.append(out)
    return out


def pooled_svm(kind, T, results, grid_n=6000):
    print(f"    [pooled SVM] RBF grid search")
    Xtr = load_pooled("asv", "train", kind)
    ytr = T["train"]["labels"]
    Xdev = load_pooled("asv", "dev", kind)
    ydev = T["dev"]["labels"]

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xdev_s = scaler.transform(Xtr), scaler.transform(Xdev)

    # grid search on a stratified subsample; a full-train RBF fit per grid
    # point would dominate the runtime of the whole classical arm
    rng = np.random.default_rng(SEED)
    sub = np.concatenate([
        rng.choice(np.flatnonzero(ytr == c),
                   min(grid_n // 2, int((ytr == c).sum())), replace=False)
        for c in (BONAFIDE, SPOOF)])
    dev_sub = rng.choice(len(ydev), min(6000, len(ydev)), replace=False)

    best = None
    for C in (1.0, 10.0, 100.0):
        for gamma in ("scale", 1e-3, 1e-2):
            t = time.time()
            m = SVC(C=C, gamma=gamma, kernel="rbf", class_weight="balanced",
                    cache_size=200).fit(Xtr_s[sub], ytr[sub])
            sc = -m.decision_function(Xdev_s[dev_sub])   # higher = bonafide
            e, _ = eer_pct(sc, ydev[dev_sub])
            print(f"      C={C:<6g} gamma={str(gamma):<6s} "
                  f"dev EER {e:6.2f}%  ({time.time()-t:.0f}s)")
            if best is None or e < best[0]:
                best = (e, C, gamma)

    _, C, gamma = best
    print(f"    [pooled SVM] refitting on full train with C={C}, gamma={gamma}")
    t = time.time()
    model = SVC(C=C, gamma=gamma, kernel="rbf", class_weight="balanced",
                cache_size=200).fit(Xtr_s, ytr)
    print(f"      fit on {len(ytr)} clips in {(time.time()-t)/60:.1f} min, "
          f"{model.n_support_.sum()} support vectors")

    dev_eer, _ = eer_pct(-model.decision_function(Xdev_s), ydev)
    out = dict(model="pooled-SVM", feature=kind, C=C, gamma=str(gamma),
               dev_eer=dev_eer, tiers={})
    for tier in ("eval", "itw", "itwtel"):
        X = scaler.transform(load_pooled(T[tier]["dataset"],
                                         T[tier]["split"], kind))
        sc = -model.decision_function(X)
        out["tiers"][tier] = summarise(f"{tier}", sc, T[tier]["labels"],
                                       boot=(tier != "eval"))
        np.save(RESULTS / f"scores_pooledsvm_{kind}_{tier}.npy", sc)
    results.append(out)
    return out


# --------------------------------------------------------------------------
# EXPERIMENT 2 — official baseline recipe: frame-level GMM
# --------------------------------------------------------------------------
def _collect_frames(kind, labels, cls, max_frames=MAX_FIT_FRAMES, seed=SEED):
    """Stack frames from training clips of one class, capped at max_frames.

    Assembled straight into a GPU tensor rather than a host array: at 2M
    frames x 90 dims the host copy alone is ~720 MB, which this machine does
    not reliably have free once the feature memmaps are in page cache.
    Clip selection is unchanged, so the frames chosen are identical either way.
    """
    mm = load_frames("asv", "train", kind)
    idx = np.flatnonzero(labels == cls)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    per_clip = mm.shape[2]
    need = int(np.ceil(max_frames / per_clip))
    idx = np.sort(idx[:need])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    total = min(len(idx) * per_clip, max_frames)
    out = torch.empty((total, mm.shape[1]), dtype=torch.float32, device=device)

    filled = 0
    for s in range(0, len(idx), 256):
        part = np.asarray(mm[idx[s:s + 256]], dtype=np.float32)   # (b, D, T)
        flat = part.transpose(0, 2, 1).reshape(-1, part.shape[1])
        take = min(len(flat), total - filled)
        if take <= 0:
            break
        out[filled:filled + take] = torch.from_numpy(flat[:take]).to(device)
        filled += take
        del part, flat
    return out[:filled]


def _score_frames(gb, gs, dataset, split, kind, frames_per_batch=48_000):
    """Mean per-frame log-likelihood ratio for every clip in a split."""
    mm = load_frames(dataset, split, kind)
    n, D, T = mm.shape
    # keep frames-per-batch constant so 401-frame families don't push four
    # times as much through the GPU as 251-frame ones
    batch_clips = max(16, frames_per_batch // T)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, batch_clips):
        part = np.asarray(mm[s:s + batch_clips], dtype=np.float32)
        b = part.shape[0]
        flat = part.transpose(0, 2, 1).reshape(-1, D)
        llr = gb.score_samples(flat) - gs.score_samples(flat)
        out[s:s + b] = llr.reshape(b, T).mean(axis=1)
    return out


def frame_gmm(kind, T, results, n_components=FRAME_K, refit=False):
    print(f"    [frame GMM] {n_components} components, official recipe")
    ytr = T["train"]["labels"]

    # Fitting 512 components over millions of frames is the single most
    # expensive step in the classical arm. The fit is seeded and
    # deterministic, so when a checkpoint is already on disk, loading it
    # gives the same model -- and, more usefully, guarantees that adding a
    # tier cannot perturb the Tier 1 and Tier 2 numbers already reported.
    # Pass refit=True to force a fresh fit.
    ckpt = CHECKPOINTS / f"framegmm_{kind}.npz"
    if ckpt.exists() and not refit:
        st = np.load(ckpt)
        gb = DiagGMM(n_components, seed=SEED).load(
            {k: st[f"bona_{k}"] for k in ("means", "vars", "log_weights")})
        gs = DiagGMM(n_components, seed=SEED).load(
            {k: st[f"spoof_{k}"] for k in ("means", "vars", "log_weights")})
        print(f"      reusing {ckpt.name} "
              f"({gb.k} components, {gb.means_.shape[1]}d) — not refitting")
    else:
        models = {}
        for cls, name in ((BONAFIDE, "bonafide"), (SPOOF, "spoof")):
            X = _collect_frames(kind, ytr, cls)
            t = time.time()
            g = DiagGMM(n_components, n_iter=100, tol=1e-4, seed=SEED).fit(X)
            print(f"      {name:9s} {X.shape[0]:>9,} frames x {X.shape[1]}d  "
                  f"{g.n_iter_run_:3d} EM iters in {time.time()-t:5.1f}s",
                  flush=True)
            models[cls] = g
            del X
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        gb, gs = models[BONAFIDE], models[SPOOF]

    dev_scores = _score_frames(gb, gs, "asv", "dev", kind)
    dev_eer, _ = eer_pct(dev_scores, T["dev"]["labels"])
    print(f"      dev EER {dev_eer:.2f}%")

    out = dict(model="frame-GMM", feature=kind, n_components=n_components,
               dev_eer=dev_eer, published_eer=PUBLISHED.get(kind), tiers={})
    for tier in ("eval", "itw", "itwtel"):
        sc = _score_frames(gb, gs, T[tier]["dataset"], T[tier]["split"], kind)
        out["tiers"][tier] = summarise(f"{tier}", sc, T[tier]["labels"],
                                       boot=(tier != "eval"))
        np.save(RESULTS / f"scores_framegmm_{kind}_{tier}.npy", sc)

    pub = PUBLISHED.get(kind)
    if pub:
        got = out["tiers"]["eval"]["eer"]
        print(f"      vs published {pub}% -> delta {got-pub:+.2f} pp")
        out["delta_vs_published"] = got - pub
    if not ckpt.exists() or refit:
        np.savez(ckpt,
                 **{f"bona_{k}": v for k, v in gb.state().items()},
                 **{f"spoof_{k}": v for k, v in gs.state().items()})
    free_gpu(gb, gs)
    results.append(out)
    return out


# --------------------------------------------------------------------------
RESULTS_JSON = RESULTS / "classical_results.json"


def load_results():
    if RESULTS_JSON.exists():
        with open(RESULTS_JSON) as f:
            return json.load(f)
    return []


def save_results(results):
    """Persist, keeping one entry per (model, feature) — latest wins."""
    merged = {}
    for r in results:
        merged[(r["model"], r["feature"])] = r
    out = list(merged.values())
    with open(RESULTS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="mfcc,cqcc20,cqcc30")
    ap.add_argument("--skip-frame", action="store_true")
    ap.add_argument("--skip-svm", action="store_true")
    ap.add_argument("--skip-pooled-gmm", action="store_true")
    ap.add_argument("--fresh", action="store_true",
                    help="discard previously saved results instead of merging")
    args = ap.parse_args()
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]

    print("loading split metadata...")
    T = tiers()
    for k, v in T.items():
        n_sp = int((v["labels"] == SPOOF).sum())
        print(f"  {k:6s} {len(v['labels']):6d} clips "
              f"({len(v['labels'])-n_sp} bonafide / {n_sp} spoof)")

    # Results accumulate across invocations: RAM is tight enough that running
    # every family in one process has been killing the run partway through,
    # so each family is meant to be launched as its own process.
    results = [] if args.fresh else load_results()
    t0 = time.time()
    for kind in kinds:
        print(f"\n{'='*72}\n{kind.upper()}\n{'='*72}", flush=True)
        if not args.skip_pooled_gmm:
            pooled_gmm(kind, T, results)
            results = save_results(results)
        if not args.skip_svm:
            pooled_svm(kind, T, results)
            results = save_results(results)
        if not args.skip_frame:
            frame_gmm(kind, T, results)
            results = save_results(results)

    print(f"\n{'='*72}\nDONE in {(time.time()-t0)/60:.1f} min\n{'='*72}")
    print(f"{'model':14s} {'feature':8s} {'eval EER':>9s} {'ITW EER':>9s} "
          f"{'published':>10s}")
    for r in sorted(results, key=lambda r: (r["feature"], r["model"])):
        pub = r.get("published_eer")
        print(f"{r['model']:14s} {r['feature']:8s} "
              f"{r['tiers']['eval']['eer']:8.2f}% "
              f"{r['tiers']['itw']['eer']:8.2f}% "
              f"{(f'{pub:.2f}%' if pub else '-'):>10s}")
    print(f"\nresults -> {RESULTS_JSON}")


if __name__ == "__main__":
    main()
