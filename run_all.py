"""Reproduce the whole project, in order, from a clean checkout.

    python run_all.py              # resume: skip anything already cached
    python run_all.py --fresh      # ignore caches and redo everything
    python run_all.py --list       # show the stages without running them

Each stage runs as its own subprocess. That is deliberate, not incidental:
Tens of gigabytes of cached features sit in the OS page cache, and
running the heavy stages inside one long-lived process repeatedly exhausted
RAM partway through. Separate processes release everything between stages.

Expected wall-clock from scratch, on the development machine
(RTX 5060 8 GB, 20 cores, 16 GB RAM):

    verify            ~1 min    environment + dataset checks
    extract          ~35 min    <- the long pole, writes 18 GB
    classical        ~12 min    GMMs and SVMs
    wav2vec2         ~45 min    fine-tune, then score Tier 1 and Tier 2
    report             <1 min   build the HTML report

With caches present, everything except scoring is skipped and a re-run takes
a few minutes.
"""
import sys
import time
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "cache"
CKPT = ROOT / "checkpoints"
PY = sys.executable

FEATURES = ("mfcc", "cqcc20", "cqcc30")


def features_cached():
    # Both representations matter. The frame-level arrays are ~17.9 of the
    # 18 GB, so they are the obvious thing to delete to reclaim disk - and
    # checking only the pooled ones would report "cached" and then fail
    # inside the classical stage.
    need = [CACHE / f"{ds}_{sp}_{k}_{rep}.npy"
            for ds, sp in (("asv", "train"), ("asv", "dev"),
                           ("asv", "eval"), ("itw", "all"),
                           ("itwtel", "all"))
            for k in FEATURES
            for rep in ("pooled", "frames")]
    return all(p.exists() for p in need)


def classical_done():
    p = RESULTS / "classical_results.json"
    if not p.exists():
        return False
    import json
    rows = json.load(open(p))
    have = {(r["model"], r["feature"]) for r in rows}
    # All three tiers must be present too, or a project scored only to Tier 2
    # would report itself as finished.
    tiered = all(set(r["tiers"]) >= {"eval", "itw", "itwtel"} for r in rows)
    return tiered and all((m, k) in have
                          for k in FEATURES
                          for m in ("pooled-GMM", "pooled-SVM", "frame-GMM"))


def modern_done():
    p = RESULTS / "modern_results.json"
    if not p.exists():
        return False
    import json
    return set(json.load(open(p))["tiers"]) >= {"eval", "itw", "itwtel"}


# (name, description, [commands], skip-predicate)
STAGES = [
    ("verify", "Check environment, datasets and the mirror vs official protocol",
     [[PY, "-u", str(SRC / "verify_data.py")]],
     lambda: False),

    ("extract", "Extract MFCC / CQCC-20 / CQCC-30, pooled + frame-level",
     [[PY, "-u", str(SRC / "features.py"), "--extract"]],
     features_cached),

    ("classical", "Pooled GMM + SVM (proposal config) and frame-level GMM (baseline)",
     [c for k in FEATURES for c in (
         [PY, "-u", str(SRC / "classical.py"), "--kinds", k, "--skip-frame"],
         [PY, "-u", str(SRC / "classical.py"), "--kinds", k,
          "--skip-svm", "--skip-pooled-gmm"])],
     classical_done),


    ("wav2vec2", "Fine-tune wav2vec2-base, then score all three tiers",
     [[PY, "-u", str(SRC / "wav2vec2.py"), "--epochs", "3",
       "--batch-size", "16", "--accum", "2",
       "--tiers", "eval,itw,itwtel"]],
     modern_done),

    ("analysis", "Per-attack breakdown and McNemar paired tests",
     [[PY, "-u", str(SRC / "analysis.py")]],
     lambda: (RESULTS / "analysis_results.json").exists()),

    ("ablation", "Feature ablation — what each block of the vector contributes",
     [[PY, "-u", str(SRC / "ablation.py")]],
     lambda: (RESULTS / "ablation_results.json").exists()),

    ("embeddings", "t-SNE of the wav2vec2 embeddings on all three tiers",
     [[PY, "-u", str(SRC / "tsne_embeddings.py")]],
     lambda: (RESULTS / "tsne_embeddings.png").exists()),

    ("attention", "Attention patterns on correctly and incorrectly classified clips",
     [[PY, "-u", str(SRC / "attention.py")]],
     lambda: (RESULTS / "attention_results.json").exists()),

    ("report", "Build the HTML results report",
     [[PY, "-u", str(ROOT.parent / "supporting_material" / "make_report.py")]],
     lambda: False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true",
                    help="ignore caches and rerun every stage")
    ap.add_argument("--only", help="comma-separated stage names")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print(f"{'stage':<12s} description")
        for name, desc, _, skip in STAGES:
            mark = "cached" if (not args.fresh and skip()) else ""
            print(f"{name:<12s} {desc}" + (f"   [{mark}]" if mark else ""))
        return 0

    known = {s[0] for s in STAGES}
    wanted = ({s.strip() for s in args.only.split(",")} if args.only else known)
    unknown = wanted - known
    if unknown:
        print(f"unknown stage(s): {', '.join(sorted(unknown))}")
        print(f"choose from: {', '.join(s[0] for s in STAGES)}")
        return 2

    t_all = time.time()
    ran, skipped = [], []
    for name, desc, cmds, skip in STAGES:
        if name not in wanted:
            continue
        if not args.fresh and skip():
            print(f"\n[skip] {name:<12s} {desc}  (already present)")
            skipped.append(name)
            continue

        print(f"\n{'='*74}\n[run ] {name} — {desc}\n{'='*74}", flush=True)
        t0 = time.time()
        for cmd in cmds:
            rc = subprocess.run(cmd, cwd=str(SRC)).returncode
            if rc != 0:
                print(f"\n!! stage '{name}' failed (exit {rc})")
                print("   Stages are independent — fix the cause and re-run")
                print(f"   just this one:  python run_all.py --only {name}")
                return rc
        print(f"[done] {name} in {(time.time()-t0)/60:.1f} min")
        ran.append(name)

    print(f"\n{'='*74}")
    print(f"ran: {', '.join(ran) or 'nothing'}")
    print(f"skipped (cached): {', '.join(skipped) or 'none'}")
    print(f"total {(time.time()-t_all)/60:.1f} min")
    print(f"report -> {ROOT.parent / 'supporting_material' / 'mid_eval_report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
