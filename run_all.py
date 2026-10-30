"""Reproduce the whole project, in order, from a clean checkout.

    python run_all.py              # resume: skip anything already cached
    python run_all.py --fresh      # ignore caches and redo everything
    python run_all.py --list       # show the stages without running them

Each stage runs as its own subprocess. That is deliberate, not incidental:
28 GB of cached features sit in the OS page cache on this machine, and
running the heavy stages inside one long-lived process repeatedly exhausted
RAM partway through. Separate processes release everything between stages.

Expected wall-clock from scratch, on the development machine
(RTX 5060 8 GB, 20 cores, 16 GB RAM):

    verify            ~1 min    environment + dataset checks
    extract          ~35 min    <- the long pole, writes 28 GB
    classical        ~12 min    GMMs and SVMs
    windowing         ~3 min    the 4-second-window control
    wav2vec2         ~45 min    fine-tune, then score both tiers
    analysis          ~8 min    McNemar + feature ablation
    tsne              ~3 min    embedding plot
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

FEATURES = ("mfcc", "cqcc20", "cqcc30", "lfcc")


def features_cached():
    need = [CACHE / f"{ds}_{sp}_{k}_pooled.npy"
            for ds, sp in (("asv", "train"), ("asv", "dev"),
                           ("asv", "eval"), ("itw", "all"))
            for k in FEATURES]
    return all(p.exists() for p in need)


def classical_done():
    p = RESULTS / "classical_results.json"
    if not p.exists():
        return False
    import json
    have = {(r["model"], r["feature"]) for r in json.load(open(p))}
    return all((m, k) in have
               for k in FEATURES
               for m in ("pooled-GMM", "pooled-SVM", "frame-GMM"))


# (name, description, [commands], skip-predicate)
STAGES = [
    ("verify", "Check environment, datasets and the mirror vs official protocol",
     [[PY, "-u", str(SRC / "verify_data.py")]],
     lambda: False),

    ("extract", "Extract MFCC / CQCC-20 / CQCC-30 / LFCC, pooled + frame-level",
     [[PY, "-u", str(SRC / "extract_features.py")]],
     features_cached),

    ("classical", "Pooled GMM + SVM (proposal config) and frame-level GMM (baseline)",
     [c for k in FEATURES for c in (
         [PY, "-u", str(SRC / "train_classical.py"), "--kinds", k, "--skip-frame"],
         [PY, "-u", str(SRC / "train_classical.py"), "--kinds", k,
          "--skip-svm", "--skip-pooled-gmm"])],
     classical_done),

    ("windowing", "Control: 4-second window vs native-length audio",
     [[PY, "-u", str(SRC / "experiment_windowing.py"), "--kind", "cqcc30",
       "--no-extract"]],
     lambda: (RESULTS / "fulllength_check_cqcc30.json").exists()),

    ("wav2vec2", "Fine-tune wav2vec2-base, then score Tier 1 and Tier 2",
     [[PY, "-u", str(SRC / "train_wav2vec2.py"), "--epochs", "3",
       "--batch-size", "16", "--accum", "2"]],
     lambda: (RESULTS / "modern_results.json").exists()),

    ("analysis", "McNemar significance testing and feature ablation",
     [[PY, "-u", str(SRC / "run_analysis.py")]],
     lambda: (RESULTS / "analysis.json").exists()),

    ("tsne", "t-SNE of the fine-tuned wav2vec2 embeddings",
     [[PY, "-u", str(SRC / "experiment_tsne.py")]],
     lambda: (RESULTS / "tsne_embeddings.png").exists()),

    ("report", "Build the HTML results report",
     [[PY, "-u", str(SRC / "make_report.py")]],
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

    wanted = ({s.strip() for s in args.only.split(",")} if args.only
              else {s[0] for s in STAGES})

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
    print(f"report -> {RESULTS/'mid_eval_report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
