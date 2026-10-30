"""One-shot setup check — run this before trusting any training run.

    python src/verify_data.py

Confirms the environment, both datasets, the label ground truth, and that a
clip from each dataset survives the shared preprocessing path. Exits non-zero
if anything is off, so it can be used as a gate in a longer script.
"""
import sys
import csv
import collections

import numpy as np
import soundfile as sf

from config import (PARQUET, PROTOCOL, ITW_ROOT, ITW_META, SAMPLE_RATE,
                    CLIP_SAMPLES, BONAFIDE, SPOOF)

# Published reference figures.
#   ASVspoof 2019 LA: Todisco et al., Interspeech 2019
#   In-the-Wild:      Muller et al., Interspeech 2022
ASV_EXPECT = {
    "train": dict(n=25380, bona=2580, spoof=22800, attacks=6),
    "dev":   dict(n=24844, bona=2548, spoof=22296, attacks=6),
    "eval":  dict(n=71237, bona=7355, spoof=63882, attacks=13),
}
ITW_EXPECT = dict(n=31779, bona=19963, spoof=11816, hours_bona=20.8, hours_spoof=17.2)

def run_checks():
    """Run every setup check. Returns (passed, total) and prints a report.

    Written as a function rather than module-level script code so a notebook
    can call it and show the output inline, instead of shelling out and
    hiding the work behind a subprocess.
    """
    checks = []

    def record(ok, label, detail=""):
        checks.append(ok)
        print(f"[{'OK  ' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


    print("=" * 72)
    print("ENVIRONMENT")
    print("=" * 72)
    try:
        import torch
        record(torch.cuda.is_available(), "CUDA available",
               f"torch {torch.__version__}, "
               f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'}")
        if torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            record(vram >= 7.0, "GPU VRAM", f"{vram:.1f} GB (need ~3 GB for wav2vec2-base)")
    except ImportError:
        record(False, "PyTorch installed")

    for mod in ("transformers", "librosa", "sklearn", "pyarrow", "soundfile", "scipy"):
        try:
            m = __import__(mod)
            record(True, f"{mod}", getattr(m, "__version__", "?"))
        except ImportError:
            record(False, f"{mod} installed")

    print()
    print("=" * 72)
    print("ASVSPOOF 2019 LA  (audio: HF parquet mirror, labels: official protocol)")
    print("=" * 72)
    for split, exp in ASV_EXPECT.items():
        if not PARQUET[split].exists():
            record(False, f"{split}: parquet file missing", str(PARQUET[split]))
            continue
        if not PROTOCOL[split].exists():
            record(False, f"{split}: protocol file missing")
            continue

        proto = {}
        with open(PROTOCOL[split]) as f:
            for line in f:
                p = line.split()
                if len(p) >= 5:
                    proto[p[1]] = (SPOOF if p[4] == "spoof" else BONAFIDE, p[3])
        n_bona = sum(1 for v in proto.values() if v[0] == BONAFIDE)
        n_spoof = len(proto) - n_bona
        atks = {v[1] for v in proto.values() if v[0] == SPOOF}

        ok = (len(proto) == exp["n"] and n_bona == exp["bona"]
              and n_spoof == exp["spoof"] and len(atks) == exp["attacks"])
        record(ok, f"{split:5s} protocol",
               f"{len(proto)} clips = {n_bona} bonafide + {n_spoof} spoof, "
               f"{len(atks)} attacks {sorted(atks)}")

    print("\n  (per-file parquet/protocol agreement is checked by verify_mirror.py)")

    print()
    print("=" * 72)
    print("IN-THE-WILD  (Tier 2)")
    print("=" * 72)
    if not ITW_META.exists():
        record(False, "meta.csv missing — zip not extracted?", str(ITW_META))
    else:
        rows = list(csv.DictReader(open(ITW_META, newline="", encoding="utf-8")))
        lab = collections.Counter(r["label"] for r in rows)
        record(len(rows) == ITW_EXPECT["n"], "clip count",
               f"{len(rows)} (expect {ITW_EXPECT['n']})")
        record(lab["bona-fide"] == ITW_EXPECT["bona"] and lab["spoof"] == ITW_EXPECT["spoof"],
               "label split",
               f"{lab['bona-fide']} bona-fide / {lab['spoof']} spoof")

        sample = rows[::200]
        missing = [r["file"] for r in sample if not (ITW_ROOT / r["file"]).exists()]
        record(not missing, f"audio files present (sampled {len(sample)})",
               f"{len(missing)} missing")

    print()
    print("=" * 72)
    print("PREPROCESSING PATH  (both models consume audio through this)")
    print("=" * 72)
    try:
        from data import ASVspoofSplit, InTheWild

        d = ASVspoofSplit("train")
        w = d.get(0)
        record(w.shape == (CLIP_SAMPLES,) and w.dtype == np.float32 and np.isfinite(w).all(),
               "ASVspoof clip -> fixed window",
               f"{d.keys[0]} -> {w.shape} {w.dtype}, range [{w.min():.2f}, {w.max():.2f}]")

        # repeat-padding and centre-cropping must both land on exactly 4 s
        from data import fix_length
        short = fix_length(np.ones(1000, dtype=np.float32))
        long = fix_length(np.ones(200000, dtype=np.float32))
        record(len(short) == CLIP_SAMPLES and len(long) == CLIP_SAMPLES,
               "pad/crop to exactly 4 s", f"{len(short)} and {len(long)} samples")

        # eval opened lazily must not try to hold 4.4 GB of bytes
        ev = ASVspoofSplit("eval", lazy=True)
        record(len(ev) == ASV_EXPECT["eval"]["n"], "eval split opens lazily",
               f"{len(ev)} clips indexed without loading audio")

        itw = InTheWild()
        w2 = itw.get(0)
        record(w2.shape == (CLIP_SAMPLES,) and np.isfinite(w2).all(),
               "In-the-Wild clip -> fixed window",
               f"{itw.keys[0]} -> {w2.shape}")

        record(len(itw) == ITW_EXPECT["n"], "In-the-Wild indexed", itw.summary())
    except Exception as e:
        record(False, f"preprocessing path raised {type(e).__name__}", str(e))

    print()
    print("=" * 72)
    print("METRIC")
    print("=" * 72)
    try:
        from metrics import compute_eer
        e_sep, _ = compute_eer(np.r_[np.ones(100) * 5, np.zeros(100)],
                               np.r_[np.zeros(100, int), np.ones(100, int)])
        rng = np.random.default_rng(0)
        e_rand, _ = compute_eer(rng.normal(size=4000), rng.integers(0, 2, 4000))
        record(e_sep == 0.0 and 0.45 < e_rand < 0.55, "EER sanity",
               f"separable={e_sep:.4f} (want 0), random={e_rand:.4f} (want ~0.5)")
    except Exception as e:
        record(False, f"EER check raised {type(e).__name__}", str(e))

    print()

    print()
    print("=" * 72)
    passed, total = sum(checks), len(checks)
    print(f"{passed}/{total} checks passed — "
          + ("SETUP READY" if passed == total else "SETUP INCOMPLETE"))
    print("=" * 72)
    return passed, total


if __name__ == "__main__":
    ok, n = run_checks()
    sys.exit(0 if ok == n else 1)
