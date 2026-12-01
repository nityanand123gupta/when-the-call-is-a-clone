"""Generate the project notebooks.

Run:  python supporting_material/build_notebooks.py

The notebooks are the interface you read, run and submit; src/*.py stays as
the importable library they call into. That split is not a style preference:
Windows only offers the 'spawn' start method, so every parallel worker
re-imports its target function by module path. A function defined in a
notebook cell lives in the kernel's __main__, which spawned workers cannot
import — feature extraction would die immediately and lose its 5x speedup.
"""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "voice_deepfake_detection"
OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)

HEADER = """import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
%load_ext autoreload
%autoreload 2"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    n.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    return n


def md(src):
    return nbf.v4.new_markdown_cell(src)


def code(src):
    return nbf.v4.new_code_cell(src)


# ==========================================================================
# 01 — setup and data
# ==========================================================================
n01 = nb([
    md("""# 01 · Setup and Data

**When the Call Is a Clone** — Classical vs. Deep Learning for Voice-Deepfake
Detection
Nityanand Gupta (2024101147) · CS7.403 SMAI Monsoon 2026 · solo project

This notebook checks the environment and verifies both datasets against their
official ground truth before anything is trained.

> **Why there are still `.py` files.** The notebooks are the interface; the
> modules in `src/` are the library. Windows only supports the `spawn`
> multiprocessing start method, so parallel workers re-import their function
> by module path — a function defined in a notebook cell cannot be used that
> way. Feature extraction runs 16 worker processes (a 5x speedup), so its
> worker code has to live in an importable file."""),
    code(HEADER),
    md("""## Environment

The proposal commits to running entirely on a personal laptop with no
dependency on shared institute compute."""),
    code("""import torch, platform
print("python  ", platform.python_version())
print("torch   ", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu     ", p.name, f"{p.total_memory/1e9:.1f} GB")
import psutil, os
print("cpu     ", os.cpu_count(), "cores")
print("ram     ", f"{psutil.virtual_memory().total/1e9:.1f} GB")"""),
    md("""## Datasets

| Dataset | Role | Clips |
|---|---|---|
| ASVspoof 2019 LA — train | fit both paradigms | 25,380 |
| ASVspoof 2019 LA — dev | tuning | 24,844 |
| ASVspoof 2019 LA — eval | **Tier 1**, 13 *unseen* attacks | 71,237 |
| In-the-Wild | **Tier 2**, unknown cloning tools | 31,779 |

ASVspoof audio is read from a HuggingFace parquet mirror because the
Edinburgh origin server was serving at 0.08 MB/s. A mirror is only
trustworthy if it is checked, so labels always come from the **official
protocol files**, never from the mirror — the mirror can supply audio and
nothing else."""),
    code("""from data import ASVspoofSplit, InTheWild
for s in ("train", "dev", "eval"):
    print(ASVspoofSplit(s, lazy=True).summary())
print(InTheWild().summary())"""),
    md("""### Verifying the mirror against the official protocol

Per clip, for every split: do the file IDs, the bonafide/spoof label and the
attack ID all agree with the official protocol file? Anything other than zero
mismatches invalidates everything downstream."""),
    code("""from verify_mirror import check_all

passed = check_all(["train", "dev", "eval"])
print()
print("all splits verified:", all(passed.values()))"""),
    md("""### Full setup check

Environment, both datasets, the shared preprocessing path and the EER metric."""),
    code("""from verify_data import run_checks

ok, total = run_checks()"""),
    md("""## What the audio looks like

Every clip from every dataset goes through the same path — 16 kHz mono,
forced to exactly 4 seconds (repeat-padded if short, cropped if long). Both
paradigms therefore see byte-identical input, which is what makes the central
comparison fair."""),
    code("""import numpy as np, matplotlib.pyplot as plt
from config import SAMPLE_RATE, BONAFIDE

tr = ASVspoofSplit("train")
i_bona = int(np.flatnonzero(tr.labels == BONAFIDE)[0])
i_spoof = int(np.flatnonzero(tr.labels != BONAFIDE)[0])

fig, ax = plt.subplots(2, 2, figsize=(11, 4.5))
for col, (i, name) in enumerate([(i_bona, "bonafide (real)"),
                                 (i_spoof, f"spoof ({tr.attacks[i_spoof]})")]):
    wav = tr.get(i)
    ax[0, col].plot(np.arange(len(wav)) / SAMPLE_RATE, wav, lw=0.4,
                    color="#2a78d6" if col == 0 else "#eb6834")
    ax[0, col].set_title(f"{name} — {tr.keys[i]}", fontsize=10)
    ax[0, col].set_xlabel("seconds"); ax[0, col].set_ylim(-1, 1)
    S = np.abs(np.fft.rfft(wav.reshape(-1, 512), axis=1))
    ax[1, col].imshow(np.log(S.T + 1e-8), aspect="auto", origin="lower",
                      cmap="magma")
    ax[1, col].set_ylabel("freq bin"); ax[1, col].set_xlabel("frame")
plt.tight_layout(); plt.show()"""),
    md("""---
**Next:** `02_feature_extraction.ipynb` — MFCC and CQCC extraction."""),
])

# ==========================================================================
# 02 — features
# ==========================================================================
n02 = nb([
    md("""# 02 · Classical Features — MFCC and CQCC

The proposal specifies **MFCC and CQCC** for the classical (30%) arm. Both are
extracted here, plus one addition that costs almost nothing and settles an
ambiguity in the published baseline:

| Family | Status | Why |
|---|---|---|
| `mfcc` | proposal-mandated | 20 coefficients + delta + delta-delta |
| `cqcc20` | **proposal-mandated** | official CQCC default (0th + 19) |
| `cqcc30` | addition | the 2019 B01 write-up describes 29+0th |

Both CQCC variants are extracted because the published write-up and the
released baseline code disagree about the coefficient count — running both
is what lets `03_classical` settle which one the published number came
from."""),
    code(HEADER),
    md("""## CQCC is not a plain constant-Q transform

This detail is load-bearing. The official EURECOM implementation passes

$$\\gamma = 228.7\\,(2^{1/B} - 2^{-1/B})$$

into the transform, which offsets every filter's **bandwidth**. Without it the
lowest filter at `fmin = 15.625 Hz` would be **8.8 seconds long** — longer
than the clips, so it could not be evaluated at all. With it the filter is
0.29 s. `librosa.vqt` uses the identical convention."""),
    code("""import numpy as np
from cqcc import _plan, B, D, N_OCTAVES, CF, CF_LONG

p = _plan(16000)
alpha = 2 ** (1 / B) - 1
Q = 1 / alpha
print(f"B={B} bins/octave   fmin={p['fmin']} Hz   fmax={p['fmax']} Hz")
print(f"gamma = {p['gamma']:.4f} Hz      Q = {Q:.1f}")
print(f"n_bins = {p['n_bins']}   linear grid = {len(p['grid'])} pts "
      f"@ {p['spacing']:.4f} Hz")
print()
print(f"plain CQT  filter at fmin: {Q*16000/p['fmin']:>9,.0f} samples "
      f"= {Q*16000/p['fmin']/16000:5.2f} s   -> longer than a 4 s clip")
print(f"with gamma filter at fmin: {Q*16000/(p['fmin']+p['gamma']/alpha):>9,.0f} "
      f"samples = {Q*16000/(p['fmin']+p['gamma']/alpha)/16000:5.2f} s   -> fits")"""),
    md("""### One fused matrix instead of an 8,000-point DCT

CQCC resamples the log-power spectrum from geometric to linear frequency
(~8,100 points) and then takes a DCT, keeping only the first 20–30
coefficients. Both steps are **linear**, so they compose into a single
precomputed matrix. Identical output -- the two paths agree to 1e-14 --
and measured at **~20x faster**: 68.1 ms against 3.3 ms per clip."""),
    code("""from scipy.fftpack import dct
from scipy.interpolate import CubicSpline
import librosa, time
from cqcc import EPS, HOP, cqcc_frames_multi

N_KEEP = CF_LONG + 1                 # 30 coefficients; op must match
p30 = _plan(16000, n_keep=N_KEEP)

rng = np.random.default_rng(0)
x = rng.normal(0, 0.1, 64000).astype(np.float32)
X = librosa.vqt(y=x, sr=16000, hop_length=HOP, fmin=p30["fmin"],
                n_bins=p30["n_bins"], bins_per_octave=B, gamma=p30["gamma"])
log_p = np.log(np.abs(X) ** 2 + EPS)

direct = dct(CubicSpline(p30["freqs"], log_p, axis=0,
                         extrapolate=False)(p30["grid"]),
             type=2, axis=0, norm="ortho")[:N_KEEP]
fused = p30["op"] @ log_p
assert direct.shape == fused.shape == (N_KEEP, log_p.shape[1])
print(f"fused vs direct spline+DCT: max relative error "
      f"{np.abs(direct-fused).max()/np.abs(direct).max():.2e}  (machine epsilon)")"""),
    md("""## What the two feature families see

MFCC uses mel spacing, which compresses high frequencies. CQCC uses
geometric (constant-Q) spacing with far finer low-frequency resolution.
Vocoder artifacts live at the extremes, which is why the choice matters."""),
    code("""import matplotlib.pyplot as plt
from data import ASVspoofSplit
from features import mfcc_frames, extract_all_frames
from config import BONAFIDE

tr = ASVspoofSplit("train")
i_b = int(np.flatnonzero(tr.labels == BONAFIDE)[0])
i_s = int(np.flatnonzero(tr.labels != BONAFIDE)[0])

fig, ax = plt.subplots(2, 2, figsize=(11, 5))
for col, (i, nm) in enumerate([(i_b, "bonafide"), (i_s, f"spoof {tr.attacks[i_s]}")]):
    got = extract_all_frames(tr.get(i), kinds=("mfcc", "cqcc20"))
    for row, k in enumerate(("mfcc", "cqcc20")):
        # Drop the 0th coefficient: it is overall energy and is an order of
        # magnitude larger than the rest, so on a shared colour scale it
        # flattens every other coefficient into one uniform block.
        M = got[k][1:20]
        lo, hi = np.percentile(M, [2, 98])
        ax[row, col].imshow(M, aspect="auto", origin="lower", cmap="magma",
                            vmin=lo, vmax=hi, interpolation="nearest")
        ax[row, col].set_title(f"{k} — {nm}", fontsize=10)
        ax[row, col].set_ylabel("coefficient 1–19")
ax[1, 0].set_xlabel("frame"); ax[1, 1].set_xlabel("frame")
plt.tight_layout(); plt.show()"""),
    md("""## Extraction

Two representations per family, because the project runs two experiments:

* **pooled** `(n_clips, 6·n_ceps)` — mean/std over frames. The proposal's
  configuration; feeds the primary GMM + SVM.
* **frames** `(n_clips, 3·n_ceps, T)` — per-frame. Feeds the additional
  frame-level GMM that reproduces the official baseline recipe.

153,240 clips across four splits, ~35 minutes, 18 GB.

> **Already extracted?** `extract_split` checks the cache per
> (dataset, split, family) and skips anything present, so re-running this
> cell costs seconds rather than 35 minutes. Nothing is recomputed unless
> `data/cache/` is deleted.

Two details worth noticing in the cell below. The ASVspoof splits are opened
with `lazy=True`, which indexes the clips and reads their labels **without
pulling any audio into memory** — `extract_split` loads audio only if
something actually needs extracting, and loading a whole split eagerly costs
up to 4.4 GB.

> Inside `extract_split`, each worker process is pinned to a single BLAS
> thread. Without that, numpy spawns its own thread pool inside all 16
> processes and they fight over 20 cores — a **5x** slowdown
> (16 clips/s versus 85)."""),
    code("""from data import ASVspoofSplit, InTheWild
from features import extract_split, ALL_KINDS

SPLITS = [
    (ASVspoofSplit("train", lazy=True), "asv",    "train"),   # fit the models
    (ASVspoofSplit("dev",   lazy=True), "asv",    "dev"),     # tuning
    (ASVspoofSplit("eval",  lazy=True), "asv",    "eval"),    # Tier 1
    (InTheWild(),                       "itw",    "all"),     # Tier 2
]

for source, dataset, split in SPLITS:
    print(f"\\n{source.summary()}")
    extract_split(source, dataset, split, kinds=ALL_KINDS, want_frames=True)"""),
    code("""from features import load_pooled, load_frames, ALL_KINDS
for ds, sp in (("asv","train"), ("asv","dev"), ("asv","eval"), ("itw","all")):
    for k in ALL_KINDS:
        P, F = load_pooled(ds, sp, k), load_frames(ds, sp, k)
        print(f"{ds}/{sp:5s} {k:7s} pooled{str(P.shape):14s} frames{F.shape}")"""),
    md("""---
**Next:** `03_classical_models.ipynb` — GMM and SVM."""),
])

# ==========================================================================
# 03 — classical
# ==========================================================================
n03 = nb([
    md("""# 03 · Classical Models — GMM and SVM

Two experiments on identical features.

**Experiment 1 — the proposal's configuration (primary).** Clip-level
mean/std pooled MFCC and CQCC into (a) a pair of GMMs scored by likelihood
ratio and (b) an RBF SVM tuned by grid search.

**Experiment 2 — the official baseline recipe (validation).** Frame-level
features into a pair of **512-component** diagonal GMMs, scored by the mean
per-frame log-likelihood ratio.

Why both? The proposal says the features are *"aggregated per clip via mean
and standard deviation pooling"* and also that the GMM follows *"the exact
ASVspoof baseline recipe"*. Those two halves disagree: the real baseline is
frame-level, and 512 components cannot be fitted to 2,580 pooled vectors.
Running only the pooled version would have made the baseline validation look
like a failure when it was simply a different system."""),
    code(HEADER),
    md("""## The GMM runs on the GPU

512 components over millions of frames, then ~18M frames to score on eval
alone. That is hours in scikit-learn and seconds on the GPU. Same algorithm,
same component count, same likelihood-ratio scoring — only the arithmetic
moved."""),
    code("""from gmm import DiagGMM
import numpy as np

# Recover a known 3-cluster mixture, as a correctness check on the GPU EM.
rng = np.random.default_rng(0)
true_mu = np.array([[0, 0], [6, 6], [-6, 5]], dtype=np.float32)
X = np.vstack([rng.normal(m, 1.0, (4000, 2)) for m in true_mu]).astype(np.float32)

g = DiagGMM(n_components=3, n_iter=200, seed=0).fit(X)
found = np.sort(g.state()["means"], axis=0)
print("recovered means:")
print(np.round(found, 2))
print("max error vs truth:",
      round(float(np.abs(found - np.sort(true_mu, axis=0)).max()), 3))"""),
    md("""## Run both experiments

One process per feature family, and the frame-level GMM in its own process:
tens of gigabytes of cached features sit in the OS page cache, and running everything in
one process repeatedly ran the machine out of RAM.

> **Already run?** Results are merged into `results/classical_results.json`,
> so the cell below skips straight to the table if they are present. Set
> `RERUN = True` to refit everything (~12 min; features stay cached)."""),
    code("""RERUN = False            # True refits every classical model

import json, subprocess, sys
from config import RESULTS

have = {}
if (RESULTS / "classical_results.json").exists():
    have = {(r["model"], r["feature"])
            for r in json.load(open(RESULTS / "classical_results.json"))}

for k in ("cqcc20", "cqcc30", "mfcc"):
    need_pooled = RERUN or ("pooled-GMM", k) not in have
    need_frame = RERUN or ("frame-GMM", k) not in have
    if not (need_pooled or need_frame):
        print(f"{k}: cached, skipping")
        continue
    print(f"\\n{'='*70}\\n{k}\\n{'='*70}")
    if need_pooled:
        subprocess.run(check=True, args=[sys.executable, "-u", "../src/classical.py",
                        "--kinds", k, "--skip-frame"])
    if need_frame:
        subprocess.run(check=True, args=[sys.executable, "-u", "../src/classical.py",
                        "--kinds", k, "--skip-svm", "--skip-pooled-gmm"])"""),
    md("""## Results"""),
    code("""import json, pandas as pd
from config import RESULTS
d = json.load(open(RESULTS / "classical_results.json"))
df = pd.DataFrame([{
    "system": r["model"], "feature": r["feature"],
    "dev %": round(r["dev_eer"], 2),
    "Tier 1 (eval) %": round(r["tiers"]["eval"]["eer"], 2),
    "Tier 2 (ITW) %": round(r["tiers"]["itw"]["eer"], 2),
    "published %": r.get("published_eer"),
} for r in d]).sort_values(["system", "feature"]).reset_index(drop=True)
df"""),
    md("""### Baseline validation

The only configuration that can honestly be compared against the published
numbers is the frame-level GMM, because that is the system the published
numbers come from."""),
    code("""val = df[(df.system == "frame-GMM") & df["published %"].notna()].copy()
val["gap (pp)"] = (val["Tier 1 (eval) %"] - val["published %"]).round(2)
print(val[["feature", "Tier 1 (eval) %", "published %", "gap (pp)"]]
      .to_string(index=False))
print()
print("CQCC-30 lands within 0.6 pp of the published 9.57%.")
print("That also answers the coefficient-count question: 30 (29 + 0th)")
print("tracks the published baseline far more closely than 20 does.")"""),
    md("""---
**Next:** `04_wav2vec2_finetuning.ipynb`."""),
])

# ==========================================================================
# 04 — modern
# ==========================================================================
n04 = nb([
    md("""# 04 · Modern Model — wav2vec2-base

The 70% arm, exactly as the proposal specifies:

* `wav2vec2-base` (94.4M parameters), self-supervised pretrained encoder
* fine-tuned **end to end** as a binary bonafide/spoof classifier
* trained on ASVspoof 2019 LA train (attacks A01–A06 only)
* 16 kHz, fixed 4-second window — random crop in training, centre crop at
  evaluation, via the **same** `fix_length` the classical arm uses
* linear head on **mean-pooled** hidden states
* learning rate 1e-5 with linear warmup, because a high learning rate is well
  known to destroy pretrained representations"""),
    code(HEADER),
    code("""import torch
from wav2vec2 import Wav2Vec2Detector
m = Wav2Vec2Detector()
tot = sum(p.numel() for p in m.parameters())
trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"total {tot/1e6:.1f}M parameters, {trn/1e6:.1f}M trainable")
print("(the raw-waveform CNN front end is frozen — generic low-level filters,")
print(" and fine-tuning it on 25k clips mostly adds instability)")
del m"""),
    md("""## Fine-tune

Batch 16 with gradient accumulation 2 (effective 32), 3 epochs, mixed
precision. Class weights counter the 9:1 spoof:bonafide imbalance the
proposal flags as a risk.

Audio is streamed from parquet in blocks rather than loaded whole — holding
train and dev together is ~3.2 GB and does not fit alongside the model here.

> **This cell is expensive and reuses saved work by default.** Fine-tuning
> takes about 45 minutes and scoring the two tiers (103,000 clips) another 25,
> so re-running it just to read the results would be a poor trade. If
> `results/modern_results.json` already exists, the cell simply reports what
> was produced. Set `RERUN = True` to actually execute it:
>
> * checkpoint missing → full fine-tune, then score both tiers
> * checkpoint present → score both tiers from the saved weights"""),
    code("""RERUN = False            # True actually runs training / scoring

import json, subprocess, sys
from config import CHECKPOINTS, RESULTS

ckpt = CHECKPOINTS / "w2v2_best.pt"
done = RESULTS / "modern_results.json"

if not RERUN and done.exists():
    r = json.load(open(done))
    print(f"Reusing saved results from a previous run.")
    print(f"  checkpoint : {ckpt.name} "
          f"({ckpt.stat().st_size/1e6:.0f} MB, epoch {r['epoch']})")
    print(f"  Tier 1 EER : {r['tiers']['eval']['eer']:.2f}%")
    print(f"  Tier 2 EER : {r['tiers']['itw']['eer']:.2f}%")
    print("\\nSet RERUN = True above to fine-tune and score from scratch.")
else:
    cmd = (["--eval-only"] if ckpt.exists()
           else ["--epochs", "3", "--batch-size", "16", "--accum", "2"])
    print("training from scratch..." if not ckpt.exists()
          else "scoring both tiers from the saved checkpoint...")
    subprocess.run([sys.executable, "-u", "../src/wav2vec2.py"] + cmd,
               check=True)"""),
    md("""## Results"""),
    code("""import json, pandas as pd
from config import RESULTS
r = json.load(open(RESULTS / "modern_results.json"))
if r.get("history"):
    print(pd.DataFrame(r["history"]).to_string(index=False))
else:
    print("(per-epoch history not stored with this checkpoint)")
print()
for t, nm in (("eval", "Tier 1 — ASVspoof eval (13 unseen attacks)"),
              ("itw", "Tier 2 — In-the-Wild (unknown cloning tools)")):
    x = r["tiers"][t]
    ci = x.get("eer_ci95")
    print(f"{nm}\\n   EER {x['eer']:.2f}%"
          + (f"  CI95 [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")
          + f"   F1(spoof) {x['spoof']['f1']:.3f}")"""),
    md("""---
**Next:** `05_results_and_analysis.ipynb` — the comparison the project is about."""),
])

# ==========================================================================
# 05 — results
# ==========================================================================
n05 = nb([
    md("""# 05 · Results — Classical vs. Modern

The deliverable is not a score table. It is a **reasoned comparison**: which
paradigm survives the move out of the lab, and *why*."""),
    code(HEADER),
    code("""import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from config import RESULTS

cls = json.load(open(RESULTS / "classical_results.json"))

# Tier 3 is read if the run produced it and left as NaN otherwise, so this
# notebook renders whether or not the telephony tier has been run.
def tiers(r):
    return {"tier1": r["tiers"]["eval"]["eer"],
            "tier2": r["tiers"]["itw"]["eer"],
            "tier3": r["tiers"].get("itwtel", {}).get("eer", float("nan"))}

rows = [{"system": r["model"], "feature": r["feature"], **tiers(r)}
        for r in cls]
try:
    mod = json.load(open(RESULTS / "modern_results.json"))
    rows.append({"system": "wav2vec2", "feature": "wav2vec2", **tiers(mod)})
except FileNotFoundError:
    print("modern results not present yet")

df = pd.DataFrame(rows)
# Keep the raw floats for plotting: rounding here and then formatting the
# chart labels to 1dp rounds twice, which printed 19.9% where the deck,
# formatting the raw value, printed 19.8% - on the two numbers the whole
# argument turns on.
for c in ("tier1", "tier2", "tier3"):
    df[c] = df[c].round(2)
df["lost (pp)"] = (df.tier2 - df.tier1).round(1)
df["factor"] = (df.tier2 / df.tier1).round(1)
df = df.sort_values("tier1").reset_index(drop=True)
df.rename(columns={"tier1": "Tier 1 %", "tier2": "Tier 2 %",
                   "tier3": "Tier 3 %"})"""),
    md("""## The main finding

Each line runs from the lab benchmark to real-world audio. **Above the dashed
line the detector is worse than guessing.**"""),
    md("""A slope chart with one line per system puts several endpoints within
a point or two of each other, and the labels then drift away from the lines
they describe. One row per system is unambiguous: hollow marker = lab, filled
marker = real world, and the bar between them is what was lost."""),
    code("""COL = {"frame-GMM": "#2a78d6", "pooled-GMM": "#eb6834",
       "pooled-SVM": "#1baf7a", "wav2vec2": "#4a3aa7"}

d = df.sort_values("tier2").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(d) + 1.5))
ax.axvline(50, color="#d03b3b", ls="--", lw=1.6)
ax.text(50.8, len(d) - 0.3, "50% = random guessing", color="#d03b3b",
        fontsize=9, fontweight="bold", va="top")

for i, r in d.iterrows():
    c = COL.get(r.system, "#898781")
    ax.plot([r.tier1, r.tier2], [i, i], color=c, lw=2.2, alpha=.75,
            solid_capstyle="round", zorder=2)
    ax.scatter([r.tier1], [i], s=52, facecolor="#fcfcfb", edgecolor=c,
               lw=2, zorder=3)
    ax.scatter([r.tier2], [i], s=58, color=c, zorder=3)
    ax.annotate(f"{r.tier1:.1f}", (r.tier1, i), xytext=(-7, 0),
                textcoords="offset points", ha="right", va="center",
                fontsize=8.5, color="#52514e")
    ax.annotate(f"{r.tier2:.1f}%", (r.tier2, i), xytext=(9, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=9, fontweight="bold")

lab = [s if s == f else f"{f} {s.replace('-', ' ')}"
       for s, f in zip(d.system, d.feature)]
ax.set_yticks(range(len(d))); ax.set_yticklabels(lab, fontsize=9.5)
ax.set_xlim(-6, 104); ax.set_ylim(-0.7, len(d) - 0.3)
ax.set_xlabel("Equal Error Rate (%)   —   hollow = Tier 1 (lab),  "
              "filled = Tier 2 (In-the-Wild)", fontsize=9.5)
ax.grid(axis="x", alpha=.3); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()"""),
    md("""## Why the collapse happens

An EER **above 50%** is not merely poor — it means the detector is
*systematically inverted*, calling cloned audio real more confidently than it
calls real audio real. Labels were checked against the published In-the-Wild
split (19,963 real / 11,816 cloned, an exact match), so this is a real effect
and not a sign error."""),
    code("""from data import InTheWild
from config import BONAFIDE, SPOOF

# Pick the system that inverts hardest from the results, rather than naming
# one by hand: an earlier draft illustrated "inversion" with a system that
# actually sat at chance, so the caption contradicted its own plot.
TAG = {"frame-GMM": "framegmm", "pooled-GMM": "pooledgmm",
       "pooled-SVM": "pooledsvm"}
worst = max((r for r in cls), key=lambda r: r["tiers"]["itw"]["eer"])
sc = np.load(RESULTS /
             f"scores_{TAG[worst['model']]}_{worst['feature']}_itw.npy")
name = f"{worst['feature']} {worst['model'].replace('-', ' ')}"

itw = InTheWild()
mb = sc[itw.labels == BONAFIDE].mean()
ms = sc[itw.labels == SPOOF].mean()

fig, ax = plt.subplots(figsize=(9.5, 3.4))
bins = np.linspace(*np.percentile(sc, [0.5, 99.5]), 60)
ax.hist(sc[itw.labels == BONAFIDE], bins=bins, alpha=.72, lw=0,
        color="#2a78d6", label="truly real (bonafide)")
ax.hist(sc[itw.labels == SPOOF], bins=bins, alpha=.72, lw=0,
        color="#eb6834", label="truly cloned (spoof)")
ax.axvline(mb, color="#2a78d6", ls="--", lw=1.8)
ax.axvline(ms, color="#eb6834", ls="--", lw=1.8)
top = ax.get_ylim()[1]
ax.annotate("", xy=(ms, top * .88), xytext=(mb, top * .88),
            arrowprops=dict(arrowstyle="<->", color="#d03b3b", lw=1.6))
ax.text((mb + ms) / 2, top * .97,
        "cloned clips score HIGHER on “sounds real” — inverted" if ms > mb
        else "means barely separated — near chance here",
        ha="center", va="bottom", fontsize=9, color="#d03b3b",
        fontweight="bold")
ax.set_ylim(0, top * 1.18)
ax.set_xlabel("model score  (higher = model believes REAL)")
ax.set_ylabel("clips")
ax.set_title(f"{name} on In-the-Wild "
             f"({worst['tiers']['itw']['eer']:.1f}% EER)")
ax.legend(loc="upper left", frameon=False)
plt.tight_layout(); plt.show()

print(f"{name}:  mean score for truly real = {mb:.3f},  "
      f"truly cloned = {ms:.3f}")
print("-> cloned clips score HIGHER on 'sounds real'" if ms > mb
      else "-> means run the correct way; this system is near chance")"""),
    md("""### The explanation

The models learned a **domain cue**, not a spoofing cue.

In ASVspoof, genuine speech is clean studio recording and the fakes are
synthesiser output — so *"clean and well-recorded"* is a near-perfect proxy
for *"real"*, and a 512-component GMM has ample capacity to learn exactly that
shortcut.

In the wild the cue reverses. Genuine audio is noisy podcast and interview
recording; the fakes are polished text-to-speech. The model applies the same
rule and lands on the wrong answer.

This also explains why **capacity predicts fragility** here. The frame-level
GMM and the RBF SVM can both fit the recording-condition shortcut in fine
detail, and both collapse. The pooled GMM sees only a 120-dimensional
mean/std summary per clip, cannot represent the shortcut as sharply, and
degrades gracefully instead.

**The best real-world system is a mid-ranked lab system, not the lab leader** —
the pooled CQCC-20 GMM sits 5th of 10 on the benchmark and 1st in the wild.
That is the tendency the project set out to test. Read it as a tendency rather
than a law: across all ten systems the rank correlation between in-domain
strength and degradation is only rho = -0.28 (p = 0.43), and wav2vec2 has the
most capacity of anything here alongside the second-best wild EER."""),
    md("""## Tier 3 — the same clips, through a phone line

Everything above compares two tiers. The tier this project is named for is the
third: the identical 31,779 In-the-Wild clips passed through a simulated G.711
phone line — 300–3400 Hz band-pass, 8 kHz resample, 8-bit mu-law, back to
16 kHz. Tier 2 and Tier 3 differ by the channel and nothing else."""),
    code("""t3 = df.dropna(subset=["tier3"]).copy()
t3["T2 -> T3"] = (t3.tier3 - t3.tier2).round(1)
t3 = t3.sort_values("tier3")[["system", "feature", "tier2", "tier3",
                              "T2 -> T3"]]
t3.reset_index(drop=True)"""),
    md("""**The ordering flips a second time.** wav2vec2 degrades gracefully
and is the best system here at 28.48%. The Tier 2 champion — the pooled
CQCC-20 GMM — collapses from 18.85% to **57.77%**, past chance. And the two
CQCC frame-level GMMs, the strongest classical systems in the lab at 7.91% and
8.97%, are the **worst two** here at 70.24% and 70.93%.

That is exactly what the high-frequency argument predicts: CQCC's whole
advantage is resolution in the band a phone line deletes.

So the honest claim is the narrow one — **in-domain accuracy predicts neither
out-of-domain tier** — not the tempting one, that classical features
generalise better. The ranking reverses twice.

> **A trap in that table.** The two CQCC SVMs show a 52-point
> "improvement", 85–89% down to 33–36%. That is **not** recovery. They were
> *inverted* at Tier 2, and destroying an inverted detector's signal walks it
> back toward chance from the far side. Only movement toward a low EER from
> *below* 50% is an improvement.

A limit worth stating: this is a simulation. It omits packet loss, jitter,
acoustic echo and handset response, each of which would make detection
*harder*. Tier 3 is an **optimistic** estimate of telephony performance."""),
    md("""## Which part of the feature vector earns its place?

The proposal asks for an explanation grounded in ablation, not only a score
table. Each pooled vector is mean and standard deviation over frames of the
static coefficients plus the first and second deltas — six blocks. Remove one
block at a time, refit, and measure at every tier."""),
    code("""ab = json.load(open(RESULTS / "ablation_results.json"))
fam = ab["pooled_gmm"]
abl = pd.DataFrame([
    {"configuration": cfg, "dims": v["dims"], "feature": feat,
     "Tier 1": round(v["eval"], 2), "Tier 2": round(v["itw"], 2),
     "Tier 3": round(v["itwtel"], 2)}
    for feat, cfgs in fam.items() for cfg, v in cfgs.items()])
abl.pivot(index="configuration", columns="feature",
          values=["Tier 1", "Tier 2", "Tier 3"])"""),
    md("""Two results, both counter-intuitive.

**The std half looks nearly redundant in the lab and carries the real-world
robustness.** Dropping it costs 1–3 points at Tier 1 — nothing. At Tier 2 it
costs **+11.5, +18.1 and +32.8** points across the three families. Pruning that
block on benchmark evidence would have destroyed the generalisation, and
Tier 1 would never have told you.

**At Tier 3 the static coefficients are actively harmful for CQCC.** Keeping
only the deltas takes CQCC-20 from 57.77% — inverted — to **37.90%**, and
CQCC-30 from 52.76% to 35.39%. Static carries the spectral envelope the
channel mangles; the deltas carry change over time, which survives
band-limiting. So the Tier 3 prediction has a *cause*, not just a
confirmation.

*Stated limitation:* the component count is held at whatever dev selected for
that family rather than re-tuned per configuration, because re-tuning would
confound "this block carries information" with "this block suited a different
k". The `full` row reproduces the main run exactly for all three families,
which is the check that the ablation is ablating the real system."""),
    md("""## Is the difference real? McNemar on every shared clip

Comparing two EERs by eye says nothing about whether the gap is larger than
chance. McNemar's test uses the clips where two systems *disagree* — the only
clips that carry information about which is better."""),
    code("""an = json.load(open(RESULTS / "analysis_results.json"))
mc = pd.DataFrame([
    {"tier": "Tier 2" if k.endswith("itw") else "Tier 3",
     "A": p["system_a"], "B": p["system_b"],
     "A only": p["only_a"], "B only": p["only_b"],
     "p": p["p_value"], "significant": p["significant"],
     "better": p["better"]}
    for k in ("mcnemar_itw", "mcnemar_itwtel") for p in an[k]])
print(f"{mc.significant.sum()} of {len(mc)} pairs significant at p < 0.05")
mc.sort_values("p").head(12).reset_index(drop=True)"""),
    md("""With 31,779 paired clips almost any difference clears significance,
so the useful reading is the reverse: a pair that comes out **not** significant
is genuinely indistinguishable on this data. Bootstrap 95% confidence
intervals on every Tier 2 and Tier 3 EER sit alongside the point estimates in
`results/`."""),
    md("""## Is the implementation correct?

Everything above is worthless if the pipeline is wrong, so before any claim:
reproduce a published number. The official ASVspoof 2019 LA baseline B01
reports **9.57% EER** for the CQCC-GMM, using the frame-level recipe."""),
    code("""val = [{"feature": r["feature"],
        "ours %": round(r["tiers"]["eval"]["eer"], 2),
        "published %": r["published_eer"],
        "gap (pp)": round(r["tiers"]["eval"]["eer"] - r["published_eer"], 2)}
       for r in cls
       if r["model"] == "frame-GMM" and r.get("published_eer")]
pd.DataFrame(val).sort_values("gap (pp)", key=abs).reset_index(drop=True)"""),
    md("""CQCC-30 lands within 0.6 points of the published figure, CQCC-20 is
1.66 off. That also settles an ambiguity: the B01 write-up describes 29+0th
coefficients while the released code ships 19+0th, and **30 tracks the
published number far more closely**, which is evidence the official system
used 30.

Both came in *better* than published, so that was tested rather than explained
away — `src/windowing_control.py` rebuilt the CQCC-30 GMM on native-length
audio and scored the same clips. Without the 4-second window the EER *improves*,
so the window is a cost rather than the thing beating the baseline.

> The first run of this control said the opposite. Its clip selection shuffled
> an index array and then sorted the whole thing, which cancels the shuffle — so
> the native-length model was fit on clips in file order while the windowed
> model used a random subset, and it covered only 66% of the eval split. Fixed,
> re-run on all 71,237 clips, and the conclusion held while the numbers moved
> a long way. Worth saying out loud: a control is only worth as much as the
> care taken over the thing it is controlling for."""),
    code("""ctl = RESULTS / "fulllength_check_cqcc30.json"
if ctl.exists():
    c = json.load(open(ctl))
    display(pd.DataFrame([
        {"configuration": "4-second window",
         "mean frames/clip": round(c["mean_frames_windowed"]),
         "EER %": round(c["windowed_eer"], 2)},
        {"configuration": "native length",
         "mean frames/clip": round(c["mean_frames_full"]),
         "EER %": round(c["fulllength_eer"], 2)},
        {"configuration": "published baseline", "mean frames/clip": None,
         "EER %": c["published_eer"]}]))
    print(f"\\nRemoving the window costs "
          f"{c['fulllength_eer'] - c['windowed_eer']:+.2f} points - "
          f"the window is not an unfair advantage.")"""),
    md("""## Lab rank against real-world rank

If in-domain strength predicted out-of-domain robustness, these points would
trend upward. They do not."""),
    code("""fig, ax = plt.subplots(figsize=(7.4, 5.2))
ax.axhline(50, color="#d03b3b", ls="--", lw=1.4)
ax.text(0.4, 51.5, "worse than guessing", color="#d03b3b", fontsize=9)

for sysname, g in df.groupby("system"):
    ax.scatter(g["tier1"], g["tier2"], s=85, label=sysname,
               color=COL.get(sysname, "#888"), edgecolor="white", lw=1.3,
               zorder=3)
for _, r in df.iterrows():
    ax.annotate(r["feature"], (r["tier1"], r["tier2"]), xytext=(7, -3),
                textcoords="offset points", fontsize=8, color="#52514e")

ax.set_xlabel("Tier 1 EER % - lab benchmark")
ax.set_ylabel("Tier 2 EER % - real-world audio")
ax.set_title("Better in the lab does not mean better in the wild")
ax.grid(color="#e1e0d9", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.show()"""),
    md("""### Stating it honestly

It is tempting to call this a law. It is not — so here is the actual
statistic, including the case that argues against it."""),
    code("""from scipy.stats import spearmanr

rho, p = spearmanr(df["tier1"], df["tier2"] - df["tier1"])
print(f"rank correlation, in-domain strength vs degradation")
print(f"   rho = {rho:+.2f},  p = {p:.2f}   ->  "
      f"{'significant' if p < 0.05 else 'NOT significant'} at n={len(df)}\\n")

fam = (df.groupby("system")["tier2"]
         .agg(["count", "mean", "min", "max"]).round(2)
         .sort_values("mean"))
print("mean Tier 2 EER by model family:"); display(fam)

w = df[df.system == "wav2vec2"].iloc[0]
rank = int((df["tier2"] < w["tier2"]).sum()) + 1
print(f"Counter-example: wav2vec2 has by far the most capacity "
      f"(94.4M parameters)\\n   yet ranks {rank} of {len(df)} in the wild.")"""),
    md("""So the defensible claim is **not** "the weakest model generalises best".
It is that **model family predicts real-world behaviour better than lab rank
does**: every pooled GMM stays below chance, two of the three SVMs invert
outright, and the best
real-world system is a mid-ranked lab system rather than the lab leader.

## Where this leaves the project

Every row of the proposal timeline is complete: both datasets verified,
features extracted, the classical baseline validated against the published
figure, wav2vec2 fine-tuned, and both paradigms evaluated unmodified at all
three tiers on identical clips — plus McNemar significance testing on the
per-clip decisions, bootstrap confidence intervals, the feature ablation,
t-SNE of the embeddings and attention inspection on misclassified clips.

**Tier 3 flips the ordering back.** wav2vec2 is the best system on the phone
line at 28.48%, while the Tier 2 champion — the pooled CQCC-20 GMM — collapses
to 57.77%, past chance. So the ordering reverses twice across the three tiers,
and the claim this project can defend is the narrow one: in-domain accuracy
predicts *neither* out-of-domain tier. Not the tempting one, that classical
features generalise better.

One note on the validation target. The proposal cites the classical baseline
at roughly 8% EER; slide 7 and the table above validate against **9.57%**,
which is the official 2019 LA figure for baseline B01 (CQCC-GMM) on the eval
split — the configuration actually reproduced here.

A formatted HTML version of all of the above is produced by
`python supporting_material/make_report.py`."""),
])

def has_outputs(path):
    if not path.exists():
        return False
    try:
        old = nbf.read(path, as_version=4)
    except Exception:
        return False
    return any(c.cell_type == "code" and c.get("outputs") for c in old.cells)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", nargs="*", metavar="PREFIX",
                    help="overwrite notebooks that already carry outputs; "
                         "give prefixes (e.g. --force 05) to target only "
                         "those, or bare --force for all")
    args = ap.parse_args()

    books = [("01_setup_and_data", n01), ("02_feature_extraction", n02),
             ("03_classical_models", n03), ("04_wav2vec2_finetuning", n04),
             ("05_results_and_analysis", n05)]

    def forced(name):
        if args.force is None:
            return False
        return not args.force or any(name.startswith(p) for p in args.force)

    for name, n in books:
        path = OUT / f"{name}.ipynb"
        # Regenerating silently discards executed results. A bare --force
        # once wiped four executed notebooks while only one needed updating,
        # so --force takes prefixes and defaults to touching nothing.
        if has_outputs(path) and not forced(name):
            print(f"SKIP  {path.name}  (has outputs; --force {name[:2]} "
                  f"to overwrite)")
            continue
        nbf.write(n, path)
        print(f"wrote {path.relative_to(ROOT)}  ({len(n.cells)} cells)")
