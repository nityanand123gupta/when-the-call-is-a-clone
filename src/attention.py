"""Attention-pattern inspection on misclassified clips.

The proposal commits to "attention-pattern inspection on misclassified clips".
This measures two things per transformer layer and compares clips the model got
right against clips it got wrong, on each tier:

1. **Attention entropy**, normalised to [0, 1] by dividing by log(T).
   1.0 means a head spreads its attention evenly over every frame; 0 means it
   puts everything on one frame. The question is whether the model is less
   certain *where to look* on the clips it gets wrong.

2. **Where the attention mass sits in time**, as a profile over ten equal
   bins across the clip. Clips shorter than 4 s are repeat-padded, so a model
   leaning on the repeat seam would be reading an artifact this pipeline
   created rather than anything about the speech. Worth checking explicitly.

What this can and cannot show, stated plainly: attention is not an explanation.
A head attending somewhere does not prove the decision was made from there, and
these numbers are descriptive. They are reported as a measurement of the
model's internal behaviour, not as evidence for a causal claim.

Misclassification is defined at each tier's own equal-error threshold, taken
from the saved results so it matches the reported EER exactly.

    python attention.py                 # all tiers, 120 clips per group
    python attention.py --n 40 --tiers eval,itw
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                     # noqa: E402
import json                                                    # noqa: E402
import time                                                    # noqa: E402
import argparse                                                # noqa: E402
import warnings                                                # noqa: E402

import numpy as np                                             # noqa: E402
import torch                                                   # noqa: E402
import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

from config import (RESULTS, CHECKPOINTS, SEED,                # noqa: E402
                    BONAFIDE, SPOOF)
from data import (ASVspoofSplit, InTheWild, InTheWildTelephony,  # noqa: E402
                  fix_length)
from wav2vec2 import Wav2Vec2Detector                          # noqa: E402

warnings.filterwarnings("ignore")

TIER_NAME = {"eval": "Tier 1 — lab", "itw": "Tier 2 — wild",
             "itwtel": "Tier 3 — phone line"}
N_BINS = 10
C_OK, C_BAD = "#2a78d6", "#eb6834"


def sources(tier):
    if tier == "eval":
        return ASVspoofSplit("eval", lazy=True)
    return InTheWild() if tier == "itw" else InTheWildTelephony()


@torch.no_grad()
def attention_stats(model, source, indices, device, batch=8):
    """Per-layer normalised entropy and temporal mass profile.

    Reads through source.read(i) so a dataset that degrades audio on read
    (Tier 3) is actually honoured — the same bypass that once made Tier 3
    silently identical to Tier 2.
    """
    ent_sum = None
    prof_sum = None
    n_done = 0
    for s in range(0, len(indices), batch):
        idx = indices[s:s + batch]
        wavs = [fix_length(source.read(int(i))) for i in idx]
        x = torch.from_numpy(np.stack(wavs)).to(device)
        out = model.encoder(x, output_attentions=True)
        # tuple of L tensors, each (B, heads, T, T)
        atts = out.attentions
        L = len(atts)
        T = atts[0].shape[-1]
        if ent_sum is None:
            ent_sum = np.zeros(L)
            prof_sum = np.zeros((L, N_BINS))

        for li, a in enumerate(atts):
            a = a.float()
            # entropy of each query row, averaged over heads and queries
            p = a.clamp_min(1e-12)
            h = -(p * p.log()).sum(-1)                 # (B, heads, T)
            ent_sum[li] += (h / np.log(T)).mean(dim=(1, 2)).sum().item()

            # how much attention each KEY position receives, pooled over
            # queries and heads -> where the layer is looking
            mass = a.mean(dim=(1, 2))                  # (B, T)
            edges = np.linspace(0, T, N_BINS + 1).astype(int)
            binned = torch.stack([mass[:, edges[b]:edges[b + 1]].sum(-1)
                                  for b in range(N_BINS)], dim=-1)  # (B, bins)
            prof_sum[li] += binned.sum(dim=0).cpu().numpy()
        n_done += len(idx)

    return ent_sum / n_done, prof_sum / n_done


def pick(scores, labels, threshold, n, seed=SEED):
    """n correct and n misclassified clip indices, class-balanced."""
    pred_bona = scores >= threshold
    is_bona = labels == BONAFIDE
    correct = pred_bona == is_bona
    rng = np.random.default_rng(seed)
    out = {}
    for name, mask in (("correct", correct), ("wrong", ~correct)):
        sel = []
        for cls in (BONAFIDE, SPOOF):
            pool = np.flatnonzero(mask & (labels == cls))
            if len(pool):
                sel.append(rng.choice(pool, min(n // 2, len(pool)),
                                      replace=False))
        out[name] = np.sort(np.concatenate(sel)) if sel else np.array([], int)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120,
                    help="clips per group (correct / wrong) per tier")
    ap.add_argument("--tiers", default="eval,itw,itwtel")
    ap.add_argument("--checkpoint", default=str(CHECKPOINTS / "w2v2_best.pt"))
    a = ap.parse_args()
    want = [t.strip() for t in a.tiers.split(",") if t.strip()]

    mod = json.load(open(RESULTS / "modern_results.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2Detector(attn_implementation="eager").to(device)
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"wav2vec2 from epoch {ck['epoch']}, "
          f"{len(model.encoder.encoder.layers)} transformer layers\n")

    res, t0 = {}, time.time()
    for tier in want:
        if tier not in mod["tiers"]:
            print(f"  skipping {tier}: not in modern_results.json")
            continue
        sp = RESULTS / f"scores_w2v2_{tier}.npy"
        if not sp.exists():
            print(f"  skipping {tier}: {sp.name} not found")
            continue

        src = sources(tier)
        scores = np.load(sp)
        thr = mod["tiers"][tier]["threshold"]
        groups = pick(scores, src.labels, thr, a.n)
        print(f"{TIER_NAME[tier]}  (threshold {thr:+.3f}, "
              f"EER {mod['tiers'][tier]['eer']:.2f}%)")

        # ASVspoofSplit is opened lazily and refuses read() until its FLAC
        # bytes are present. Load only the rows actually sampled -- pulling
        # the whole eval 'audio' column peaks at 4.4 GB. Indices become local
        # to the subset afterwards.
        local = dict(groups)
        if isinstance(src, ASVspoofSplit):
            flat = np.concatenate([groups[g] for g in groups if len(groups[g])])
            order = np.sort(np.unique(flat))
            src._bytes = src.load_subset_bytes(order)
            pos = {int(v): j for j, v in enumerate(order)}
            local = {g: np.array([pos[int(i)] for i in groups[g]], int)
                     for g in groups}

        res[tier] = {}
        for g, idx in local.items():
            if not len(idx):
                continue
            ent, prof = attention_stats(model, src, idx, device)
            res[tier][g] = dict(n=int(len(groups[g])),
                                entropy=[float(x) for x in ent],
                                profile=[[float(v) for v in row]
                                         for row in prof])
            print(f"   {g:8s} n={len(idx):4d}  mean entropy "
                  f"{ent.mean():.4f}  (layer 1 {ent[0]:.3f} -> "
                  f"layer {len(ent)} {ent[-1]:.3f})", flush=True)
        if {"correct", "wrong"} <= set(res[tier]):
            d = (np.array(res[tier]["wrong"]["entropy"])
                 - np.array(res[tier]["correct"]["entropy"]))
            print(f"   wrong - correct entropy: mean {d.mean():+.4f}, "
                  f"max {d.max():+.4f} at layer {int(d.argmax())+1}")
        del src

    # ---- figure: entropy per layer, and where attention sits in time ----
    tiers_have = [t for t in want if t in res and
                  {"correct", "wrong"} <= set(res[t])]
    if tiers_have:
        fig, axes = plt.subplots(2, len(tiers_have),
                                 figsize=(5.4 * len(tiers_have), 7.4),
                                 squeeze=False)
        for c, tier in enumerate(tiers_have):
            ax = axes[0][c]
            for g, col in (("correct", C_OK), ("wrong", C_BAD)):
                e = res[tier][g]["entropy"]
                ax.plot(range(1, len(e) + 1), e, "-o", ms=4, color=col,
                        label=f"{g} (n={res[tier][g]['n']})")
            ax.set_title(TIER_NAME[tier], fontsize=11)
            ax.set_xlabel("transformer layer", fontsize=9)
            ax.set_ylabel("normalised attention entropy", fontsize=9)
            ax.grid(color="#e8e8e4", lw=.8); ax.set_axisbelow(True)
            for sp_ in ("top", "right"):
                ax.spines[sp_].set_visible(False)
            if c == 0:
                ax.legend(frameon=False, fontsize=9)

            ax = axes[1][c]
            for g, col in (("correct", C_OK), ("wrong", C_BAD)):
                prof = np.array(res[tier][g]["profile"]).mean(axis=0)
                ax.plot(np.linspace(0, 100, N_BINS), prof, "-o", ms=4,
                        color=col, label=g)
            ax.set_xlabel("position in the 4 s clip (%)", fontsize=9)
            ax.set_ylabel("share of attention mass", fontsize=9)
            ax.grid(color="#e8e8e4", lw=.8); ax.set_axisbelow(True)
            for sp_ in ("top", "right"):
                ax.spines[sp_].set_visible(False)
        fig.suptitle("Attention on clips the model gets right vs wrong",
                     fontsize=12.5)
        fig.tight_layout()
        out = RESULTS / "attention_patterns.png"
        fig.savefig(out, dpi=150, facecolor="#fcfcfb")
        print(f"\nfigure -> {out}")

    path = RESULTS / "attention_results.json"
    with open(path, "w") as f:
        json.dump({"tiers": res,
                   "notes": {
                       "entropy": "mean over heads and query positions, "
                                  "divided by log(T) so 1.0 = uniform",
                       "profile": f"attention mass received by key positions, "
                                  f"in {N_BINS} equal time bins",
                       "misclassified": "at each tier's own equal-error "
                                        "threshold from modern_results.json",
                       "caveat": "attention is descriptive, not an "
                                 "explanation; a head attending to a region "
                                 "does not prove the decision came from it",
                   }}, f, indent=2)
    print(f"results -> {path}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    sys.exit(main())
