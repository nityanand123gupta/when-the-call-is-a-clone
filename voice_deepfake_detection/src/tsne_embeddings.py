"""t-SNE of the fine-tuned wav2vec2 embeddings.

The proposal promises this specifically: "t-SNE plots of the pooled
embeddings will show whether bonafide/spoof classes stay separable once the
model is moved to real-world audio."

So the same model is embedded on both tiers and plotted side by side. If the
classes separate cleanly on ASVspoof eval but smear together on In-the-Wild,
that is the generalisation failure made visible in the representation itself,
not just inferred from an EER.

    python src/tsne_embeddings.py [--n 3000]
"""
import argparse
import warnings

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

from config import RESULTS, CHECKPOINTS, SEED, BONAFIDE, SPOOF  # noqa: E402
from data import (ASVspoofSplit, InTheWild, InTheWildTelephony,  # noqa: E402
                  fix_length)
from wav2vec2 import Wav2Vec2Detector                            # noqa: E402

warnings.filterwarnings("ignore")

S_BONA, S_SPOOF = "#2a78d6", "#eb6834"


@torch.no_grad()
def embed(model, source, indices, device, batch=32):
    """Mean-pooled encoder hidden states — the vector the linear head sees.

    Reads through `source.read(i)` rather than branching on
    hasattr(source, "paths") and calling read_file/decode directly. That
    branch is exactly what silently bypassed InTheWildTelephony.read() in
    wav2vec2.py once before, scoring Tier 3 on clean audio and returning the
    Tier 2 number. Delegating keeps any dataset that transforms audio on read
    working, which is what makes the Tier 3 panel below mean anything.
    """
    out = []
    for s in range(0, len(indices), batch):
        idx = indices[s:s + batch]
        wavs = []
        for i in idx:
            wavs.append(fix_length(source.read(i)))
        x = torch.from_numpy(np.stack(wavs)).to(device)
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=device == "cuda"):
            h = model.encoder(x).last_hidden_state.mean(dim=1)
        out.append(h.float().cpu().numpy())
    return np.concatenate(out)


def stratified(labels, n, seed=SEED):
    """Balanced sample so t-SNE is not dominated by the 9:1 majority class."""
    rng = np.random.default_rng(seed)
    per = n // 2
    pick = []
    for cls in (BONAFIDE, SPOOF):
        idx = np.flatnonzero(labels == cls)
        pick.append(rng.choice(idx, min(per, len(idx)), replace=False))
    return np.sort(np.concatenate(pick))


def draw(panels):
    """Render the panels to results/tsne_embeddings.png."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 5.2),
                             squeeze=False)
    for ax, (title, Z, y) in zip(axes[0], panels):
        for cls, col, lab in ((BONAFIDE, S_BONA, "real (bonafide)"),
                              (SPOOF, S_SPOOF, "cloned (spoof)")):
            m = y == cls
            ax.scatter(Z[m, 0], Z[m, 1], s=7, c=col, alpha=0.55,
                       linewidths=0, label=lab)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c3c2b7")
    axes[0][0].legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle("wav2vec2 mean-pooled embeddings — the same model, "
                 f"{len(panels)} domains", fontsize=12.5)
    fig.tight_layout()
    out = RESULTS / "tsne_embeddings.png"
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    print(f"\nsaved -> {out}")


TIER_TITLES = {
    "eval": "Tier 1 — ASVspoof eval\n(lab, 13 unseen attacks)",
    "itw": "Tier 2 — In-the-Wild\n(real world, unknown tools)",
    "itwtel": "Tier 3 — In-the-Wild + phone line\n(same clips, narrowband G.711)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--checkpoint", default=str(CHECKPOINTS / "w2v2_best.pt"))
    ap.add_argument("--replot", action="store_true",
                    help="redraw from the saved 2-D coordinates, without "
                         "re-embedding or re-running t-SNE")
    args = ap.parse_args()

    if args.replot:
        # embeddings_<tier>.npz already holds the 2-D coordinates and labels,
        # so a cosmetic change to the figure costs seconds instead of the
        # ~12 minutes a full re-embed would.
        panels = []
        for tier, title in TIER_TITLES.items():
            f = RESULTS / f"embeddings_{tier}.npz"
            if f.exists():
                d = np.load(f)
                panels.append((title, d["tsne"], d["labels"]))
        if not panels:
            raise SystemExit("no saved embeddings to replot")
        print(f"replotting {len(panels)} saved panels")
        draw(panels)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2Detector().to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded wav2vec2 from epoch {ck['epoch']}")

    from sklearn.manifold import TSNE

    panels = []
    sources = {
        "eval": lambda: ASVspoofSplit("eval", lazy=True),
        "itw": InTheWild,
        "itwtel": InTheWildTelephony,
    }
    for tier, title in (
            ("eval", "Tier 1 — ASVspoof eval\n(lab, 13 unseen attacks)"),
            ("itw", "Tier 2 — In-the-Wild\n(real world, unknown tools)"),
            ("itwtel", "Tier 3 — In-the-Wild + phone line\n(same clips, "
                       "narrowband G.711)")):
        src = sources[tier]()
        if tier == "eval":
            idx = stratified(src.labels, args.n)
            src._bytes = src.load_subset_bytes(idx)
            y = src.labels[idx]
            local = np.arange(len(idx))
        else:
            local = stratified(src.labels, args.n)
            y = src.labels[local]

        print(f"  embedding {len(y)} {tier} clips...", flush=True)
        E = embed(model, src, local, device)
        print(f"    {E.shape} -> t-SNE", flush=True)
        Z = TSNE(n_components=2, perplexity=30, init="pca",
                 random_state=SEED, max_iter=1000).fit_transform(E)
        panels.append((title, Z, y))
        np.savez(RESULTS / f"embeddings_{tier}.npz", tsne=Z, labels=y)
        del src, E

    draw(panels)


if __name__ == "__main__":
    main()
