"""t-SNE of the fine-tuned wav2vec2 embeddings.

The proposal promises this specifically: "t-SNE plots of the pooled
embeddings will show whether bonafide/spoof classes stay separable once the
model is moved to real-world audio."

So the same model is embedded on both tiers and plotted side by side. If the
classes separate cleanly on ASVspoof eval but smear together on In-the-Wild,
that is the generalisation failure made visible in the representation itself,
not just inferred from an EER.

    python src/experiment_tsne.py [--n 3000]
"""
import argparse
import warnings

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

from config import RESULTS, CHECKPOINTS, SEED, BONAFIDE, SPOOF  # noqa: E402
from data import ASVspoofSplit, InTheWild, fix_length, decode, read_file  # noqa: E402
from train_wav2vec2 import Wav2Vec2Detector                            # noqa: E402

warnings.filterwarnings("ignore")

S_BONA, S_SPOOF = "#2a78d6", "#eb6834"


@torch.no_grad()
def embed(model, source, indices, device, batch=32):
    """Mean-pooled encoder hidden states — the vector the linear head sees."""
    is_path = hasattr(source, "paths")
    out = []
    for s in range(0, len(indices), batch):
        idx = indices[s:s + batch]
        wavs = []
        for i in idx:
            raw = (read_file(source.paths[i]) if is_path
                   else decode(source._bytes[i]))
            wavs.append(fix_length(raw))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--checkpoint", default=str(CHECKPOINTS / "w2v2_best.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2Detector().to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded wav2vec2 from epoch {ck['epoch']}")

    from sklearn.manifold import TSNE

    panels = []
    for tier, title in (("eval", "Tier 1 — ASVspoof eval\n(lab, 13 unseen attacks)"),
                        ("itw", "Tier 2 — In-the-Wild\n(real world, unknown tools)")):
        src = (InTheWild() if tier == "itw"
               else ASVspoofSplit("eval", lazy=True))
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

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, (title, Z, y) in zip(axes, panels):
        for cls, col, lab in ((BONAFIDE, S_BONA, "real (bonafide)"),
                              (SPOOF, S_SPOOF, "cloned (spoof)")):
            m = y == cls
            ax.scatter(Z[m, 0], Z[m, 1], s=7, c=col, alpha=0.55,
                       linewidths=0, label=lab)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c3c2b7")
    axes[0].legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle("wav2vec2 mean-pooled embeddings — the same model, two domains",
                 fontsize=12.5)
    fig.tight_layout()
    out = RESULTS / "tsne_embeddings.png"
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
