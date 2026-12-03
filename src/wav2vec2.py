"""The modern (70%) arm — wav2vec2-base fine-tuned end to end.

Exactly the configuration the approved proposal specifies:

  * wav2vec2-base (94.4M params), self-supervised pretrained encoder
  * fine-tuned end-to-end as a binary bonafide/spoof classifier
  * trained on ASVspoof 2019 LA train (25,380 utterances, attacks A01-A06)
  * 16 kHz input, fixed 4-second window, random crop in training and
    centre crop at evaluation (data.fix_length — the exact same function the
    classical arm uses, so both paradigms see byte-identical audio)
  * linear classification head on mean-pooled hidden states
  * small learning rate (1e-5) with linear warmup, because a high learning
    rate is well known to destroy pretrained representations

Scores follow the project convention: higher = more bonafide. The score is
logit(bonafide) - logit(spoof), which is monotone in P(bonafide) and so is a
valid detection score for EER.

    python src/wav2vec2.py --epochs 3
    python src/wav2vec2.py --eval-only --checkpoint checkpoints/w2v2_best.pt
"""
import sys
import time
import json
import argparse
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from pathlib import Path
from config import CHECKPOINTS, RESULTS, ROOT, SEED, BONAFIDE, SPOOF
from data import (ASVspoofSplit, InTheWild, InTheWildTelephony,
                  decode, fix_length)
from metrics import compute_eer, classification_report_at, bootstrap_eer_ci

warnings.filterwarnings("ignore")

MODEL_NAME = "facebook/wav2vec2-base"


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------
class ClipDataset(Dataset):
    """Serves fixed 4 s waveforms. Decoding is ~0.5 ms/clip, so doing it
    inline beats spawning Windows worker processes that would each need their
    own 1.6 GB copy of the FLAC bytes."""

    def __init__(self, source, train=False, seed=SEED):
        self.source = source
        self.train = train
        self.labels = source.labels
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        # Always go through the source's own read(). An earlier version
        # branched on hasattr(source, "paths") and called read_file directly,
        # which silently bypassed InTheWildTelephony.read() -- so Tier 3 was
        # scored on un-degraded audio and returned exactly the Tier 2 number.
        # Do not reintroduce that branch: a dataset that transforms audio as
        # it reads must keep working without this class knowing about it.
        wav = fix_length(self.source.read(i), train=self.train, rng=self.rng)
        return torch.from_numpy(wav), int(self.labels[i])


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class Wav2Vec2Detector(nn.Module):
    """wav2vec2-base encoder + mean pooling + linear head."""

    def __init__(self, model_name=MODEL_NAME, freeze_extractor=True,
                 attn_implementation=None):
        super().__init__()
        from transformers import Wav2Vec2Model
        # transformers defaults to the SDPA attention kernel, which is faster
        # but returns no attention weights -- output_attentions=True comes
        # back as an empty tuple. attention.py passes "eager" so the weights
        # exist to inspect. Left as None everywhere else, so training and
        # scoring keep the fast path and nothing about the reported numbers
        # depends on this argument.
        kw = ({} if attn_implementation is None
              else {"attn_implementation": attn_implementation})
        self.encoder = Wav2Vec2Model.from_pretrained(model_name, **kw)
        if freeze_extractor:
            # The raw-waveform CNN front end is standard practice to freeze:
            # it learns generic low-level filters and fine-tuning it on 25k
            # clips mostly adds instability.
            self.encoder.feature_extractor._freeze_parameters()
        hidden = self.encoder.config.hidden_size
        self.head = nn.Linear(hidden, 2)

    def forward(self, wav):
        out = self.encoder(wav).last_hidden_state      # (B, T', H)
        return self.head(out.mean(dim=1))              # (B, 2)


def scores_from_logits(logits):
    """higher = more bonafide, matching the classical arm's convention."""
    return (logits[:, BONAFIDE] - logits[:, SPOOF]).detach().float().cpu().numpy()


# --------------------------------------------------------------------------
# train / evaluate
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, source, device, batch_size=32, amp=True, desc=""):
    model.eval()
    ds = ClipDataset(source, train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    out, t0 = [], time.time()
    for bi, (wav, _) in enumerate(dl):
        wav = wav.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(scores_from_logits(model(wav)))
        if desc and bi and bi % 200 == 0:
            done = bi * batch_size
            rate = done / (time.time() - t0)
            print(f"      {desc} {done}/{len(ds)} "
                  f"({rate:.0f} clips/s, eta {(len(ds)-done)/rate/60:.1f} min)",
                  flush=True)
    return np.concatenate(out)


@torch.no_grad()
def evaluate_lazy(model, split_name, device, batch_size=32, amp=True,
                  block=3000, desc=""):
    """Score a whole ASVspoof split without ever holding all its audio.

    The eval split is 4.4 GB of FLAC; loading it in one go alongside the
    model does not fit. Audio is pulled one block of clips at a time, and the
    block is released before the next one is read.

    The block size is deliberately small. At 8,000 clips this reproducibly
    died three blocks into the eval split: roughly 500 MB of FLAC bytes per
    block, and CPython does not necessarily return freed blocks to the OS
    promptly, so the high-water mark crept up until the machine ran out.
    3,000 clips keeps each block near 200 MB, and gc.collect() between blocks
    makes the release deterministic rather than hopeful.
    """
    import gc

    src = ASVspoofSplit(split_name, lazy=True)
    n = len(src)
    out, t0 = [], time.time()

    class _Block:
        """One slice of a split, exposing the same read(i) as a real split."""

        def __init__(s, byts, labs):
            s._bytes, s.labels = byts, labs

        def read(s, i):
            return decode(s._bytes[i])

    for s0, byts in src.iter_byte_blocks(block):
        blk = _Block(byts, src.labels[s0:s0 + len(byts)])
        out.append(evaluate(model, blk, device, batch_size, amp))
        blk._bytes = None
        byts.clear()
        del blk
        gc.collect()
        done = s0 + len(out[-1])
        rate = done / (time.time() - t0)
        if done % (block * 4) < block or done == n:
            print(f"      {desc} {done}/{n} ({rate:.0f} clips/s, "
                  f"eta {(n-done)/rate/60:.1f} min)", flush=True)
    return np.concatenate(out), src


def summarise(name, scores, labels, boot=False):
    e, thr = compute_eer(scores, labels)
    e *= 100
    # NOTE: thr is this system's own equal-error point on the tier being
    # reported, so the accuracy / precision / recall / F1 below are read at an
    # oracle operating point and are an optimistic upper bound. EER itself is
    # threshold-free and unaffected, which is why EER is the headline metric
    # everywhere in this project. Choosing the threshold on dev instead is
    # left for the final evaluation; it would change these secondary numbers
    # but not the EER comparison the conclusions rest on.
    rep = classification_report_at(scores, labels, thr)
    res = dict(eer=e, threshold=float(thr), accuracy=rep["accuracy"],
               bonafide=rep["bonafide"], spoof=rep["spoof"])
    if boot:
        lo, hi = bootstrap_eer_ci(scores, labels, n_boot=500, seed=SEED)
        res["eer_ci95"] = [100 * lo, 100 * hi]
        print(f"    {name:18s} EER {e:6.2f}%  CI95 [{100*lo:.2f}, {100*hi:.2f}]"
              f"  F1(spoof) {rep['spoof']['f1']:.3f}", flush=True)
    else:
        print(f"    {name:18s} EER {e:6.2f}%   "
              f"F1(spoof) {rep['spoof']['f1']:.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2, help="grad accumulation")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--dev-subset", type=int, default=6000,
                    help="clips used for the per-epoch dev check")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--tiers", default="eval,itw",
                    help="which tiers to score; results for tiers not listed "
                         "are kept from the previous run")
    ap.add_argument("--checkpoint", default=str(CHECKPOINTS / "w2v2_best.pt"))
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (not args.no_amp) and device == "cuda"
    print(f"device={device}  amp={amp}  "
          f"{torch.cuda.get_device_name(0) if device=='cuda' else ''}")

    model = Wav2Vec2Detector().to(device)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"wav2vec2-base: {n_par/1e6:.1f}M params, {n_tr/1e6:.1f}M trainable")

    if not args.eval_only:
        train_src = ASVspoofSplit("train")
        # dev is opened lazily and only the scoring subset's audio is pulled:
        # holding train + dev bytes together is ~3.2 GB and does not fit
        # alongside the model on this machine.
        dev_src = ASVspoofSplit("dev", lazy=True)
        ds = ClipDataset(train_src, train=True)

        # 9:1 spoof:bonafide — weight the loss so the minority class is not
        # simply ignored (the proposal flags class imbalance as a risk).
        counts = np.bincount(train_src.labels, minlength=2)
        w = torch.tensor(counts.sum() / (2.0 * counts),
                         dtype=torch.float32, device=device)
        print(f"class counts {counts.tolist()} -> loss weights "
              f"{[round(float(x),3) for x in w]}")
        lossfn = nn.CrossEntropyLoss(weight=w)

        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=True)
        steps_per_epoch = len(dl) // args.accum
        total_steps = steps_per_epoch * args.epochs
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=total_steps,
            pct_start=args.warmup_frac, anneal_strategy="linear",
            cycle_momentum=False)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        # fixed dev subset for a cheap per-epoch signal
        rng = np.random.default_rng(SEED)
        sub = np.sort(rng.choice(len(dev_src.labels),
                                 min(args.dev_subset, len(dev_src.labels)),
                                 replace=False))

        class _Sub:
            def __init__(s, src, idx):
                s._bytes = src.load_subset_bytes(idx)
                s.labels = src.labels[idx]
        dev_sub = _Sub(dev_src, sub)
        del dev_src

        print(f"\ntraining: {len(ds)} clips, batch {args.batch_size}"
              f" x accum {args.accum} = effective {args.batch_size*args.accum},"
              f" {total_steps} optimiser steps over {args.epochs} epochs")

        best = (np.inf, -1)
        history = []
        for epoch in range(args.epochs):
            model.train()
            t0, run, seen = time.time(), 0.0, 0
            opt.zero_grad(set_to_none=True)
            for bi, (wav, y) in enumerate(dl):
                wav, y = wav.to(device, non_blocking=True), y.to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = lossfn(model(wav), y) / args.accum
                scaler.scale(loss).backward()
                run += float(loss) * args.accum
                seen += 1

                if (bi + 1) % args.accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    if sched.last_epoch < total_steps - 1:
                        sched.step()

                if (bi + 1) % 200 == 0:
                    done = (bi + 1) * args.batch_size
                    rate = done / (time.time() - t0)
                    mem = (torch.cuda.max_memory_allocated() / 1e9
                           if device == "cuda" else 0)
                    print(f"  ep{epoch} {done}/{len(ds)} loss {run/seen:.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} "
                          f"{rate:.0f} clips/s peakVRAM {mem:.2f}GB "
                          f"eta {(len(ds)-done)/rate/60:.1f} min", flush=True)
                    run, seen = 0.0, 0

            dev_scores = evaluate(model, dev_sub, device, args.eval_batch, amp)
            dev_eer = 100 * compute_eer(dev_scores, dev_sub.labels)[0]
            print(f"  epoch {epoch} done in {(time.time()-t0)/60:.1f} min  "
                  f"dev-subset EER {dev_eer:.2f}%", flush=True)
            history.append(dict(epoch=epoch, dev_eer=dev_eer))

            if dev_eer < best[0]:
                best = (dev_eer, epoch)
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "dev_eer": dev_eer, "args": vars(args)},
                           args.checkpoint)
                print(f"    new best -> {args.checkpoint}", flush=True)
        print(f"\nbest dev-subset EER {best[0]:.2f}% at epoch {best[1]}")
        # dev_src was already released once its subset was materialised
        del train_src, ds, dl, dev_sub
        import gc
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    else:
        history = []

    # ---- load best and run the tiers
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"\nloaded checkpoint from epoch {ck['epoch']} "
          f"(dev-subset EER {ck['dev_eer']:.2f}%)")

    want = {s.strip() for s in args.tiers.split(",") if s.strip()}
    # Keep tiers we are not re-scoring: each one costs 3-20 minutes and
    # nothing about them changes when only a new tier is added.
    # Record the checkpoint relative to the project root. Storing the absolute
    # path would bake this machine's directory layout into a published result.
    try:
        ckpt_rel = Path(args.checkpoint).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        ckpt_rel = Path(args.checkpoint).name
    results = dict(model="wav2vec2-base", checkpoint=ckpt_rel,
                   epoch=ck["epoch"], history=history, tiers={})
    prev_path = RESULTS / "modern_results.json"
    if prev_path.exists():
        prev = json.load(open(prev_path))
        results["tiers"] = {k: v for k, v in prev.get("tiers", {}).items()
                            if k not in want}
        results["history"] = history or prev.get("history", [])
        if results["tiers"]:
            print(f"keeping previous results for: "
                  f"{', '.join(sorted(results['tiers']))}")

    if "eval" in want:
        print("\nTier 1 — ASVspoof 2019 LA eval (13 unseen attacks)")
        sc, ev = evaluate_lazy(model, "eval", device, args.eval_batch, amp,
                               desc="eval")
        results["tiers"]["eval"] = summarise("eval", sc, ev.labels)
        np.save(RESULTS / "scores_w2v2_eval.npy", sc)
        del ev

    if "itw" in want:
        print("\nTier 2 — In-the-Wild (unseen cloning tools)")
        itw = InTheWild()
        sc = evaluate(model, itw, device, args.eval_batch, amp, desc="itw")
        results["tiers"]["itw"] = summarise("itw", sc, itw.labels,
                                            boot=True)
        np.save(RESULTS / "scores_w2v2_itw.npy", sc)
        del itw

    if "itwtel" in want:
        print("\nTier 3 — In-the-Wild through a simulated phone line")
        itwtel = InTheWildTelephony()
        sc = evaluate(model, itwtel, device, args.eval_batch, amp,
                      desc="itw+tel")
        results["tiers"]["itwtel"] = summarise("itw+telephony", sc,
                                               itwtel.labels, boot=True)
        np.save(RESULTS / "scores_w2v2_itwtel.npy", sc)
        del itwtel

    with open(RESULTS / "modern_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nresults -> {RESULTS/'modern_results.json'}")
    print(f"\n{'='*60}\nwav2vec2  Tier1 {results['tiers']['eval']['eer']:.2f}%"
          f"   Tier2 {results['tiers']['itw']['eer']:.2f}%\n{'='*60}")


if __name__ == "__main__":
    sys.exit(main())
