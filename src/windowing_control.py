"""Control experiment: does the 4 s window explain beating the published EER?

Both frame-level GMMs with a published figure to compare against came in
better than it (CQCC-30 8.97% vs 9.57%, CQCC-20 7.91% vs 9.57%). Two out of
two in the same direction is systematic, not noise.

Leading hypothesis: our clips are forced to exactly 4 s, while the official
baseline scores whole utterances. ASVspoof LA clips average ~3.5 s, so most
get repeat-padded — and because the clip score is the MEAN per-frame
log-likelihood ratio, padding averages the same evidence over more frames and
shrinks score variance, which can flatter the EER.

This script rebuilds the CQCC-30 frame GMM on NATIVE-LENGTH audio, changing
nothing else, so the only difference from the cached run is the windowing.

    python src/windowing_control.py [--kind cqcc30]

Frames are variable-length here, so they are streamed to a flat .f16 file
with a companion array of per-clip frame counts instead of a fixed 3-D array.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                     # noqa: E402
import time                                                    # noqa: E402
import json                                                    # noqa: E402
import argparse                                                # noqa: E402
import warnings                                                # noqa: E402
from concurrent.futures import ProcessPoolExecutor             # noqa: E402

import numpy as np                                             # noqa: E402

from config import CACHE, RESULTS, SEED, BONAFIDE, SPOOF       # noqa: E402

warnings.filterwarnings("ignore")

CHUNK = 32
PUBLISHED = {"cqcc30": 9.57, "cqcc20": 9.57}


def raw_path(split, kind):
    return CACHE / f"full_{split}_{kind}.f16"


def len_path(split, kind):
    return CACHE / f"full_{split}_{kind}_lengths.npy"


def _init_worker():
    warnings.filterwarnings("ignore")
    from cqcc import _plan, CF_LONG
    _plan(16000, n_keep=CF_LONG + 1)


def _run_chunk(payload):
    """Native-length frames for a chunk of clips — no fix_length call."""
    kind, items = payload
    from data import decode
    from features import extract_all_frames
    out = []
    for raw in items:
        wav = decode(raw)                       # 16 kHz mono, NOT windowed
        got = extract_all_frames(wav, kinds=(kind,))
        out.append(got[kind].astype(np.float16))
    return out


def part_path(split, kind):
    return CACHE / f"full_{split}_{kind}_lengths.partial.npy"


def _iter_waves(split, kind, start, wave_chunks):
    """Yield waves of worker jobs, streaming FLAC bytes from parquet.

    Holding a whole split's bytes in the parent (4.4 GB for eval) is what was
    killing this run partway through; a wave is ~75 MB instead.
    """
    import pyarrow.parquet as pq
    from config import PARQUET

    pf = pq.ParquetFile(PARQUET[split])
    idx, buf, jobs = 0, [], []
    for batch in pf.iter_batches(batch_size=256, columns=["audio"]):
        for rec in batch.column("audio").to_pylist():
            if idx < start:
                idx += 1
                continue
            idx += 1
            buf.append(rec["bytes"] if isinstance(rec, dict) else rec)
            if len(buf) == CHUNK:
                jobs.append((kind, buf))
                buf = []
                if len(jobs) == wave_chunks:
                    yield jobs
                    jobs = []
    if buf:
        jobs.append((kind, buf))
    if jobs:
        yield jobs


def extract_fulllength(split, kind, workers=10, dim=None):
    """Stream native-length frames for one split to disk.

    Checkpointed every few thousand clips: this machine's free RAM swings
    with the page cache holding the feature memmaps, and an unlucky dip has
    killed long extractions outright. On restart we truncate back to the
    last completed clip and carry on instead of starting over.
    """
    if raw_path(split, kind).exists() and len_path(split, kind).exists():
        print(f"  {split}/{kind}: already extracted")
        return np.load(len_path(split, kind))

    from data import ASVspoofSplit
    from features import frames_dim
    dim = dim or frames_dim(kind)
    itemsize = dim * 2                       # float16

    # resume if a checkpoint is present
    start = 0
    done_lengths = []
    if part_path(split, kind).exists() and raw_path(split, kind).exists():
        done_lengths = list(np.load(part_path(split, kind)))
        start = len(done_lengths)
        keep_bytes = int(np.sum(done_lengths)) * itemsize
        with open(raw_path(split, kind), "r+b") as fh:
            fh.truncate(keep_bytes)
        print(f"  {split}/{kind}: resuming from clip {start}", flush=True)

    n = len(ASVspoofSplit(split, lazy=True))
    if start >= n:
        lengths = np.array(done_lengths[:n], dtype=np.int64)
        np.save(len_path(split, kind), lengths)
        return lengths

    print(f"  {split}/{kind}: {n-start} clips to go, native length, "
          f"{workers} procs", flush=True)

    t0, done = time.time(), start
    mode = "ab" if start else "wb"
    wave = workers * 4                       # chunks held in memory at once
    with open(raw_path(split, kind), mode) as fh:
        with ProcessPoolExecutor(max_workers=workers,
                                 initializer=_init_worker) as ex:
            for jobs in _iter_waves(split, kind, start, wave):
                for res in ex.map(_run_chunk, jobs, chunksize=1):
                    for f in res:
                        # frame-major, so each clip is a contiguous block
                        fh.write(np.ascontiguousarray(f.T).tobytes())
                        done_lengths.append(f.shape[1])
                        done += 1
                del jobs
                fh.flush()
                os.fsync(fh.fileno())
                np.save(part_path(split, kind),
                        np.array(done_lengths, dtype=np.int64))
                rate = (done - start) / (time.time() - t0)
                print(f"    {done}/{n}  {rate:.0f} clips/s  "
                      f"eta {(n-done)/rate/60:5.1f} min", flush=True)

    lengths = np.array(done_lengths, dtype=np.int64)
    np.save(len_path(split, kind), lengths)
    part_path(split, kind).unlink(missing_ok=True)
    print(f"  {split}/{kind} done in {(time.time()-t0)/60:.1f} min, "
          f"{lengths.sum():,} frames "
          f"(mean {lengths.mean():.0f}/clip vs 251 when windowed)")
    return lengths


def open_full(split, kind, dim, allow_partial=False):
    """Open the native-length frame store.

    allow_partial accepts a checkpointed, incomplete extraction. Parquet row
    order is effectively shuffled with respect to class and attack, so a
    prefix is a representative sample — but the comparison must then be made
    against the windowed scores for the SAME clips, which main() enforces.
    """
    if len_path(split, kind).exists():
        lengths = np.load(len_path(split, kind))
    elif allow_partial and part_path(split, kind).exists():
        lengths = np.load(part_path(split, kind))
    else:
        raise FileNotFoundError(f"no frames for {split}/{kind}")
    data = np.memmap(raw_path(split, kind), dtype=np.float16, mode="r",
                     shape=(int(lengths.sum()), dim))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    return data, offsets, lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="cqcc30")
    ap.add_argument("--components", type=int, default=512)
    ap.add_argument("--max-fit-frames", type=int, default=2_000_000)
    ap.add_argument("--no-extract", action="store_true",
                    help="analyse whatever is already extracted")
    args = ap.parse_args()
    kind = args.kind

    print(f"{'='*72}\nFULL-LENGTH CONTROL — {kind}\n{'='*72}")
    if not args.no_extract:
        for split in ("train", "eval"):
            extract_fulllength(split, kind)

    # imports deferred so extraction does not pay torch's startup cost
    import torch
    from features import frames_dim
    from data import ASVspoofSplit
    from gmm import DiagGMM
    from metrics import compute_eer

    dim = frames_dim(kind)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ytr = ASVspoofSplit("train", lazy=True).labels
    yev_all = ASVspoofSplit("eval", lazy=True).labels
    tr_data, tr_off, tr_len = open_full("train", kind, dim)
    ev_data, ev_off, ev_len = open_full("eval", kind, dim, allow_partial=True)

    n_ev = len(ev_len)
    yev = yev_all[:n_ev]
    if n_ev < len(yev_all):
        print(f"\n  NOTE: eval extracted for {n_ev}/{len(yev_all)} clips "
              f"({100*n_ev/len(yev_all):.0f}%). Both configurations are scored "
              f"on exactly these clips, so the comparison stays controlled.")
    print(f"\n  train {tr_len.sum():,} frames (mean {tr_len.mean():.0f}/clip)")
    print(f"  eval  {ev_len.sum():,} frames (mean {ev_len.mean():.0f}/clip)")

    # --- fit one GMM per class, same recipe and budget as the windowed run
    models = {}
    rng = np.random.default_rng(SEED)
    for cls, name in ((BONAFIDE, "bonafide"), (SPOOF, "spoof")):
        idx = np.flatnonzero(ytr == cls)
        # Pick a RANDOM subset, then sort it so the parquet read stays
        # sequential. Sorting the whole array instead would undo the shuffle
        # and silently select the first clips in file order -- which is the
        # bug this line used to have, and which classical.py never had.
        rng.shuffle(idx)
        need = int(np.ceil(args.max_fit_frames / 200))   # ~200 frames/clip
        idx = np.sort(idx[:max(need, 1)])

        buf, total = [], 0
        for i in idx:
            block = np.asarray(tr_data[tr_off[i]:tr_off[i + 1]],
                               dtype=np.float32)
            buf.append(block)
            total += len(block)
            if total >= args.max_fit_frames:
                break
        X = torch.from_numpy(
            np.concatenate(buf)[:args.max_fit_frames]).to(device)
        del buf

        t = time.time()
        g = DiagGMM(args.components, n_iter=100, tol=1e-4, seed=SEED).fit(X)
        print(f"  {name:9s} {X.shape[0]:>9,} frames x {X.shape[1]}d  "
              f"{g.n_iter_run_:3d} EM iters in {time.time()-t:5.1f}s", flush=True)
        models[cls] = g
        del X
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gb, gs = models[BONAFIDE], models[SPOOF]

    # --- score eval, averaging the per-frame LLR over each clip's real frames
    print("\n  scoring eval...", flush=True)
    scores = np.empty(len(yev), dtype=np.float64)
    t0 = 0
    while t0 < len(yev):
        t1 = t0
        frames = 0
        while t1 < len(yev) and frames < 48_000:
            frames += ev_len[t1]
            t1 += 1
        block = np.asarray(ev_data[ev_off[t0]:ev_off[t1]], dtype=np.float32)
        llr = gb.score_samples(block) - gs.score_samples(block)
        cuts = np.cumsum(ev_len[t0:t1])[:-1]
        scores[t0:t1] = [s.mean() for s in np.split(llr, cuts)]
        t0 = t1

    eer = 100 * compute_eer(scores, yev)[0]
    np.save(RESULTS / f"scores_framegmm_full_{kind}_eval.npy", scores)

    # --- compare against the windowed run on EXACTLY the same clips
    win_path = RESULTS / f"scores_framegmm_{kind}_eval.npy"
    windowed_same = None
    if win_path.exists():
        ws = np.load(win_path)[:n_ev]
        windowed_same = 100 * compute_eer(ws, yev)[0]

    with open(RESULTS / "classical_results.json") as f:
        prev = {(r["model"], r["feature"]): r for r in json.load(f)}
    windowed_full = prev.get(("frame-GMM", kind), {}).get("tiers", {}) \
                        .get("eval", {}).get("eer")
    pub = PUBLISHED.get(kind)

    print(f"\n{'='*72}\nRESULT — {kind} frame-GMM, Tier 1 EER\n{'='*72}")
    print(f"  scored on {n_ev:,} clips (identical set for both rows)")
    print(f"  4-second window : {windowed_same:.2f}%")
    print(f"  full length     : {eer:.2f}%")
    print(f"  published       : {pub:.2f}%")
    print(f"\n  windowing effect : {windowed_same - eer:+.2f} pp "
          f"(positive = windowing made EER look worse)")
    print(f"  full-length gap to published : {eer - pub:+.2f} pp")
    print(f"  windowed  gap to published : {windowed_same - pub:+.2f} pp")
    verdict = ("windowing EXPLAINS the gap"
               if abs(eer - pub) < abs(windowed_same - pub)
               else "windowing does NOT explain the gap")
    print(f"  -> {verdict}")

    out = dict(kind=kind, windowed_eer=windowed_same,
               windowed_eer_full_split=windowed_full,
               fulllength_eer=eer, published_eer=pub,
               n_eval_clips=int(n_ev),
               mean_frames_windowed=251,
               mean_frames_full=float(ev_len.mean()),
               n_components=args.components)
    with open(RESULTS / f"fulllength_check_{kind}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {RESULTS/f'fulllength_check_{kind}.json'}")


if __name__ == "__main__":
    sys.exit(main())
