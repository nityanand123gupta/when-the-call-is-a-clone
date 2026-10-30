"""Classical acoustic features for the 30% classical arm of the project.

Feature families
----------------
  mfcc    20 MFCC  + delta + delta-delta   (proposal-mandated)
  cqcc20  20 CQCC  + delta + delta-delta   (proposal-mandated, primary)
  cqcc30  30 CQCC  + delta + delta-delta   (variant: the B01 write-up describes
                                            29+0th; extracted for comparison)
  lfcc    20 LFCC  + delta + delta-delta   (OPTIONAL extra ablation only —
                                            substitutes for nothing)

Two representations are produced for every family, because the project runs
two classical experiments:

  pooled  (n_clips, 6*n_ceps)              mean/std over frames.
          This is the proposal's configuration and feeds the primary
          GMM + SVM experiment.

  frames  (n_clips, 3*n_ceps, n_frames)    per-frame coefficients, float16.
          This feeds the additional frame-level GMM that reproduces the
          official ASVspoof baseline recipe, whose published EERs are the
          validation target.

All families share the same 4 s window (via data.fix_length), the same HTK
delta operator and the same pooling, so differences between them come from
the filterbank rather than incidental implementation choices.
"""
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import librosa
from scipy.fftpack import dct

from config import SAMPLE_RATE, CACHE
from cqcc import cqcc_frames_multi, htk_deltas, CF, CF_LONG, HOP as CQCC_HOP

N_FFT = 512          # 32 ms window at 16 kHz
HOP = 160            # 10 ms hop (MFCC / LFCC)
WIN = 400            # 25 ms window
N_FILTERS = 70       # filterbank channels (ASVspoof LFCC baseline uses 70)

# n_ceps -> static coefficients; frames are 3x that (static+delta+deltadelta),
# pooled is 6x that (mean and std of the above).
SPECS = {
    "mfcc":   dict(n_ceps=20, n_frames=401),
    "cqcc20": dict(n_ceps=20, n_frames=251),
    "cqcc30": dict(n_ceps=30, n_frames=251),
    "lfcc":   dict(n_ceps=20, n_frames=401),
}
PROPOSAL_KINDS = ("mfcc", "cqcc20")           # what the proposal specifies
ALL_KINDS = ("mfcc", "cqcc20", "cqcc30", "lfcc")


def frames_dim(kind):
    return 3 * SPECS[kind]["n_ceps"]


def pooled_dim(kind):
    return 6 * SPECS[kind]["n_ceps"]


# --------------------------------------------------------------------------
# single-clip extractors
# --------------------------------------------------------------------------
def _pool(frames):
    """(n, T) -> 2n vector of per-coefficient mean and std."""
    return np.concatenate([frames.mean(axis=1),
                           frames.std(axis=1)]).astype(np.float32)


def _with_deltas(static):
    d1 = htk_deltas(static)
    d2 = htk_deltas(d1)
    return np.vstack([static, d1, d2])


def mfcc_frames(wav, sr=SAMPLE_RATE):
    m = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=SPECS["mfcc"]["n_ceps"],
                             n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                             n_mels=N_FILTERS, fmin=20, fmax=sr // 2)
    return _with_deltas(m)


def _linear_filterbank(sr, n_fft, n_filters, fmin=20.0, fmax=None):
    """Triangular filters spaced LINEARLY in Hz (that is what makes it LFCC).

    Mel spacing compresses high frequencies; vocoder artifacts sit up there,
    which is why the ASVspoof baseline prefers linear spacing.
    """
    fmax = fmax or sr / 2
    edges = np.linspace(fmin, fmax, n_filters + 2)
    bins = np.floor((n_fft + 1) * edges / sr).astype(int)
    fb = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_filters):
        left, centre, right = bins[i], bins[i + 1], bins[i + 2]
        if centre == left:
            centre = left + 1
        if right <= centre:
            right = centre + 1
        right = min(right, fb.shape[1] - 1)
        if centre >= fb.shape[1]:
            break
        fb[i, left:centre] = np.linspace(0, 1, centre - left, endpoint=False)
        fb[i, centre:right] = np.linspace(1, 0, right - centre, endpoint=False)
    return fb


_FB_CACHE = {}


def lfcc_frames(wav, sr=SAMPLE_RATE):
    key = (sr, N_FFT, N_FILTERS)
    if key not in _FB_CACHE:
        _FB_CACHE[key] = _linear_filterbank(sr, N_FFT, N_FILTERS)
    spec = np.abs(librosa.stft(wav, n_fft=N_FFT, hop_length=HOP,
                               win_length=WIN, window="hamming")) ** 2
    log_e = np.log(_FB_CACHE[key] @ spec + 1e-10)
    ceps = dct(log_e, type=2, axis=0, norm="ortho")[:SPECS["lfcc"]["n_ceps"]]
    return _with_deltas(ceps)


def extract_all_frames(wav, sr=SAMPLE_RATE, kinds=ALL_KINDS):
    """Every requested family for one clip, computing the VQT only once."""
    out = {}
    cqcc_kinds = [k for k in kinds if k.startswith("cqcc")]
    if cqcc_kinds:
        cfs = tuple(SPECS[k]["n_ceps"] - 1 for k in cqcc_kinds)
        got = cqcc_frames_multi(wav, sr, cfs=cfs)
        for k in cqcc_kinds:
            out[k] = got[SPECS[k]["n_ceps"] - 1]
    if "mfcc" in kinds:
        out["mfcc"] = mfcc_frames(wav, sr)
    if "lfcc" in kinds:
        out["lfcc"] = lfcc_frames(wav, sr)
    return out


# single-vector convenience wrappers (used by tests)
def mfcc_vector(wav, sr=SAMPLE_RATE):
    return _pool(mfcc_frames(wav, sr))


def lfcc_vector(wav, sr=SAMPLE_RATE):
    return _pool(lfcc_frames(wav, sr))


# --------------------------------------------------------------------------
# parallel bulk extraction with on-disk caching
# --------------------------------------------------------------------------
def pooled_path(dataset, split, kind):
    return CACHE / f"{dataset}_{split}_{kind}_pooled.npy"


def frames_path(dataset, split, kind):
    return CACHE / f"{dataset}_{split}_{kind}_frames.npy"


def _init_worker():
    warnings.filterwarnings("ignore")
    from cqcc import _plan
    _plan(SAMPLE_RATE, n_keep=CF_LONG + 1)      # prebuild the fused operator


def _run_chunk(payload):
    """Decode a chunk of clips and extract every requested family."""
    kinds, items, is_path, want_frames, codec = payload
    from data import decode, read_file, fix_length
    telephony = None
    if codec:
        from telephony import apply_telephony as telephony

    n = len(items)
    pooled = {k: np.empty((n, pooled_dim(k)), dtype=np.float32) for k in kinds}
    frames = ({k: np.empty((n, frames_dim(k), SPECS[k]["n_frames"]),
                           dtype=np.float16) for k in kinds}
              if want_frames else None)

    for i, item in enumerate(items):
        raw = read_file(item) if is_path else decode(item)
        if telephony is not None:
            raw = telephony(raw)
        wav = fix_length(raw)
        got = extract_all_frames(wav, kinds=kinds)
        for k in kinds:
            f = got[k]
            pooled[k][i] = _pool(f)
            if want_frames:
                frames[k][i] = f.astype(np.float16)
    return pooled, frames


def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def extract_split(dataset_obj, dataset, split, kinds=ALL_KINDS,
                  want_frames=True, force=False, workers=None, chunk_size=48):
    """Extract features for a whole split, cached per (dataset, split, kind).

    Frames are streamed straight into on-disk memmaps as worker results
    arrive — holding every split's frames in RAM at once would need ~12 GB.
    """
    if isinstance(kinds, str):
        kinds = (kinds,)
    n = len(dataset_obj)

    todo = []
    for k in kinds:
        have_pooled = pooled_path(dataset, split, k).exists()
        have_frames = frames_path(dataset, split, k).exists() or not want_frames
        if have_pooled and have_frames and not force:
            if len(np.load(pooled_path(dataset, split, k), mmap_mode="r")) == n:
                continue
            print(f"  cache size mismatch for {dataset}/{split}/{k} — redoing")
        todo.append(k)
    if not todo:
        print(f"  {dataset}/{split}: all {len(kinds)} families cached")
        return
    todo = tuple(todo)

    workers = workers or max(1, min(16, (os.cpu_count() or 4) - 2))

    # Hand workers the raw payload (flac bytes, or a path for In-the-Wild)
    # rather than decoded audio, to keep what gets pickled small.
    if hasattr(dataset_obj, "paths"):
        items, is_path = [str(p) for p in dataset_obj.paths], True
    else:
        if dataset_obj._bytes is None:
            dataset_obj._bytes = dataset_obj._load_bytes()
        items, is_path = dataset_obj._bytes, False

    pooled_out = {k: np.empty((n, pooled_dim(k)), dtype=np.float32) for k in todo}
    frame_mm = {}
    if want_frames:
        for k in todo:
            frame_mm[k] = np.lib.format.open_memmap(
                frames_path(dataset, split, k), mode="w+", dtype=np.float16,
                shape=(n, frames_dim(k), SPECS[k]["n_frames"]))

    codec = bool(getattr(dataset_obj, "apply_codec", False))
    jobs = [(todo, c, is_path, want_frames, codec)
            for c in _chunks(items, chunk_size)]
    gb = sum(n * frames_dim(k) * SPECS[k]["n_frames"] * 2 for k in todo) / 1e9
    print(f"  {dataset}/{split}: {n} clips x {'+'.join(todo)} "
          f"over {workers} procs" + (f", frames ~{gb:.1f} GB" if want_frames else ""))

    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for pooled, frames in ex.map(_run_chunk, jobs, chunksize=1):
            m = len(next(iter(pooled.values())))
            for k in todo:
                pooled_out[k][done:done + m] = pooled[k]
                if want_frames:
                    frame_mm[k][done:done + m] = frames[k]
            done += m
            if done % (chunk_size * 25) < chunk_size or done == n:
                rate = done / (time.time() - t0)
                print(f"    {done}/{n}  {rate:.0f} clips/s  "
                      f"eta {(n-done)/rate/60:5.1f} min", flush=True)

    for k in todo:
        np.save(pooled_path(dataset, split, k), pooled_out[k])
        if want_frames:
            frame_mm[k].flush()
            del frame_mm[k]
    print(f"  {dataset}/{split} done in {(time.time()-t0)/60:.1f} min")


def load_pooled(dataset, split, kind):
    return np.load(pooled_path(dataset, split, kind))


def load_frames(dataset, split, kind, mmap=True):
    return np.load(frames_path(dataset, split, kind),
                   mmap_mode="r" if mmap else None)


def extract_all_splits(kinds=ALL_KINDS, want_frames=True):
    """Extract features for every split the project uses.

    Lives here rather than in a separate driver script: this module already
    owns extraction, and a one-function wrapper does not deserve its own file.
    Splits are opened lazily so no audio is read when the cache is warm.
    """
    import time
    from data import ASVspoofSplit, InTheWild, InTheWildTelephony

    splits = [
        (lambda: ASVspoofSplit("train", lazy=True), "asv", "train"),
        (lambda: ASVspoofSplit("dev", lazy=True), "asv", "dev"),
        (lambda: ASVspoofSplit("eval", lazy=True), "asv", "eval"),
        (InTheWild, "itw", "all"),
        (InTheWildTelephony, "itwtel", "all"),
    ]
    t0 = time.time()
    bar = "=" * 72
    for make, dataset, split in splits:
        print(f"\n{bar}", flush=True)
        source = make()
        print(f"  {source.summary()}", flush=True)
        extract_split(source, dataset, split, kinds=kinds,
                      want_frames=want_frames)
        del source
    print(f"\n{bar}\nALL DONE in {(time.time()-t0)/60:.1f} min\n{bar}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    import sys
    if "--extract" in sys.argv:
        extract_all_splits()
        raise SystemExit(0)

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, SAMPLE_RATE * 4).astype(np.float32)
    tone = np.sin(2 * np.pi * 440 *
                  np.arange(SAMPLE_RATE * 4) / SAMPLE_RATE).astype(np.float32)

    extract_all_frames(noise)                     # warm up
    t = time.time()
    got = extract_all_frames(noise)
    dt = time.time() - t
    got_t = extract_all_frames(tone)
    print(f"all families in one pass: {dt*1000:.1f} ms/clip\n")
    for k in ALL_KINDS:
        f, v = got[k], _pool(got[k])
        assert f.shape == (frames_dim(k), SPECS[k]["n_frames"]), (k, f.shape)
        assert v.shape == (pooled_dim(k),), (k, v.shape)
        print(f"  {k:7s} frames={str(f.shape):12s} pooled={v.shape[0]:3d} "
              f"finite={np.isfinite(v).all()} "
              f"||tone-noise||={np.linalg.norm(_pool(got_t[k])-v):8.1f}")
