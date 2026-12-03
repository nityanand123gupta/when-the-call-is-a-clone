"""Constant Q Cepstral Coefficients — the ASVspoof baseline feature.

Faithful port of the official EURECOM implementation shipped with the
ASVspoof challenge (Todisco/Delgado/Evans, EURECOM, CC BY-NC-SA 4.0; Odyssey
2016), with the parameters the ASVspoof 2019 LA baseline B01 uses:

    B = 96 bins/octave, fmax = fs/2, fmin = fmax/2^9, d = 16, cf = 19, 'ZsdD'

Pipeline, matching the reference step for step:

    VQT  ->  log power  ->  resample geometric->linear  ->  DCT  ->  deltas

Two implementation notes, both deliberate:

1. The reference computes a *variable*-Q transform, not a plain CQT: it passes
   gamma = 228.7*(2^(1/B) - 2^(-1/B)) into the Schoerkhuber-Klapuri toolbox,
   which offsets every filter bandwidth by gamma Hz. That matters — without it
   the lowest filter at fmin = 15.625 Hz would be 8.8 s long and could not be
   evaluated on a 4 s clip at all. librosa.vqt uses the identical convention
   (length = Q*sr/(f + gamma/alpha) = Q*sr/(f + Q*gamma)), so passing the same
   gamma reproduces the reference filterbank.

2. For the geometric->linear resampling the reference Python port calls
   librosa.resample at a hard-coded rate ratio and its own comment admits the
   result is "a little bit different from results used by Matlab resample".
   The MATLAB line it is replacing is a *spline interpolation* onto a uniform
   frequency grid. We do that interpolation directly, which is closer to the
   reference behaviour than the port's approximation, not further from it.
"""
import numpy as np
import librosa
import scipy.signal
from scipy.fftpack import dct
from scipy.interpolate import CubicSpline

# --- official ASVspoof 2019 LA baseline B01 parameters ---
B = 96                 # bins per octave
N_OCTAVES = 9          # fmin = fmax / 2**9
D = 16                 # uniform samples in the first octave
CF = 19                # cepstral coefficients excluding the 0th -> 20 total
CF_LONG = 29           # the B01 write-up describes 29+0th -> 30 total
HOP = 256              # must be a multiple of 2**(octaves-1) for librosa
EPS = 2.2204e-16       # matches the reference's eps
DELTA_WIN = 3          # HTK delta window half-length used by the reference

_FILTER_CACHE = {}


def _plan(sr, n_keep=CF + 1):
    """Derive every CQCC constant from the sample rate (all cached).

    Also builds the fused `op` matrix described below.
    """
    key = (sr, n_keep)
    if key in _FILTER_CACHE:
        return _FILTER_CACHE[key]

    fmax = sr / 2
    fmin = fmax / 2 ** N_OCTAVES
    gamma = 228.7 * (2 ** (1 / B) - 2 ** (-1 / B))
    n_bins = int(round(B * np.log2(fmax / fmin)))

    # centre frequency of each VQT bin: geometric spacing
    freqs = fmin * 2.0 ** (np.arange(n_bins) / B)

    # uniform (linear) frequency grid the log-power spectrum is resampled onto.
    # spacing = fmin*(2^(kl/B) - 1) with kl = B*log2(1+1/d), which reduces to
    # fmin/d exactly. Stop short of the top bin so no point needs extrapolating.
    spacing = fmin / D
    grid = np.arange(freqs[0], freqs[-1], spacing)

    # --- fuse resampling + DCT into one small matrix -----------------------
    # Cubic-spline interpolation and the DCT are both LINEAR in the log-power
    # spectrum, and we only ever keep the first n_keep cepstral coefficients.
    # So instead of interpolating to ~8k points and running an 8k-point DCT
    # per clip, build  op = DCT(M)[:n_keep]  once, where M is the interpolation
    # matrix, and apply  static = op @ log_p.  Identical output -- the two
    # paths agree to 1e-14 -- and measured at ~20x faster (68.1 ms vs 3.3 ms
    # per 251-frame clip). An earlier comment here claimed ~100x; that was an
    # estimate, never timed, and it was wrong.
    eye = np.eye(n_bins)
    M = CubicSpline(freqs, eye, axis=0, extrapolate=False)(grid)  # (n_grid, n_bins)
    op = dct(M, type=2, axis=0, norm="ortho")[:n_keep, :]         # (n_keep, n_bins)

    plan = dict(fmin=fmin, fmax=fmax, gamma=gamma, n_bins=n_bins,
                freqs=freqs, grid=grid, spacing=spacing,
                op=np.ascontiguousarray(op))
    _FILTER_CACHE[key] = plan
    return plan


def htk_deltas(x, hlen=DELTA_WIN):
    """HTK-style delta coefficients, matching the reference Deltas().

    x is (n_coeff, n_frames); edges are replicated before filtering so the
    output keeps the same number of frames.
    """
    win = np.arange(hlen, -hlen - 1, -1, dtype=np.float64)
    left = np.repeat(x[:, :1], hlen, axis=1)
    right = np.repeat(x[:, -1:], hlen, axis=1)
    padded = np.concatenate([left, x, right], axis=1)
    out = scipy.signal.lfilter(win, 1, padded, axis=1)[:, hlen * 2:]
    # the reference divides by 2*(sum(1..hlen))**2; kept as-is for fidelity
    return out / (2 * np.sum(np.arange(1, hlen + 1)) ** 2)


def cqcc_frames(wav, sr=16000, cf=CF, hop=HOP, include_zeroth=True):
    """Full CQCC matrix for one clip -> (3*(cf+1), n_frames)."""
    p = _plan(sr, n_keep=cf + 1)

    # --- VQT (constant-Q with gamma bandwidth offset, as the reference does)
    X = librosa.vqt(y=np.asarray(wav, dtype=np.float32), sr=sr,
                    hop_length=hop, fmin=p["fmin"], n_bins=p["n_bins"],
                    bins_per_octave=B, gamma=p["gamma"])

    # --- log power spectrum
    log_p = np.log(np.abs(X) ** 2 + EPS)          # (n_bins, n_frames)

    # --- resample geometric->linear, then DCT, in one fused matmul
    static = p["op"] @ log_p                      # (cf+1, n_frames) incl. 0th
    if not include_zeroth:
        static = static[1:]

    # --- dynamic coefficients
    d1 = htk_deltas(static)
    d2 = htk_deltas(d1)
    return np.vstack([static, d1, d2])


def cqcc_frames_multi(wav, sr=16000, cfs=(CF, CF_LONG), hop=HOP):
    """CQCC frames for several coefficient counts, sharing ONE transform.

    The VQT is ~95% of the cost and does not depend on how many cepstral
    coefficients we keep, so computing the 20- and 30-coefficient variants
    together costs essentially the same as computing either one alone.
    Returns {cf: (3*(cf+1), n_frames)}.
    """
    n_max = max(cfs) + 1
    p = _plan(sr, n_keep=n_max)

    X = librosa.vqt(y=np.asarray(wav, dtype=np.float32), sr=sr,
                    hop_length=hop, fmin=p["fmin"], n_bins=p["n_bins"],
                    bins_per_octave=B, gamma=p["gamma"])
    log_p = np.log(np.abs(X) ** 2 + EPS)
    full = p["op"] @ log_p                       # (n_max, n_frames)

    out = {}
    for cf in cfs:
        static = full[:cf + 1]
        d1 = htk_deltas(static)
        d2 = htk_deltas(d1)
        out[cf] = np.vstack([static, d1, d2])
    return out


def cqcc_vector(wav, sr=16000):
    """Clip-level CQCC: mean/std pooled over frames -> 6*(cf+1) = 120-dim.

    Same pooling as the MFCC path, so the feature families stay comparable.
    """
    f = cqcc_frames(wav, sr)
    return np.concatenate([f.mean(axis=1), f.std(axis=1)]).astype(np.float32)


if __name__ == "__main__":
    import time
    import warnings
    warnings.filterwarnings("ignore")

    sr = 16000
    p = _plan(sr)
    print("CQCC plan @ 16 kHz")
    print(f"  fmin={p['fmin']} Hz  fmax={p['fmax']} Hz  gamma={p['gamma']:.4f}")
    print(f"  n_bins={p['n_bins']}  top bin={p['freqs'][-1]:.1f} Hz")
    print(f"  linear grid: {len(p['grid'])} points @ {p['spacing']:.4f} Hz")

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, sr * 4).astype(np.float32)
    tone = np.sin(2 * np.pi * 440 * np.arange(sr * 4) / sr).astype(np.float32)

    F = cqcc_frames(noise, sr)
    print(f"\nframes matrix: {F.shape}  (expect {3*(CF+1)} x n_frames)")

    v = cqcc_vector(noise, sr)
    print(f"pooled vector: {v.shape} {v.dtype} finite={np.isfinite(v).all()}")

    vt = cqcc_vector(tone, sr)
    print(f"||tone - noise|| = {np.linalg.norm(vt - v):.1f}  (should be >> 0)")

    cqcc_vector(noise, sr)  # warm up
    t = time.time()
    for _ in range(5):
        cqcc_vector(noise, sr)
    dt = (time.time() - t) / 5
    print(f"\nspeed: {dt*1000:.1f} ms/clip -> {1/dt:.1f} clips/s")
    print(f"153,240 clips single-threaded = {153240*dt/3600:.1f} h"
          f"  |  across 16 procs = {153240*dt/3600/16*60:.0f} min")

    # --- the fused-matrix claim, measured rather than asserted -----------
    # The docstring says the fused `op` matrix is an exact refactor and worth
    # roughly 20x. Both halves are checked here so the number in the write-up
    # is reproducible: an earlier comment claimed ~100x purely from the shapes
    # involved, and timing it showed that was about five times too generous.
    from scipy.interpolate import CubicSpline

    n_frames = 251
    log_p = rng.normal(size=(p["n_bins"], n_frames))

    t = time.time()
    for _ in range(10):
        interp = CubicSpline(p["freqs"], log_p, axis=0)(p["grid"])
        naive = dct(interp, type=2, axis=0, norm="ortho")[:CF + 1]
    t_naive = (time.time() - t) / 10

    t = time.time()
    for _ in range(10):
        fused = p["op"] @ log_p
    t_fused = (time.time() - t) / 10

    print(f"\nfused-matrix check, {n_frames} frames:")
    print(f"  naive  spline->{len(p['grid'])} pts + DCT : {t_naive*1000:7.1f} ms")
    print(f"  fused  ({CF+1} x {p['n_bins']}) matmul      : {t_fused*1000:7.1f} ms")
    print(f"  speedup {t_naive/t_fused:.1f}x   "
          f"max|diff| {np.abs(naive - fused).max():.1e} (exact refactor)")
