"""Simulating a telephone channel — Tier 3.

The whole motivation for this project is that voice-cloning fraud arrives as a
**phone call**, not as a clean audio file. A phone call does three things to
speech, and all three are plausible ways to break a detector:

1. **Band-limiting.** Telephony keeps roughly 300-3400 Hz and throws the rest
   away. This is the part that should matter most here, because vocoder
   artifacts — the things an anti-spoofing model is supposed to detect — live
   disproportionately at high frequencies. The channel deletes the evidence.

2. **Downsampling to 8 kHz.** Everything above 4 kHz is gone entirely, which
   is a harder cut than the band-pass alone.

3. **G.711 companding.** The signal is quantised to 8 bits, but not uniformly:
   it is compressed logarithmically first, so quiet parts get finer resolution
   than loud parts. This keeps speech intelligible at 8 bits but adds
   quantisation noise that scales with amplitude.

We apply all three and then resample back to 16 kHz, because that is what both
models expect as input. Upsampling obviously cannot restore the lost
high-frequency content — the point is to feed the models audio that has been
through a phone line while keeping the input format identical, so nothing else
about the comparison changes.

This is a *simulation*, not a real call. It leaves out packet loss, jitter,
acoustic echo and handset response. Those would make things worse, not better,
so treating this as an optimistic estimate of telephony performance is the
honest reading.

Run `python telephony.py` to see the effect measured on a real clip.
"""
import numpy as np
import scipy.signal

from config import SAMPLE_RATE

PHONE_RATE = 8000          # the sample rate of the telephone network
BAND = (300.0, 3400.0)     # ITU-T G.712 passband
MU = 255                   # G.711 mu-law companding parameter (North America)


# --------------------------------------------------------------------------
# G.711 mu-law companding
# --------------------------------------------------------------------------
def mulaw_encode(x):
    """Float waveform in [-1, 1] -> 8-bit mu-law codes (0..255).

    The compression curve is

        y = sign(x) * ln(1 + mu|x|) / ln(1 + mu)

    which spends more code words on quiet samples than loud ones. That is why
    8-bit telephony sounds acceptable where 8-bit uniform quantisation would
    sound obviously grainy.
    """
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    # map [-1, 1] onto the 256 available levels
    return np.clip(((y + 1) / 2 * 255 + 0.5).astype(np.int16), 0, 255)


def mulaw_decode(codes):
    """8-bit mu-law codes -> float waveform. Inverse of the curve above."""
    y = codes.astype(np.float32) / 255 * 2 - 1
    x = np.sign(y) * ((1 + MU) ** np.abs(y) - 1) / MU
    return x.astype(np.float32)


# --------------------------------------------------------------------------
# the full channel
# --------------------------------------------------------------------------
_FILTER_CACHE = {}


def _bandpass(sr):
    """4th-order Butterworth band-pass, as second-order sections.

    SOS rather than transfer-function coefficients because a high-order IIR
    filter expressed as b/a is numerically fragile; SOS is the stable form.
    """
    if sr not in _FILTER_CACHE:
        nyq = sr / 2
        lo, hi = BAND[0] / nyq, min(BAND[1] / nyq, 0.999)
        _FILTER_CACHE[sr] = scipy.signal.butter(4, [lo, hi], btype="band",
                                                output="sos")
    return _FILTER_CACHE[sr]


def apply_telephony(wav, sr=SAMPLE_RATE):
    """Push a waveform through a simulated phone line and back to 16 kHz.

    band-pass -> downsample to 8 kHz -> G.711 -> upsample to 16 kHz
    """
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav

    # 1. restrict to the telephone passband.
    #    sosfiltfilt runs the filter forwards then backwards, which cancels
    #    the phase response. A causal sosfilt leaves tens of milliseconds of
    #    group delay, shifting the whole clip against the original; that is a
    #    distortion of our own making rather than anything a phone line does,
    #    and it would show up as a misalignment rather than as band-limiting.
    out = scipy.signal.sosfiltfilt(_bandpass(sr), wav).astype(np.float32)

    # 2. down to 8 kHz (resample_poly filters properly, so no aliasing)
    if sr != PHONE_RATE:
        g = np.gcd(int(sr), PHONE_RATE)
        out = scipy.signal.resample_poly(out, PHONE_RATE // g, int(sr) // g)

    # 3. 8-bit mu-law round trip — this is the lossy, irreversible step
    peak = np.max(np.abs(out)) or 1.0
    out = mulaw_decode(mulaw_encode(out / peak)) * peak

    # 4. back to 16 kHz so the models see their expected input format
    if sr != PHONE_RATE:
        g = np.gcd(int(sr), PHONE_RATE)
        out = scipy.signal.resample_poly(out, int(sr) // g, PHONE_RATE // g)

    # resample_poly can be a sample or two off; trim or pad to match
    if len(out) > len(wav):
        out = out[:len(wav)]
    elif len(out) < len(wav):
        out = np.pad(out, (0, len(wav) - len(out)))
    return np.ascontiguousarray(out, dtype=np.float32)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    from data import InTheWild

    itw = InTheWild()
    wav = itw.get(0)
    deg = apply_telephony(wav)

    def band_energy(x, lo, hi, sr=SAMPLE_RATE):
        f, p = scipy.signal.welch(x, sr, nperseg=1024)
        m = (f >= lo) & (f < hi)
        return float(p[m].sum())

    print("effect of the simulated phone channel on one real clip\n")
    print(f"{'band (Hz)':>14s} {'original':>12s} {'telephony':>12s} "
          f"{'change':>10s}   note")
    bands = [(0, 200, "below passband"), (200, 300, "transition"),
             (300, 3400, "TELEPHONE PASSBAND"), (3400, 4000, "transition"),
             (4000, 8000, "removed by 8 kHz sampling")]
    for lo, hi, note in bands:
        a, b = band_energy(wav, lo, hi), band_energy(deg, lo, hi)
        ratio = 10 * np.log10((b + 1e-20) / (a + 1e-20))
        print(f"{lo:6d}-{hi:<7d} {a:12.2e} {b:12.2e} {ratio:+9.1f} dB   {note}")

    print(f"\nlength preserved : {len(wav)} -> {len(deg)}")
    print(f"correlation      : {np.corrcoef(wav, deg)[0,1]:+.3f}  "
          f"(high: the passband survives, which is the point)")
    print("\nThe passband is nearly untouched; everything above 4 kHz is gone.")
    print("That upper band is where vocoder artifacts concentrate, so the")
    print("channel deletes much of what a spoofing detector relies on.")
