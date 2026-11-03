# Third-party reference code — not written for this project

The files in this directory are the **official CQCC implementation** shipped
with the ASVspoof challenge baselines. They are vendored here unmodified so
that the port in `src/cqcc.py` can be checked against its source, and so the
origin of the algorithm is unambiguous.

**Source:**
https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-CQCC-GMM/python/CQCC

**Authors:** Massimiliano Todisco, Héctor Delgado, Nicholas Evans (EURECOM, France)

**Citation:**
> M. Todisco, H. Delgado, and N. Evans. "A New Feature for Automatic Speaker
> Verification Anti-Spoofing: Constant Q Cepstral Coefficients."
> *Proc. Odyssey — The Speaker and Language Recognition Workshop*, 2016.

**Licence:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International (CC BY-NC-SA 4.0) — https://creativecommons.org/licenses/by-nc-sa/4.0/

This directory is **not executed** by the project. `src/cqcc.py` is an
independent implementation that follows the reference step for step; these
files exist only so the two can be compared.

## Where the port deviates, and why

1. **`librosa.vqt` replaces the MATLAB CQT toolbox.** The reference passes
   `gamma = 228.7·(2^(1/B) − 2^(−1/B))` into the Schörkhuber–Klapuri toolbox,
   which offsets every filter's bandwidth. `librosa.vqt` uses the identical
   convention — filter length `Q·sr/(f + γ/α)` — so the same gamma reproduces
   the same filterbank. This is not cosmetic: without the offset the lowest
   filter at `fmin = 15.625 Hz` is 141,311 samples (8.8 s) and cannot be
   evaluated on a 4-second clip at all.

2. **Real spline interpolation replaces an approximation.** For the
   geometric→linear resampling, `cqcc.py` in the reference calls
   `librosa.resample` at a hard-coded rate ratio, and its own inline comment
   notes the result is *"a little bit different from results used by Matlab
   resample"*. The MATLAB line being replaced is a spline interpolation onto
   a uniform frequency grid, which `src/cqcc.py` performs directly — closer
   to the reference behaviour, not further from it.

3. **Resampling and DCT are fused into one matrix.** Both operations are
   linear and only the first 20–30 cepstral coefficients are kept, so they
   compose into a single precomputed `(n_keep, n_bins)` operator. Verified
   identical to the unfused path at ~1e-16 relative error (machine epsilon),
   and roughly 20× faster (measured) than interpolating to ~8,100 points and running an
   8,100-point DCT per clip.
