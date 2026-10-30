"""Loading audio — the one place both models get their data from.

This is probably the most important file for understanding the experiment, so
it is worth reading before anything else.

The project compares two very different approaches: hand-designed acoustic
features fed to a GMM/SVM, and a 94-million-parameter neural network. For that
comparison to mean anything, both have to see *exactly* the same audio. If the
classical side quietly got whole utterances while the neural side got 4-second
crops, any difference in results could just be the preprocessing.

So everything goes through this module, and specifically through fix_length():

    16 kHz mono, exactly 4 seconds
    shorter clips  -> the audio is repeated until it fills 4 s
    longer clips   -> cropped (randomly during training, from the centre at
                      evaluation so the scores are repeatable)

Why repeat rather than pad with silence: a silent tail is itself a pattern a
model can learn, and it would be an artifact of our preprocessing rather than
anything about the audio.

The two datasets are stored quite differently — ASVspoof clips are FLAC bytes
embedded inside parquet files, In-the-Wild clips are ordinary .wav files on
disk — but both are exposed here with the same small interface, so nothing
downstream has to care which is which.

One rule is enforced strictly: **labels always come from the official ASVspoof
protocol files, never from the audio mirror we download.** The mirror supplies
sound and nothing else. Even a corrupted mirror could then only ever give us
bad audio, never bad ground truth.
"""
import io
import csv
import functools

import numpy as np
import soundfile as sf
import librosa
import pyarrow.parquet as pq

from config import (SAMPLE_RATE, CLIP_SAMPLES, PARQUET, PROTOCOL,
                    ITW_ROOT, ITW_META, BONAFIDE, SPOOF)

AUDIO_COLS = ["audio", "audio_file_name", "system_id", "key"]


# --------------------------------------------------------------------------
# waveform helpers
# --------------------------------------------------------------------------
def decode(raw, target_sr=SAMPLE_RATE):
    """FLAC/WAV bytes -> mono float32 at target_sr."""
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


def read_file(path, target_sr=SAMPLE_RATE):
    """Audio file on disk -> mono float32 at target_sr."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


def fix_length(wav, train=False, rng=None, n=CLIP_SAMPLES):
    """Force a waveform to exactly n samples.

    Short clips are repeat-padded (ASVspoof convention — silence padding would
    hand the model an artificial cue). Long clips are randomly cropped during
    training for augmentation, centre-cropped at eval time so scores are
    deterministic and reruns are comparable.
    """
    length = len(wav)
    if length == 0:
        return np.zeros(n, dtype=np.float32)
    if length < n:
        wav = np.tile(wav, int(np.ceil(n / length)))[:n]
    elif length > n:
        if train:
            rng = rng or np.random.default_rng()
            start = int(rng.integers(0, length - n + 1))
        else:
            start = (length - n) // 2
        wav = wav[start:start + n]
    return np.ascontiguousarray(wav, dtype=np.float32)


# --------------------------------------------------------------------------
# ASVspoof 2019 LA
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def read_protocol(split):
    """file_id -> (label, attack_id) straight from the official protocol file.

    Labels always come from here, never from the mirror, so the mirror can
    only ever supply audio — not ground truth.
    """
    out = {}
    with open(PROTOCOL[split]) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                out[p[1]] = (SPOOF if p[4] == "spoof" else BONAFIDE, p[3])
    return out


class ASVspoofSplit:
    """One ASVspoof split, with the FLAC bytes held in RAM.

    train/dev are ~1.6 GB each, which is fine. eval is ~4.4 GB — pass
    `lazy=True` to stream it from disk in row-group batches instead.
    """

    def __init__(self, split, lazy=False):
        self.split = split
        self.lazy = lazy
        proto = read_protocol(split)

        tbl = pq.read_table(PARQUET[split],
                            columns=["audio_file_name", "system_id", "key"])
        names = tbl.column("audio_file_name").to_pylist()
        self.keys = [n[:-5] if n.endswith(".flac") else n for n in names]

        # ground truth from the official protocol, not from the mirror
        self.labels = np.array([proto[k][0] for k in self.keys], dtype=np.int64)
        self.attacks = np.array([proto[k][1] for k in self.keys], dtype=object)

        self._bytes = None
        if not lazy:
            self._bytes = self._load_bytes()

    def _load_bytes(self):
        col = pq.read_table(PARQUET[self.split], columns=["audio"]).column("audio")
        return [r["bytes"] if isinstance(r, dict) else r for r in col.to_pylist()]

    def __len__(self):
        return len(self.keys)

    def read(self, i):
        if self._bytes is None:
            raise RuntimeError("split opened lazily — use iter_batches() instead")
        return decode(self._bytes[i])

    def get(self, i, train=False, rng=None):
        return fix_length(self.read(i), train=train, rng=rng)

    def load_subset_bytes(self, indices):
        """FLAC bytes for selected rows only, streamed from parquet.

        Reading the whole 'audio' column just to keep a few thousand clips
        peaks at the full split size (1.6 GB for dev, 4.4 GB for eval), which
        is enough to push training off this machine. This keeps only one
        row-group batch live at a time.
        """
        want = set(int(i) for i in indices)
        pf = pq.ParquetFile(PARQUET[self.split])
        out, pos = {}, 0
        for batch in pf.iter_batches(batch_size=256, columns=["audio"]):
            recs = batch.column("audio").to_pylist()
            for r in recs:
                if pos in want:
                    out[pos] = r["bytes"] if isinstance(r, dict) else r
                pos += 1
            if len(out) == len(want):
                break
        return [out[int(i)] for i in indices]

    def iter_byte_blocks(self, block=3000):
        """Yield (start, bytes_list) over the split in one pass.

        load_subset_bytes restarts the parquet scan each time it is called,
        so asking for 24 sequential blocks re-reads the file 24 times. This
        walks it once and hands out blocks as it goes, which is what any
        sequential pass over a split actually wants.
        """
        pf = pq.ParquetFile(PARQUET[self.split])
        buf, start = [], 0
        for batch in pf.iter_batches(batch_size=256, columns=["audio"]):
            for r in batch.column("audio").to_pylist():
                buf.append(r["bytes"] if isinstance(r, dict) else r)
                if len(buf) == block:
                    yield start, buf
                    start += len(buf)
                    buf = []
        if buf:
            yield start, buf

    def iter_batches(self, batch_size=256):
        """Stream (waveforms, labels, attacks, keys) without holding it all.

        Row order matches self.keys/self.labels, so indices line up.
        """
        pf = pq.ParquetFile(PARQUET[self.split])
        i = 0
        for batch in pf.iter_batches(batch_size=batch_size, columns=["audio"]):
            recs = batch.column("audio").to_pylist()
            wavs = [decode(r["bytes"] if isinstance(r, dict) else r) for r in recs]
            j = i + len(wavs)
            yield wavs, self.labels[i:j], self.attacks[i:j], self.keys[i:j]
            i = j

    def summary(self):
        n_sp = int((self.labels == SPOOF).sum())
        return (f"{self.split}: {len(self)} clips "
                f"({len(self) - n_sp} bonafide / {n_sp} spoof), "
                f"{len(set(self.attacks[self.labels == SPOOF]))} attack types")


# --------------------------------------------------------------------------
# In-the-Wild (Tier 2)
# --------------------------------------------------------------------------
class InTheWild:
    """In-the-Wild: .wav files on disk + meta.csv (file, speaker, label)."""

    def __init__(self):
        self.paths, labels = [], []
        with open(ITW_META, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row = {k.strip().lower(): v for k, v in row.items()}
                self.paths.append(ITW_ROOT / row["file"].strip())
                labels.append(BONAFIDE if row["label"].strip().lower().startswith("bona")
                              else SPOOF)
        self.labels = np.array(labels, dtype=np.int64)
        self.attacks = np.array(["ITW"] * len(labels), dtype=object)
        self.keys = [p.name for p in self.paths]

    def __len__(self):
        return len(self.paths)

    def read(self, i):
        return read_file(self.paths[i])

    def get(self, i, train=False, rng=None):
        return fix_length(self.read(i), train=train, rng=rng)

    def summary(self):
        n_sp = int((self.labels == SPOOF).sum())
        return (f"in-the-wild: {len(self)} clips "
                f"({len(self) - n_sp} bonafide / {n_sp} spoof)")


class InTheWildTelephony(InTheWild):
    """Tier 3 — the same In-the-Wild clips, pushed through a phone line.

    Deliberately the *same clips* as Tier 2, so the only thing that changes
    between the two tiers is the channel. Any drop from Tier 2 to Tier 3 is
    therefore attributable to the telephony simulation and nothing else:
    same speakers, same cloning tools, same recordings.

    The codec is applied on read rather than written to disk as a second copy
    of the dataset, which would cost another 8 GB for no benefit.
    """

    apply_codec = True          # extract_split checks this flag

    def read(self, i):
        from telephony import apply_telephony
        return apply_telephony(super().read(i))

    def summary(self):
        n_sp = int((self.labels == SPOOF).sum())
        return (f"in-the-wild + telephony: {len(self)} clips "
                f"({len(self) - n_sp} bonafide / {n_sp} spoof)")


if __name__ == "__main__":
    import time
    for sp in ("train", "dev"):
        t = time.time()
        d = ASVspoofSplit(sp)
        w = d.get(0)
        print(f"{d.summary()}  | loaded in {time.time()-t:.1f}s | "
              f"clip0 {d.keys[0]} -> {w.shape} {w.dtype} "
              f"[{w.min():.3f}, {w.max():.3f}]")
    d = ASVspoofSplit("eval", lazy=True)
    print(d.summary(), "| lazy")
    try:
        itw = InTheWild()
        w = itw.get(0)
        print(f"{itw.summary()} | clip0 {itw.keys[0]} -> {w.shape}")
    except FileNotFoundError:
        print("in-the-wild: not extracted yet")
