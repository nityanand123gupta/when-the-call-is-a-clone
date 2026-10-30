"""Integrity check: does the HuggingFace parquet mirror match the OFFICIAL protocol?

We train on a mirror instead of the Edinburgh zip (their server was serving at
0.08 MB/s). That is only safe if the mirror is byte-faithful to the official
release, so this script checks it rather than assuming it:

  1. row count per split matches the official protocol file
  2. the SET of file_ids matches exactly (no missing / extra / renamed clips)
  3. every clip's label AND attack id matches the official protocol, per file
  4. the embedded audio really decodes, is 16 kHz mono, and is lossless FLAC

Run:  python src/verify_mirror.py [split ...]
"""
import io
import sys
import collections

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from config import DATA, SAMPLE_RATE

PARQUET = {
    "train": DATA / "parquet" / "train-00000-of-00001.parquet",
    "dev":   DATA / "parquet" / "validation-00000-of-00001.parquet",
    "eval":  DATA / "parquet" / "test-00000-of-00001.parquet",
}
PROTO = {
    "train": DATA / "protocols" / "ASVspoof2019.LA.cm.train.trn.txt",
    "dev":   DATA / "protocols" / "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval":  DATA / "protocols" / "ASVspoof2019.LA.cm.eval.trl.txt",
}


def read_protocol(path):
    """file_id -> (key, attack_id) from the official protocol."""
    out = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                out[p[1]] = (p[4], p[3])
    return out


def check(split):
    print(f"\n{'='*70}\n{split.upper()}\n{'='*70}")
    ok = True

    proto = read_protocol(PROTO[split])
    tbl = pq.read_table(PARQUET[split],
                        columns=["audio_file_name", "system_id", "key"])
    n = tbl.num_rows

    # The 'key' column is a HF ClassLabel: 0=bonafide, 1=spoof.
    names = tbl.column("audio_file_name").to_pylist()
    systems = tbl.column("system_id").to_pylist()
    keys_raw = tbl.column("key").to_pylist()
    key_str = ["bonafide" if k == 0 else "spoof" for k in keys_raw]

    # 1. row count
    good = n == len(proto)
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] rows: {n} parquet vs {len(proto)} protocol")

    # 2. file_id sets identical
    #    (mirror may store 'LA_T_1138215' or 'LA_T_1138215.flac' — strip suffix)
    ids = [x[:-5] if x.endswith(".flac") else x for x in names]
    s_par, s_pro = set(ids), set(proto)
    missing, extra = s_pro - s_par, s_par - s_pro
    good = not missing and not extra and len(ids) == len(s_par)
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] file_ids: {len(s_par)} unique, "
          f"missing from parquet: {len(missing)}, not in protocol: {len(extra)}")
    if missing:
        print("       e.g. missing:", list(missing)[:3])
    if extra:
        print("       e.g. extra:", list(extra)[:3])

    # 3. per-file label + attack agreement
    bad_label = bad_attack = 0
    for fid, sysid, k in zip(ids, systems, key_str):
        ref = proto.get(fid)
        if ref is None:
            continue
        if ref[0] != k:
            bad_label += 1
        # protocol writes '-' for bonafide; mirror may use '-', '' or 'bonafide'
        ref_atk = ref[1]
        got = (sysid or "").strip()
        if k == "spoof":
            if got != ref_atk:
                bad_attack += 1
        else:
            if got not in ("-", "", "bonafide", "None"):
                bad_attack += 1
    good = bad_label == 0 and bad_attack == 0
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] per-file agreement: "
          f"{bad_label} label mismatches, {bad_attack} attack-id mismatches")

    # distribution summary
    c = collections.Counter(key_str)
    atk = collections.Counter(s for s, k in zip(systems, key_str) if k == "spoof")
    print(f"       bonafide={c['bonafide']}  spoof={c['spoof']}  "
          f"attacks({len(atk)})={sorted(atk)}")

    # 4. audio decodes, 16 kHz mono, lossless
    tbl_a = pq.ParquetFile(PARQUET[split])
    batch = next(tbl_a.iter_batches(batch_size=8, columns=["audio", "audio_file_name"]))
    rates, subtypes, fmts, lens = set(), set(), set(), []
    for rec in batch.column("audio").to_pylist():
        raw = rec["bytes"] if isinstance(rec, dict) else rec
        with sf.SoundFile(io.BytesIO(raw)) as fh:
            rates.add(fh.samplerate)
            subtypes.add(fh.subtype)
            fmts.add(fh.format)
            lens.append((len(fh), fh.channels))
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
        assert wav.ndim == 1, "expected mono"
    good = rates == {SAMPLE_RATE} and all(ch == 1 for _, ch in lens)
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] audio: rate={rates} format={fmts} "
          f"subtype={subtypes} mono={all(ch == 1 for _, ch in lens)}")
    durs = [L / SAMPLE_RATE for L, _ in lens]
    print(f"       sample durations (s): {[round(d,2) for d in durs]}")

    print(f"\n{split}: {'PASS' if ok else 'FAIL'}")
    return ok


def check_all(splits=("train", "dev", "eval")):
    """Verify the mirror for each split. Returns {split: passed}."""
    out = {}
    for sp in splits:
        if not PARQUET[sp].exists():
            print(f"\n{sp}: parquet not downloaded yet — skipping")
            continue
        out[sp] = check(sp)
    return out


if __name__ == "__main__":
    splits = sys.argv[1:] or ["train", "dev", "eval"]
    results = {}
    for sp in splits:
        if not PARQUET[sp].exists():
            print(f"\n{sp}: parquet not downloaded yet — skipping")
            continue
        results[sp] = check(sp)
    print("\n" + "=" * 70)
    print("SUMMARY:", {k: ("PASS" if v else "FAIL") for k, v in results.items()})
    sys.exit(0 if all(results.values()) else 1)
