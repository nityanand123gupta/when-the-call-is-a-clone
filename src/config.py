"""Central config: all paths and audio constants live here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
CACHE = DATA / "cache"
for _d in (RESULTS, CHECKPOINTS, CACHE):
    _d.mkdir(parents=True, exist_ok=True)

# Audio settings — every clip from every dataset is forced through these,
# so the classical and modern models always see identical input.
SAMPLE_RATE = 16000
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)  # 64000

# ---- ASVspoof 2019 LA ----
# Audio comes from the HuggingFace parquet mirror (Bisher/ASVspoof_2019_LA);
# the Edinburgh origin server was serving at 0.08 MB/s. The mirror is verified
# byte-for-byte against the official protocols by src/verify_parquet.py.
PARQUET = {
    "train": DATA / "parquet" / "train-00000-of-00001.parquet",
    "dev":   DATA / "parquet" / "validation-00000-of-00001.parquet",
    "eval":  DATA / "parquet" / "test-00000-of-00001.parquet",
}
# Official protocol files (ground truth for labels + attack ids).
PROTOCOL = {
    "train": DATA / "protocols" / "ASVspoof2019.LA.cm.train.trn.txt",
    "dev":   DATA / "protocols" / "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval":  DATA / "protocols" / "ASVspoof2019.LA.cm.eval.trl.txt",
}

# ---- In-the-Wild (Tier 2) ----
ITW_ZIP = DATA / "release_in_the_wild.zip"
ITW_ROOT = DATA / "release_in_the_wild"
ITW_META = ITW_ROOT / "meta.csv"

# Labels: 0 = bonafide (real), 1 = spoof (cloned/fake) — everywhere.
BONAFIDE, SPOOF = 0, 1

SEED = 1337
