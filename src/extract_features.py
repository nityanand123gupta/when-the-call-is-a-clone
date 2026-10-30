"""Extract classical features for every split.

    python src/extract_features.py [split ...]      # default: all four

Produces, per split and per feature family, a pooled .npy (the proposal's
configuration) and a frame-level .npy memmap (for the additional baseline
GMM). Safe to re-run: anything already cached is skipped.
"""
import os

# Pin every BLAS/OpenMP pool to a single thread BEFORE numpy is imported.
# Each worker process is already one unit of parallelism; letting numpy spawn
# its own thread pool inside all 16 of them oversubscribes the 20 cores and
# costs roughly 3x throughput. Children inherit these via spawn.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                          # noqa: E402
import time                                         # noqa: E402
import warnings                                     # noqa: E402

warnings.filterwarnings("ignore")

from data import ASVspoofSplit, InTheWild          # noqa: E402
from features import extract_split, ALL_KINDS      # noqa: E402

SPLITS = ["train", "dev", "eval", "itw"]


def open_split(name):
    """Open a split WITHOUT pulling its audio into memory.

    extract_split materialises the FLAC bytes only if something actually
    needs extracting. Constructing eagerly here loaded 1.6-4.4 GB per split
    even when every feature was already cached, which is enough to raise
    MemoryError on a 16 GB machine with the feature cache in page cache.
    """
    if name == "itw":
        return InTheWild(), "itw", "all"        # paths on disk, nothing loaded
    return ASVspoofSplit(name, lazy=True), "asv", name


def main(which):
    t0 = time.time()
    for name in which:
        print(f"\n{'='*72}\n{name.upper()}\n{'='*72}", flush=True)
        obj, dataset, split = open_split(name)
        print(f"  {obj.summary()}", flush=True)
        extract_split(obj, dataset, split, kinds=ALL_KINDS, want_frames=True)
        del obj
    print(f"\n{'='*72}\nALL DONE in {(time.time()-t0)/60:.1f} min\n{'='*72}")


if __name__ == "__main__":
    main(sys.argv[1:] or SPLITS)
