"""Execute the notebooks in place so they carry their outputs.

    python supporting_material/execute_notebooks.py [01 02 ...]

A notebook with empty cells asks the reader to run it before they can learn
anything. Executing them means the repository can simply be read. Everything
expensive is cached, so this is minutes rather than hours.

Each notebook runs in its own kernel process with a generous timeout; a
failure is reported with the offending cell rather than silently truncating.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parent.parent / "voice_deepfake_detection"
NB = ROOT / "notebooks"
TIMEOUT = 7200          # per cell; the training cell can be long


def run(path):
    print(f"\n{'='*70}\n{path.name}\n{'='*70}", flush=True)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=TIMEOUT, kernel_name="python3",
                            resources={"metadata": {"path": str(NB)}},
                            allow_errors=False)
    t0 = time.time()
    try:
        client.execute()
        nbformat.write(nb, path)
        print(f"  OK   {path.name} in {(time.time()-t0)/60:.1f} min")
        return True
    except CellExecutionError as e:
        nbformat.write(nb, path)        # keep partial output for debugging
        msg = str(e).strip().splitlines()
        print(f"  FAIL {path.name} after {(time.time()-t0)/60:.1f} min")
        print("       " + "\n       ".join(msg[-6:]))
        return False


def main():
    want = sys.argv[1:]
    books = sorted(NB.glob("*.ipynb"))
    if want:
        books = [b for b in books if any(b.name.startswith(w) for w in want)]

    ok = []
    for b in books:
        ok.append((b.name, run(b)))

    print(f"\n{'='*70}")
    for name, good in ok:
        print(f"  {'OK  ' if good else 'FAIL'}  {name}")
    return 0 if all(g for _, g in ok) else 1


if __name__ == "__main__":
    sys.exit(main())
