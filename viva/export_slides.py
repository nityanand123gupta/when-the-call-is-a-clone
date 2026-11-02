"""Export each slide to PNG so the deck can be eyeballed, not just built.

    python viva/export_slides.py

A deck that builds without error can still have clipped text, collided
labels or an empty-looking slide. The only way to know is to look at it.
"""
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DECK = ROOT / "mid_eval_presentation.pptx"
OUT = ROOT / "slide_png"


def export(src=DECK, out=OUT, width=1600, height=900):
    import win32com.client

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    app = win32com.client.Dispatch("PowerPoint.Application")
    deck = None
    try:
        deck = app.Presentations.Open(str(src.resolve()), ReadOnly=True,
                                      WithWindow=False)
        for i, slide in enumerate(deck.Slides, 1):
            slide.Export(str((out / f"slide_{i:02d}.png").resolve()),
                         "PNG", width, height)
        n = deck.Slides.Count
    finally:
        if deck is not None:
            deck.Close()
        app.Quit()
    return n, out


if __name__ == "__main__":
    n, out = export()
    print(f"exported {n} slides -> {out}")
