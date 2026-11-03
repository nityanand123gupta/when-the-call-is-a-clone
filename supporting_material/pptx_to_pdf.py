"""Convert the deck to PDF using the installed PowerPoint.

    python supporting_material/pptx_to_pdf.py [input.pptx] [output.pdf]

PowerPoint's own exporter is used rather than a third-party renderer so the
PDF matches exactly what the examiner sees when the deck is opened — same
fonts, same table rendering, same spacing.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_IN = ROOT / "mid_eval_presentation.pptx"
PDF_DIR = ROOT / "pdf"      # every generated PDF lands here

PDF_FORMAT = 32          # ppSaveAsPDF


def convert(src: Path, dst: Path) -> Path:
    import win32com.client

    src, dst = src.resolve(), dst.resolve()
    if not src.exists():
        raise FileNotFoundError(src)

    app = win32com.client.Dispatch("PowerPoint.Application")
    deck = None
    try:
        # WithWindow=False keeps it headless; ReadOnly avoids touching the
        # source file at all.
        deck = app.Presentations.Open(str(src), ReadOnly=True,
                                      WithWindow=False)
        deck.SaveAs(str(dst), PDF_FORMAT)
    finally:
        if deck is not None:
            deck.Close()
        app.Quit()
    return dst


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IN
    PDF_DIR.mkdir(exist_ok=True)
    dst = (Path(sys.argv[2]) if len(sys.argv) > 2
           else PDF_DIR / (src.stem + ".pdf"))
    out = convert(src, dst)
    print(f"{src.name} -> {out}  ({out.stat().st_size/1024:.0f} KB)")
