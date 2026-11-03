"""Render the two presentation markdown documents to HTML and PDF.

    python supporting_material/render_docs.py

THEORY_GUIDE.md and PRESENTATION_NOTES.md are the sources of truth; the .html
and .pdf next to them are generated copies handed to a reader who would rather
not open a markdown file.

This script exists because those copies previously had no generator. They were
produced once by hand, and then silently went stale the moment either markdown
file was edited — which is exactly what happened when the project scope
changed. Anything derived from a source file needs a one-command way to rebuild
it, or it will eventually disagree with the thing it was derived from.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ("THEORY_GUIDE", "PRESENTATION_NOTES")
PDF_DIR = ROOT / "pdf"      # every generated PDF lands here

CSS = """body{font-family:Georgia,serif;max-width:860px;margin:0 auto;\
padding:40px 28px;line-height:1.62;color:#1a1a1a}
h1{font-size:27px;color:#10233d;border-bottom:2px solid #10233d;padding-bottom:8px}
h2{font-size:21px;color:#10233d;margin-top:34px;border-bottom:1px solid #d8d8d8;\
padding-bottom:5px}
h3{font-size:16.5px;color:#2a4a6d;margin-top:22px}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px}
th,td{border:1px solid #d8d8d8;padding:7px 10px;text-align:left}
th{background:#10233d;color:#fff}
tr:nth-child(even){background:#f7f7f5}
code{background:#eef0f2;padding:1px 5px;border-radius:3px;font-size:13px}
blockquote{border-left:4px solid #2a78d6;margin:14px 0;padding:8px 16px;\
background:#f3f6fa;font-style:normal}
strong{color:#10233d}"""


def to_html(md_path: Path, html_path: Path) -> Path:
    import markdown

    body = markdown.markdown(
        md_path.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html_path.write_text(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{md_path.stem}</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>",
        encoding="utf-8",
    )
    return html_path


def to_pdf(html_path: Path, pdf_path: Path) -> Path:
    from xhtml2pdf import pisa

    with open(pdf_path, "wb") as out:
        # xhtml2pdf writes a non-fatal status object; raise only on hard error
        status = pisa.CreatePDF(html_path.read_text(encoding="utf-8"), dest=out)
    if status.err:
        raise RuntimeError(f"PDF conversion failed for {html_path.name}")
    return pdf_path


def render(stem: str) -> tuple[Path, Path]:
    md = ROOT / f"{stem}.md"
    if not md.exists():
        raise FileNotFoundError(md)
    html = to_html(md, ROOT / f"{stem}.html")
    PDF_DIR.mkdir(exist_ok=True)
    pdf = to_pdf(html, PDF_DIR / f"{stem}.pdf")
    return html, pdf


if __name__ == "__main__":
    stems = sys.argv[1:] or DOCS
    for stem in stems:
        html, pdf = render(stem)
        print(f"{stem}.md -> {html.name} ({html.stat().st_size/1024:.0f} KB)"
              f"  +  {pdf.name} ({pdf.stat().st_size/1024:.0f} KB)")
