"""Render the two presentation markdown documents to HTML and PDF.

    python supporting_material/render_docs.py [STEM ...]

THEORY_GUIDE.md and PRESENTATION_NOTES.md are the sources of truth; the .html
beside them and the .pdf in pdf/ are generated copies for a reader who would
rather not open a markdown file.

Two things here are deliberate and were both bugs once.

**Lists need a blank line before them.** The markdown is written as

    **If asked:**
    - first question
    - second question

which reads fine as text, but Python-Markdown treats a list that starts on the
line directly after a paragraph as a lazy continuation of that paragraph. The
bullets came out run together into one long line. `_fix_lists` inserts the
blank line at render time so the markdown stays pleasant to edit.

**PDFs are printed by headless Chrome, not xhtml2pdf.** xhtml2pdf supports
only a small subset of CSS: it ignored the page margins, mishandled
`max-width` with `margin:0 auto`, and turned the line spacing into enormous
vertical gaps. Chrome applies the real print stylesheet, so what the PDF shows
is what the HTML says.
"""
import re
import sys
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ("THEORY_GUIDE", "PRESENTATION_NOTES", "VIVA_QUESTIONS")
PDF_DIR = ROOT / "pdf"      # every generated PDF lands here

CHROME_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/usr/bin/google-chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)

CSS = """
@page { size: A4; margin: 18mm 20mm; }

body {
  font-family: "Segoe UI", -apple-system, system-ui, sans-serif;
  font-size: 10.5pt;
  line-height: 1.45;
  color: #1a1a1a;
  margin: 0;
}

h1 {
  font-size: 20pt; color: #10233d; margin: 0 0 4pt;
  border-bottom: 2px solid #10233d; padding-bottom: 5pt;
}
h2 {
  font-size: 14pt; color: #10233d; margin: 18pt 0 6pt;
  border-bottom: 1px solid #d8d8d8; padding-bottom: 3pt;
  page-break-after: avoid;
}
h3 { font-size: 11.5pt; color: #2a4a6d; margin: 12pt 0 4pt;
     page-break-after: avoid; }
h1 + p, h2 + p, h3 + p { margin-top: 0; }

p { margin: 0 0 6pt; orphans: 3; widows: 3; }

/* The notes are mostly bullet lists. Tight, hanging-indent, no gap before
   the first item -- the heading above it is its label. */
ul, ol { margin: 0 0 7pt; padding-left: 17pt; }
li { margin: 0 0 2.5pt; }
li > ul, li > ol { margin-top: 2.5pt; }

table {
  border-collapse: collapse; width: 100%; margin: 7pt 0 10pt;
  font-size: 9pt; page-break-inside: avoid;
}
th, td { border: 1px solid #d8d8d8; padding: 3.5pt 6pt; text-align: left;
         vertical-align: top; }
th { background: #10233d; color: #fff; font-weight: 600; }
tr:nth-child(even) { background: #f7f7f5; }

code { background: #eef0f2; padding: 0.5pt 3pt; border-radius: 2px;
       font-family: Consolas, "Courier New", monospace; font-size: 9pt; }
pre { background: #f4f5f7; padding: 7pt 9pt; border-radius: 3px;
      border-left: 3px solid #c3c2b7; font-size: 8.5pt; line-height: 1.35;
      overflow-wrap: break-word; white-space: pre-wrap;
      page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }

blockquote {
  border-left: 3px solid #2a78d6; margin: 7pt 0; padding: 5pt 11pt;
  background: #f3f6fa; page-break-inside: avoid;
}
blockquote p { margin: 0; }

hr { border: none; border-top: 1px solid #d8d8d8; margin: 14pt 0; }
strong { color: #10233d; }
"""

# A paragraph line, then a list bullet on the very next line. Python-Markdown
# reads that as one paragraph; insert the blank line it wants.
_LIST_AFTER_TEXT = re.compile(r"(?m)^(?P<text>(?!\s*$)(?![-*+] )(?!\d+\. )"
                              r"(?!#)(?!>)(?!\|).+)\n(?=(?:[-*+] |\d+\. ))")


def _fix_lists(md: str) -> str:
    return _LIST_AFTER_TEXT.sub(lambda m: m.group("text") + "\n\n", md)


def find_chrome() -> str | None:
    for c in CHROME_CANDIDATES:
        if Path(c).exists():
            return c
    return None


def to_html(md_path: Path, html_path: Path) -> Path:
    import markdown

    body = markdown.markdown(
        _fix_lists(md_path.read_text(encoding="utf-8")),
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
    """Print the HTML with headless Chrome, falling back to xhtml2pdf."""
    chrome = find_chrome()
    if chrome:
        # Chrome refuses to overwrite, and writes relative to its own cwd.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.pdf"
            subprocess.run(
                [chrome, "--headless", "--disable-gpu", "--no-sandbox",
                 "--no-pdf-header-footer", f"--print-to-pdf={out}",
                 html_path.resolve().as_uri()],
                check=True, capture_output=True, timeout=180,
            )
            if out.exists() and out.stat().st_size > 0:
                pdf_path.write_bytes(out.read_bytes())
                return pdf_path

    from xhtml2pdf import pisa
    with open(pdf_path, "wb") as fh:
        status = pisa.CreatePDF(html_path.read_text(encoding="utf-8"), dest=fh)
    if status.err:
        raise RuntimeError(f"PDF conversion failed for {html_path.name}")
    return pdf_path


def render(stem: str) -> tuple[Path, Path]:
    md = ROOT / f"{stem}.md"
    if not md.exists():
        raise FileNotFoundError(md)
    html = to_html(md, ROOT / f"{stem}.html")
    PDF_DIR.mkdir(exist_ok=True)
    return html, to_pdf(html, PDF_DIR / f"{stem}.pdf")


if __name__ == "__main__":
    engine = "headless Chrome" if find_chrome() else "xhtml2pdf (fallback)"
    print(f"PDF engine: {engine}")
    for stem in (sys.argv[1:] or DOCS):
        html, pdf = render(stem)
        print(f"{stem}.md -> {html.name} ({html.stat().st_size/1024:.0f} KB)"
              f"  +  pdf/{pdf.name} ({pdf.stat().st_size/1024:.0f} KB)")
