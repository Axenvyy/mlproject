#!/usr/bin/env python3
"""Render the spacious project report to HTML for Chrome's print-to-PDF."""
from pathlib import Path

import markdown

DOCS = Path("/home/arch/Documents/DeepFenseODSS/docs")
SRC = DOCS / "DeepFense_ODSS_Report.md"
OUT = DOCS / "_report_build.html"

CSS = """
@page { size: A4; margin: 21mm 21mm 19mm 21mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "DejaVu Sans", "Liberation Sans", system-ui, sans-serif;
  font-size: 11.4pt; line-height: 1.72; color: #1b1b1b; margin: 0;
  hyphens: none; text-align: left;
}
p { margin: 0 0 11pt 0; orphans: 2; widows: 2; }
h2 {
  font-size: 17.5pt; line-height: 1.25; color: #173a56;
  margin: 30pt 0 14pt 0; padding-bottom: 7pt;
  border-bottom: 1.4pt solid #2c5f8a;
  page-break-before: auto; page-break-after: avoid;
  break-after: avoid;
}
h3 {
  font-size: 12.8pt; color: #1f4d70; margin: 22pt 0 8pt 0;
  page-break-after: avoid;
}
strong { color: #0f1a22; }
ul, ol { margin: 0 0 12pt 0; padding-left: 18pt; }
li { margin: 0 0 5pt 0; }
code {
  font-family: "DejaVu Sans Mono", monospace; font-size: 9.4pt;
  background: #f1f3f5; padding: 1pt 3pt; border-radius: 2pt;
}
pre {
  background: #f6f8fa; border: 0.5pt solid #dde1e5; border-radius: 4pt;
  padding: 9pt 11pt; margin: 10pt 0 14pt 0; white-space: pre-wrap;
  font-size: 9.2pt; line-height: 1.45; page-break-inside: avoid;
}
pre code { background: none; padding: 0; font-size: 9.2pt; }
table {
  width: 100%; border-collapse: collapse; margin: 8pt 0 16pt 0;
  font-size: 9.8pt; line-height: 1.4;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th {
  background: #eaf0f5; color: #173a56; font-weight: bold; text-align: left;
  border: 0.5pt solid #b9c6d2; padding: 6pt 7pt;
}
td { border: 0.5pt solid #c9d2da; padding: 5.5pt 7pt; vertical-align: top; }
tbody tr:nth-child(even) { background: #fafbfc; }
figure { margin: 14pt 0 18pt 0; page-break-inside: avoid; text-align: center; }
figure img { width: 100%; height: auto; }
.caption {
  font-size: 9.2pt; line-height: 1.45; color: #5b6670; font-style: italic;
  margin-top: 7pt; text-align: left;
}

/* ---------- cover ---------- */
.cover {
  page-break-after: always;
  padding-top: 8mm;
}
.cover-kicker {
  font-size: 9.5pt; letter-spacing: 2.4pt; text-transform: uppercase;
  color: #6b7780; margin-bottom: 26mm;
}
.cover h1 {
  font-size: 31pt; line-height: 1.2; color: #12283a;
  margin: 0 0 12pt 0; font-weight: bold;
}
.cover-sub {
  font-size: 14.5pt; line-height: 1.5; color: #3f4a53;
  margin-bottom: 14mm;
}
.cover-rule {
  width: 46mm; height: 0; border-top: 2pt solid #2c5f8a;
  margin: 0 0 10mm 0;
}
table.cover-meta { width: 100%; margin: 0 0 0 0; font-size: 9.8pt; }
table.cover-meta td {
  border: none; padding: 3.2pt 0; vertical-align: top; color: #2a343c;
}
table.cover-meta td:first-child {
  width: 30mm; color: #6b7780; text-transform: uppercase;
  font-size: 8.4pt; letter-spacing: 0.8pt; padding-top: 4.2pt;
}
.cover-abstract {
  margin-top: 18mm; background: #f4f7fa; border-left: 3pt solid #2c5f8a;
  padding: 13pt 16pt 4pt 16pt;
}
.cover-abstract-title {
  font-size: 9pt; letter-spacing: 1.8pt; text-transform: uppercase;
  color: #2c5f8a; margin-bottom: 6pt; font-weight: bold;
}
.cover-abstract p { font-size: 10.6pt; line-height: 1.65; color: #27313a; margin-bottom: 9pt; }
"""


def main():
    text = SRC.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
        output_format="html5",
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Frozen Self-Supervised Transformers for Audio Deepfake Detection</title>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    OUT.write_text(doc, encoding="utf-8")
    print("wrote", OUT, len(doc), "bytes")


if __name__ == "__main__":
    main()
