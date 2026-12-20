#!/bin/sh
# Redraw every figure: LaTeX to PDF, then PDF to SVG with the text kept as outlines.
# Needs pdflatex (with TikZ and pgfplots) and pdftocairo from poppler.
set -e
cd "$(dirname "$0")/figures"
for f in fig-*.tex; do
  b=${f%.tex}
  pdflatex -interaction=nonstopmode -halt-on-error "$f" > "$b.log" 2>&1 || { tail -30 "$b.log"; exit 1; }
  pdftocairo -svg "$b.pdf" "$b.svg"
done
rm -f ./*.aux ./*.log ./*.pdf
