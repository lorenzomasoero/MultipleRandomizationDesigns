#!/bin/sh
# Build a latexdiff PDF of the paper between a base commit (default: tag v5.0, the arXiv v5 source) and the working tree.
# Usage (from the repository root): sh tools/make_diff.sh [base-commit]
# Output: diff/ArXivMain_diff_<base>.pdf. Needs Docker (TeX Live 2023, the version arXiv uses).
set -e
base=${1:-v5.0}
top=$(git rev-parse --show-toplevel)
work=$(mktemp -d)
mkdir -p "$work/old" "$top/diff"
git -C "$top" archive "$base" paper | tar -x -C "$work/old"
cp -r "$top/paper" "$work/new"
# Drop build leftovers: latexdiff --flatten would inline a stale .bbl and mark up the bibliography.
rm -f "$work"/new/*.bbl "$work"/new/*.aux "$work"/old/paper/*.bbl "$work"/old/paper/*.aux
cp "$top/tools/diff_markup.py" "$work/"
# Colour-only markup (blue added, red deleted); changed displays shown whole, old above new. See tools/diff_markup.py.
docker run --rm -v "$work":/w -w /w/new texlive/texlive:TL2023-historic sh -c "
  latexdiff --flatten --math-markup=whole ../old/paper/ArXivMain.tex ArXivMain.tex > diff.tex 2> latexdiff.log
  python3 ../diff_markup.py diff.tex
  pdflatex -interaction=nonstopmode diff > /dev/null; bibtex diff > /dev/null
  pdflatex -interaction=nonstopmode diff > /dev/null; pdflatex -interaction=nonstopmode diff | tail -1"
cp "$work/new/diff.pdf" "$top/diff/ArXivMain_diff_$base.pdf"
echo "wrote diff/ArXivMain_diff_$base.pdf"
