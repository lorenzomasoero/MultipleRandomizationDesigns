#!/bin/sh
# Build the arXiv source tarball of the paper from one commit, without the
# reproducibility tags (%!repro, %!repro-fig), and check that it says the same
# thing as the tagged source.
#
# Lorenzo Masoero (masoerl) — last updated 2026-12-22
#
# Usage: tools/make_arxiv.sh [commit] [out-dir]     (defaults: HEAD, /tmp/mrdv5-arxiv-<short>)
# Output: <out>/mrd-v5-arxiv-<short>.tar.gz and <out>/MANIFEST.txt. The manifest
# names the source commit, so the arXiv copy maps back to the tagged source
# (paper/ at that commit), where every figure and number is wired to its code.
# Needs Docker (TeX Live 2023, the version arXiv uses), pdftotext.
set -eu
top=$(git rev-parse --show-toplevel)
commit=$(git -C "$top" rev-parse "${1:-HEAD}")
short=$(printf %.7s "$commit")
out=${2:-/tmp/mrdv5-arxiv-$short}
img=texlive/texlive:TL2023-historic
rm -rf "$out"; mkdir -p "$out/tagged" "$out/src" "$out/test"

# Only the files the build needs (allowlist). Everything else in paper/
# (review notes, reproduce.sh, repro tables, logs) stays internal.
keep="00README.json ArXivMain.tex authors.tex packages.tex shortcuts.tex nicematrix.sty agsm.bst references.bib references_app.bib content figures generated"
git -C "$top" archive "$commit" paper | tar -x -C "$out/tagged" --strip-components=1
for f in $keep; do cp -r "$out/tagged/$f" "$out/src/"; done

# Strip whole-line reproducibility tags. A line holding only a comment produces
# no output in TeX, so removing it cannot change the PDF; the text check below
# confirms it.
grep -rn -E '^[[:space:]]*%!repro' "$out/src" --include=*.tex | sed "s|$out/src/||" > "$out/stripped.txt" || true
find "$out/src" -name '*.tex' -exec sed -i -E '/^[[:space:]]*%!repro/d' {} +
if grep -rq '%!repro' "$out/src" --include=*.tex; then echo "FAIL: repro tag left"; exit 1; fi

build() {  # dir, with-bibtex
  docker run --rm -v "$1":/w -w /w $img sh -c \
    "pdflatex -interaction=nonstopmode ArXivMain >/dev/null; \
     if [ $2 = 1 ]; then bibtex ArXivMain >/dev/null; fi; \
     for i in 1 2 3; do pdflatex -interaction=nonstopmode ArXivMain >/dev/null; done" >/dev/null 2>&1 || true
}
build "$out/tagged" 1
build "$out/src" 1
[ -s "$out/src/ArXivMain.bbl" ] || { echo "FAIL: no .bbl"; exit 1; }
(cd "$out/src" && rm -f ArXivMain.aux ArXivMain.blg ArXivMain.log ArXivMain.out ArXivMain.pdf \
  && tar -czf "$out/mrd-v5-arxiv-$short.tar.gz" .)

# arXiv's build: the tarball alone, no bibtex (it uses the shipped .bbl).
tar -xzf "$out/mrd-v5-arxiv-$short.tar.gz" -C "$out/test"
build "$out/test" 0
log="$out/test/ArXivMain.log"
und=$(grep -c 'undefined' "$log" || true); rer=$(grep -c 'Rerun to get' "$log" || true)
pdftotext -layout "$out/tagged/ArXivMain.pdf" "$out/tagged.txt"
pdftotext -layout "$out/test/ArXivMain.pdf" "$out/arxiv.txt"
if cmp -s "$out/tagged.txt" "$out/arxiv.txt"; then same=identical; else same=DIFFERENT; fi
pages=$(pdfinfo "$out/test/ArXivMain.pdf" | awk '/^Pages:/{print $2}')
cp "$out/test/ArXivMain.pdf" "$out/ArXivMain-arxiv-$short.pdf"

{
  echo "arXiv source for 2112.13495v5"
  echo "source commit: $commit (paper/ in github.com/lorenzomasoero/MultipleRandomizationDesigns)"
  echo "built: $(date -u +%Y-%m-%dT%H:%MZ) with $img"
  echo "tarball: mrd-v5-arxiv-$short.tar.gz sha256 $(sha256sum "$out/mrd-v5-arxiv-$short.tar.gz" | cut -d' ' -f1)"
  echo "check: $pages pages; undefined references $und; rerun warnings $rer; text of the tarball build vs the tagged source: $same"
  echo "stripped tag lines ($(wc -l < "$out/stripped.txt")):"; sed 's/^/  /' "$out/stripped.txt"
  echo "files (sha256):"; (cd "$out/src" && find . -type f | sort | xargs sha256sum | sed 's/^/  /')
} > "$out/MANIFEST.txt"
sed -n 1,5p "$out/MANIFEST.txt"
[ "$same" = identical ] && [ "$und" = 0 ] && [ "$rer" = 0 ] || { echo "FAIL"; exit 1; }
echo "OK: $out"
