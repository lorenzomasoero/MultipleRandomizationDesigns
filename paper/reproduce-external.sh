#!/usr/bin/env bash
# Reruns the results this package can rerun, then checks every output against
# the copy shipped with the package. Run from this folder.
# Passing: prints PASS and exits 0. PDFs are compared by rendered pages when
# pdftoppm (poppler) is installed, because they embed a timestamp.
set -euo pipefail
cd "$(dirname "$0")"
outputs=('figures/main_cc_new.pdf' 'figures/main_spill_new.pdf' 'figures/t-stat_new.pdf' 'figures/comparison_new.pdf' 'generated/section5.tex' 'figures/ali_cc.pdf' 'figures/spill_buyer.pdf' 'figures/ib.pdf' 'figures/is.pdf' 'figures/tr.pdf' 'figures/spill_direct.pdf' 'figures/spill_seller.pdf' 'figures/spill_pairs.pdf' 'figures/delta_means_null_10000.pdf' 'figures/t_test_pop_null_10000.pdf' 'figures/sign_window_new.pdf')
snap=$(mktemp -d)
for o in "${outputs[@]}"; do mkdir -p "$snap/$(dirname "$o")"; cp -p "$o" "$snap/$o"; done

( cd .. && python3 figures/section5.py )
( cd .. && python3 figures/appendix_c.py )

status=0
for o in "${outputs[@]}"; do
  if cmp -s "$snap/$o" "$o"; then echo "match   $o"; continue; fi
  if [[ "$o" == *.pdf ]] && command -v pdftoppm >/dev/null; then
    t=$(mktemp -d); pdftoppm -r 100 -png "$snap/$o" "$t/a"; pdftoppm -r 100 -png "$o" "$t/b"
    same=1; [[ $(ls "$t"/a-*.png | wc -l) -eq $(ls "$t"/b-*.png | wc -l) ]] || same=0
    for p in "$t"/a-*.png; do cmp -s "$p" "$t/b-${p##*/a-}" || same=0; done
    rm -rf "$t"
    if (( same )); then echo "match   $o (rendered pages; PDF metadata differs)"; continue; fi
  fi
  echo "DIFFERS $o"; status=1
done
rm -rf "$snap"
(( status )) && { echo "FAIL: a rerun changed a shipped output"; exit 1; }
echo PASS
