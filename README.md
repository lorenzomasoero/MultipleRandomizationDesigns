# Multiple Randomization Designs: code for the paper

Code for *Multiple Randomization Designs: Estimation and Inference with Interference* (Masoero, Vijaykumar, Richardson, McQueen, Rosen, Burdick, Bajari, Imbens), [arXiv:2112.13495](https://arxiv.org/abs/2112.13495).

This repository accompanies arXiv version 5. Tag [`v5.0`](../../tree/v5.0) is the code cited in the paper; tag [`v5.1`](../../tree/v5.1) adds the LaTeX source of arXiv v5, with each figure and number tagged with the command that produces it, so the whole paper can be rebuilt and checked from this repository. The code is the same in both. The code for earlier versions, including the version published in JRSS-B, is at tag [`v4`](../../tree/v4).

## Contents

| Path | What it is |
| --- | --- |
| `mrd/` | The design (simple multiple randomization design), the estimators of Section 4 (type means, contrasts, variance estimators, the conservative bound of Eq. (15)), exact moments by enumeration, and the creator–advertiser model of Example 2.5 |
| `figures/section5.py` | Figures 1–4, the numbers quoted in Section 5 (written to `paper/generated/section5.tex`), and the figure of Appendix D |
| `figures/appendix_c.py` | The figures of Appendix C |
| `tests/test_exact.py` | Checks every formula of Section 4 against exact enumeration of all assignments of small designs |
| `paper/figures/`, `paper/generated/` | The committed outputs, as they appear in the paper |
| `paper/ArXivMain.tex`, `paper/content/`, `paper/*.bib` | LaTeX source of arXiv v5. A `%!repro:` or `%!repro-fig:` comment above each figure and each block of numbers gives the command that produces it |
| `paper/reproduce-external.sh`, `paper/REPRODUCE-external.md` | Reruns every tagged command and checks each output against the committed copy; the table of all 25 results, their inputs and seeds |
| `tools/check_repro.py`, `paper/repro_allow.tsv` | Reproducibility checker: every figure and printed number in `paper/` must come from a tagged command (constants are listed with a reason in `repro_allow.tsv`); `--rerun` regenerates every output and compares it byte for byte |
| `tools/pre-commit` | Git hook that runs the checker on every commit touching `paper/` (install: `ln -sf ../../tools/pre-commit .git/hooks/pre-commit`) |
| `tools/make_arxiv.sh`, `paper/00README.json` | Builds the arXiv source tarball from one commit, with the `%!repro` tags stripped, and checks it gives the same text as the tagged source (needs Docker) |
| `tools/make_diff.sh`, `tools/diff_markup.py` | latexdiff PDF of the paper against a base commit, default `v5.1` (needs Docker) |

## Reproduce

```bash
pip install -r requirements.txt
python3 tests/test_exact.py
python3 figures/section5.py
python3 figures/appendix_c.py
```

Each script is seeded. With the package versions in `requirements.txt`, a rerun reproduces the committed files in `paper/figures/` and `paper/generated/` byte for byte (`git status` shows no change). Each figure script takes a few minutes on a laptop.

To rerun every result and check it against the committed copy (prints `PASS`), and to build the paper (TeX Live 2023, as on arXiv):

```bash
bash paper/reproduce-external.sh
cd paper && pdflatex ArXivMain && bibtex ArXivMain && pdflatex ArXivMain && pdflatex ArXivMain && pdflatex ArXivMain
```

The same check from the repository root, and the arXiv tarball of the current commit:

```bash
python3 tools/check_repro.py paper --rerun
sh tools/make_arxiv.sh
```

## License

MIT, see `LICENSE`.
