"""Make the latexdiff output build cleanly and fit the page.

Usage: python3 diff_markup.py <diff.tex>   (rewrites the file in place)

latexdiff's default markup (ulem \\sout and \\uwave) puts each changed span in a box
that cannot break across lines, so deleted or added inline math runs into the margin.
This script switches to colour only: added text in blue, deleted text in red. It also

- adds \\relax before \\ifmmode, so a macro at the start of an align cell sees math mode;
- drops a \\label from a deleted block when the new text, or an earlier deleted block, defines it,
  or when it sits in a starred (unnumbered) display, where amsmath rejects it;
- drops a blank line just before the closing brace of a marked equation (a \\par in math);
- prints cross-reference and citation links in black, so they do not look like deletions.

Run latexdiff with --math-markup=whole: a changed display then appears as the old
display in red followed by the new one in blue, each at its own width.
"""
import re
import sys

ADD = r"\providecommand{\DIFaddtex}[1]{\relax\ifmmode\protect\color{blue}#1\else{\protect\color{blue}#1}\fi} %DIF PREAMBLE"
DEL = r"\providecommand{\DIFdeltex}[1]{\relax\ifmmode\protect\color{red}#1\else{\protect\color{red}#1}\fi} %DIF PREAMBLE"
LINKS = r"\AtBeginDocument{\hypersetup{linkcolor=black,citecolor=black,urlcolor=black}} %DIF PREAMBLE"

path = sys.argv[1]
t = open(path).read()
t, n_add = re.subn(r"^\\providecommand\{\\DIFaddtex\}.*$", lambda m: ADD, t, count=1, flags=re.M)
t, n_del = re.subn(r"^\\providecommand\{\\DIFdeltex\}.*$", lambda m: DEL + "\n" + LINKS, t, count=1, flags=re.M)
if n_add != 1 or n_del != 1:
    sys.exit("diff_markup.py: latexdiff preamble lines not found")
DEL_BLOCK = re.compile(r"\\DIFdelbegin.*?\\DIFdelend", re.S)
LABEL = re.compile(r"\\label\{([^}]*)\}")
kept = set(LABEL.findall(DEL_BLOCK.sub("", t)))  # labels the new text defines
def keep_once(l):
    if l.group(1) in kept:
        return ""
    kept.add(l.group(1))  # an old-only label stays once, so old references still resolve
    return l.group(0)
STARRED = re.compile(r"\\begin\{(\w+)\*\}.*?\\end\{\1\*\}", re.S)
def fix_block(m):
    # latexdiff turns a deleted numbered display into its starred form, where \label is an error
    b = STARRED.sub(lambda s: LABEL.sub("", s.group(0)), m.group(0))
    return LABEL.sub(keep_once, b)
t = DEL_BLOCK.sub(fix_block, t)
t = re.sub(r"\n[ \t]*\n([ \t]*\}\\end\{)", r"\n\1", t)
open(path, "w").write(t)
