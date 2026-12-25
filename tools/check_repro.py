#!/usr/bin/env python3
"""
Enforce the reproducibility standard on a LaTeX document.

Usage: python3 tools/check_repro.py <doc_dir> [<doc_dir> ...] [--rerun] [--warn]
       python3 tools/check_repro.py --commands <doc_dir>

<doc_dir> is the folder that holds the main file: main.tex, or else the one .tex file there with
\\documentclass (paper.tex, for example). Commands in %!repro tags run from <doc_dir>.
Exit code 0 if every check passes, 1 otherwise. With --warn (draft mode) every violation is reported
as open and the exit code is 0. --commands prints each tagged command once, in document order (the
commands reproduce.sh runs).

A number written as \draftnum{0.72} is a placeholder on purpose: R5 skips it, and the report counts it.

Rules:
  R1  Every figure carries a `%!repro-fig: <command>` tag, inside its figure environment or on the
      comment lines just above it (one tag per figure, not per file).
  R2  A file that uses a generated macro, or inputs a generated table, carries a `%!repro: <command>` tag.
  R3  Every tag starts with an executable command (python3, python, Rscript, bash, sh, make, cd ... &&).
  R4  Every script named in a tag exists.
  R5  No result number is typed by hand: prose outside comments contains no decimal number, percentage
      or thousands-separated number, except the conventional levels below, cross-references
      (Section 4.5, Eq. 12, ...), and constants listed with a reason in <doc_dir>/repro_allow.tsv
      (one `<token><TAB><reason>[<TAB><file>,<file>...]` per line; for design constants, quoted source
      numbers, versions; the optional third column limits the token to the listed files, relative to
      <doc_dir>). Numbers in \\newcommand, \\renewcommand and \\def definitions are checked
      too, in the preamble as well, so a result cannot hide in a hand-written macro (layout parameters
      such as \\arraystretch are skipped).
  R6  (--rerun) Every tagged command runs, and leaves generated/, data/ and tables/ unchanged (no stale
      outputs). Figures are PDFs with timestamps and are rebuilt but not compared.

Generated macros are the \\newcommand definitions in any file under a `generated/` folder that main.tex
inputs, directly or through ../ paths.
"""
import os
import re
import shlex
import subprocess
import sys

TAG = re.compile(r"%!repro(-fig)?:\s*(.*)")
EXECUTABLES = ("python3", "python", "Rscript", "bash", "sh", "make", "cd")
ALLOWED_NUMBERS = {"1\\%", "5\\%", "10\\%", "95\\%", "0.05", "1.96"}
CROSSREF = re.compile(r"(?:Section|Sections|Eq\.|Eqs\.|Equation|Proposition|Propositions|Lemma|Corollary|Table|Figure|Appendix|Claim|Claims)[~\s]+[\d.]+")
NUMBER = re.compile(r"(?<![\w\\{.])(\d+(?:\.\d+)?\\%|\d{1,3}(?:\{,\}\d{3})+(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)")
SKIP_ARGS = re.compile(
    r"\\(?:label|ref|cref|Cref|eqref|cite\w*|href|url|nolinkurl|includegraphics|input|"
    r"csname\s*@@input\\endcsname|bibliography\w*|usepackage|documentclass|begin|end|hspace|vspace|draftnum)"
    r"(?:\[[^\]]*\])*\{[^{}]*\}"
)
PREAMBLE = {"main.tex", "packages.tex", "shortcuts.tex"}
DRAFTNUM = re.compile(r"\\draftnum\{[^{}]*\}")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def inputs_of(path, root):
    """Files \\input-ed by path, resolved relative to root (LaTeX resolves from the compile directory).
    Commented-out \\input lines are skipped: those files are not part of the document."""
    out = []
    text = "\n".join(strip_comment(l) for l in read(path).splitlines())
    for name in re.findall(r"\\(?:input|include)\{([^}]+)\}", text):
        p = os.path.normpath(os.path.join(root, name if name.endswith(".tex") else name + ".tex"))
        if os.path.exists(p):
            out.append(p)
    return out


def main_file(root):
    """main.tex, or else the single top-level .tex file with \\documentclass."""
    if os.path.exists(os.path.join(root, "main.tex")):
        return os.path.join(root, "main.tex")
    hits = [os.path.join(root, f) for f in sorted(os.listdir(root)) if f.endswith(".tex")
            and re.search(r"^\s*\\documentclass", read(os.path.join(root, f)), re.M)]
    if len(hits) != 1:
        sys.exit(f"{root}: no main.tex, and {len(hits)} top-level .tex files with \\documentclass; expected one")
    return hits[0]


def document_files(root):
    seen, stack = [], [main_file(root)]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.append(p)
        stack.extend(inputs_of(p, root))
    return seen


def generated_macros(files):
    names = set()
    for p in files:
        if os.sep + "generated" + os.sep in p:
            names.update(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", read(p)))
    return names


def strip_comment(line):
    return re.sub(r"(?<!\\)%.*", "", line)


def check_command(cmd, root):
    errors = []
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return [f"unparsable command: {cmd}"]
    if not tokens or tokens[0] not in EXECUTABLES:
        return [f"tag is not an executable command (starts with {tokens[0] if tokens else '<empty>'}): {cmd}"]
    cwd = root
    for i, tok in enumerate(tokens):
        if tok == "cd" and i + 1 < len(tokens):
            cwd = os.path.normpath(os.path.join(cwd, tokens[i + 1]))
        if re.search(r"\.(py|R|sh)$", tok) and not os.path.exists(os.path.join(cwd, tok)):
            errors.append(f"script not found: {tok} (from {os.path.relpath(cwd, root)})")
    return errors


def allowlist(root):
    """token -> files it is allowed in ("*" for every file), from <doc_dir>/repro_allow.tsv."""
    path = os.path.join(root, "repro_allow.tsv")
    allowed, errors = {}, []
    if os.path.exists(path):
        for n, line in enumerate(read(path).splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            token, reason, scope = (line.split("\t", 2) + ["", ""])[:3]
            if not reason.strip():
                errors.append(f"repro_allow.tsv:{n}: R5 allowed constant {token!r} has no reason")
            files = [os.path.normpath(f.strip()) for f in scope.split(",") if f.strip()]
            allowed.setdefault(token, []).extend(files or ["*"])
    return allowed, errors


def is_allowed(token, rel, allowed):
    """A token is allowed in every file, or only in the files its third column lists."""
    return any(f == "*" or f == os.path.normpath(rel) for f in allowed.get(token, []))


MACRO_DEF = re.compile(r"\\(?:(?:re)?newcommand\*?|def)\b")
# layout parameters that LaTeX defines as macros; their values are not results
LAYOUT_MACROS = ("arraystretch", "baselinestretch", "textfraction", "topfraction", "bottomfraction",
                 "floatpagefraction", "dbltopfraction", "dblfloatpagefraction")
LAYOUT_DEF = re.compile(r"\\(?:(?:re)?newcommand\*?\s*\{?|def)\s*\\(?:" + "|".join(LAYOUT_MACROS) + r")(?![A-Za-z])\}?\s*\{[^{}]*\}")


def is_macro_def(line):
    """A line that defines a macro, once the layout parameters it sets are removed."""
    return bool(MACRO_DEF.search(LAYOUT_DEF.sub("", strip_comment(line))))


# in a macro definition the number usually sits right after a brace: \newcommand{\rate}{0.72}
MACRO_NUMBER = re.compile(NUMBER.pattern.replace(r"(?<![\w\\{.])", r"(?<![\w\\.])", 1))


def prose_numbers(line, number=NUMBER):
    """Result-like numbers in one source line, outside comments, arguments that hold no prose, and cross-references."""
    prose = SKIP_ARGS.sub("", LAYOUT_DEF.sub("", strip_comment(line)))
    prose = re.sub(r"\{[^{}]*\\textwidth\}", "", prose)
    prose = CROSSREF.sub("", prose)
    return number.findall(prose)


def snapshot(dirs):
    """Hashes of the generated tables, macros and data files (PDFs carry timestamps and are skipped)."""
    import hashlib
    out = {}
    for d in dirs:
        for sub in ("generated", "data", "tables"):
            for dirpath, _, names in os.walk(os.path.join(d, sub)):
                for n in names:
                    if not n.endswith(".pdf"):
                        p = os.path.join(dirpath, n)
                        out[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def untagged_figures(text):
    """Line numbers of \\includegraphics whose figure has no %!repro-fig tag inside it or just above it."""
    lines = text.splitlines(); out = []
    for i, l in enumerate(lines):
        if "\\includegraphics" not in strip_comment(l):
            continue
        b = next((j for j in range(i, max(-1, i - 40), -1) if "\\begin{figure" in strip_comment(lines[j])), i)
        e = next((j for j in range(i, min(len(lines), i + 40)) if "\\end{figure" in strip_comment(lines[j])), i)
        a = b
        while a > 0 and b - a < 6 and (not lines[a - 1].strip() or lines[a - 1].lstrip().startswith("%")):
            a -= 1
        if not any(TAG.search(lines[j]) and "%!repro-fig" in lines[j] for j in range(a, e + 1)):
            out.append(i + 1)
    return out


def check(root, rerun, info=None):
    files = document_files(root)
    info = {} if info is None else info
    info.setdefault("placeholders", 0)
    info.setdefault("commands", [])
    allowed, errors = allowlist(root)
    macros = generated_macros(files)
    macro_use = re.compile(r"\\(" + "|".join(sorted(macros, key=len, reverse=True)) + r")(?![A-Za-z])") if macros else None
    commands = []
    for p in files:
        rel = os.path.relpath(p, root)
        if os.sep + "generated" + os.sep in p:
            continue
        text = read(p)
        if os.path.basename(p) in PREAMBLE or p == files[0]:
            # a preamble file is checked only from \begin{document} on (a single-file paper keeps its body there);
            # before it, only macro definitions are checked for typed numbers
            lines = text.splitlines()
            start = next((i for i, l in enumerate(lines) if "\\begin{document}" in strip_comment(l)), None)
            for n, line in enumerate(lines[:start] if start is not None else lines, 1):
                if is_macro_def(line):
                    errors += [f"{rel}:{n}: R5 hand-typed number {m!r} in a macro definition"
                               for m in prose_numbers(line, MACRO_NUMBER)
                               if m not in ALLOWED_NUMBERS and not is_allowed(m, rel, allowed)]
            if start is None:
                continue
            text = "\n".join([""] * start + lines[start:])
        tags = TAG.findall(text)
        fig_tags = [c for fig, c in tags if fig]
        num_tags = [c for fig, c in tags if not fig]
        body = "\n".join(strip_comment(l) for l in text.splitlines())
        errors += [f"{rel}:{n}: R1 figure without a %!repro-fig tag" for n in untagged_figures(text)]
        uses_generated = (macro_use and macro_use.search(body)) or re.search(r"input\S*\s*\{?\S*generated/", body)
        if uses_generated and not num_tags and not fig_tags:
            errors.append(f"{rel}: R2 uses generated numbers or tables without a %!repro tag")
        for c in fig_tags + num_tags:
            commands.append(c)
            errors += [f"{rel}: R3/R4 {e}" for e in check_command(c, root)]
        for n, line in enumerate(text.splitlines(), 1):
            info["placeholders"] += len(DRAFTNUM.findall(strip_comment(line)))
            number = MACRO_NUMBER if is_macro_def(line) else NUMBER
            for m in prose_numbers(line, number):
                if m not in ALLOWED_NUMBERS and not is_allowed(m, rel, allowed):
                    errors.append(f"{rel}:{n}: R5 hand-typed number {m!r}")
    info["commands"] = list(dict.fromkeys(commands))
    if rerun:
        dirs = {root}
        for c in commands:
            m = re.match(r"\s*cd\s+(\S+)\s*&&", c)
            if m:
                dirs.add(os.path.normpath(os.path.join(root, m.group(1))))
        before = snapshot(dirs)
        for c in dict.fromkeys(commands):
            r = subprocess.run(c, shell=True, cwd=root, capture_output=True, text=True)
            if r.returncode:
                errors.append(f"R6 command failed ({r.returncode}): {c}\n{r.stderr[-500:]}")
        after = snapshot(dirs)
        changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
        if changed:
            errors.append("R6 rerun changed committed outputs (stale):\n  " + "\n  ".join(os.path.relpath(p, root) for p in changed))
    return errors


def main(argv):
    rerun, warn = "--rerun" in argv, "--warn" in argv
    roots = [a for a in argv if not a.startswith("--")]
    if not roots:
        print(__doc__)
        return 2
    if "--commands" in argv:
        for root in roots:
            info = {}
            check(os.path.abspath(root), False, info)
            print("\n".join(info["commands"]))
        return 0
    failed = False
    for root in roots:
        root = os.path.abspath(root)
        info = {}
        errors = check(root, rerun, info)
        word = "open" if warn else "violation(s)"
        line = f"{os.path.relpath(root)}: {'OK' if not errors else str(len(errors)) + ' ' + word}"
        if info["placeholders"]:
            line += f", {info['placeholders']} \\draftnum placeholder(s)"
        print(line)
        for e in errors:
            print("  " + e)
        failed |= bool(errors)
    return 1 if failed and not warn else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
