"""Build the Word draft of the article (ocs_ma_paper/main_jabg_draft.docx) with pandoc.

pandoc does not run TeX, so the article is first flattened into one file:
\\input and \\rawinput are expanded, the definitions that pandoc cannot parse
(\\rawinput, xr) are dropped, and \\sref{label} is replaced by the number that
label has in the compiled Supporting Information (read from
supporting_information.aux, so compile the PDFs first). Macro stubs for
packages that pandoc ignores are in ocs_ma_paper/pandoc_macros.tex.

Usage (from the repository root):
    python scripts/release/build_word_draft.py
"""
from pathlib import Path
import re
import subprocess
import os

PAPER = Path(__file__).resolve().parents[2] / "ocs_ma_paper"


def si_labels():
    aux = (PAPER / "supporting_information.aux").read_text(encoding="utf-8", errors="replace")
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{(si:[^}]+)\}\{\{([^}]*)\}", aux)}


def flatten(path, depth=0):
    text = path.read_text(encoding="utf-8")
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        if "\\makeatletter" in line or "\\externaldocument" in line or "\\usepackage{xr}" in line \
                or line.startswith("\\newcommand{\\sref}"):
            continue

        def inc(m):
            name = m.group(2)
            p = PAPER / (name if name.endswith(".tex") else name + ".tex")
            return flatten(p, depth + 1)
        line = re.sub(r"\\(input|rawinput)\{([^}]+)\}", inc, line)
        out.append(line)
    return "\n".join(out)


def main():
    labels = si_labels()
    s = flatten(PAPER / "main.tex")
    missing = sorted(set(re.findall(r"\\sref\{([^}]+)\}", s)) - set(labels))
    if missing:
        raise SystemExit(f"labels not in supporting_information.aux: {missing}")
    s = re.sub(r"\\sref\{([^}]+)\}", lambda m: labels[m.group(1)], s)
    flat = PAPER / "_pandoc_main.tex"
    flat.write_text(s, encoding="utf-8", newline="\n")
    cmd = ["pandoc", "pandoc_macros.tex", flat.name, "-o", "main_jabg_draft.docx", "--citeproc",
           "--bibliography=references.bib", "--resource-path=" + os.pathsep.join([".", "figures"])]
    r = subprocess.run(cmd, cwd=PAPER, capture_output=True, text=True)
    print(r.stderr.strip()[-2000:])
    flat.unlink()
    if r.returncode:
        raise SystemExit(r.returncode)
    print(f"saved -> {PAPER / 'main_jabg_draft.docx'}")


if __name__ == "__main__":
    main()
