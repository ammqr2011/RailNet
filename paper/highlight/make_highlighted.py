#!/usr/bin/env python3
"""Build the camera-ready paper with its revisions highlighted.

Compares the submitted (reviewed) version, earlier/railnet_ieee_v2.tex, with the
camera-ready railnet_ieee_v3.tex using latexdiff and writes
railnet_ieee_v3_highlighted.tex: text added or changed since the reviewed version
is blue, removed text is not shown. Run from paper/:

    python3 highlight/make_highlighted.py && latexmk -pdf railnet_ieee_v3_highlighted.tex

Removed text is dropped from the latexdiff output entirely rather than only
hidden by the preamble: a removed passage that spanned a paragraph break, or a
removed section heading, would otherwise still leave an empty paragraph or an
empty numbered heading in the PDF. Equations are not marked up (they keep the
camera-ready layout); their surrounding text is.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OLD = PAPER / "earlier" / "railnet_ieee_v2.tex"
NEW = PAPER / "railnet_ieee_v3.tex"
OUT = PAPER / "railnet_ieee_v3_highlighted.tex"

_REGION = re.compile(r"\\DIFdelbegin(FL)?\b.*?\\DIFdelend(FL)?\b ?", re.S)


def drop_deletions(tex: str) -> str:
    """Remove every \\DIFdelbegin ... \\DIFdelend region of a latexdiff output's body."""
    head, sep, body = tex.partition("\\begin{document}")
    if not sep:
        raise SystemExit("no \\begin{document} in the latexdiff output")

    def repl(m: re.Match[str]) -> str:
        before = body[: m.start()]
        after = body[m.end() : m.end() + 1]
        # keep a control word from running into the letters after the region
        if re.search(r"\\[A-Za-z]+$", before) and after.isalpha():
            return "{}"
        return ""

    body = _REGION.sub(repl, body)
    left = [k for k in ("\\DIFdelbegin", "\\DIFdelend", "\\DIFdel{") if k in body]
    if left:
        raise SystemExit(f"unbalanced deletion markers left: {left}")
    return head + sep + body


def main() -> int:
    old = OLD.read_text()
    # the earlier version reads ../references.bib; the diff is built in paper/
    old = old.replace("\\bibliography{../references}", "\\bibliography{references}")
    with tempfile.TemporaryDirectory() as tmp:
        old_path = Path(tmp) / "railnet_ieee_v2.tex"
        old_path.write_text(old)
        diff = subprocess.run(
            [
                "latexdiff",
                f"--preamble={HERE / 'difpreamble.tex'}",
                "--math-markup=off",
                "--graphics-markup=none",
                str(old_path),
                str(NEW),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    OUT.write_text(drop_deletions(diff))
    print(f"wrote {OUT.relative_to(PAPER)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
