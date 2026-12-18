#!/usr/bin/env python3
"""Plain-text abstract for the submission form, expanded from paper/main.tex and the generated number macros."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    macros = {}
    for line in (ROOT / "paper" / "generated" / "numbers.tex").read_text().splitlines():
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line)
        if m:
            value = m.group(2)
            value = re.sub(r"^\\ensuremath\{(.*)\}$", r"\1", value)
            value = value.replace("{,}", ",").replace("\\times10^{", "e").replace("}", "")
            macros[m.group(1)] = value
    source = (ROOT / "paper" / "main.tex").read_text()
    text = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, flags=re.S).group(1)
    text = text.replace("\\pkg{}", "socnav-metrology")
    text = re.sub(r"\\([A-Za-z]+)\{\}", lambda m: macros.get(m.group(1), m.group(0)), text)
    text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text)
    text = text.replace("\\%", "%")
    text = text.replace("~", " ").replace("---", "—").replace("--", "–")
    text = re.sub(r"\s+", " ", text).strip()
    if "\\" in text:
        raise SystemExit(f"unexpanded LaTeX left in abstract: {text}")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n[{len(text.split())} words]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
