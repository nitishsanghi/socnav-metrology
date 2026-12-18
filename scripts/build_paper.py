#!/usr/bin/env python3
"""Rebuild every paper asset from saved results, compile the PDF and run the paper checks.

  python scripts/build_paper.py [--latexmk COMMAND] [--skip-pdf]

Order: E0 tables -> figures/tables -> tool comparison -> benchmark table -> E4 figure -> number macros -> LaTeX -> checks.
No experiment is rerun. The PDF is a tagged (accessible) PDF and needs LuaLaTeX from TeX Live 2025 or later, run
through latexmk; --latexmk takes the command to call (for example a container wrapper).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], cwd: Path = ROOT) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latexmk", default="latexmk", help="latexmk command (TeX Live 2025 or later)")
    parser.add_argument("--skip-pdf", action="store_true")
    args = parser.parse_args()
    py = sys.executable
    run([py, "scripts/e0_semantic_table.py", "--output", "results/core-v1"])
    run([py, "scripts/make_figures.py", "--results", "results/core-v1", "--output", "paper"])
    run([py, "scripts/make_tool_table.py"])
    run([py, "scripts/make_benchmark_table.py", "--e0", "results/core-v2/e0", "--output", "paper/tables"])
    run([py, "scripts/make_e4_figure.py", "--e4", "results/core-v2/e4", "--e4r", "results/core-v2/e4r", "--output", "paper"])
    run([py, "scripts/paper_numbers.py"])
    if not args.skip_pdf:
        run([*shlex.split(args.latexmk), "-lualatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
             "main.tex"], cwd=ROOT / "paper")
    run([py, "scripts/check_paper.py"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
