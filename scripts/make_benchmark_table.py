#!/usr/bin/env python3
"""Table 1 (six benchmarks): pinned commit, licence, scores reproduced, upstream-generated test cases and one note.

  python scripts/make_benchmark_table.py --e0 results/core-v2/e0 --output paper/tables

Counts come from the E0 benchmark report; notes from research/benchmark-findings.yaml (each with evidence paths).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def tex(text: str) -> str:
    return (text.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("#", "\\#").replace("+", "+"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e0", type=Path, default=ROOT / "results" / "core-v2" / "e0")
    parser.add_argument("--output", type=Path, default=ROOT / "paper" / "tables")
    args = parser.parse_args()
    bench = pd.read_csv(args.e0 / "benchmarks.csv")
    notes = yaml.safe_load((ROOT / "research" / "benchmark-findings.yaml").read_text(encoding="utf-8"))["benchmarks"]
    missing = [evidence for item in notes.values() for evidence in item["evidence"] if not (ROOT / evidence).exists()]
    if missing:
        raise SystemExit(f"evidence paths missing: {missing}")
    lines = ["\\begin{tabularx}{\\textwidth}{@{}l l r r X@{}}", "\\toprule",
             "Benchmark (commit) & Licence & Scores & Test cases & What executing the original code shows\\\\", "\\midrule"]
    for row in bench.itertuples():
        star = "$^\\dagger$" if row.toolchain_dependent_profiles else ""
        lines.append(f"{tex(row.benchmark)} (\\texttt{{{row.commit[:7]}}}) & {tex(row.licence)} & {row.profiles}{star} & "
                     f"{row.advertised_fixtures} & {tex(notes[row.benchmark]['note'])}\\\\")
    lines += ["\\bottomrule", "\\end{tabularx}"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "table1_benchmarks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bench.to_csv(args.output / "table1_benchmarks.csv", index=False)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
