#!/usr/bin/env python3
"""Paper checks: numeric traceability and claim-language restrictions.

1. Every result number in paper/main.tex must be a generated macro. Literal
   digits left in the prose are listed; each must be covered by an allowlist
   pattern whose match contains that literal (a pattern elsewhere in the
   surrounding text does not excuse it) and that explains why it is a
   specification, fixture definition or identifier rather than a result.
   Anything else fails.
2. Forbidden claim phrasings (fixed in the study plan before writing)
   must not appear in main.tex, the figure descriptions or the tables.
3. Every macro used in main.tex must exist in numbers.tex and in the trace
   file; capitalised macros that are neither generated nor known LaTeX/acmart
   commands fail; every traced source must still have its recorded SHA-256
   (stale numbers fail).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "main.tex"
FIGURE_TEXT = sorted((ROOT / "paper" / "figures").glob("*.txt"))
TABLE_FILES = sorted((ROOT / "paper" / "tables").glob("*.tex"))
KNOWN_CAPITALISED_COMMANDS = {"Description", "Delta"}
NUMBERS = ROOT / "paper" / "generated" / "numbers.tex"
TRACE = ROOT / "paper" / "generated" / "numbers-trace.json"

# (regex on the literal's surrounding text, justification)
ALLOWED = [
    (r"35c2d81|2724ea85|6797f6e", "upstream or Robot SF commit identifiers"),
    (r"snm-signature-v1|core-v1|core-v2|e2-v1", "schema and protocol identifiers"),
    (r"\bE[0-4](-R)?\b|RQ\d|P0\d|V0\d", "experiment and scenario labels"),
    (r"run\\_e4\.py", "script name"),
    (r"ROS~2|rclpy Humble", "software name"),
    (r"64-bit", "integer width in the data contract"),
    (r"float32|float64", "dtype names"),
    (r"SHA-256", "hash algorithm name"),
    (r"2-D", "dimensionality"),
    (r"25 September 2026", "date of the literature search"),
    (r"Python~\$\\geq\$3\.11|Python 3\.11 and 3\.12", "supported and tested Python versions"),
    (r"100~Hz grid", "protocol base-grid definition (core-v1 sampling)"),
    (r"CC~BY~4\.0", "dataset licence name"),
    (r"\(1\)|\(2\)|\(3\)|\(4\)|\(5\)", "contribution and guidance list markers"),
    (r"s\(t\)=1\+t|over 1~s", "E0 fixture definition (speed ramp over 1 s)"),
    (r"at 5, 10 and 20~Hz", "E0 fixture definition (VS1 rates)"),
    (r"with 3, 11 (and|or) 101 samples", "E0 fixture definition (path sample counts)"),
    (r"bands \(0\.45, 1\.2 and 3\.6~m\)", "upstream constants: HuNavSim indicator_function_space bands (hunav_metrics.py lines 23-43, inspected)"),
    (r"commit is from September 2026", "commit date of the audited HuNavSim pin (research/socnav-metrology-prior-art-audit.md section 4)"),
    (r"shifted 10~m", "E0 fixture definition (translation)"),
    (r"\(L\+10\^\{-5\}\)/D", "upstream formula constant"),
    (r"\\geq\$1~s steps", "E0 fixture family (step length)"),
    (r"at 20~Hz\)", "E0 fixture definition (storage diagnostic rate)"),
    (r"\\tau=1~s|\$=1\$~s", "protocol process label (tau = 1 s)"),
    (r"t\^2", "formula exponent (Delta t squared)"),
    (r"\$\$1~s steps", "E0 fixture family (steps of at least 1 s)"),
    (r"\\\{0, \\\}", "protocol noise levels {0, sigma}"),
    (r"Python~\$\$3\.11", "minimum supported Python version"),
    (r"m/s\$\^3\$", "unit exponent"),
    (r"95\\?%", "interval level"),
    (r"THÖR-MAGNI", "dataset name"),
    (r"Scenarios~4 and~5|Scenario~3", "THÖR-MAGNI scenario identifiers"),
    (r"Bi3", "dataset name"),
    (r"\(4\)~how well", "list marker (four recording choices)"),
]
FORBIDDEN = [
    r"\bfirst (to|tool|library|work|study)\b", r"\bno existing (library|tool)\b", r"\bnovel\b", r"\bwe discovered\b",
    r"\bcanonical definition\b", r"(?<!not )\bexhaustive\b", r"\bvalidat(e|es|ed) (comfort|safety|legibility)\b",
    r"\bnoise[- ]dominated\b", r"\bdominated by noise\b", r"\bRobot SF is (wrong|buggy)\b", r"\buniversal(ly)?\b",
    r"\bprevalen(ce|t) (is|of flips is) (high|common)\b",
]


def strip_non_prose(text: str) -> str:
    text = re.sub(r"(?m)^%.*$", "", text)
    text = re.sub(r"\\begin\{CCSXML\}.*?\\end\{CCSXML\}", "", text, flags=re.S)
    text = re.sub(r"\\ccsdesc\[\d+\]\{[^}]*\}", "", text)
    text = re.sub(r"\\(cite|ref|label|input|includegraphics|describedgraphic|orcid|email|bibliography|bibliographystyle|documentclass|usepackage)(\[[^\]]*\])?\{[^}]*\}", "", text)
    text = re.sub(r"\\[A-Za-z]+\{\}", "", text)  # macro with empty group
    text = re.sub(r"\\[A-Za-z]+", "", text)  # other macros (generated numbers are alphabetic names)
    return text


def main() -> int:
    source = PAPER.read_text(encoding="utf-8")
    body = source[source.index("\\begin{document}"):]
    prose = strip_non_prose(body)
    literals = []
    for match in re.finditer(r"\d+(?:\.\d+)?", prose):
        start, end = max(0, match.start() - 40), min(len(prose), match.end() + 40)
        context = prose[start:end].replace("\n", " ")
        own_start, own_end = match.start() - start, match.end() - start
        reason = next((why for pattern, why in ALLOWED
                       if any(m.start() <= own_start and m.end() >= own_end for m in re.finditer(pattern, context))),
                      None)
        literals.append({"literal": match.group(), "context": context, "allowed_because": reason})
    unexplained = [item for item in literals if item["allowed_because"] is None]
    forbidden = []
    scanned = [("paper/main.tex", body)] + [(str(p.relative_to(ROOT)), p.read_text(encoding="utf-8"))
                                             for p in (*FIGURE_TEXT, *TABLE_FILES)]
    for name, text in scanned:
        lowered = re.sub(r"\s+", " ", text)
        for pattern in FORBIDDEN:
            for match in re.finditer(pattern, lowered, flags=re.I):
                forbidden.append({"file": name, "pattern": pattern,
                                  "context": lowered[max(0, match.start() - 60):match.end() + 60]})
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", NUMBERS.read_text()))
    trace = json.loads(TRACE.read_text())
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)\{\}", body)) | set(re.findall(r"\\([A-Z][A-Za-z]+)\b", body))
    generated_used = sorted(name for name in used if name in defined)
    missing_trace = [name for name in generated_used if name not in trace]
    preamble = source[:source.index("\\begin{document}")]
    locally_defined = set(re.findall(r"\\newcommand\{?\\([A-Za-z]+)", preamble))
    unknown_macros = sorted(name for name in used if name not in defined and name not in locally_defined
                            and name not in KNOWN_CAPITALISED_COMMANDS)
    stale = []
    for name in generated_used:
        entry = trace.get(name, {})
        source_path = ROOT / str(entry.get("source", ""))
        if entry.get("source_sha256") and source_path.is_file():
            import hashlib

            if hashlib.sha256(source_path.read_bytes()).hexdigest() != entry["source_sha256"]:
                stale.append(name)
        elif entry.get("source_sha256"):
            stale.append(name)
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paper": str(PAPER.relative_to(ROOT)), "generated_macros_used": len(generated_used),
        "macros_missing_from_trace": missing_trace,
        "unknown_macros": unknown_macros, "stale_macros": stale,
        "scanned_for_forbidden_phrases": [name for name, _ in scanned],
        "literal_numbers": len(literals), "unexplained_literals": unexplained,
        "forbidden_phrases": forbidden,
        "passed": not unexplained and not forbidden and not missing_trace and not unknown_macros and not stale,
    }
    out = ROOT / "evidence" / "paper-checks.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("generated_macros_used", "literal_numbers", "passed")}))
    for item in unexplained:
        print("UNEXPLAINED:", item["literal"], "|", item["context"])
    for item in forbidden:
        print("FORBIDDEN:", item["pattern"], "|", item["context"])
    if missing_trace:
        print("MISSING TRACE:", missing_trace)
    if unknown_macros:
        print("UNKNOWN MACROS:", unknown_macros)
    if stale:
        print("STALE MACROS (source changed since numbers were generated):", stale)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
