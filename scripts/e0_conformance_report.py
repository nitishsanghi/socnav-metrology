#!/usr/bin/env python3
"""Run the E0 conformance suite and write a machine-readable per-case report."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import e0_support  # noqa: E402
import test_e0_conformance  # noqa: E402
from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.registry import get_profile  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "e0-conformance-report.json")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_e0_conformance)
    result = unittest.TextTestRunner(verbosity=0, stream=io.StringIO()).run(suite)
    profiles = {}
    for profile_id, cases in e0_support.REPORTS.items():
        profile = get_profile(profile_id)
        parity = [c for c in cases.values() if c["outcome"] == "parity"]
        profiles[profile_id] = {
            "conformance_status_in_record": profile.conformance_status,
            "tolerances": profile.tolerances,
            "cases": cases,
            "counts": {kind: sum(1 for c in cases.values() if c["outcome"] == kind)
                       for kind in ("parity", "documented_status", "not_representable", "diagnostic_only")},
            "max_abs_diff_over_parity_cases": max((c["max_abs_diff"] for c in parity), default=None),
        }
    fixtures = {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "fixtures").rglob("*.json"))}
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": "python scripts/e0_conformance_report.py",
        "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pyyaml": yaml.__version__},
        "tests_run": result.testsRun,
        "failures": [str(t[0]) for t in result.failures],
        "errors": [str(t[0]) for t in result.errors],
        "passed": result.wasSuccessful(),
        "fixture_files_sha256": fixtures,
        "profile_records_sha256": {str(p.relative_to(ROOT)): sha256(p)
                                   for p in sorted((ROOT / "src/socnav_metrology/profiles").glob("*.yaml"))},
        "profiles": profiles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "tests_run": result.testsRun,
                      "counts": {k: v["counts"] for k, v in profiles.items()},
                      "max_abs_diff": {k: v["max_abs_diff_over_parity_cases"] for k, v in profiles.items()}}, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
