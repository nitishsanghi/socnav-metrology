#!/usr/bin/env python3
"""E0 across all bundled benchmarks: fixture counts by domain and the conformance test results.

  python scripts/e0_benchmarks_report.py --output results/core-v2/e0

For every bundled upstream profile it counts the upstream-generated fixture cases
(advertised vs documented outside the supported domain), records the declared
tolerances, and runs the benchmark's conformance test module. It writes
benchmarks.csv, profiles.csv and report.json.
"""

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

import pandas as pd  # noqa: E402

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.registry import list_profiles  # noqa: E402

TEST_MODULES = {
    "hunav": ["test_e0_conformance", "test_e0_extra_conformance"],
    "socnavbench": ["test_e0_conformance", "test_e0_extra_conformance"],
    "crowdnav": ["test_crowdnav_conformance"],
    "crowdnav_pp": ["test_crowdnav_pp_conformance"],
    "igibson": ["test_igibson_conformance"],
    "srpb": ["test_srpb_conformance"],
}
NAMES = {"hunav": "HuNavSim", "socnavbench": "SocNavBench", "crowdnav": "CrowdNav", "crowdnav_pp": "CrowdNav++",
         "igibson": "iGibson Social Nav", "srpb": "SRPB"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_counts(record: dict) -> dict:
    files = record.get("fixture_files") or []
    listed = set(record.get("fixtures") or [])
    advertised = outside = 0
    for name in files:
        document = json.loads((ROOT / name).read_text(encoding="utf-8"))
        for case in document.get("cases", []):
            domain = case.get("domain", "advertised")
            fixture_id = case.get("fixture_id")
            if domain == "advertised" and (not listed or fixture_id in listed or "kind" not in case.get("expected", {})):
                advertised += 1
            elif domain != "advertised":
                outside += 1
    return {"advertised_fixtures": advertised, "outside_domain_fixtures": outside}


def run_module(name: str) -> dict:
    try:
        module = __import__(name)
    except ImportError:
        return {"module": name, "present": False}
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(verbosity=0, stream=io.StringIO()).run(suite)
    return {"module": name, "present": True, "tests_run": result.testsRun, "failures": len(result.failures),
            "errors": len(result.errors), "passed": result.wasSuccessful()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "core-v2" / "e0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    profiles = [p for p in list_profiles() if p.conformance_status.startswith("faithful")]
    rows = []
    for profile in profiles:
        family = profile.profile_id.split(".", 1)[0]
        counts = fixture_counts(profile.raw)
        rows.append({"benchmark": NAMES[family], "family_key": family, "profile_id": profile.profile_id,
                     "conformance_status": profile.conformance_status, "construct_family": profile.family,
                     "commit": profile.raw["source"]["commit"][:12], "licence": profile.raw["source"].get("licence", ""),
                     "atol": profile.tolerances.get("atol"), "rtol": profile.tolerances.get("rtol"), **counts})
    table = pd.DataFrame(rows).sort_values(["benchmark", "profile_id"]).reset_index(drop=True)
    modules = {name: run_module(name) for name in sorted({m for ms in TEST_MODULES.values() for m in ms})}
    bench_rows = []
    for family, group in table.groupby("family_key", sort=False):
        results = [modules[m] for m in TEST_MODULES[family] if modules[m].get("present")]
        bench_rows.append({"benchmark": NAMES[family], "commit": group["commit"].iloc[0],
                           "licence": group["licence"].iloc[0].split(" (")[0],
                           "profiles": int(len(group)),
                           "toolchain_dependent_profiles": int((group["conformance_status"] != "faithful").sum()),
                           "advertised_fixtures": int(group["advertised_fixtures"].sum()),
                           "outside_domain_fixtures": int(group["outside_domain_fixtures"].sum()),
                           "conformance_tests_run": int(sum(r["tests_run"] for r in results)),
                           "conformance_tests_passed": bool(results) and all(r["passed"] for r in results)})
    bench = pd.DataFrame(bench_rows).sort_values("benchmark").reset_index(drop=True)
    table.to_csv(args.output / "profiles.csv", index=False)
    bench.to_csv(args.output / "benchmarks.csv", index=False)
    report = {"schema_version": 1, "task": "E0-BENCHMARKS",
              "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "package_version": __version__, "environment": {"python": platform.python_version()},
              "modules": modules, "benchmarks": bench_rows, "profiles": int(len(table)),
              "advertised_fixtures_total": int(table["advertised_fixtures"].sum()),
              "all_passed": all(m["passed"] for m in modules.values() if m.get("present")),
              "fixture_files_sha256": {n: sha256(ROOT / n) for p in profiles for n in (p.raw.get("fixture_files") or [])}}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(bench.to_string(index=False))
    print("all passed:", report["all_passed"], "profiles:", report["profiles"], "advertised:",
          report["advertised_fixtures_total"])
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
