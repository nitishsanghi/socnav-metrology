#!/usr/bin/env python3
"""Fresh-extraction verification of the release bundle.

Run from inside an extracted bundle:

  python3 scripts/verify_bundle.py --python python3.11 --workdir /tmp/snm-verify --output verify.json \
      [--zip ../socnav-metrology-0.2.0a1.zip | --zip-sha256 HEX] [--workers N]

Steps (each recorded with command, exit code and runtime; every step must exit 0):
 1. fresh venv; install only the shipped wheel of the pyproject version (runtime dependencies)
    and run `snm demo`;
 2. install constraints-dev.txt; run the test suite against the installed wheel (at least one test);
 3. validate the core-v1 protocol; run the E0 conformance report;
 4. regenerate E1-P, E1-V and E3 and compare rows, traces, failures and checks with results/core-v1
    (compressed files by their decompressed content, others byte-for-byte);
 5. in an empty results root holding copies of the shipped stage folders only, regenerate E0
    (conformance report, Table 1 and Figure 1 inputs), the analysis tables, figures and tables;
    regenerate the tool-comparison table and the paper number macros; compare all of them with
    the shipped files (the E0 report ignoring created_at_utc and the interpreter environment).
The SHA-256 of the verified zip (--zip or --zip-sha256) is recorded in the report.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# socnav_metrology.parallel uses the standard library only (no venv needed to import it).
from socnav_metrology.parallel import resolve_workers, single_thread_env  # noqa: E402

STAGES = ("e1-position", "e1-velocity", "e3")
STAGE_FILES = ("rows.csv.gz", "traces.npz", "traces-native.json.gz", "failures.json", "checks.json")
ANALYSIS_FILES = ("observation_error_summary.csv", "sampling_reference_error_summary.csv", "noise_model_checks.csv",
                  "e3_decision_summary.csv", "failure_accounting.csv", "evaluations.csv")
E0_FILES = ("semantic_diagnostics.csv", "table1_profiles.csv")
TOOL_TABLE_FILES = ("table3_tool_probe.csv", "table3_probe.tex", "table3_capabilities.csv")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_sha(path: Path) -> str:
    """SHA-256 of the content: decompressed for .gz and per .npz member (zlib builds differ), raw otherwise."""

    if path.suffix == ".gz":
        return hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
    if path.suffix == ".npz":
        digest = hashlib.sha256()
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(archive.read(name)).digest())
        return digest.hexdigest()
    return sha(path)


def same_content(new: Path, old: Path) -> bool:
    return new.is_file() and old.is_file() and content_sha(new) == content_sha(old)


def same_json(new: Path, old: Path, ignore: tuple[str, ...] = ("created_at_utc",)) -> bool:
    if not (new.is_file() and old.is_file()):
        return False
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in (new, old)]
    for document in documents:
        for key in ignore:
            document.pop(key, None)
    return documents[0] == documents[1]


def compare_outputs(new_root: Path, old_root: Path, folders: tuple[str, ...],
                    skip: tuple[str, ...] = ("manifest.json",)) -> dict[str, bool]:
    """Byte comparison of every regenerated file under NEW_ROOT/<folder> with OLD_ROOT/<folder>."""

    results = {}
    for folder in folders:
        for path in sorted((new_root / folder).glob("*")):
            if path.is_file() and path.name not in skip:
                old = old_root / folder / path.name
                results[f"{folder}/{path.name}"] = old.is_file() and sha(path) == sha(old)
    return results


def project_version(root: Path = ROOT) -> str:
    match = re.search(r'^version\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise SystemExit("no version in pyproject.toml")
    return match.group(1)


def select_wheel(root: Path = ROOT) -> Path:
    """The one shipped wheel of the pyproject version (superseded wheels are never picked)."""

    version = project_version(root)
    wheels = sorted((root / "dist").glob(f"socnav_metrology-{version}-*.whl"))
    if len(wheels) != 1:
        found = [wheel.name for wheel in wheels]
        raise SystemExit(f"expected exactly one dist/socnav_metrology-{version}-*.whl, found {found}")
    return wheels[0]


def tests_passed(output: str) -> int:
    """Passed-test count from the pytest summary line (0 when no test ran)."""

    counts = re.findall(r"(\d+) passed", output)
    return int(counts[-1]) if counts else 0


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


E4_FILES = ("rows.csv.gz", "e4_clean_thresholds.csv", "e4_clean_distance_values.csv", "e4_noisy_verdict_rates.csv",
            "e4_clean_disagreement.csv")
BENCHMARK_TABLE_FILES = ("table1_benchmarks.tex", "table1_benchmarks.csv")
E4_FIGURE_FILES = ("fig4_e4_verdicts.pdf", "fig4_e4_verdicts.png", "fig4_e4_verdicts.txt", "fig4_e4_verdicts_thresholds.csv")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default="python3.11")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip", type=Path, default=None, help="the bundle zip that was extracted (SHA-256 recorded)")
    parser.add_argument("--zip-sha256", default=None, help="SHA-256 of the extracted zip, if the zip is not at hand")
    parser.add_argument("--workers", type=positive_int, default=None, help="worker processes for regeneration "
                        "(default: available CPUs, capped by SNM_MAX_WORKERS or 12)")
    args = parser.parse_args()
    workers = resolve_workers(sys.maxsize, args.workers)
    zip_sha = sha(args.zip) if args.zip is not None else None
    declared_sha = args.zip_sha256.lower() if args.zip_sha256 else None
    zip_ok = zip_sha is None or declared_sha is None or zip_sha == declared_sha
    wheel = select_wheel()
    work = args.workdir.resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    env = single_thread_env({k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and k != "VIRTUAL_ENV"})
    steps: list[dict] = []
    venv = work / "venv"
    py = str(venv / "bin" / "python")

    def run(name: str, command: list[str], cwd: Path = ROOT, extra_env: dict | None = None) -> dict:
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=cwd, env={**env, **(extra_env or {})}, capture_output=True, text=True)
        record = {"step": name, "command": " ".join(command), "exit_code": completed.returncode,
                  "runtime_s": round(time.perf_counter() - started, 2),
                  "stdout_tail": completed.stdout[-1500:], "stderr_tail": completed.stderr[-1500:]}
        steps.append(record)
        print(f"[{record['exit_code']}] {name} ({record['runtime_s']} s)", flush=True)
        return record

    def reproduce(name: str, stage: str, output: Path) -> dict:
        return run(name, [py, "scripts/reproduce_paper.py", "--config", "experiments/core-v1.yaml", "--stage", stage,
                          "--output", str(output), "--workers", str(workers)])

    run("create_venv", [args.python, "-m", "venv", str(venv)])
    run("install_wheel_runtime_only", [py, "-m", "pip", "install", "--no-cache-dir", str(wheel)])
    demo = run("demo", [str(venv / "bin" / "snm"), "demo", "--output", str(work / "demo")], cwd=work)
    expected = ["5 Hz: 4.166667", "10 Hz: 9.090909", "20 Hz: 19.047619",
                "same path shifted +10 m in y: 1.489462 rad"]
    demo_ok = demo["exit_code"] == 0 and all(line in demo["stdout_tail"] for line in expected) and demo["runtime_s"] < 300
    run("install_test_constraints", [py, "-m", "pip", "install", "--no-cache-dir", "-r", str(ROOT / "constraints-dev.txt")])
    tests = run("pytest_installed_wheel", [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"])
    tests_run = tests_passed(tests["stdout_tail"])
    run("protocol_dry_run", [py, "scripts/protocol_dry_run.py", "--output", str(work / "dry-run.json")])
    run("e0_conformance", [py, "scripts/e0_conformance_report.py", "--output", str(work / "e0.json")])

    shipped = ROOT / "results" / "core-v1"
    comparisons: dict[str, bool] = {}
    for stage in STAGES:
        reproduce(f"regenerate_{stage}", stage, work / "regen" / stage)
        for name in STAGE_FILES:
            comparisons[f"{stage}/{name}"] = same_content(work / "regen" / stage / name, shipped / stage / name)

    # Empty results root: only the shipped stage folders are inputs; everything else is regenerated.
    fresh = work / "fresh" / "core-v1"
    for stage in STAGES:
        shutil.copytree(shipped / stage, fresh / stage)
    reproduce("regenerate_e0", "e0", fresh)
    for name in E0_FILES:
        comparisons[f"e0/{name}"] = same_content(fresh / "e0" / name, shipped / "e0" / name)
    comparisons["e0/e0-conformance-report.json (ignoring created_at_utc and environment)"] = same_json(
        fresh / "e0" / "e0-conformance-report.json", shipped / "e0" / "e0-conformance-report.json",
        ignore=("created_at_utc", "environment"))
    reproduce("regenerate_analysis", "analysis", fresh)
    for name in ANALYSIS_FILES:
        comparisons[f"analysis/{name}"] = same_content(fresh / "analysis" / name, shipped / "analysis" / name)
    reproduce("regenerate_figures", "figures", fresh)
    figure_outputs = compare_outputs(fresh, ROOT / "paper", ("figures", "tables"))
    comparisons.update(figure_outputs)

    # These two scripts write into the tree; compare with the hashes taken before they run.
    tables = ROOT / "paper" / "tables"
    before = {name: sha(tables / name) if (tables / name).is_file() else None for name in TOOL_TABLE_FILES}
    run("regenerate_tool_table", [py, "scripts/make_tool_table.py"])
    for name in TOOL_TABLE_FILES:
        after = sha(tables / name) if (tables / name).is_file() else None
        comparisons[f"tables/{name}"] = before[name] is not None and after == before[name]

    # core-v2: E4 (analytic; E4-R needs the dataset), the six-benchmark E0 report, Table 1 and Figure 4.
    shipped_v2 = ROOT / "results" / "core-v2"
    e4_out = work / "regen-v2" / "e4"
    run("regenerate_e4", [py, "scripts/run_e4.py", "--output", str(e4_out), "--workers", str(workers)])
    for name in E4_FILES:
        comparisons[f"core-v2/e4/{name}"] = same_content(e4_out / name, shipped_v2 / "e4" / name)
    e0b_out = work / "regen-v2" / "e0"
    run("regenerate_e0_benchmarks", [py, "scripts/e0_benchmarks_report.py", "--output", str(e0b_out)])
    for name in ("benchmarks.csv", "profiles.csv"):
        comparisons[f"core-v2/e0/{name}"] = same_content(e0b_out / name, shipped_v2 / "e0" / name)
    comparisons["core-v2/e0/report.json (ignoring created_at_utc and environment)"] = same_json(
        e0b_out / "report.json", shipped_v2 / "e0" / "report.json", ignore=("created_at_utc", "environment"))
    figures = ROOT / "paper" / "figures"
    in_tree = {f"tables/{name}": tables / name for name in BENCHMARK_TABLE_FILES}
    in_tree.update({f"figures/{name}": figures / name for name in E4_FIGURE_FILES})
    before_v2 = {key: sha(path) if path.is_file() else None for key, path in in_tree.items()}
    run("regenerate_benchmark_table", [py, "scripts/make_benchmark_table.py", "--e0", "results/core-v2/e0",
                                       "--output", "paper/tables"])
    run("regenerate_e4_figure", [py, "scripts/make_e4_figure.py", "--e4", "results/core-v2/e4",
                                 "--e4r", "results/core-v2/e4r", "--output", "paper"])
    for key, path in in_tree.items():
        comparisons[key] = before_v2[key] is not None and path.is_file() and sha(path) == before_v2[key]

    shipped_outputs = {f"{folder}/{p.name}" for folder in ("figures", "tables")
                       for p in (ROOT / "paper" / folder).glob("*") if p.is_file() and p.name != "manifest.json"
                       and p.name != "fig4_e4_manifest.json"}
    comparisons["paper/figures+tables all regenerated"] = bool(figure_outputs) and shipped_outputs <= (
        set(figure_outputs) | {f"tables/{name}" for name in TOOL_TABLE_FILES} | set(in_tree))
    numbers_path = ROOT / "paper" / "generated" / "numbers.tex"
    numbers_before = sha(numbers_path)
    run("regenerate_paper_numbers", [py, "scripts/paper_numbers.py"])
    comparisons["paper/generated/numbers.tex"] = sha(numbers_path) == numbers_before
    run("paper_checks", [py, "scripts/check_paper.py"])

    failed_steps = [s["step"] for s in steps if s["exit_code"] != 0]
    passed = (demo_ok and tests_run > 0 and not failed_steps and all(comparisons.values()) and zip_ok)
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "python": args.python, "workers": workers,
              "zip": args.zip.name if args.zip is not None else None, "zip_sha256": zip_sha or declared_sha,
              "zip_sha256_source": "computed" if zip_sha else ("declared" if declared_sha else None),
              "zip_sha256_matches_declared": None if zip_sha is None or declared_sha is None else zip_ok,
              "wheel": wheel.name, "wheel_sha256": sha(wheel), "demo_ok": demo_ok,
              "demo_runtime_s": demo["runtime_s"], "tests_passed": tests_run, "failed_steps": failed_steps,
              "comparisons": comparisons, "steps": steps, "passed": passed}
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "zip_sha256": report["zip_sha256"], "demo_runtime_s": demo["runtime_s"],
                      "tests_passed": tests_run, "failed_steps": failed_steps,
                      "failed_comparisons": [k for k, v in comparisons.items() if not v]}, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
