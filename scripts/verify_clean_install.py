#!/usr/bin/env python3
"""Install a built wheel into a fresh virtual environment and run the demo.

The check records machine-readable evidence: interpreter and dependency
versions, exact commands, exit codes, runtimes, wheel hash, demo values and
whether network access or system site packages were needed. It optionally runs
the repository test suite against the installed wheel, outside the source tree.

This script uses only the standard library so it can drive any interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_DEMO_LINES = ("5 Hz: 4.166667", "10 Hz: 9.090909", "20 Hz: 19.047619")
DEMO_LIMIT_S = 300.0


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env.pop("VIRTUAL_ENV", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def run(
    command: list[str],
    *,
    cwd: Path,
    log_dir: Path,
    name: str,
    timeout: float = 1800.0,
) -> dict[str, object]:
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.perf_counter() - started
    log_path = log_dir / f"{name}.log"
    log_path.write_text(
        f"$ {' '.join(command)}\n# cwd: {cwd}\n# exit_code: {completed.returncode}\n"
        f"# elapsed_s: {elapsed:.3f}\n--- stdout ---\n{completed.stdout}"
        f"--- stderr ---\n{completed.stderr}",
        encoding="utf-8",
    )
    return {
        "command": command,
        "cwd": str(cwd),
        "exit_code": completed.returncode,
        "elapsed_s": round(elapsed, 3),
        "log": str(log_path),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def summary(step: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in step.items() if key not in {"stdout", "stderr"}}


def strict_json(path: Path) -> object:
    def reject(value: str) -> object:
        raise ValueError(f"non-finite JSON constant {value!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, help="interpreter used to create the venv")
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True, help="fresh directory outside the repo")
    parser.add_argument("--output", type=Path, required=True, help="evidence JSON path")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument(
        "--test-root",
        type=Path,
        default=None,
        help="repository root whose tests/, fixtures/, examples/, experiments/ and docs/ run against the installed wheel",
    )
    parser.add_argument(
        "--test-constraints",
        type=Path,
        default=None,
        help="constraints file installed after the runtime-only demo, before the test suite (e.g. constraints-dev.txt)",
    )
    args = parser.parse_args()

    wheel = args.wheel.resolve()
    workdir = args.workdir.resolve()
    log_dir = args.log_dir.resolve()
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    venv = workdir / "venv"
    vpy = venv / "bin" / "python"
    started_at = utc_now()
    steps: dict[str, dict[str, object]] = {}
    failures: list[str] = []

    steps["create_venv"] = run(
        [args.python, "-m", "venv", "--clear", str(venv)], cwd=workdir, log_dir=log_dir, name="01-create-venv"
    )
    pyvenv_cfg = (venv / "pyvenv.cfg").read_text(encoding="utf-8")
    system_site = re.search(r"include-system-site-packages\s*=\s*(\w+)", pyvenv_cfg)
    system_site_packages = bool(system_site and system_site.group(1).lower() == "true")

    steps["interpreter"] = run(
        [
            str(vpy),
            "-c",
            "import json,sys,platform;print(json.dumps({'version':platform.python_version(),"
            "'implementation':platform.python_implementation(),'executable':sys.executable,"
            "'prefix':sys.prefix,'base_prefix':sys.base_prefix,'no_user_site':sys.flags.no_user_site,"
            "'path':sys.path}))",
        ],
        cwd=workdir,
        log_dir=log_dir,
        name="02-interpreter",
    )
    interpreter = json.loads(steps["interpreter"]["stdout"])
    steps["freeze_before"] = run(
        [str(vpy), "-m", "pip", "list", "--format=json"], cwd=workdir, log_dir=log_dir, name="03-pip-list-before"
    )
    packages_before = json.loads(steps["freeze_before"]["stdout"])

    # Probe: can the wheel install with no package index? This records whether
    # network access was needed for dependencies rather than assuming it.
    steps["offline_probe"] = run(
        [str(vpy), "-m", "pip", "install", "--no-index", "--no-cache-dir", "--dry-run", str(wheel)],
        cwd=workdir,
        log_dir=log_dir,
        name="04-offline-probe",
    )
    offline_install_possible = steps["offline_probe"]["exit_code"] == 0

    steps["install"] = run(
        [str(vpy), "-m", "pip", "install", "--no-cache-dir", str(wheel)],
        cwd=workdir,
        log_dir=log_dir,
        name="05-pip-install",
    )
    install_output = str(steps["install"]["stdout"]) + str(steps["install"]["stderr"])
    downloaded = sorted(set(re.findall(r"Downloading (\S+\.whl)", install_output)))
    if steps["install"]["exit_code"] != 0:
        failures.append("pip install failed")

    steps["freeze_after"] = run(
        [str(vpy), "-m", "pip", "list", "--format=json"], cwd=workdir, log_dir=log_dir, name="06-pip-list-after"
    )
    packages_after = {item["name"]: item["version"] for item in json.loads(steps["freeze_after"]["stdout"])}
    steps["import_location"] = run(
        [str(vpy), "-c", "import socnav_metrology,numpy,yaml;print(socnav_metrology.__file__)"],
        cwd=workdir,
        log_dir=log_dir,
        name="07-import-location",
    )
    import_path = str(steps["import_location"]["stdout"]).strip()
    imported_from_venv = import_path.startswith(str(venv))
    if not imported_from_venv:
        failures.append(f"package imported outside venv: {import_path}")

    snm = venv / "bin" / "snm"
    steps["version"] = run([str(snm), "--version"], cwd=workdir, log_dir=log_dir, name="08-snm-version")
    demo_dir = workdir / "demo-output"
    steps["demo"] = run(
        [str(snm), "demo", "--output", str(demo_dir)],
        cwd=workdir,
        log_dir=log_dir,
        name="09-snm-demo",
        timeout=DEMO_LIMIT_S,
    )
    demo_stdout = str(steps["demo"]["stdout"])
    observed = dict(re.findall(r"^(\d+ Hz): (\S+)$", demo_stdout, flags=re.MULTILINE))
    expected_lines_present = {line: line in demo_stdout.splitlines() for line in EXPECTED_DEMO_LINES}
    if steps["demo"]["exit_code"] != 0:
        failures.append("demo exit code is not 0")
    if not all(expected_lines_present.values()):
        failures.append("demo output lacks an expected mean line")
    if float(steps["demo"]["elapsed_s"]) >= DEMO_LIMIT_S:
        failures.append("demo exceeded five minutes")

    outputs = {}
    for name in ("results.json", "manifest.json"):
        path = demo_dir / name
        if not path.exists():
            failures.append(f"demo did not write {name}")
            continue
        try:
            parsed = strict_json(path)
        except ValueError as exc:
            failures.append(str(exc))
            parsed = None
        outputs[name] = {"sha256": sha256_file(path), "strict_json": parsed is not None}
        if name == "results.json" and isinstance(parsed, dict):
            outputs[name]["statuses"] = [item["status"] for item in parsed["results"]]
            outputs[name]["signatures"] = [item["signature"] for item in parsed["results"]]
            outputs[name]["native_means_full_precision"] = [
                item["named_summaries"].get("native_mean") for item in parsed["results"]
            ]
        if name == "manifest.json" and isinstance(parsed, dict):
            outputs[name]["external_dependencies"] = parsed.get("external_dependencies")

    tests = None
    if args.test_root is not None:
        root = args.test_root.resolve()
        test_copy = workdir / "repo-tests"
        for folder in ("tests", "fixtures", "examples", "experiments", "docs"):
            if (root / folder).exists():
                shutil.copytree(root / folder, test_copy / folder)
        if args.test_constraints is not None:
            steps["test_dependencies"] = run(
                [str(vpy), "-m", "pip", "install", "--no-cache-dir", "-r", str(args.test_constraints.resolve())],
                cwd=workdir,
                log_dir=log_dir,
                name="10a-pip-install-test-constraints",
            )
            if steps["test_dependencies"]["exit_code"] != 0:
                failures.append("test dependency installation failed")
        steps["tests"] = run(
            [str(vpy), "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=test_copy,
            log_dir=log_dir,
            name="10-unittest-installed-wheel",
        )
        text = str(steps["tests"]["stderr"])
        ran = re.search(r"Ran (\d+) tests?", text)
        tests = {
            "scope": "repository tests/, fixtures/, examples/, experiments/ and docs/ copied outside the source tree; "
            "socnav_metrology imported from the installed wheel; test-only dependencies installed after the demo",
            "exit_code": steps["tests"]["exit_code"],
            "tests_run": int(ran.group(1)) if ran else None,
            "ok": bool(re.search(r"^OK", text, flags=re.MULTILINE)),
        }
        if steps["tests"]["exit_code"] != 0:
            failures.append("installed-wheel test suite failed")
        if not tests["tests_run"]:
            failures.append("installed-wheel test suite ran no tests")

    evidence = {
        "schema_version": 1,
        "task": "clean install check",
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "driver_python": platform.python_version(),
        },
        "wheel": {"path": str(args.wheel), "sha256": sha256_file(wheel), "size_bytes": wheel.stat().st_size},
        "environment": {
            "base_interpreter": args.python,
            "python": interpreter["version"],
            "implementation": interpreter["implementation"],
            "fresh_venv_created_by": "python -m venv --clear (new directory, removed first if present)",
            "system_site_packages": system_site_packages,
            "user_site_disabled": bool(interpreter["no_user_site"]),
            "pythonpath_cleared": True,
            "packages_before_install": {item["name"]: item["version"] for item in packages_before},
            "packages_after_install": packages_after,
            "dependency_versions": {
                name: packages_after.get(name) for name in ("numpy", "PyYAML", "socnav-metrology")
            },
        },
        "network": {
            "offline_install_possible": offline_install_possible,
            "network_required_for_dependencies": not offline_install_possible,
            "pip_cache_disabled": True,
            "downloaded_distributions": downloaded,
        },
        "install": {"import_path": import_path, "imported_from_venv": imported_from_venv},
        "demo": {
            "command": steps["demo"]["command"],
            "exit_code": steps["demo"]["exit_code"],
            "elapsed_s": steps["demo"]["elapsed_s"],
            "limit_s": DEMO_LIMIT_S,
            "stdout": demo_stdout,
            "observed_means": observed,
            "expected_lines_present": expected_lines_present,
            "outputs": outputs,
        },
        "tests": tests,
        "steps": {name: summary(step) for name, step in steps.items()},
        "failures": failures,
        "result": "pass" if not failures else "fail",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"result": evidence["result"], "failures": failures, "output": str(args.output)}))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
