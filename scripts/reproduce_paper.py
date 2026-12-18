#!/usr/bin/env python3
"""Reproduction interface for protocol core-v1.

  python scripts/reproduce_paper.py --config experiments/core-v1.yaml --stage STAGE --output DIR [--pilot]

STAGE is e0, e1-position, e1-velocity, e3, analysis, figures or all-core; the
optional recorded-motion check is a separate stage e2 (requires --data-dir) and is
never part of all-core.
Experiment stages write rows.csv.gz, traces.npz, traces-native.json.gz,
failures.json, checks.json and manifest.json into DIR. ``--pilot`` runs trial IDs
10000-10009 into a separate output directory; pilot rows never enter main
summaries. For ``e0``, ``analysis``, ``figures`` and ``all-core`` DIR is the results
root: ``e0`` writes DIR/e0 (conformance report, Table 1 and Figure 1 inputs), and
``figures`` and ``analysis`` consume saved result tables under DIR only.
``--workers`` defaults to the capped count of socnav_metrology.parallel; the
effective count is recorded in each manifest.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from socnav_metrology.parallel import resolve_workers, single_thread_env  # noqa: E402

# One BLAS/OpenMP thread per process (set before numpy loads; explicit settings win).
os.environ.update(single_thread_env())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.experiments.checks import run_checks  # noqa: E402
from socnav_metrology.experiments.protocol import load_protocol, validate_protocol  # noqa: E402
from socnav_metrology.experiments.runner import STAGE_BRANCH, run_stage  # noqa: E402

EXPERIMENT_STAGES = ("e1-position", "e1-velocity", "e3")
DECLARED_STAGES = ("e0", *EXPERIMENT_STAGES, "analysis", "figures", "all-core", "e2")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment() -> dict[str, str]:
    return {"python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "PyYAML", "pandas") if _installed(name)}}


def _installed(name: str) -> bool:
    try:
        version(name)
        return True
    except Exception:
        return False


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def save_traces(output: Path, traces: dict[str, dict]) -> None:
    arrays = {}
    natives = {}
    for key, trace in sorted(traces.items()):
        safe = key.replace("|", "__")
        for field in ("t_ns", "robot_xy", "person_xy", "speed"):
            if field in trace:
                arrays[f"{safe}__{field}"] = trace[field]
        natives[key] = {"native": trace["native"], "clean_native": trace["clean_native"]}
    np.savez_compressed(output / "traces.npz", **arrays)
    payload = json.dumps(natives, sort_keys=True).encode("utf-8")
    # Fixed header (name, mtime=0) so the bytes depend on the content only.
    with (output / "traces-native.json.gz").open("wb") as raw, \
            gzip.GzipFile(filename="traces-native.json", mode="wb", fileobj=raw, mtime=0) as handle:
        handle.write(payload)


def stage_workers(config: dict, stage: str, trial_ids: list[int], requested: int | None) -> int:
    """Effective worker count for run_stage (one task per scenario and trial ID)."""

    block = config[STAGE_BRANCH[stage]]
    return resolve_workers(len(block.get("scenarios", block.get("cases"))) * len(trial_ids), requested)


def run_experiment(config: dict, config_path: Path, stage: str, output: Path, *, pilot: bool, workers: int | None) -> int:
    output.mkdir(parents=True, exist_ok=True)
    trial_ids = list(config["trials"]["pilot_ids"]) if pilot else list(range(config["trials"]["main_id_start"],
                                                                                  config["trials"]["main_id_stop_inclusive"] + 1))
    workers = stage_workers(config, stage, trial_ids, workers)
    started_at = utc_now()
    started = time.perf_counter()
    result = run_stage(config, stage, trial_ids, workers=workers)
    runtime = time.perf_counter() - started
    rows = pd.DataFrame(result["rows"])
    rows = rows.sort_values(["scenario_id", "trial_id", "rate_hz", "sigma", "process"], kind="mergesort")
    rows.to_csv(output / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    save_traces(output, result["traces"])
    write_json(output / "failures.json", result["failures"])
    checks = run_checks(config, stage, rows, result["failures"], pilot=pilot, traces=result["traces"])
    write_json(output / "checks.json", checks)
    status_cols = [c for c in rows.columns if c.endswith("__status")]
    failure_counts = {col.split("__")[0]: rows[col].value_counts().to_dict() for col in status_cols}
    manifest = {
        "schema_version": 1,
        "protocol": "core-v1",
        "stage": stage,
        "pilot": pilot,
        "config": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        "protocol_sha256": sha256(config_path),
        "package_version": __version__,
        "environment": environment(),
        "rng": config["rng"],
        "master_seed": config["master_seed"],
        "trial_ids": [trial_ids[0], trial_ids[-1]],
        "counts": {"unique": int(len(rows)), "nominal": int(rows["nominal_weight"].sum())},
        "status_counts": failure_counts,
        "failure_records": len(result["failures"]),
        "traces_retained": len(result["traces"]),
        "checks_passed": all(c["pass"] for c in checks),
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "runtime_s": round(runtime, 2),
        "workers": workers,
        "command": " ".join(sys.argv),
        "outputs_sha256": {name: sha256(output / name) for name in
                           ("rows.csv.gz", "traces.npz", "traces-native.json.gz", "failures.json", "checks.json")},
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"stage": stage, "pilot": pilot, "counts": manifest["counts"],
                      "failure_records": manifest["failure_records"], "checks_passed": manifest["checks_passed"],
                      "failed_checks": [c["check"] for c in checks if not c["pass"]],
                      "runtime_s": manifest["runtime_s"]}, indent=1))
    return 0 if manifest["checks_passed"] else 3


def run_script(name: str, *arguments: str) -> int:
    code = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *arguments], check=False,
                          env=single_thread_env()).returncode
    return code if code >= 0 else 128 - code  # killed by a signal: report failure (shell convention)


def run_e0(output: Path) -> int:
    """E0 conformance report plus the Table 1 / Figure 1 inputs, written to OUTPUT/e0."""

    return run_script("e0_semantic_table.py", "--output", str(output))


def run_tables(script: str, config_path: Path, output: Path) -> int:
    """analyze_results.py / make_figures.py over saved tables under OUTPUT, with the protocol config."""

    return run_script(script, "--results", str(output), "--output", str(output), "--config", str(config_path))


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=DECLARED_STAGES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="run pilot trial IDs 10000-10009")
    parser.add_argument("--workers", type=positive_int, default=None,
                        help="worker processes (default: available CPUs, capped by SNM_MAX_WORKERS or 12)")
    parser.add_argument("--data-dir", type=Path, default=None, help="extracted THOR-MAGNI v1.1 (stage e2 only)")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_protocol(config_path)
    errors = validate_protocol(config, root=ROOT, schema_path=ROOT / "experiments" / "core-v1.schema.json")
    if errors:
        print(json.dumps({"protocol_errors": errors}, indent=1))
        return 2
    if args.stage == "e0":
        return run_e0(args.output)
    if args.stage in EXPERIMENT_STAGES:
        return run_experiment(config, config_path, args.stage, args.output, pilot=args.pilot, workers=args.workers)
    if args.stage == "e2":
        # Optional recorded-motion check (experiments/e2-v1.yaml); needs the official THOR-MAGNI v1.1 archive.
        if args.data_dir is None:
            print("stage e2 needs --data-dir pointing at the extracted THOR-MAGNI v1.1 archive (not redistributed)")
            return 2
        workers = resolve_workers(sys.maxsize, args.workers)  # task count unknown here: request or capped default
        return run_script("run_e2.py", "--data-dir", str(args.data_dir), "--output", str(args.output),
                          "--workers", str(workers))
    if args.stage in ("analysis", "figures", "all-core"):
        module = {"analysis": "analyze_results.py", "figures": "make_figures.py"}.get(args.stage)
        if args.stage == "all-core":
            code = run_e0(args.output)
            for stage in EXPERIMENT_STAGES:
                code = max(code, run_experiment(config, config_path, stage, args.output / stage, pilot=False,
                                                workers=args.workers))
            for script in ("analyze_results.py", "make_figures.py"):
                code = max(code, run_tables(script, config_path, args.output))
            return code
        if not (ROOT / "scripts" / module).exists():
            print(f"stage {args.stage} is declared but {module} is not implemented yet")
            return 3
        return run_tables(module, config_path, args.output)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
