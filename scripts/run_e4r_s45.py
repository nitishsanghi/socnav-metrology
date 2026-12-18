#!/usr/bin/env python3
"""E4-R on THOR-MAGNI Scenarios 4 and 5 under experiments/e2-v2-s45.yaml (same rules as core-v2 verdicts_real).

  python scripts/run_e4r_s45.py --data-dir ../data/thor-magni/extracted_v1.1 --output results/core-v2/e4r-s45

Runs the unchanged E4-R task and analysis of scripts/run_e4.py (real_task, analyse_real) on the Scenario 4/5
windows of scripts/run_e2_s45.py, with the evaluations, rates and assumed 0.30 m radius of core-v2
verdicts_real. Results are reported separately from Scenario 3 (results/core-v2/e4r).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.experiments import verdicts  # noqa: E402
from socnav_metrology.parallel import resolve_workers, single_thread_env  # noqa: E402

PROTOCOL = ROOT / "experiments" / "e2-v2-s45.yaml"
CORE_V2 = ROOT / "experiments" / "core-v2.yaml"
_MODULES: dict = {}


def script_module(name: str):
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _real_task(args: tuple) -> list[dict]:
    return script_module("run_e4").real_task(args)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "core-v2" / "e4r-s45")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    os.environ.update(single_thread_env())
    run_e4 = script_module("run_e4")
    s45 = script_module("run_e2_s45")
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    config = yaml.safe_load(CORE_V2.read_text(encoding="utf-8"))
    evaluations, skipped = verdicts.active_evaluations(config)
    radius = float(config["verdicts_real"]["radius_m_assumed"].split()[0])
    rates = list(config["verdicts_real"]["rates_hz"])
    assert rates == protocol["e4r"]["rates_hz"], (rates, protocol["e4r"]["rates_hz"])
    assert radius == float(protocol["e4r"]["radius_m_assumed"].split()[0])
    windows = s45.s45_windows()
    assessment = json.loads(s45.ASSESSMENT.read_text(encoding="utf-8"))
    assert assessment["recommendation"] == "admit" and len(windows) == assessment["counts"]["selected_windows_total"]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = time.perf_counter()
    tasks = [(args.data_dir, w, evaluations, radius, rates) for w in windows]
    workers = resolve_workers(len(tasks), args.workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_real_task, tasks))
    runtime = time.perf_counter() - started
    rows = pd.DataFrame([row for result in results for row in result])
    rows.to_csv(out / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    summary = run_e4.analyse_real(rows, evaluations, out)
    status_cols = [c for c in rows.columns if c.endswith("__status")]
    scenario_of = {w["recording"]: w["scenario"] for w in windows}
    manifest = {
        "schema_version": 1, "task": "E4-R-S45", "protocol": "e2-v2-s45", "protocol_sha256": run_e4.sha256(PROTOCOL),
        "rules_from": "experiments/core-v2.yaml verdicts_real", "core_v2_sha256": run_e4.sha256(CORE_V2),
        "gate_assessment_sha256": run_e4.sha256(s45.ASSESSMENT), "selection_log_sha256": run_e4.sha256(s45.SELECTION),
        "runner_sha256": {f"scripts/{n}.py": run_e4.sha256(ROOT / "scripts" / f"{n}.py")
                          for n in ("run_e4r_s45", "run_e4", "run_e2", "run_e2_s45")},
        "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": version("numpy"), "pandas": version("pandas"),
                        "platform": platform.platform()},
        "evaluations": [e["key"] for e in evaluations], "optional_evaluations_skipped": skipped,
        "radius_m_assumed": radius, "rates_hz": rates,
        "windows": len(windows), "recordings": len({w["recording"] for w in windows}),
        "windows_by_scenario": {s: sum(v == s for v in (scenario_of[w["recording"]] for w in windows))
                                for s in sorted(set(scenario_of.values()))},
        "file_sha256": {w["recording"]: s45.sha256(args.data_dir / "THOR_MAGNI" / "CSVs_Scenarios" / w["scenario_dir"]
                                                   / f"THOR-Magni_{w['recording']}.csv")
                        for w in windows},
        "rows": int(len(rows)), "expected_rows": len(windows) * len(rates),
        "rows_reconcile": int(len(rows)) == len(windows) * len(rates),
        "workers": workers, "started_at_utc": started_at, "runtime_s": round(runtime, 2),
        "status_counts": {c.split("__")[0]: rows[c].value_counts().to_dict() for c in status_cols},
        "summary": summary,
        "command": f"scripts/run_e4r_s45.py --data-dir <data-dir>/extracted_v1.1 --output "
                   f"{out.resolve().relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else '<scratch>'} --workers {workers}",
        "reported_separately_from": "results/core-v2/e4r (Scenario 3); no pooled summary",
        "outputs_sha256": {p.name: run_e4.sha256(p) for p in sorted(out.glob("*")) if p.name != "manifest.json"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("task", "windows", "rows", "rows_reconcile", "workers", "runtime_s",
                                                "summary", "optional_evaluations_skipped")}, indent=1))
    return 0 if manifest["rows_reconcile"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
