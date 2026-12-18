#!/usr/bin/env python3
"""E2 on THOR-MAGNI Scenarios 4 and 5 under experiments/e2-v2-s45.yaml (secondary extension of e2-v1).

  python scripts/run_e2_s45.py --data-dir ../data/thor-magni/extracted_v1.1 --output results/e2-v2-s45

Uses the windows selected by dev/e2/thor_magni_gate_s45.py (evidence/e2-gate-selection-log-s45.csv, cap 3 per
recording already applied) and runs them through the unchanged e2-v1 pipeline of scripts/run_e2.py with the
Scenario 4/5 seed base (4000 + window_index). Writes the e2-v1 tables for all windows (primary) plus the same
summary per scenario (secondary). Results are reported separately from Scenario 3 (results/e2-v1).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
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
from socnav_metrology.parallel import resolve_workers  # noqa: E402

PROTOCOL = ROOT / "experiments" / "e2-v2-s45.yaml"
E2_PROTOCOL = ROOT / "experiments" / "e2-v1.yaml"
SELECTION = ROOT / "evidence" / "e2-gate-selection-log-s45.csv"
ASSESSMENT = ROOT / "evidence" / "e2-gate-assessment-s45.json"
SCENARIO_BASE = 4000  # e2-v2-s45 e2.injected_error.seed_entropy (e2-v1 uses 3000)
CAP = 3
_RUN_E2 = None


def run_e2_module():
    """scripts/run_e2.py loaded once per process (its functions are the e2-v1 pipeline)."""
    global _RUN_E2
    if _RUN_E2 is None:
        spec = importlib.util.spec_from_file_location("run_e2", ROOT / "scripts" / "run_e2.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _RUN_E2 = module
    return _RUN_E2


def s45_windows(selection: Path = SELECTION) -> list[dict]:
    """Gate-selected Scenario 4/5 windows in (recording, time) order with window_index 1..N."""
    rows = [r for r in csv.DictReader(selection.open()) if r["window_id"]]
    by_recording: dict[str, list[dict]] = {}
    for row in rows:
        by_recording.setdefault(row["recording"], []).append(row)
    kept = []
    for recording in sorted(by_recording):
        group = sorted(by_recording[recording], key=lambda r: float(r["time_of_min_s"]))
        if len(group) > CAP:
            raise ValueError(f"{recording}: {len(group)} windows exceed the cap of {CAP}")
        kept.extend(group)
    for index, row in enumerate(kept, start=1):
        row["window_index"] = index
        row["scenario_dir"] = row["scenario"]
    return kept


def _run(args: tuple) -> dict:
    return run_e2_module().run_window(args)


def sha256(path: Path) -> str:
    return run_e2_module().sha256(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "e2-v2-s45")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes (default: available CPUs capped at 12, see SNM_MAX_WORKERS)")
    args = parser.parse_args()
    run_e2 = run_e2_module()
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    e2_protocol = yaml.safe_load(E2_PROTOCOL.read_text(encoding="utf-8"))
    specs = [dict(e) for e in e2_protocol["evaluations"]]
    assessment = json.loads(ASSESSMENT.read_text(encoding="utf-8"))
    if assessment["recommendation"] != "admit":
        raise SystemExit("gate did not admit Scenarios 4/5; nothing to run")
    windows = s45_windows()
    assert len(windows) == assessment["counts"]["selected_windows_total"], len(windows)
    assert protocol["e2"]["sampling"]["rates_hz"] == run_e2.RATES
    assert protocol["e2"]["injected_error"]["processes"] == run_e2.PROCESSES
    assert protocol["e2"]["injected_error"]["sigma_m_per_axis"][1:] == run_e2.SIGMAS
    assert protocol["e2"]["injected_error"]["realizations_per_window"] == run_e2.REALIZATIONS
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = time.perf_counter()
    workers = resolve_workers(len(windows), args.workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run, [(args.data_dir, w, specs, SCENARIO_BASE) for w in windows]))
    runtime = time.perf_counter() - started
    rows = pd.DataFrame([row for result in results for row in result["rows"]])
    scenario_of = {w["recording"]: w["scenario"] for w in windows}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    recordings = sorted({w["recording"] for w in windows})
    per_window, summary = run_e2.summarize(rows, specs, recordings, SCENARIO_BASE)
    per_window.to_csv(out / "window_summary.csv", index=False, float_format="%.17g")
    summary.to_csv(out / "summary.csv", index=False, float_format="%.17g")
    secondary = {}
    for scenario, name in (("Scenario_4", "summary_s4.csv"), ("Scenario_5", "summary_s5.csv")):
        recs = sorted(r for r in recordings if scenario_of[r] == scenario)
        _, sub = run_e2.summarize(rows[rows["recording"].isin(recs)], specs, recs, SCENARIO_BASE)
        sub.to_csv(out / name, index=False, float_format="%.17g")
        secondary[scenario] = {"file": name, "windows": sum(scenario_of[w["recording"]] == scenario for w in windows),
                               "recordings": len(recs)}
    facts = pd.DataFrame([{"window_index": r["window"]["window_index"], "window_id": r["window"]["window_id"],
                           "recording": r["window"]["recording"], "scenario": r["window"]["scenario"],
                           "condition": r["window"]["condition"], **r["facts"]} for r in results])
    facts.to_csv(out / "window_facts.csv", index=False, float_format="%.17g")
    status_cols = [c for c in rows.columns if c.endswith("__status")]
    expected_rows = len(windows) * len(run_e2.RATES) * (1 + len(run_e2.SIGMAS) * len(run_e2.PROCESSES) * run_e2.REALIZATIONS)
    names = ("rows.csv.gz", "window_summary.csv", "summary.csv", "summary_s4.csv", "summary_s5.csv", "window_facts.csv")
    manifest = {
        "schema_version": 1, "task": "E2-S45", "protocol": "e2-v2-s45", "protocol_sha256": sha256(PROTOCOL),
        "evaluations_from": "experiments/e2-v1.yaml", "e2_v1_protocol_sha256": sha256(E2_PROTOCOL),
        "gate_assessment_sha256": sha256(ASSESSMENT), "selection_log_sha256": sha256(SELECTION),
        "runner_sha256": {"scripts/run_e2_s45.py": sha256(Path(__file__)), "scripts/run_e2.py": sha256(ROOT / "scripts" / "run_e2.py")},
        "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": version("numpy"), "pandas": version("pandas"),
                        "platform": platform.platform()},
        "scenario_base": SCENARIO_BASE,
        "windows": len(windows), "recordings": len(recordings), "days": len({w["day"] for w in windows}),
        "windows_by_scenario": {s: v["windows"] for s, v in secondary.items()},
        "windows_by_condition": {c: sum(w["condition"] == c for w in windows) for c in sorted({w["condition"] for w in windows})},
        "secondary_per_scenario_summaries": secondary,
        "window_checks_all_pass": all(all(r["checks"].values()) for r in results),
        "window_checks": {r["window"]["window_id"]: r["checks"] for r in results},
        "file_sha256": {r["window"]["recording"]: r["file_sha256"] for r in results},
        "rows": int(len(rows)), "expected_rows": expected_rows, "rows_reconcile": int(len(rows)) == expected_rows,
        "status_counts": {c.split("__")[0]: rows[c].value_counts().to_dict() for c in status_cols},
        "started_at_utc": started_at, "runtime_s": round(runtime, 2),
        "command": f"scripts/run_e2_s45.py --data-dir <data-dir>/extracted_v1.1 --output {out.resolve().relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else '<scratch>'}"
                   f" --workers {workers}",
        "outputs_sha256": {n: sha256(out / n) for n in names},
        "workers": workers,
        "window_duration_s": 2 * run_e2.HALF / 100.0,
        "windows_centre_not_minimum": int((~facts["centre_is_window_minimum"]).sum()),
        "windows_robot_stationary": int(facts["robot_stationary"].sum()),
        "stationary_rule": f"robot path < {run_e2.STATIONARY_PATH_M} m over the window (path ratios not meaningful)",
        "reported_separately_from": "results/e2-v1 (Scenario 3); no pooled summary",
        "depends_on_core": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("windows", "recordings", "days", "window_checks_all_pass", "rows",
                                                "expected_rows", "rows_reconcile", "status_counts", "runtime_s")}, indent=1))
    return 0 if manifest["rows_reconcile"] and manifest["window_checks_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
