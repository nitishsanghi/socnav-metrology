#!/usr/bin/env python3
"""E4-R robot-footprint sensitivity (protocol core-v2-e4r-footprint).

  python scripts/run_e4r_footprint.py --data-dir /path/to/extracted_v1.1 --output results/core-v2/e4r-footprint

Repeats E4-R on the e2-v1 windows with each declared robot radius (person radius fixed) and writes
rows.csv.gz, per-radius verdict counts and disagreement tables, and manifest.json. Reuses the E4-R
code in run_e4.py; only the robot radius differs.
"""

from __future__ import annotations

import argparse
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.experiments import verdicts  # noqa: E402
from socnav_metrology.models import AgentTrack, Episode  # noqa: E402
from socnav_metrology.parallel import resolve_workers, single_thread_env  # noqa: E402

PROTOCOL = ROOT / "experiments" / "core-v2-e4r-footprint.yaml"
BASE = ROOT / "experiments" / "core-v2.yaml"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def footprint_task(args: tuple[Path, dict, list[dict], float, float, list[float]]) -> list[dict]:
    data_dir, window, evaluations, robot_radius, person_radius, rates = args
    run_e2 = load_script("run_e2")
    data = run_e2.load_window(data_dir, window)
    rows = []
    if not all(data["checks"].values()):
        return rows
    for rate in rates:
        stride = int(round(100 / rate))
        idx = np.arange(0, 2 * run_e2.HALF + 1, stride)
        t_ns = data["t_ns"][idx]
        robot = AgentTrack("robot", "robot", t_ns, data["robot_xy"][idx], yaw_rad=data["robot_yaw"][idx],
                           radius_m=robot_radius)
        person = AgentTrack("person", "human", t_ns, data["human_xy"][idx], radius_m=person_radius)
        episode = Episode(f"w{window['window_index']}-{rate}-r{robot_radius}", robot, (person,))
        rows.append({"robot_radius_m": robot_radius, "window_index": window["window_index"],
                     "window_id": window["window_id"], "recording": window["recording"], "rate_hz": rate,
                     **verdicts.evaluate_verdicts(episode, evaluations)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROTOCOL)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    import os
    os.environ.update(single_thread_env())
    check = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    evaluations, skipped = verdicts.active_evaluations(base)
    radii = [float(r["value"]) for r in check["robot_radii_m"]]
    person_radius = float(check["person_radius_m"])
    rates = list(base["verdicts_real"]["rates_hz"])
    run_e4 = load_script("run_e4")
    windows = load_script("run_e2").capped_windows()
    args.output.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = time.perf_counter()
    tasks = [(args.data_dir, w, evaluations, r, person_radius, rates) for r in radii for w in windows]
    workers = resolve_workers(len(tasks), args.workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(footprint_task, tasks))
    runtime = time.perf_counter() - started
    rows = pd.DataFrame([row for result in results for row in result])
    rows.to_csv(args.output / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    verdict_evals = [e for e in evaluations if e["verdict"] != "value"]
    counts, dis = [], []
    for (radius, rate), group in rows.groupby(["robot_radius_m", "rate_hz"], sort=True):
        for e in verdict_evals:
            col = f"{e['key']}__verdict"
            counts.append({"robot_radius_m": radius, "rate_hz": rate, "evaluation": e["key"], "n_windows": int(len(group)),
                           "n_valid": int(group[col].notna().sum()), "n_verdict": int((group[col] == True).sum())})  # noqa: E712
        dis.append({"robot_radius_m": radius, "rate_hz": rate, "n_windows": int(len(group)),
                    "intrusion_disagree": int(run_e4.disagreement(group, run_e4.INTRUSION_KEYS).sum()),
                    "collision_disagree": int(run_e4.disagreement(group, run_e4.COLLISION_KEYS).sum())})
    pd.DataFrame(counts).to_csv(args.output / "e4r_footprint_verdict_counts.csv", index=False)
    pd.DataFrame(dis).to_csv(args.output / "e4r_footprint_disagreement.csv", index=False)
    manifest = {
        "schema_version": 1, "task": "E4-R footprint sensitivity", "protocol": check["protocol_id"],
        "protocol_sha256": run_e4.sha256(args.config), "base_protocol_sha256": run_e4.sha256(BASE),
        "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": version("numpy"), "pandas": version("pandas")},
        "robot_radii_m": radii, "person_radius_m": person_radius, "evaluations": [e["key"] for e in evaluations],
        "rows": int(len(rows)), "workers": workers, "started_at_utc": started_at, "runtime_s": round(runtime, 2),
        "command": " ".join(sys.argv[:1] + ["--data-dir", "<THOR-MAGNI v1.1 extracted>"] + sys.argv[3:]),
        "outputs_sha256": {p.name: run_e4.sha256(p) for p in sorted(args.output.glob("*")) if p.name != "manifest.json"},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(pd.DataFrame(dis)[lambda d: d.rate_hz == 10.0].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
