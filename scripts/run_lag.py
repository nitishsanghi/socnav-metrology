#!/usr/bin/env python3
"""Clock offset between robot and person logs (protocol core-v2-lag).

  python scripts/run_lag.py --output results/core-v2/lag

For each E4 encounter, logging rate and declared lag, the person's samples are taken at t - lag while the
robot's stay at t (positive lag = person stream late). Writes rows.csv.gz, clearance-change and
verdict-change tables, and manifest.json. Lag 0 reproduces the clean E4 cases.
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
from socnav_metrology.experiments import noise, verdicts  # noqa: E402
from socnav_metrology.experiments.runner import build_episode, clean_channels  # noqa: E402
from socnav_metrology.parallel import resolve_workers, single_thread_env  # noqa: E402

PROTOCOL = ROOT / "experiments" / "core-v2-lag.yaml"
BASE = ROOT / "experiments" / "core-v2.yaml"


def load_run_e4():
    spec = importlib.util.spec_from_file_location("run_e4", ROOT / "scripts" / "run_e4.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lag_task(args: tuple[dict, list[dict], list[int], str, int]) -> list[dict]:
    base, evaluations, lags_ms, kind, gap_index = args
    spec = base["verdicts"]
    scenario = verdicts.verdict_scenario(kind, gap_index)
    rows = []
    for rate, step in zip(spec["rates_hz"], spec["intervals_ns"], strict=True):
        t_ns = noise.time_grid_ns(verdicts.clean_phase_ns(spec["clean"], scenario, step), step)
        clean = clean_channels(scenario, t_ns)
        for lag in lags_ms:
            person = clean_channels(scenario, t_ns - np.int64(lag) * 1_000_000)
            clean.person_yaw = person.person_yaw
            episode = build_episode(f"{scenario.scenario_id}-{rate}-lag{lag}", clean, clean.robot_xy, person.person_xy, None)
            rows.append({"kind": kind, "gap_index": gap_index, "gap_m": verdicts.GAPS_M[gap_index],
                         "centre_distance_m": scenario.analytic_min_centre_distance_m, "rate_hz": rate, "lag_ms": lag,
                         **verdicts.evaluate_verdicts(episode, evaluations)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROTOCOL)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    import os
    os.environ.update(single_thread_env())
    check = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    evaluations, skipped = verdicts.active_evaluations(base)
    lags = [int(v) for v in check["lags_ms"]]
    run_e4 = load_run_e4()
    args.output.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = time.perf_counter()
    tasks = [(base, evaluations, lags, kind, g) for kind in verdicts.TYPES for g in range(len(verdicts.GAPS_M))]
    workers = resolve_workers(len(tasks), args.workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lag_task, tasks))
    runtime = time.perf_counter() - started
    rows = pd.DataFrame([row for result in results for row in result])
    rows.to_csv(args.output / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})

    key = ["kind", "gap_index", "rate_hz"]
    zero = rows[rows["lag_ms"] == 0].set_index(key)
    clearance = []
    for col in ("hunav_min__value", "ref_segment__value"):
        for (kind, rate, lag), group in rows.groupby(["kind", "rate_hz", "lag_ms"], sort=True):
            diff = group.set_index(key)[col].astype(float) - zero[col].astype(float).reindex(group.set_index(key).index)
            clearance.append({"value": col.split("__")[0], "kind": kind, "rate_hz": rate, "lag_ms": lag,
                              "max_abs_change_m": float(diff.abs().max()), "median_change_m": float(diff.median()),
                              "min_change_m": float(diff.min()), "max_change_m": float(diff.max())})
    pd.DataFrame(clearance).to_csv(args.output / "lag_clearance_change.csv", index=False, float_format="%.17g")
    changes = []
    verdict_evals = [e for e in evaluations if e["verdict"] != "value"]
    for e in verdict_evals:
        col = f"{e['key']}__verdict"
        for (rate, lag), group in rows.groupby(["rate_hz", "lag_ms"], sort=True):
            g = group.set_index(key)[col]
            z = zero[col].reindex(g.index)
            both = g.notna() & z.notna()
            changes.append({"evaluation": e["key"], "rate_hz": rate, "lag_ms": lag, "n_compared": int(both.sum()),
                            "n_changed": int((g[both] != z[both]).sum())})
    pd.DataFrame(changes).to_csv(args.output / "lag_verdict_changes.csv", index=False)
    dis = rows.assign(intrusion_disagree=run_e4.disagreement(rows, run_e4.INTRUSION_KEYS),
                      collision_disagree=run_e4.disagreement(rows, run_e4.COLLISION_KEYS))
    per_lag = dis.groupby("lag_ms", sort=True)[["intrusion_disagree", "collision_disagree"]].sum().reset_index()
    per_lag["n_encounters"] = dis.groupby("lag_ms").size().to_numpy()
    per_lag.to_csv(args.output / "lag_disagreement.csv", index=False)
    manifest = {
        "schema_version": 1, "task": "clock offset", "protocol": check["protocol_id"],
        "protocol_sha256": run_e4.sha256(args.config), "base_protocol_sha256": run_e4.sha256(BASE),
        "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": version("numpy"), "pandas": version("pandas")},
        "lags_ms": lags, "evaluations": [e["key"] for e in evaluations], "optional_evaluations_skipped": skipped,
        "rows": int(len(rows)), "workers": workers, "started_at_utc": started_at, "runtime_s": round(runtime, 2),
        "command": " ".join(sys.argv),
        "outputs_sha256": {p.name: run_e4.sha256(p) for p in sorted(args.output.glob("*")) if p.name != "manifest.json"},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(per_lag.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
