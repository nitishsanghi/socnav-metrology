#!/usr/bin/env python3
"""Run E4 (analytic verdict sweep) and optionally E4-R (recorded windows) of protocol core-v2.

  python scripts/run_e4.py --output results/core-v2/e4 [--workers N]
  python scripts/run_e4.py --real --data-dir /path/to/extracted_v1.1 --output results/core-v2/e4r

Writes rows.csv.gz, the analysis tables and manifest.json. Rows are gathered in
task order, so outputs do not depend on the worker count.
"""

from __future__ import annotations

import argparse
import hashlib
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
from socnav_metrology.experiments.analysis import clopper_pearson  # noqa: E402
from socnav_metrology.models import AgentTrack, Episode  # noqa: E402
from socnav_metrology.parallel import resolve_workers, single_thread_env  # noqa: E402

PROTOCOL = ROOT / "experiments" / "core-v2.yaml"
INTRUSION_KEYS = ("hunav_intimate", "crowdnav_danger", "crowdnav_pp_intrusion", "igibson_violation", "srpb_violation")
COLLISION_KEYS = ("hunav_collision", "crowdnav_collision", "crowdnav_pp_collision", "igibson_collision")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run_e2():
    spec = importlib.util.spec_from_file_location("run_e2", ROOT / "scripts" / "run_e2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def real_task(args: tuple[Path, dict, list[dict], float, list[float]]) -> list[dict]:
    data_dir, window, evaluations, radius, rates = args
    run_e2 = load_run_e2()
    data = run_e2.load_window(data_dir, window)
    rows = []
    if not all(data["checks"].values()):
        return rows
    for rate in rates:
        stride = int(round(100 / rate))
        idx = np.arange(0, 2 * run_e2.HALF + 1, stride)
        t_ns = data["t_ns"][idx]
        robot = AgentTrack("robot", "robot", t_ns, data["robot_xy"][idx], yaw_rad=data["robot_yaw"][idx], radius_m=radius)
        person = AgentTrack("person", "human", t_ns, data["human_xy"][idx], radius_m=radius)
        episode = Episode(f"w{window['window_index']}-{rate}", robot, (person,))
        rows.append({"window_index": window["window_index"], "window_id": window["window_id"],
                     "recording": window["recording"], "rate_hz": rate,
                     **verdicts.evaluate_verdicts(episode, evaluations)})
    return rows


def disagreement(frame: pd.DataFrame, keys: tuple[str, ...]) -> pd.Series:
    present = [k for k in keys if f"{k}__verdict" in frame.columns]
    flags = frame[[f"{k}__verdict" for k in present]]
    valid = flags.notna()
    true = (flags == True).sum(axis=1)  # noqa: E712
    n = valid.sum(axis=1)
    return (true > 0) & (true < n)


def analyse_sim(rows: pd.DataFrame, evaluations: list[dict], out: Path) -> dict:
    tables = {}
    verdict_evals = [e for e in evaluations if e["verdict"] != "value"]
    clean = rows[rows["sigma"] == 0.0]
    records = []
    for e in verdict_evals:
        col = f"{e['key']}__verdict"
        for (kind, rate), group in clean.groupby(["kind", "rate_hz"], sort=True):
            flagged = group.loc[group[col] == True, "gap_m"]  # noqa: E712
            unsupported = int(group[f"{e['key']}__status"].ne("ok").sum())
            records.append({"evaluation": e["key"], "construct": e["construct"], "kind": kind, "rate_hz": rate,
                            "n_gaps": int(len(group)), "n_unsupported": unsupported,
                            "n_flagged": int(len(flagged)),
                            "largest_flagged_gap_m": float(flagged.max()) if len(flagged) else None,
                            "smallest_flagged_gap_m": float(flagged.min()) if len(flagged) else None,
                            "flagged_gaps_contiguous_from_smallest": bool(
                                len(flagged) == 0 or set(np.round(flagged, 2)) == set(np.round(
                                    [g for g in sorted(group["gap_m"].unique()) if g <= flagged.max() + 1e-9], 2)))})
    tables["e4_clean_thresholds.csv"] = pd.DataFrame.from_records(records)
    values = []
    for e in evaluations:
        if e["verdict"] != "value":
            continue
        sub = clean[["kind", "rate_hz", "gap_m", "centre_distance_m", f"{e['key']}__status", f"{e['key']}__value"]]
        sub = sub.rename(columns={f"{e['key']}__status": "status", f"{e['key']}__value": "value"})
        sub.insert(0, "evaluation", e["key"])
        values.append(sub)
    if values:
        tables["e4_clean_distance_values.csv"] = pd.concat(values, ignore_index=True)
    noisy = rows[rows["sigma"] > 0]
    records = []
    for e in verdict_evals:
        col = f"{e['key']}__verdict"
        for (kind, gap, rate), group in noisy.groupby(["kind", "gap_m", "rate_hz"], sort=True):
            valid = group[col].notna()
            n = int(valid.sum())
            k = int((group[col] == True).sum())  # noqa: E712
            lo, hi = clopper_pearson(k, n) if n else (None, None)
            records.append({"evaluation": e["key"], "kind": kind, "gap_m": gap, "rate_hz": rate, "n_trials": int(len(group)),
                            "n_valid": n, "n_verdict": k, "share": (k / n) if n else None, "share_lo": lo, "share_hi": hi})
    tables["e4_noisy_verdict_rates.csv"] = pd.DataFrame.from_records(records)
    clean_dis = clean.assign(intrusion_disagree=disagreement(clean, INTRUSION_KEYS),
                             collision_disagree=disagreement(clean, COLLISION_KEYS))
    summary = (clean_dis.groupby(["rate_hz"], sort=True)[["intrusion_disagree", "collision_disagree"]].sum()
               .reset_index())
    summary["n_encounters"] = clean_dis.groupby("rate_hz").size().to_numpy()
    tables["e4_clean_disagreement.csv"] = summary
    for name, table in tables.items():
        table.to_csv(out / name, index=False, float_format="%.17g")
    return {"clean_encounters": int(len(clean)), "noisy_cases": int(len(noisy)),
            "intrusion_disagreements_clean": int(clean_dis["intrusion_disagree"].sum()),
            "collision_disagreements_clean": int(clean_dis["collision_disagree"].sum())}


def analyse_real(rows: pd.DataFrame, evaluations: list[dict], out: Path) -> dict:
    verdict_evals = [e for e in evaluations if e["verdict"] != "value"]
    records = []
    for e in verdict_evals:
        col = f"{e['key']}__verdict"
        for rate, group in rows.groupby("rate_hz", sort=True):
            records.append({"evaluation": e["key"], "construct": e["construct"], "rate_hz": rate,
                            "n_windows": int(len(group)), "n_valid": int(group[col].notna().sum()),
                            "n_verdict": int((group[col] == True).sum())})  # noqa: E712
    table = pd.DataFrame.from_records(records)
    table.to_csv(out / "e4r_verdict_counts.csv", index=False, float_format="%.17g")
    dis = rows.assign(intrusion_disagree=disagreement(rows, INTRUSION_KEYS),
                      collision_disagree=disagreement(rows, COLLISION_KEYS))
    per_rate = dis.groupby("rate_hz", sort=True)[["intrusion_disagree", "collision_disagree"]].sum().reset_index()
    per_rate["n_windows"] = dis.groupby("rate_hz").size().to_numpy()
    per_rate.to_csv(out / "e4r_disagreement.csv", index=False)
    return {"windows": int(rows["window_index"].nunique()),
            "intrusion_disagree_by_rate": {str(r): int(v) for r, v in zip(per_rate["rate_hz"], per_rate["intrusion_disagree"])}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROTOCOL)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--real", action="store_true", help="run E4-R on the e2-v1 recorded windows")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    import os
    os.environ.update(single_thread_env())
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    evaluations, skipped = verdicts.active_evaluations(config)
    args.output.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = time.perf_counter()
    if args.real:
        if args.data_dir is None:
            raise SystemExit("--real needs --data-dir")
        run_e2 = load_run_e2()
        windows = run_e2.capped_windows()
        tasks = [(args.data_dir, w, evaluations, float(config["verdicts_real"]["radius_m_assumed"].split()[0]),
                  list(config["verdicts_real"]["rates_hz"])) for w in windows]
        workers = resolve_workers(len(tasks), args.workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(real_task, tasks))
    else:
        gaps = verdicts.grid_from_spec(config["verdicts"])[0]
        tasks = [(config, evaluations, kind, gap_index) for kind in verdicts.TYPES
                 for gap_index in range(len(gaps))]
        workers = resolve_workers(len(tasks), args.workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(verdicts.run_verdict_task, tasks))
    runtime = time.perf_counter() - started
    rows = pd.DataFrame([row for result in results for row in result])
    rows.to_csv(args.output / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    summary = analyse_real(rows, evaluations, args.output) if args.real else analyse_sim(rows, evaluations, args.output)
    status_cols = [c for c in rows.columns if c.endswith("__status")]
    manifest = {
        "schema_version": 1, "task": "E4-R" if args.real else "E4", "protocol": "core-v2",
        "protocol_sha256": sha256(args.config), "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": version("numpy"), "pandas": version("pandas")},
        "evaluations": [e["key"] for e in evaluations], "optional_evaluations_skipped": skipped,
        "rows": int(len(rows)), "workers": workers, "started_at_utc": started_at, "runtime_s": round(runtime, 2),
        "status_counts": {c.split("__")[0]: rows[c].value_counts().to_dict() for c in status_cols},
        "summary": summary, "command": " ".join(sys.argv),
        "outputs_sha256": {p.name: sha256(p) for p in sorted(args.output.glob("*")) if p.name != "manifest.json"},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("task", "rows", "workers", "runtime_s", "summary",
                                                "optional_evaluations_skipped")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
