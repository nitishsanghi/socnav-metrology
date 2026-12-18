#!/usr/bin/env python3
"""E2: optional recorded-motion sensitivity check under experiments/e2-v1.yaml.

  python scripts/run_e2.py --data-dir ../data/thor-magni/extracted_v1.1 --output results/e2-v1

Requires the official THOR-MAGNI v1.1 archive (not redistributed). Uses the
gate-selected windows (evidence/e2-gate-selection-log.csv) capped at three per
recording, raw rigid-body centroids, exact decimation and the core-v1 noise
generator with e2-v1 seeds. Writes its own manifest; no core stage depends on it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
from socnav_metrology.engine import compute_fast_native  # noqa: E402
from socnav_metrology.experiments import noise  # noqa: E402
from socnav_metrology.parallel import resolve_workers  # noqa: E402
from socnav_metrology.models import AgentTrack, Episode  # noqa: E402

PROTOCOL = ROOT / "experiments" / "e2-v1.yaml"
SELECTION = ROOT / "evidence" / "e2-gate-selection-log.csv"
HEADER_ROWS = 16
HALF = 400
RATES = [2.5, 5, 10, 20, 25, 50, 100]
PROCESSES = ["iid", "exp_tau0.2", "exp_tau1"]
SIGMAS = [0.02, 0.05, 0.10]
REALIZATIONS = 100
SCENARIO_BASE = 3000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def capped_windows() -> list[dict]:
    rows = [r for r in csv.DictReader(SELECTION.open()) if r["window_id"]]
    by_recording: dict[str, list[dict]] = {}
    for row in rows:
        by_recording.setdefault(row["recording"], []).append(row)
    kept = []
    for recording in sorted(by_recording):
        kept.extend(sorted(by_recording[recording], key=lambda r: float(r["time_of_min_s"]))[:3])
    for index, row in enumerate(kept, start=1):
        row["window_index"] = index
    return kept


def load_window(data_dir: Path, window: dict) -> dict:
    # Scenario folder: Scenario_3 unless the window names another (used by protocol e2-v2-s45).
    scenario_dir = window.get("scenario_dir", "Scenario_3")
    path = data_dir / "THOR_MAGNI" / "CSVs_Scenarios" / scenario_dir / f"THOR-Magni_{window['recording']}.csv"
    robot, human = window["robot_body_id"], window["focal_human_id"]
    columns = ["Frame", "Time", f"{robot} Centroid_X", f"{robot} Centroid_Y", f"{robot} R0", f"{robot} R1",
               f"{human} Centroid_X", f"{human} Centroid_Y"]
    frame = pd.read_csv(path, skiprows=HEADER_ROWS, header=0, usecols=columns, na_values=["N/A", ""],
                        keep_default_na=False, dtype={c: "float64" for c in columns if c != "Frame"} | {"Frame": "int64"},
                        float_precision="round_trip")
    centre = int(window["frame_of_min"])
    part = frame[(frame["Frame"] >= centre - HALF) & (frame["Frame"] <= centre + HALF)]
    frames = part["Frame"].to_numpy()
    checks = {
        "consecutive_unique_frames": bool(len(frames) == 2 * HALF + 1 and np.array_equal(frames, np.arange(centre - HALF, centre + HALF + 1))),
        "time_step_exact": bool(np.all(np.abs(np.diff(part["Time"].to_numpy()) - 0.01) <= 1e-9)),
        "finite_robot_xy": bool(np.isfinite(part[[f"{robot} Centroid_X", f"{robot} Centroid_Y"]].to_numpy()).all()),
        "finite_human_xy": bool(np.isfinite(part[[f"{human} Centroid_X", f"{human} Centroid_Y"]].to_numpy()).all()),
        "finite_robot_rotation": bool(np.isfinite(part[[f"{robot} R0", f"{robot} R1"]].to_numpy()).all()),
    }
    return {
        "t_ns": frames.astype(np.int64) * np.int64(10_000_000),
        "robot_xy": part[[f"{robot} Centroid_X", f"{robot} Centroid_Y"]].to_numpy(dtype=np.float64) / 1000.0,
        "human_xy": part[[f"{human} Centroid_X", f"{human} Centroid_Y"]].to_numpy(dtype=np.float64) / 1000.0,
        "robot_yaw": np.arctan2(part[f"{robot} R1"].to_numpy(dtype=np.float64), part[f"{robot} R0"].to_numpy(dtype=np.float64)),
        "checks": checks,
        "file_sha256": sha256(path),
    }


def evaluate(episode: Episode, spec: dict) -> tuple[str, float | None]:
    status, output, _ = compute_fast_native(episode, spec["profile"], spec["params"])
    if output is None or status != "ok":
        return status, None
    value = output.summaries.get(spec["summary"])
    if value is None:
        return "undefined", None
    value = float(value)
    return ("ok", value) if math.isfinite(value) else ("nonfinite_output", None)


def episode_for(data: dict, idx: np.ndarray, robot_xy: np.ndarray, human_xy: np.ndarray, name: str) -> Episode:
    t_ns = data["t_ns"][idx]
    robot = AgentTrack("robot", "robot", t_ns, robot_xy, yaw_rad=data["robot_yaw"][idx], radius_m=0.0)
    person = AgentTrack("person", "human", t_ns, human_xy, radius_m=0.0)
    return Episode(name, robot, (person,))


STATIONARY_PATH_M = 0.10  # robot path below this over the 8 s window: path ratios are not meaningful


def window_facts(data: dict) -> dict:
    """Descriptive facts about a window (not gating): where the clean minimum lies and robot motion."""

    centre_distance = np.hypot(*(data["robot_xy"] - data["human_xy"]).T)
    argmin = int(np.nanargmin(centre_distance))
    steps = np.hypot(*np.diff(data["robot_xy"], axis=0).T)
    path = float(np.sum(steps))
    return {
        "clean_min_index": argmin,
        "clean_min_offset_s": (argmin - HALF) / 100.0,
        "centre_is_window_minimum": bool(centre_distance[HALF] == centre_distance[argmin]),
        "centre_distance_at_centre_m": float(centre_distance[HALF]),
        "clean_min_distance_m": float(centre_distance[argmin]),
        "robot_path_m": path,
        "robot_displacement_m": float(np.hypot(*(data["robot_xy"][-1] - data["robot_xy"][0]))),
        "robot_stationary": bool(path < STATIONARY_PATH_M),
    }


def run_window(args: tuple) -> dict:
    """args = (data_dir, window, specs[, scenario_base]); scenario_base defaults to e2-v1's SCENARIO_BASE."""
    data_dir, window, specs = args[:3]
    scenario_base = args[3] if len(args) > 3 else SCENARIO_BASE
    data = load_window(data_dir, window)
    w = window["window_index"]
    rows: list[dict] = []
    if not all(data["checks"].values()):
        return {"window": window, "checks": data["checks"], "rows": [], "file_sha256": data["file_sha256"], "facts": {}}
    facts = window_facts(data)
    # Unit errors on the 801-sample base grid, generated once per (process, realization, agent).
    units = {(process, r): (noise.unit_process(1, scenario_base + w, r, process, 0, 2),
                            noise.unit_process(1, scenario_base + w, r, process, 1, 2))
             for process in PROCESSES for r in range(REALIZATIONS)}
    clean_100 = None
    for rate in RATES:
        stride = int(round(100 / rate))
        idx = np.arange(0, 2 * HALF + 1, stride)
        clean_episode = episode_for(data, idx, data["robot_xy"][idx], data["human_xy"][idx], f"w{w}-{rate}-clean")
        clean = {s["key"]: evaluate(clean_episode, s) for s in specs}
        if rate == 100:
            clean_100 = clean
        base = {"window_index": w, "window_id": window["window_id"], "recording": window["recording"],
                "day": window["day"], "rate_hz": rate, "n_samples": len(idx)}
        row = dict(base, sigma=0.0, process="none", realization=-1)
        for s in specs:
            row[f"{s['key']}__status"], row[f"{s['key']}__recorded"] = clean[s["key"]]
        rows.append(row)
        for process in PROCESSES:
            for r in range(REALIZATIONS):
                e_robot = units[(process, r)][0][idx]
                e_person = units[(process, r)][1][idx]
                for sigma in SIGMAS:
                    episode = episode_for(data, idx, data["robot_xy"][idx] + sigma * e_robot,
                                          data["human_xy"][idx] + sigma * e_person, f"w{w}-{rate}-{sigma}-{process}-{r}")
                    row = dict(base, sigma=sigma, process=process, realization=r)
                    for s in specs:
                        status, value = evaluate(episode, s)
                        recorded = clean[s["key"]][1]
                        row[f"{s['key']}__status"] = status if clean[s["key"]][0] == "ok" else f"clean_{clean[s['key']][0]}"
                        row[f"{s['key']}__observed"] = value
                        row[f"{s['key']}__recorded"] = recorded
                        row[f"{s['key']}__obs_error"] = (value - recorded) if (value is not None and recorded is not None) else None
                    rows.append(row)
    for row in rows:
        if row["process"] == "none":
            for s in specs:
                a, b = row[f"{s['key']}__recorded"], clean_100[s["key"]][1]
                row[f"{s['key']}__decimation_difference"] = (a - b) if (a is not None and b is not None) else None
    return {"window": window, "checks": data["checks"], "rows": rows, "file_sha256": data["file_sha256"], "facts": facts}


def summarize(rows: pd.DataFrame, specs: list[dict], recordings: list[str],
              scenario_base: int = SCENARIO_BASE) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = noise.generator([noise.MASTER_SEED, noise.BOOTSTRAP_STREAM, 1, scenario_base])
    boot = rng.integers(0, len(recordings), size=(2000, len(recordings)))
    noisy = rows[rows["sigma"] > 0]
    window_records = []
    for (w, rec, rate, sigma, process), group in noisy.groupby(["window_index", "recording", "rate_hz", "sigma", "process"]):
        record = {"window_index": w, "recording": rec, "rate_hz": rate, "sigma": sigma, "process": process}
        for s in specs:
            err = group[f"{s['key']}__obs_error"].to_numpy(dtype=np.float64)
            ok = (group[f"{s['key']}__status"] == "ok").to_numpy()
            record[f"{s['key']}__n_ok"] = int(ok.sum())
            record[f"{s['key']}__bias"] = float(np.mean(err[ok])) if ok.any() else None
            record[f"{s['key']}__rmse"] = float(np.sqrt(np.mean(err[ok] ** 2))) if ok.any() else None
        window_records.append(record)
    per_window = pd.DataFrame(window_records)
    summary = []
    rec_index = {rec: i for i, rec in enumerate(recordings)}
    for (rate, sigma, process), group in per_window.groupby(["rate_hz", "sigma", "process"]):
        for s in specs:
            bias = group[f"{s['key']}__bias"].to_numpy(dtype=np.float64)
            rmse = group[f"{s['key']}__rmse"].to_numpy(dtype=np.float64)
            complete = bool(np.isfinite(bias).all() and (group[f"{s['key']}__n_ok"] == REALIZATIONS).all())
            record = {"evaluation": s["key"], "profile": s["profile"], "rate_hz": rate, "sigma": sigma, "process": process,
                      "n_windows": int(len(group)), "n_recordings": int(group["recording"].nunique()),
                      "all_cases_ok": complete,
                      "mean_window_bias": float(np.nanmean(bias)),
                      "q05_window_bias": float(np.nanquantile(bias, 0.05, method="linear")),
                      "median_window_bias": float(np.nanquantile(bias, 0.5, method="linear")),
                      "q95_window_bias": float(np.nanquantile(bias, 0.95, method="linear")),
                      "mean_window_rmse": float(np.nanmean(rmse)),
                      "q05_window_rmse": float(np.nanquantile(rmse, 0.05, method="linear")),
                      "median_window_rmse": float(np.nanquantile(rmse, 0.5, method="linear")),
                      "q95_window_rmse": float(np.nanquantile(rmse, 0.95, method="linear"))}
            if complete:
                cluster = np.array([rec_index[r] for r in group["recording"]])
                sums = np.bincount(cluster, weights=bias, minlength=len(recordings))
                counts = np.bincount(cluster, minlength=len(recordings))
                means = sums[boot].sum(axis=1) / counts[boot].sum(axis=1)
                record["mean_bias_lo"] = float(np.percentile(means, 2.5))
                record["mean_bias_hi"] = float(np.percentile(means, 97.5))
                record["intervals"] = "recording_cluster_bootstrap_2000"
            else:
                record["intervals"] = "suppressed: failures present"
            summary.append(record)
    clean = rows[rows["sigma"] == 0]
    for rate, group in clean.groupby("rate_hz"):
        for s in specs:
            diff = group[f"{s['key']}__decimation_difference"].to_numpy(dtype=np.float64)
            recorded = group[f"{s['key']}__recorded"].to_numpy(dtype=np.float64)
            summary.append({"evaluation": s["key"], "profile": s["profile"], "rate_hz": rate, "sigma": 0.0, "process": "none",
                            "n_windows": int(len(group)), "n_recordings": int(group["recording"].nunique()),
                            "all_cases_ok": bool((group[f"{s['key']}__status"] == "ok").all()),
                            "median_recorded_value": float(np.nanmedian(recorded)),
                            "median_decimation_difference": float(np.nanmedian(diff)),
                            "q05_decimation_difference": float(np.nanquantile(diff, 0.05, method="linear")),
                            "q95_decimation_difference": float(np.nanquantile(diff, 0.95, method="linear")),
                            "min_decimation_difference": float(np.nanmin(diff)),
                            "max_decimation_difference": float(np.nanmax(diff)),
                            "n_windows_decimation_changed": int(np.sum(np.abs(diff) > 0)),
                            "intervals": "descriptive"})
    return per_window, pd.DataFrame(summary)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "e2-v1")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes (default: available CPUs capped at 12, see SNM_MAX_WORKERS)")
    args = parser.parse_args()
    protocol = yaml.safe_load(PROTOCOL.read_text())
    specs = [dict(e) for e in protocol["evaluations"]]
    windows = capped_windows()
    assert len(windows) == protocol["windows"]["expected_windows"], len(windows)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = time.perf_counter()
    workers = resolve_workers(len(windows), args.workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_window, [(args.data_dir, w, specs) for w in windows]))
    runtime = time.perf_counter() - started
    rows = pd.DataFrame([row for result in results for row in result["rows"]])
    args.output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    recordings = sorted({w["recording"] for w in windows})
    per_window, summary = summarize(rows, specs, recordings)
    per_window.to_csv(args.output / "window_summary.csv", index=False, float_format="%.17g")
    facts = pd.DataFrame([{"window_index": r["window"]["window_index"], "window_id": r["window"]["window_id"],
                           "recording": r["window"]["recording"], **r["facts"]} for r in results])
    facts.to_csv(args.output / "window_facts.csv", index=False, float_format="%.17g")
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.17g")
    status_cols = [c for c in rows.columns if c.endswith("__status")]
    expected_rows = len(windows) * len(RATES) * (1 + len(SIGMAS) * len(PROCESSES) * REALIZATIONS)
    manifest = {
        "schema_version": 1, "task": "E2", "protocol": "e2-v1", "protocol_sha256": sha256(PROTOCOL),
        "selection_log_sha256": sha256(SELECTION), "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": version("numpy"), "pandas": version("pandas")},
        "windows": len(windows), "recordings": len(recordings), "days": len({w["day"] for w in windows}),
        "window_checks_all_pass": all(all(r["checks"].values()) for r in results),
        "window_checks": {r["window"]["window_id"]: r["checks"] for r in results},
        "file_sha256": {r["window"]["recording"]: r["file_sha256"] for r in results},
        "rows": int(len(rows)), "expected_rows": expected_rows, "rows_reconcile": int(len(rows)) == expected_rows,
        "status_counts": {c.split("__")[0]: rows[c].value_counts().to_dict() for c in status_cols},
        "started_at_utc": started_at, "runtime_s": round(runtime, 2), "command": " ".join(sys.argv),
        "outputs_sha256": {n: sha256(args.output / n) for n in ("rows.csv.gz", "window_summary.csv", "summary.csv",
                                                               "window_facts.csv")},
        "workers": workers,
        "window_duration_s": 2 * HALF / 100.0,
        "windows_centre_not_minimum": int((~facts["centre_is_window_minimum"]).sum()),
        "windows_robot_stationary": int(facts["robot_stationary"].sum()),
        "stationary_rule": f"robot path < {STATIONARY_PATH_M} m over the window (path ratios not meaningful)",
        "depends_on_core": False,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("windows", "recordings", "days", "window_checks_all_pass", "rows",
                                                "expected_rows", "rows_reconcile", "status_counts", "runtime_s")}, indent=1))
    return 0 if manifest["rows_reconcile"] and manifest["window_checks_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
