#!/usr/bin/env python3
"""Summarize a pilot/main stage pair into task evidence (counts, checks, replay, model checks)."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_ratio(rows: pd.DataFrame, value: str, prediction: str) -> dict:
    d = rows[rows["sigma"] > 0]
    ratio = d[value] / d[prediction]
    table = ratio.groupby([d["process"], d["rate_hz"]]).mean().round(4)
    return {"per_process_rate_mean_ratio": {f"{p}|{r}": v for (p, r), v in table.items()},
            "min": float(table.min()), "max": float(table.max())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--main-dir", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = {"schema_version": 1, "stage": args.stage,
                "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    for label, directory in (("pilot", args.pilot_dir), ("main", args.main_dir)):
        manifest = json.loads((directory / "manifest.json").read_text())
        checks = json.loads((directory / "checks.json").read_text())
        rows = pd.read_csv(directory / "rows.csv.gz", float_precision="round_trip")
        entry = {"directory": str(directory.resolve().relative_to(ROOT)), "manifest": manifest,
                 "checks": checks, "all_checks_pass": all(c["pass"] for c in checks)}
        if args.stage == "e1-position":
            entry["jerk_error_second_moment_over_prediction"] = model_ratio(
                rows, "snb_jerk__jerk_vector_error_ms", "snb_jerk__jerk_vector_error_ms_pred")
        if args.stage == "e1-velocity":
            entry["hunav_signed_step_error_second_moment_over_prediction"] = model_ratio(
                rows, "hunav_overacc__signed_step_error_ms", "hunav_overacc__signed_step_error_ms_pred")
        evidence[label] = entry
    if args.replay_dir:
        evidence["replay"] = {
            "directory": str(args.replay_dir),
            "rows_sha256_equal": sha256(args.replay_dir / "rows.csv.gz") == sha256(args.main_dir / "rows.csv.gz"),
            "failures_sha256_equal": sha256(args.replay_dir / "failures.json") == sha256(args.main_dir / "failures.json"),
            "replay_workers": json.loads((args.replay_dir / "manifest.json").read_text())["workers"],
        }
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pilot_pass": evidence["pilot"]["all_checks_pass"], "main_pass": evidence["main"]["all_checks_pass"],
                      "replay": evidence.get("replay")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
