#!/usr/bin/env python3
"""Locked core-v1 summaries and failure accounting from saved main rows.

  python scripts/analyze_results.py --results results/core-v1 --output results/core-v1

Reads <results>/{e1-position,e1-velocity,e3}/rows.csv.gz (main trials only; pilot
directories are never read) and writes <output>/analysis/*.csv plus manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.experiments import analysis  # noqa: E402
from socnav_metrology.experiments.protocol import load_protocol  # noqa: E402
from socnav_metrology.registry import get_profile  # noqa: E402

STAGES = {"e1-position": ("position_branch", 1), "e1-velocity": ("scalar_speed_branch", 2), "e3": ("decision_demo", 1)}
TARGET_MEANING = {
    "none": "no analytic target",
    "analytic_min_clearance": "physical minimum clearance of the analytic encounter",
    "physical_jerk_rms_at_stencil_midpoints": "physical jerk RMS at the stencil midpoints",
    "continuous_ratio": "continuous path ratio of the analytic window",
    "continuous_ratio_plus_legacy_epsilon": "continuous path ratio with the legacy +1e-5 m numerator term",
    "legacy_formula_prediction": ("closed-form value of the legacy formula itself, not a physical quantity: "
                                  "a bias near 0 shows the port follows the formula, not that sampling is harmless"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_metadata(config: dict) -> pd.DataFrame:
    records = []
    for stage, (block, _) in STAGES.items():
        for item in config[block]["evaluations"]:
            profile = get_profile(item["profile"])
            default_kind = "reference" if profile.conformance_status == "project_reference" else "native"
            target = item.get("target", "analytic_min_clearance" if stage == "e3" else "none")
            records.append({"stage": stage, "evaluation": item["key"], "profile": item["profile"],
                            "params": json.dumps(item["params"], sort_keys=True), "summary": item["summary"],
                            "summary_kind": item.get("summary_kind", default_kind), "units": profile.units,
                            "conformance_status": profile.conformance_status,
                            "target": target, "target_meaning": TARGET_MEANING.get(target, target)})
    return pd.DataFrame.from_records(records)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "core-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "core-v1")
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "core-v1.yaml")
    args = parser.parse_args()
    config = load_protocol(args.config)
    out = args.output / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    metadata = evaluation_metadata(config)
    inputs = {}
    observation, sampling, failures, model, decisions = [], [], [], [], []
    for stage, (_, branch_code) in STAGES.items():
        path = args.results / stage / "rows.csv.gz"
        manifest = json.loads((args.results / stage / "manifest.json").read_text())
        if manifest["pilot"]:
            raise SystemExit(f"{path} is a pilot run; pilot rows never enter main summaries")
        rows = pd.read_csv(path, keep_default_na=True, float_precision="round_trip")
        inputs[stage] = {"rows": str(path), "sha256": sha256(path), "unique": len(rows),
                         "nominal": int(rows["nominal_weight"].sum())}
        obs = analysis.summarize_errors(rows, branch_code=branch_code, error_column="obs_error",
                                        sigma_filter="positive")
        obs.insert(0, "stage", stage)
        observation.append(obs)
        samp = analysis.summarize_errors(rows, branch_code=branch_code, error_column="sampling_error",
                                         sigma_filter="zero")
        samp.insert(0, "stage", stage)
        sampling.append(samp)
        failures.append(analysis.failure_accounting(rows, stage))
        if stage == "e1-position":
            model.append(analysis.summarize_model_checks(rows, branch_code=1, value="snb_jerk__jerk_vector_error_ms",
                                                         prediction="snb_jerk__jerk_vector_error_ms_pred"))
        if stage == "e1-velocity":
            model.append(analysis.summarize_model_checks(rows, branch_code=2,
                                                         value="hunav_overacc__signed_step_error_ms",
                                                         prediction="hunav_overacc__signed_step_error_ms_pred"))
        if stage == "e3":
            decisions.append(analysis.summarize_decisions(rows, keys=[e["key"] for e in
                                                                     config["decision_demo"]["evaluations"]]))
    tables = {
        "evaluations.csv": metadata,
        "observation_error_summary.csv": pd.concat(observation, ignore_index=True).merge(
            metadata[["stage", "evaluation", "profile", "summary", "units"]], on=["stage", "evaluation"], how="left"),
        "sampling_reference_error_summary.csv": pd.concat(sampling, ignore_index=True).merge(
            metadata[["stage", "evaluation", "profile", "summary", "units", "target", "target_meaning"]],
            on=["stage", "evaluation"], how="left"),
        "noise_model_checks.csv": pd.concat(model, ignore_index=True),
        "e3_decision_summary.csv": pd.concat(decisions, ignore_index=True),
        "failure_accounting.csv": pd.concat(failures, ignore_index=True),
    }
    hashes = {}
    for name, table in tables.items():
        table.to_csv(out / name, index=False, float_format="%.17g")
        hashes[name] = sha256(out / name)
    decisions_table = tables["e3_decision_summary.csv"]
    obs_table = tables["observation_error_summary.csv"]
    manifest = {
        "schema_version": 1,
        "task": "core-v1 analysis",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join(sys.argv),
        "protocol_sha256": sha256(args.config),
        "analysis_module_sha256": sha256(ROOT / "src/socnav_metrology/experiments/analysis.py"),
        "script_sha256": sha256(Path(__file__)),
        "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": version("numpy"), "pandas": version("pandas")},
        "inputs": inputs,
        "outputs_sha256": hashes,
        "rules": {"statistics": list(analysis.STAT_NAMES), "quantile_method": "linear",
                  "bootstrap": "2000 percentile resamples of trial IDs; SeedSequence([20260925, 90, branch, scenario])",
                  "interval": list(analysis.INTERVAL), "failures": "any failure suppresses intervals",
                  "e3_exact_interval": "Clopper-Pearson 95% (flip_exact_lo/hi), reported alongside because percentile "
                                       "bootstrap intervals have zero width at 0 or 100 flips",
                  "csv_parsing": "float_precision=round_trip"},
        "checks": {
            "observation_conditions": int(len(obs_table)),
            "observation_conditions_with_intervals": int((obs_table["intervals"] == "bootstrap_2000_trial_ids").sum()),
            "sampling_conditions": int(len(tables["sampling_reference_error_summary.csv"])),
            "e3_conditions": int(len(decisions_table)),
            "e3_all_outcomes_sum_to_planned": bool(decisions_table["outcomes_sum_to_planned"].all()),
            "failure_statuses": sorted(set(tables["failure_accounting.csv"]["status"])),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest["checks"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
