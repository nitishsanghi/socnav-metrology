#!/usr/bin/env python3
"""Run E1-X (protocol experiments/core-v2-e1x.yaml) and its analysis.

  python scripts/run_e1x.py --output results/core-v2/e1x [--workers N]
  python scripts/run_e1x.py --config experiments/core-v2-e1x2.yaml --output results/core-v2/e1x2

The same runner serves E1-X2 (protocol core-v2-e1x2: four distance-type scores,
same design and pairing). Protocol-specific behaviour is read from the protocol:
the task label, the stage label of failure_accounting.csv and, for E1-X2 only,
``outputs.trace_exempt_statuses`` (cases whose only non-ok statuses are declared
by-construction exceptions keep no trace). E1-X outputs are unchanged.

E1-X applies E1-P's paired design (core-v1 position branch) to scores reproduced
after core-v1 was frozen. The evaluations with the supplied heading run through
``runner.run_scenario_trial`` -- E1-P's own code path -- with the E1-X evaluation
list in place of E1-P's. The declared derived-heading variants (keys ending in
``_dyaw``) are evaluated on the same clean and observed positions with the robot
heading derived from those positions; each such row must reproduce the runner
row's ``observed_sha256``. Analytic targets are added afterwards (the runner does
not know the E1-X target names). Rows are gathered in task order, so outputs do
not depend on the worker count.

Writes rows.csv.gz, traces.npz, traces-native.json.gz, failures.json,
checks.json, evaluations.csv, observation_error_summary.csv,
sampling_reference_error_summary.csv, clean_values_by_rate.csv,
failure_accounting.csv and manifest.json into the output directory.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from socnav_metrology.parallel import resolve_workers, single_thread_env  # noqa: E402

os.environ.update(single_thread_env())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.experiments import analysis, noise, runner, scenarios  # noqa: E402
from socnav_metrology.experiments.checks import _pairing_check  # noqa: E402
from socnav_metrology.experiments.protocol import PROCESS_NAMES, count_cases, enumerate_cases  # noqa: E402
from socnav_metrology.registry import get_profile  # noqa: E402

PROTOCOL = ROOT / "experiments" / "core-v2-e1x.yaml"
BASE_PROTOCOL = ROOT / "experiments" / "core-v1.yaml"
E1P_ROWS = ROOT / "results" / "core-v1" / "e1-position" / "rows.csv.gz"
STAGE = "e1-position"
PROTOCOL_IDS = ("core-v2-e1x", "core-v2-e1x2")
CASE_KEYS = ["scenario_id", "trial_id", "rate_hz", "sigma", "process"]
OUTPUT_FILES = ("rows.csv.gz", "traces.npz", "traces-native.json.gz", "failures.json", "checks.json",
                "evaluations.csv", "observation_error_summary.csv", "sampling_reference_error_summary.csv",
                "clean_values_by_rate.csv", "failure_accounting.csv")


def _load_driver():
    """scripts/reproduce_paper.py helpers (trace writer, JSON writer, hashes, environment)."""

    spec = importlib.util.spec_from_file_location("reproduce_paper", ROOT / "scripts" / "reproduce_paper.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


def pairing_errors(e1x: dict, base: dict) -> list[str]:
    """Differences between the E1-X pairing block and core-v1 (must be empty)."""

    pairing, branch = e1x["pairing_with_e1p"], base["position_branch"]
    checks = {
        "scenarios": (pairing["scenarios"], branch["scenarios"]),
        "scenario_codes": (pairing["scenario_codes"], branch["scenario_codes"]),
        "noise_branch_code": (pairing["noise_branch_code"], branch["branch_code"]),
        "rates_hz": (pairing["rates_hz"], base["sampling"]["rates_hz"]),
        "intervals_ns": (pairing["intervals_ns"], base["sampling"]["intervals_ns"]),
        "sigma_m_per_axis": (pairing["sigma_m_per_axis"], branch["sigma_m_per_axis"]),
        "processes": (pairing["processes"], branch["processes"]),
        "trials": ([pairing["trials"]["main_id_start"], pairing["trials"]["main_id_stop_inclusive"]],
                   [base["trials"]["main_id_start"], base["trials"]["main_id_stop_inclusive"]]),
        "counts": (pairing["counts"], {"unique": branch["unique_realizations_after_zero_noise_deduplication"],
                                       "nominal": branch["nominal_realizations"]}),
        "master_seed": (e1x["master_seed"], base["master_seed"]),
    }
    errors = [f"{name}: E1-X {mine!r} != core-v1 {theirs!r}" for name, (mine, theirs) in checks.items() if mine != theirs]
    if pairing["noise_branch_code"] != noise.BRANCH_CODES["position"]:
        errors.append("noise branch code differs from the position-branch code constant")
    return errors


def load(protocol_path: Path = PROTOCOL) -> tuple[dict, dict, list[runner.EvaluationSpec]]:
    """Protocol, runner config (core-v1 with the E1-X supplied-heading evaluations) and the derived-heading specs."""

    e1x = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    base = yaml.safe_load(BASE_PROTOCOL.read_text(encoding="utf-8"))
    if e1x.get("protocol_id") not in PROTOCOL_IDS:
        raise SystemExit(f"{protocol_path} is not one of the protocols {PROTOCOL_IDS}")
    errors = pairing_errors(e1x, base)
    keys = [e["key"] for e in e1x["evaluations"]]
    if len(keys) != len(set(keys)) or any("__" in key for key in keys):
        errors.append("evaluation keys must be unique and must not contain '__'")
    for evaluation in e1x["evaluations"]:
        profile = get_profile(evaluation["profile"])  # KeyError for an unknown profile
        if profile.conformance_status != "faithful":
            errors.append(f"{profile.profile_id} is {profile.conformance_status}, not faithful")
        if evaluation["target"] not in e1x["targets"] or evaluation["target"] == "rule":
            errors.append(f"{evaluation['key']}: target {evaluation['target']!r} is not declared")
        if evaluation["heading"] not in ("supplied", "derived", "not_read"):
            errors.append(f"{evaluation['key']}: unknown heading variant {evaluation['heading']!r}")
    if any(e["heading"] == "derived" for e in e1x["evaluations"]) and \
            e1x["heading_channel_variants"].get("derived_velocity_form") != "uniform_scalar_interval":
        errors.append("derived heading: this runner implements uniform_scalar_interval only")
    if errors:
        raise SystemExit("protocol errors:\n" + "\n".join(errors))
    run_config = copy.deepcopy(base)
    run_config["position_branch"]["evaluations"] = [
        {"key": e["key"], "profile": e["profile"], "params": dict(e["params"]), "summary": e["summary"],
         "target": e["target"]}
        for e in e1x["evaluations"] if e["heading"] != "derived"]
    derived = [runner.EvaluationSpec(e["key"], e["profile"], dict(e["params"]), e["summary"], e["target"], ())
               for e in e1x["evaluations"] if e["heading"] == "derived"]
    return e1x, run_config, derived


# ---------------------------------------------------------------------------
# Derived heading and analytic targets
# ---------------------------------------------------------------------------


def derived_heading(xy: np.ndarray, t_ns: np.ndarray) -> np.ndarray:
    """Direction of the central-difference velocity; 0 where that velocity is exactly zero.

    numpy.gradient with the scalar sampling interval (uniform form), so a
    constant coordinate gives exactly 0. Passing the float sample times instead (as
    adapters_ext.derived_velocity does) selects numpy's non-uniform formula, whose
    weights leave rounding velocities of order 1e-15 m/s on constant coordinates.
    """

    xy = np.asarray(xy, dtype=np.float64)
    steps = np.diff(np.asarray(t_ns, dtype=np.int64))
    if len(xy) < 2:
        return np.zeros(len(xy))
    if not np.all(steps == steps[0]):
        raise ValueError("derived heading needs an exactly regular time grid")
    h = int(steps[0]) / 1e9
    velocity = np.column_stack([np.gradient(xy[:, 0], h), np.gradient(xy[:, 1], h)])
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    return np.where(speed > 0.0, np.arctan2(velocity[:, 1], velocity[:, 0]), 0.0)


def with_derived_heading(episode):
    robot = episode.robot
    provenance = {**robot.channel_provenance, "yaw_rad": "derived from xy_m (central differences, uniform scalar interval)"}
    robot = dataclasses.replace(robot, yaw_rad=derived_heading(robot.xy_m, robot.timestamps_ns),
                                channel_provenance=provenance)
    return dataclasses.replace(episode, robot=robot)


def target_values(scenario_id: str, phase_ns: int, step_ns: int) -> dict[str, float | None]:
    """Analytic construct values declared in core-v2-e1x.yaml and core-v2-e1x2.yaml (targets)."""

    scenario = scenarios.POSITION_SCENARIOS[scenario_id]
    phase_s = phase_ns / 1e9
    t = scenarios.seconds(noise.time_grid_ns(phase_ns, step_ns))
    acceleration = scenario.robot.acceleration(t[1:-1])
    return {
        "continuous_path_length": {"P01": 9.6, "P02": 9.6, "P03": 9.6, "P04": 3.6 - 1.2 * phase_s,
                                   "P05": 6.4}[scenario_id],
        "continuous_total_heading_change": 3.2 if scenario_id == "P05" else 0.0,
        "mean_abs_body_velocity_rate": 0.15 if scenario_id == "P04" else 0.0,
        "mean_abs_heading_rate_change": 0.0,
        "physical_acceleration_rms_at_stencil_centres": float(np.sqrt(np.mean(np.sum(acceleration**2, axis=1)))),
        "full_personal_space_compliance": 1.0,  # E1-X2: analytic centre distance >= 0.8 m > 0.5 m, no violation
        "none": None,
    }


# ---------------------------------------------------------------------------
# One (scenario, trial) task
# ---------------------------------------------------------------------------


def _fill(row: dict[str, Any], spec: runner.EvaluationSpec, clean: runner.Evaluated,
          observed: runner.Evaluated) -> bool:
    """Runner-format columns for one evaluation; returns True when the case failed for it."""

    row[f"{spec.key}__status"] = observed.status
    row[f"{spec.key}__clean_status"] = clean.status
    row[f"{spec.key}__clean"] = clean.value
    row[f"{spec.key}__observed"] = observed.value
    row[f"{spec.key}__obs_error"] = (observed.value - clean.value
                                     if observed.value is not None and clean.value is not None else None)
    row[f"{spec.key}__target"] = None
    row[f"{spec.key}__sampling_error"] = None
    if observed.status != "ok" or clean.status != "ok":
        row[f"{spec.key}__diagnostics"] = "|".join(observed.diagnostics + clean.diagnostics)
        return True
    return False


def add_derived_heading(run_config: dict, specs: list[runner.EvaluationSpec], scenario_id: str, trial_id: int,
                        result: dict[str, Any], trace_trial: int) -> None:
    """Evaluate the derived-heading variants on the runner's clean and observed positions (same order and seeds)."""

    scenario = scenarios.POSITION_SCENARIOS[scenario_id]
    block = run_config["position_branch"]
    sigmas = [float(s) for s in block["sigma_m_per_axis"]]
    processes = [PROCESS_NAMES[int(p["code"])] for p in block["processes"]]
    code = scenario.rng_scenario_code
    phase = noise.phase_ns(code, trial_id)
    branch = noise.BRANCH_CODES["position"]
    units = {process: {agent: noise.unit_process(branch, code, trial_id, process, noise.AGENT_CODES[agent], 2)
                       for agent in ("robot", "person")} for process in processes}
    rows = iter(result["rows"])
    for rate, step_ns in zip(run_config["sampling"]["rates_hz"], run_config["sampling"]["intervals_ns"], strict=True):
        t_ns = noise.time_grid_ns(phase, step_ns)
        clean = runner.clean_channels(scenario, t_ns)
        base = noise.base_indices(step_ns)
        clean_episode = with_derived_heading(runner.build_episode(f"{scenario_id}-{trial_id}-{rate}-clean-dyaw", clean,
                                                                  clean.robot_xy, clean.person_xy, clean.speed))
        clean_results = {spec.key: runner.evaluate(clean_episode, spec, {}) for spec in specs}
        conditions = [(0.0, "none")] + [(s, p) for s in sigmas if s > 0 for p in processes]
        for sigma, process in conditions:
            row = next(rows)
            if (row["rate_hz"], row["sigma"], row["process"], row["phase_ns"]) != (rate, sigma, process, phase):
                raise RuntimeError(f"row order differs from the runner at {scenario_id}/{trial_id}/{rate}/{sigma}/{process}")
            if sigma == 0.0:
                robot_xy, person_xy, observed_results = clean.robot_xy, clean.person_xy, clean_results
            else:
                robot_xy = clean.robot_xy + sigma * units[process]["robot"][base]
                person_xy = clean.person_xy + sigma * units[process]["person"][base]
                episode = with_derived_heading(runner.build_episode(
                    f"{scenario_id}-{trial_id}-{rate}-{sigma}-{process}-dyaw", clean, robot_xy, person_xy, clean.speed))
                observed_results = {spec.key: runner.evaluate(episode, spec, {}) for spec in specs}
            if runner.sha256_arrays(robot_xy, person_xy) != row["observed_sha256"]:
                raise RuntimeError(f"derived-heading input differs from the runner's at {scenario_id}/{trial_id}/"
                                   f"{rate}/{sigma}/{process}")
            failed = False
            for spec in specs:
                failed |= _fill(row, spec, clean_results[spec.key], observed_results[spec.key])
            key = f"{scenario_id}|{process}|{sigma}|{rate}|{trial_id}"
            if (failed or trial_id == trace_trial) and key not in result["traces"]:
                result["traces"][key] = {"t_ns": t_ns, "robot_xy": np.asarray(robot_xy), "person_xy": np.asarray(person_xy),
                                         "native": {}, "clean_native": {}}
            if key in result["traces"]:
                trace = result["traces"][key]
                for spec in specs:
                    trace["native"][spec.key] = runner._native_for_trace(observed_results[spec.key].native)
                    trace["clean_native"][spec.key] = runner._native_for_trace(clean_results[spec.key].native)
    if next(rows, None) is not None:
        raise RuntimeError("runner produced more rows than the derived-heading pass")


def add_targets(rows: list[dict[str, Any]], evaluations: list[dict[str, Any]]) -> None:
    cache: dict[tuple[str, int, int], dict[str, float | None]] = {}
    for row in rows:
        signature = (row["scenario_id"], int(row["phase_ns"]), int(row["step_ns"]))
        if signature not in cache:
            cache[signature] = target_values(*signature)
        targets = cache[signature]
        for evaluation in evaluations:
            key = evaluation["key"]
            if row[f"{key}__target"] is not None:
                raise RuntimeError(f"{key}: unexpected runner target")
            target = targets[evaluation["target"]]
            clean = row[f"{key}__clean"]
            row[f"{key}__target"] = target
            row[f"{key}__sampling_error"] = (clean - target) if (clean is not None and target is not None) else None


def failure_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """runner.run_scenario_trial's failure record, over every evaluation of the merged row."""

    records = []
    for row in rows:
        statuses = [v for k, v in row.items() if k.endswith(("__status", "__clean_status"))]
        if any(status != "ok" for status in statuses):
            records.append({k: row[k] for k in ("scenario_id", "trial_id", "rate_hz", "sigma", "process", "phase_ns",
                                                 "observed_sha256")}
                           | {k: v for k, v in row.items() if k.endswith(("__status", "__diagnostics"))})
    return records


def exempt_only(row: dict[str, Any], exempt: dict[str, list[str]]) -> bool:
    """True when the row has non-ok statuses and every one is declared in outputs.trace_exempt_statuses."""

    non_ok = [(k.split("__")[0], v) for k, v in row.items() if k.endswith(("__status", "__clean_status")) and v != "ok"]
    return bool(non_ok) and all(status in exempt.get(key, ()) for key, status in non_ok)


def drop_exempt_traces(result: dict[str, Any], exempt: dict[str, list[str]], trace_trial: int) -> int:
    """Remove the traces of exempt-only cases (never of the traced trial); returns the number removed.

    The clean trace of a scenario, trial and rate is kept whenever one of its noisy traces is kept, because the
    pairing check recovers the injected error from the noisy and clean traces together.
    """

    drop = {f"{row['scenario_id']}|{row['process']}|{row['sigma']}|{row['rate_hz']}|{row['trial_id']}"
            for row in result["rows"] if row["trial_id"] != trace_trial and exempt_only(row, exempt)}
    needed = set()
    for key in result["traces"]:
        scenario_id, _, sigma, rate, trial = key.split("|")
        if key not in drop and float(sigma) != 0.0:
            needed.add(f"{scenario_id}|none|0.0|{rate}|{trial}")
    removed = [key for key in result["traces"] if key in drop and key not in needed]
    for key in removed:
        del result["traces"][key]
    return len(removed)


def run_task(args: tuple) -> dict[str, Any]:
    """(run_config, evaluations, derived, scenario_id, trial_id, trace_trial[, trace_exempt_statuses])."""

    run_config, evaluations, derived, scenario_id, trial_id, trace_trial = args[:6]
    exempt = args[6] if len(args) > 6 else {}
    result = runner.run_scenario_trial(run_config, STAGE, scenario_id, trial_id, trace_trial)
    if derived:
        add_derived_heading(run_config, derived, scenario_id, trial_id, result, trace_trial)
    add_targets(result["rows"], evaluations)
    result["failures"] = failure_records(result["rows"])
    result["traces_exempted"] = drop_exempt_traces(result, exempt, trace_trial) if exempt else 0
    return result


# ---------------------------------------------------------------------------
# Checks and analysis
# ---------------------------------------------------------------------------


def _result(name: str, passed: bool, detail: Any = None) -> dict[str, Any]:
    return {"check": name, "pass": bool(passed), "detail": detail}


def run_checks(run_config: dict, rows: pd.DataFrame, failures: list[dict], traces: dict,
               e1p_rows: Path = E1P_ROWS) -> list[dict[str, Any]]:
    """The checks declared in core-v2-e1x.yaml (structure, pairing with E1-P, zero-noise identity, failures)."""

    results = []
    cases = enumerate_cases(run_config, STAGE)
    expected = count_cases(cases)
    observed = {"unique": int(len(rows)), "nominal": int(rows["nominal_weight"].sum())}
    results.append(_result("counts_reconcile", observed == expected, {"expected": expected, "observed": observed}))
    rates = list(run_config["sampling"]["rates_hz"])
    expected_keys = {(c.scenario_id, c.trial_id, float(rates[c.rate_index]), float(c.sigma), c.process) for c in cases}
    observed_keys = set(zip(rows["scenario_id"], rows["trial_id"].astype(int), rows["rate_hz"].astype(float),
                            rows["sigma"].astype(float), rows["process"], strict=True))
    results.append(_result("case_keys_equal_enumeration", observed_keys == expected_keys,
                           {"missing": len(expected_keys - observed_keys), "unexpected": len(observed_keys - expected_keys)}))
    trial_ids = sorted(rows["trial_id"].unique().tolist())
    results.append(_result("trial_ids", trial_ids == list(range(100)), {"first": trial_ids[:3], "last": trial_ids[-3:]}))
    results.append(_result("unique_case_keys", not rows.duplicated(CASE_KEYS).any()))
    phases = rows.groupby(["scenario_id", "trial_id"])["phase_ns"].nunique()
    results.append(_result("pairing_single_phase_per_scenario_trial", bool((phases == 1).all())))
    results.append(_result("phase_range", bool(rows["phase_ns"].between(0, 399_999_999).all())))
    results.append(_result("exact_sample_counts", bool((rows["n_samples"] == 8_000_000_000 // rows["step_ns"] + 1).all())))
    results.append(_result("paired_8s_durations", bool(((rows["last_ns"] - rows["first_ns"]) == 8_000_000_000).all()
                                                       and (rows["first_ns"] == rows["phase_ns"]).all())))
    reference = pd.read_csv(e1p_rows, usecols=[*CASE_KEYS, "phase_ns", "observed_sha256"], float_precision="round_trip")
    merged = rows[[*CASE_KEYS, "phase_ns", "observed_sha256"]].merge(reference, on=CASE_KEYS, how="outer",
                                                                     suffixes=("", "_e1p"), indicator=True)
    matched = merged["_merge"] == "both"
    same = matched & (merged["phase_ns"] == merged["phase_ns_e1p"]) & (merged["observed_sha256"] == merged["observed_sha256_e1p"])
    results.append(_result("pairing_with_e1p_phase_and_observed_sha256", bool(same.all()),
                           {"e1p_rows": str(e1p_rows.relative_to(ROOT)) if e1p_rows.is_relative_to(ROOT) else str(e1p_rows),
                            "cases": int(len(merged)), "matched_keys": int(matched.sum()), "identical": int(same.sum())}))
    passed, detail = _pairing_check(run_config, STAGE, rows, traces)
    results.append(_result("noise_pairing_across_rates_and_sigma", passed, detail))
    keys = analysis.evaluation_keys(rows)
    zero = rows[rows["sigma"] == 0.0]
    identity = all(((zero[f"{k}__obs_error"] == 0.0) | (zero[f"{k}__status"] != "ok")).all() for k in keys)
    results.append(_result("zero_noise_identity", identity))
    results.append(_result("zero_noise_process_label", bool((zero["process"] == "none").all()
                                                             and (zero["nominal_weight"] == 3).all())))
    status_cols = [c for c in rows.columns if c.endswith(("__status", "__clean_status"))]
    failure_rows = int((rows[status_cols] != "ok").any(axis=1).sum())
    results.append(_result("failures_recorded", failure_rows == len(failures),
                           {"rows_with_non_ok_status": failure_rows, "failure_records": len(failures)}))
    return results


def evaluation_table(e1x: dict) -> pd.DataFrame:
    records = []
    for e in e1x["evaluations"]:
        profile = get_profile(e["profile"])
        records.append({"evaluation": e["key"], "benchmark": e["benchmark"], "profile": e["profile"],
                        "summary": e["summary"], "units": profile.units, "heading": e["heading"],
                        "target": e["target"], "construct": e["construct"],
                        "params": json.dumps(e["params"], sort_keys=True)})
    return pd.DataFrame.from_records(records)


def clean_values_by_rate(rows: pd.DataFrame, evaluations: list[dict], n_planned: int = 100) -> pd.DataFrame:
    """Sampling dependence: the clean (sigma = 0) value per evaluation x scenario x rate over the 100 trials."""

    records = []
    zero = rows[rows["sigma"] == 0.0]
    for e in evaluations:
        key = e["key"]
        for (scenario_id, rate), group in zero.groupby(["scenario_id", "rate_hz"], sort=True):
            status = group[f"{key}__clean_status"]
            ok = (status == "ok").to_numpy() & group[f"{key}__clean"].notna().to_numpy()
            values = group[f"{key}__clean"].to_numpy(dtype=np.float64)[ok]
            targets = group[f"{key}__target"].to_numpy(dtype=np.float64)
            record: dict[str, Any] = {
                "evaluation": key, "scenario_id": scenario_id, "rate_hz": rate, "n_planned": n_planned,
                "n_rows": int(len(group)), "n_ok": int(ok.sum()),
                "clean_status_counts": ";".join(f"{k}={v}" for k, v in sorted(status.value_counts().to_dict().items())),
                "target": e["target"],
                "target_mean": float(np.mean(targets)) if np.isfinite(targets).all() and len(targets) else None,
                "target_min": float(np.min(targets)) if np.isfinite(targets).all() and len(targets) else None,
                "target_max": float(np.max(targets)) if np.isfinite(targets).all() and len(targets) else None,
            }
            if len(values):
                q05, q50, q95 = np.quantile(values, analysis.QUANTILES, method="linear")
                record.update({"clean_mean": float(np.mean(values)), "clean_sd": float(np.std(values)),
                               "clean_min": float(np.min(values)), "clean_q05": float(q05), "clean_q50": float(q50),
                               "clean_q95": float(q95), "clean_max": float(np.max(values))})
                record["statistics"] = ("all planned trials" if ok.all() and len(group) == n_planned
                                        else "valid trials only (failures present)")
            else:
                record["statistics"] = "no valid trials"
            records.append(record)
    return pd.DataFrame.from_records(records)


def analyse(rows: pd.DataFrame, e1x: dict) -> dict[str, pd.DataFrame]:
    metadata = evaluation_table(e1x)
    observation = analysis.summarize_errors(rows, branch_code=1, error_column="obs_error", sigma_filter="positive")
    sampling = analysis.summarize_errors(rows, branch_code=1, error_column="sampling_error", sigma_filter="zero")
    columns = ["evaluation", "benchmark", "profile", "summary", "units", "heading", "target"]
    return {
        "evaluations.csv": metadata,
        "observation_error_summary.csv": observation.merge(metadata[columns[:-1]], on="evaluation", how="left"),
        "sampling_reference_error_summary.csv": sampling.merge(metadata[columns], on="evaluation", how="left"),
        "clean_values_by_rate.csv": clean_values_by_rate(rows, e1x["evaluations"]).merge(
            metadata[columns[:-1]], on="evaluation", how="left"),
        "failure_accounting.csv": analysis.failure_accounting(rows, e1x["id"].lower().replace("-", "")),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROTOCOL)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    driver = _load_driver()
    config_path = args.config.resolve()
    e1x, run_config, derived = load(config_path)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    block = run_config["trials"]
    trial_ids = list(range(block["main_id_start"], block["main_id_stop_inclusive"] + 1))
    trace_trial = min(trial_ids)
    exempt = dict(e1x.get("outputs", {}).get("trace_exempt_statuses") or {})
    unknown = sorted(set(exempt) - {e["key"] for e in e1x["evaluations"]})
    if unknown:
        raise SystemExit(f"trace_exempt_statuses names unknown evaluations {unknown}")
    tasks = [(run_config, e1x["evaluations"], derived, scenario_id, trial, trace_trial, exempt)
             for scenario_id in run_config["position_branch"]["scenarios"] for trial in trial_ids]
    workers = resolve_workers(len(tasks), args.workers)
    started_at = driver.utc_now()
    started = time.perf_counter()
    if workers <= 1:
        results = [run_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_task, tasks, chunksize=1))
    runtime = time.perf_counter() - started
    rows = pd.DataFrame([row for result in results for row in result["rows"]])
    rows = rows.sort_values(["scenario_id", "trial_id", "rate_hz", "sigma", "process"], kind="mergesort")
    traces = {key: value for result in results for key, value in result["traces"].items()}
    failures = [failure for result in results for failure in result["failures"]]
    rows.to_csv(output / "rows.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    driver.save_traces(output, traces)
    driver.write_json(output / "failures.json", failures)
    # Analysis and checks read the saved rows back, as core-v1's analysis does.
    saved = pd.read_csv(output / "rows.csv.gz", keep_default_na=True, float_precision="round_trip")
    checks = run_checks(run_config, saved, failures, traces)
    driver.write_json(output / "checks.json", checks)
    for name, table in analyse(saved, e1x).items():
        table.to_csv(output / name, index=False, float_format="%.17g")
    status_cols = [c for c in saved.columns if c.endswith("__status") and not c.endswith("__clean_status")]
    clean_rows = saved[saved["sigma"] == 0.0]
    manifest = {
        "schema_version": 1,
        "task": e1x["id"],
        "protocol": e1x["protocol_id"],
        "config": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        "protocol_sha256": driver.sha256(config_path),
        "base_protocol": str(BASE_PROTOCOL.relative_to(ROOT)),
        "base_protocol_sha256": driver.sha256(BASE_PROTOCOL),
        "package_version": __version__,
        "environment": driver.environment(),
        "rng": run_config["rng"],
        "master_seed": run_config["master_seed"],
        "trial_ids": [trial_ids[0], trial_ids[-1]],
        "evaluations": [e["key"] for e in e1x["evaluations"]],
        "counts": {"unique": int(len(saved)), "nominal": int(saved["nominal_weight"].sum())},
        "status_counts": {col.split("__")[0]: saved[col].value_counts().to_dict() for col in status_cols},
        "clean_status_counts": {col.split("__")[0]: clean_rows[col.replace("__status", "__clean_status")]
                                .value_counts().to_dict() for col in status_cols},
        "failure_records": len(failures),
        "traces_retained": len(traces),
        **({"trace_exempt_statuses": exempt, "traces_exempted": sum(r["traces_exempted"] for r in results)}
           if exempt else {}),
        "checks_passed": all(c["pass"] for c in checks),
        "started_at_utc": started_at,
        "finished_at_utc": driver.utc_now(),
        "runtime_s": round(runtime, 2),
        "workers": workers,
        "command": " ".join(["scripts/run_e1x.py", *sys.argv[1:]]),
        "outputs_sha256": {name: driver.sha256(output / name) for name in OUTPUT_FILES},
    }
    driver.write_json(output / "manifest.json", manifest)
    print(json.dumps({"counts": manifest["counts"], "failure_records": manifest["failure_records"],
                      "checks_passed": manifest["checks_passed"],
                      "failed_checks": [c["check"] for c in checks if not c["pass"]],
                      "runtime_s": manifest["runtime_s"], "workers": workers}, indent=1))
    return 0 if manifest["checks_passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
