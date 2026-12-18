#!/usr/bin/env python3
"""Run E1-G (protocol experiments/core-v2-e1g.yaml) and its analysis.

  python scripts/run_e1g.py --output results/core-v2/e1g [--workers N]

E1-G applies E1-P's paired motion design (core-v1 position branch) to the goal
(success) and time scores of CrowdNav, CrowdNav++, iGibson and SRPB, with the
goal at the robot's true final position (g0) and at offsets d ahead of it along
the true final heading, d = tol - 2 cm (dm2), tol (d0) and tol + 2 cm (dp2),
where tol is each benchmark's own goal tolerance. The noisy positions are built
exactly as runner.run_scenario_trial builds them (same seeds, same functions)
and every case is checked against E1-P's observed_sha256. Rows are gathered in
task order, so outputs do not depend on the worker count.

Writes rows.csv.gz, failures.csv.gz, checks.json, evaluations.csv,
success_summary.csv, navtime_summary.csv, motion_efficiency_summary.csv,
srpb_rate_invariance.csv, failure_accounting.csv and manifest.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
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
from scipy.stats import beta  # noqa: E402

from socnav_metrology import __version__, adapters_ext  # noqa: E402
from socnav_metrology.engine import compute_fast_native  # noqa: E402
from socnav_metrology.experiments import noise, runner, scenarios  # noqa: E402
from socnav_metrology.experiments.protocol import PROCESS_NAMES, count_cases, enumerate_cases  # noqa: E402
from socnav_metrology.metrics import crowdnav_pp, igibson  # noqa: E402
from socnav_metrology.registry import get_profile  # noqa: E402

PROTOCOL = ROOT / "experiments" / "core-v2-e1g.yaml"
BASE_PROTOCOL = ROOT / "experiments" / "core-v1.yaml"
E1P_ROWS = ROOT / "results" / "core-v1" / "e1-position" / "rows.csv.gz"
STAGE = "e1-position"
CASE_KEYS = ["scenario_id", "trial_id", "rate_hz", "sigma", "process"]
GOALS = ("g0", "dm2", "d0", "dp2")
GOAL_SCORES = ("cn", "cnpp", "cnppns", "ig", "srpb")
TIME_SCORES = ("cn", "cnpp", "cnppns")
BENCHMARK_OF = {"cn": "crowdnav", "cnpp": "crowdnav_pp", "cnppns": "crowdnav_pp", "ig": "igibson", "srpb": "srpb"}
ARRIVAL_GRID_S = 1e-4
NOTE_PREFIX = "note:"  # non-fatal diagnostics of an ok non-strict CrowdNav++ replay
OUTPUT_FILES = ("rows.csv.gz", "failures.csv.gz", "checks.json", "evaluations.csv", "success_summary.csv",
                "navtime_summary.csv", "motion_efficiency_summary.csv", "srpb_rate_invariance.csv",
                "failure_accounting.csv")


def _load_driver():
    """scripts/reproduce_paper.py helpers (JSON writer, hashes, environment)."""

    spec = importlib.util.spec_from_file_location("reproduce_paper", ROOT / "scripts" / "reproduce_paper.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


def pairing_errors(e1g: dict, base: dict) -> list[str]:
    """Differences between the E1-G pairing block and core-v1 (must be empty)."""

    pairing, branch = e1g["pairing_with_e1p"], base["position_branch"]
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
        "master_seed": (e1g["master_seed"], base["master_seed"]),
    }
    errors = [f"{name}: E1-G {mine!r} != core-v1 {theirs!r}" for name, (mine, theirs) in checks.items() if mine != theirs]
    if pairing["noise_branch_code"] != noise.BRANCH_CODES["position"]:
        errors.append("noise branch code differs from the position-branch code constant")
    return errors


def load(protocol_path: Path = PROTOCOL) -> tuple[dict, dict, dict]:
    """Protocol, core-v1 config and the run configuration (profiles, params, offsets) taken from the protocol."""

    e1g = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    base = yaml.safe_load(BASE_PROTOCOL.read_text(encoding="utf-8"))
    if e1g.get("protocol_id") != "core-v2-e1g":
        raise SystemExit(f"{protocol_path} is not protocol core-v2-e1g")
    errors = pairing_errors(e1g, base)
    evaluations = {e["key"]: e for e in e1g["evaluations"]}
    if sorted(evaluations) != sorted([*GOAL_SCORES, "srpbme"]):
        errors.append(f"evaluation keys {sorted(evaluations)} differ from the runner's")
    config: dict[str, Any] = {"profiles": {}, "params": {}, "offsets": {}, "tol": {}}
    for key, e in evaluations.items():
        profiles = e.get("profiles") or {kind: e["profile"] for kind in e["summaries"]}
        for kind, profile_id in profiles.items():
            profile = get_profile(profile_id)
            if profile.conformance_status != "faithful":
                errors.append(f"{profile.profile_id} is {profile.conformance_status}, not faithful")
        config["profiles"][key] = {kind: (profiles[kind], e["summaries"][kind]) for kind in e["summaries"]}
        config["params"][key] = dict(e["params"])
    tolerances = e1g["goal_design"]["tolerances"]
    for key in GOAL_SCORES:
        block = tolerances[BENCHMARK_OF[key]]
        tol, offsets = float(block["tol_m"]), [float(v) for v in block["offsets_m"]]
        expected = [round(tol - 0.02, 10), tol, round(tol + 0.02, 10)]
        if [round(v, 10) for v in offsets] != expected:
            errors.append(f"{key}: offsets {offsets} are not tol - 0.02, tol, tol + 0.02")
        config["tol"][key] = tol
        config["offsets"][key] = dict(zip(("dm2", "d0", "dp2"), offsets, strict=True))
    if config["tol"]["cn"] != config["tol"]["cnpp"]:
        errors.append("cn and cnpp tolerances differ; the analytic arrival uses one radius")
    if errors:
        raise SystemExit("protocol errors:\n" + "\n".join(errors))
    return e1g, base, config


# ---------------------------------------------------------------------------
# Goals and analytic arrival
# ---------------------------------------------------------------------------


def goal_points(clean: runner.CleanChannels, offsets: dict[str, float]) -> dict[str, np.ndarray]:
    """g0 = true final position; offsets d ahead of it along the true final heading."""

    end = np.asarray(clean.robot_xy[-1], dtype=np.float64)
    direction = np.array([math.cos(clean.goal_yaw), math.sin(clean.goal_yaw)])
    goals = {"g0": end.copy()}
    for name, d in offsets.items():
        goals[name] = end + d * direction
    return goals


def arrival_time(scenario: scenarios.Scenario, phase_ns: int, goal: np.ndarray, tol: float) -> float | None:
    """First time from the window start at which the analytic robot is strictly within tol of the goal."""

    t0 = phase_ns / 1e9
    count = int(round(noise.WINDOW_NS / 1e9 / ARRIVAL_GRID_S))
    grid = t0 + np.arange(count + 1, dtype=np.float64) * ARRIVAL_GRID_S
    grid[-1] = (phase_ns + noise.WINDOW_NS) / 1e9

    def distance(t: np.ndarray) -> np.ndarray:
        p = scenario.robot.position(np.atleast_1d(np.asarray(t, dtype=np.float64)))
        return np.hypot(p[:, 0] - goal[0], p[:, 1] - goal[1])

    inside = distance(grid) < tol
    if not inside.any():
        return None
    first = int(np.argmax(inside))
    if first == 0:
        return 0.0
    lo, hi = float(grid[first - 1]), float(grid[first])
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if distance(mid)[0] < tol:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-12:
            break
    return hi - t0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Result:
    status: str
    success: float | None
    time: float | None
    outcome: str | None
    diagnostics: tuple[str, ...]


def with_goal(episode, goal_xy: np.ndarray):
    return dataclasses.replace(episode, robot=dataclasses.replace(episode.robot, goal_xy_m=np.asarray(goal_xy)))


def _summary(output, name: str) -> float | None:
    value = output.summaries.get(name)
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _registered(episode, profile_id: str, params: dict, cache: dict):
    status, output, diagnostics = compute_fast_native(episode, profile_id, params, validation_cache=cache)
    return status, output, tuple(d.code for d in diagnostics)


def evaluate_cn(episode, config: dict, cache: dict) -> Result:
    (profile_id, success_name), (_, time_name) = config["profiles"]["cn"]["success"], config["profiles"]["cn"]["time"]
    status, output, codes = _registered(episode, profile_id, config["params"]["cn"], cache)
    if status != "ok" or output is None:
        return Result(status, None, None, None, codes)
    return Result("ok", _summary(output, success_name), _summary(output, time_name),
                  output.native["episodes"][0]["outcome"], codes)


def evaluate_cnpp(episode, config: dict, cache: dict) -> Result:
    profiles = config["profiles"]["cnpp"]
    params = config["params"]["cnpp"]
    s_status, s_out, s_codes = _registered(episode, profiles["success"][0], params, cache)
    t_status, t_out, t_codes = _registered(episode, profiles["time"][0], params, cache)
    if (s_status, s_codes) != (t_status, t_codes):
        status = s_status if s_status != "ok" else t_status
        return Result(status, None, None, None, (*s_codes, *t_codes, "success_time_status_mismatch"))
    if s_status != "ok" or s_out is None or t_out is None:
        return Result(s_status, None, None, None, s_codes)
    if s_out.native["outcome"] != t_out.native["outcome"]:
        raise RuntimeError("CrowdNav++ success and time replays disagree on the outcome")
    return Result("ok", _summary(s_out, profiles["success"][1]), _summary(t_out, profiles["time"][1]),
                  s_out.native["outcome"], s_codes)


def evaluate_cnpp_nonstrict(episode, config: dict) -> Result:
    """Declared variant: adapters_ext.crowdnav_pp_run's mapping with simulate_episode(strict=False)."""

    params = config["params"]["cnppns"]
    try:
        h = adapters_ext._step_seconds(episode)
        pred_timestep = float(params["pred_timestep_s"])
        base = crowdnav_pp.CrowdNavPPParams(time_step=h, pred_timestep=pred_timestep)
        if base.pred_interval < 1:
            raise crowdnav_pp.CrowdNavPPDomainError("pred_interval_zero", f"int({pred_timestep} // {h}) is 0")
        run_params = crowdnav_pp.CrowdNavPPParams(time_step=h, time_limit=int(params["time_limit_s"]),
                                                   pred_timestep=pred_timestep,
                                                   robot_radius=float(episode.robot.radius_m),
                                                   humans_config_radius=float(params["humans_config_radius_m"]))
        robot_xy = np.asarray(episode.robot.xy_m, dtype=np.float64)
        people = (np.stack([np.asarray(hm.xy_m, dtype=np.float64) for hm in episode.humans]) if episode.humans
                  else np.zeros((0, len(robot_xy), 2), dtype=np.float64))
        radii = [float(hm.radius_m) for hm in episode.humans]
        goal = adapters_ext._goal(episode, str(params["goal_policy"]))
        trace = crowdnav_pp.simulate_episode(robot_xy, goal, people, radii, run_params, strict=False)
    except crowdnav_pp.CrowdNavPPDomainError as exc:
        return Result("unsupported", None, None, None, (f"outside_native_domain:{exc.code}",))
    outcome = crowdnav_pp.episode_outcome(trace)
    nav = crowdnav_pp.navigation_time(trace)
    return Result("ok", float(outcome["success"]), float(nav["recorded_time_s"]), outcome["outcome"],
                  tuple(sorted(set(NOTE_PREFIX + d.split("@")[0] for d in trace.diagnostics))))


def evaluate_ig(episode, config: dict, cache: dict) -> Result:
    profile_id, name = config["profiles"]["ig"]["success"]
    params = config["params"]["ig"]
    status, output, codes = _registered(episode, profile_id, params, cache)
    if status != "ok" or output is None:
        return Result(status, None, None, None, codes)
    inputs = adapters_ext.igibson_inputs(episode, params)
    robot_xy, peds, goal = inputs.pop("robot_xy"), inputs.pop("pedestrians_xy"), inputs.pop("goal_xy")
    native = igibson.episode_native(robot_xy, peds, goal, **inputs)
    outcome = "+".join(native["terminating_conditions"]) or "not_done"
    if bool(native["success"]) != bool(output.summaries[name]):
        raise RuntimeError("iGibson outcome label disagrees with the registered success")
    return Result("ok", _summary(output, name), None, outcome, codes)


def evaluate_srpb(episode, config: dict, cache: dict) -> Result:
    profile_id, name = config["profiles"]["srpb"]["success"]
    status, output, codes = _registered(episode, profile_id, config["params"]["srpb"], cache)
    if status != "ok" or output is None:
        return Result(status, None, None, None, codes)
    value, xy, yaw = output.native
    outcome = "reached" if value == 1.0 else "+".join(n for n, f in (("xy_violated", xy), ("yaw_violated", yaw)) if f)
    return Result("ok", _summary(output, name), None, outcome, codes)


def evaluate_srpbme(episode, config: dict) -> Result:
    profile_id, name = config["profiles"]["srpbme"]["time"]
    status, output, codes = _registered(episode, profile_id, config["params"]["srpbme"], {})
    if status != "ok" or output is None:
        return Result(status, None, None, None, codes)
    return Result("ok", None, _summary(output, name), None, codes)


def evaluate_all(episode, goals: dict[str, dict[str, np.ndarray]], config: dict) -> dict[str, Result]:
    results: dict[str, Result] = {"srpbme": evaluate_srpbme(episode, config)}
    for goal in GOALS:
        episodes = {key: with_goal(episode, goals[key][goal]) for key in GOAL_SCORES}
        results[f"cn_{goal}"] = evaluate_cn(episodes["cn"], config, {})
        results[f"cnpp_{goal}"] = evaluate_cnpp(episodes["cnpp"], config, {})
        results[f"cnppns_{goal}"] = evaluate_cnpp_nonstrict(episodes["cnppns"], config)
        results[f"ig_{goal}"] = evaluate_ig(episodes["ig"], config, {})
        results[f"srpb_{goal}"] = evaluate_srpb(episodes["srpb"], config, {})
    return results


def result_keys() -> list[str]:
    return ["srpbme", *[f"{score}_{goal}" for goal in GOALS for score in GOAL_SCORES]]


def _fill(row: dict[str, Any], key: str, clean: Result, observed: Result) -> bool:
    row[f"{key}__status"] = observed.status
    row[f"{key}__clean_status"] = clean.status
    if key != "srpbme":
        row[f"{key}__success_clean"] = clean.success
        row[f"{key}__success"] = observed.success
        row[f"{key}__outcome_clean"] = clean.outcome
        row[f"{key}__outcome"] = observed.outcome
    if key == "srpbme" or key.split("_")[0] in TIME_SCORES:
        row[f"{key}__time_clean"] = clean.time
        row[f"{key}__time"] = observed.time
    if observed.status != "ok" or clean.status != "ok":
        row[f"{key}__diagnostics"] = "|".join(observed.diagnostics + clean.diagnostics)
        return True
    return False


# ---------------------------------------------------------------------------
# One (scenario, trial) task
# ---------------------------------------------------------------------------


def run_task(args: tuple[dict, dict, str, int]) -> dict[str, Any]:
    base_config, config, scenario_id, trial_id = args
    scenario = scenarios.POSITION_SCENARIOS[scenario_id]
    block = base_config["position_branch"]
    sigmas = [float(s) for s in block["sigma_m_per_axis"]]
    processes = [PROCESS_NAMES[int(p["code"])] for p in block["processes"]]
    code = scenario.rng_scenario_code
    phase = noise.phase_ns(code, trial_id)
    branch = noise.BRANCH_CODES["position"]
    units = {process: {agent: noise.unit_process(branch, code, trial_id, process, noise.AGENT_CODES[agent], 2)
                       for agent in ("robot", "person")} for process in processes}
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    reference_goals: dict[str, dict[str, np.ndarray]] | None = None
    arrivals: dict[str, float | None] = {}
    for rate, step_ns in zip(base_config["sampling"]["rates_hz"], base_config["sampling"]["intervals_ns"], strict=True):
        t_ns = noise.time_grid_ns(phase, step_ns)
        clean = runner.clean_channels(scenario, t_ns)
        goals = {key: goal_points(clean, config["offsets"][key]) for key in GOAL_SCORES}
        if reference_goals is None:
            reference_goals = goals
            tol = config["tol"]["cn"]
            arrivals = {goal: arrival_time(scenario, phase, goals["cn"][goal], tol) for goal in GOALS}
        elif any(not np.array_equal(goals[k][g], reference_goals[k][g]) for k in GOAL_SCORES for g in GOALS):
            raise RuntimeError(f"goal differs across rates at {scenario_id}/{trial_id}/{rate}")
        base = noise.base_indices(step_ns)
        clean_episode = runner.build_episode(f"{scenario_id}-{trial_id}-{rate}-clean", clean, clean.robot_xy,
                                             clean.person_xy, clean.speed)
        clean_results = evaluate_all(clean_episode, goals, config)
        conditions = [(0.0, "none")] + [(s, p) for s in sigmas if s > 0 for p in processes]
        for sigma, process in conditions:
            if sigma == 0.0:
                robot_xy, person_xy, observed_results = clean.robot_xy, clean.person_xy, clean_results
            else:
                robot_xy = clean.robot_xy + sigma * units[process]["robot"][base]
                person_xy = clean.person_xy + sigma * units[process]["person"][base]
                episode = runner.build_episode(f"{scenario_id}-{trial_id}-{rate}-{sigma}-{process}", clean, robot_xy,
                                               person_xy, clean.speed)
                observed_results = evaluate_all(episode, goals, config)
            row: dict[str, Any] = {
                "scenario_id": scenario_id, "rng_scenario_code": code, "trial_id": trial_id, "rate_hz": rate,
                "step_ns": step_ns, "n_samples": len(t_ns), "first_ns": int(t_ns[0]), "last_ns": int(t_ns[-1]),
                "phase_ns": phase, "sigma": sigma, "process": process, "nominal_weight": 3 if sigma == 0.0 else 1,
                "observed_sha256": runner.sha256_arrays(robot_xy, *(a for a in (person_xy, clean.speed)
                                                                    if a is not None)),
            }
            for goal in GOALS:
                row[f"arrival_s_{goal}"] = arrivals[goal]
            failed_keys = [key for key in result_keys()
                           if _fill(row, key, clean_results[key], observed_results[key])]
            rows.append(row)
            for key in failed_keys:
                failures.append({**{k: row[k] for k in (*CASE_KEYS, "phase_ns", "observed_sha256")},
                                 "evaluation": key, "status": row[f"{key}__status"],
                                 "clean_status": row[f"{key}__clean_status"],
                                 "diagnostics": row[f"{key}__diagnostics"]})
    return {"rows": rows, "failures": failures}


# ---------------------------------------------------------------------------
# Checks and analysis
# ---------------------------------------------------------------------------


def _result(name: str, passed: bool, detail: Any = None) -> dict[str, Any]:
    return {"check": name, "pass": bool(passed), "detail": detail}


def _same(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a == b) | (a.isna() & b.isna())


def run_checks(base_config: dict, rows: pd.DataFrame, failures: pd.DataFrame, e1p_rows: Path = E1P_ROWS,
               full: bool = True) -> list[dict[str, Any]]:
    results = []
    if full:
        cases = enumerate_cases(base_config, STAGE)
        expected = count_cases(cases)
        observed = {"unique": int(len(rows)), "nominal": int(rows["nominal_weight"].sum())}
        results.append(_result("counts_reconcile", observed == expected, {"expected": expected, "observed": observed}))
        rates = list(base_config["sampling"]["rates_hz"])
        expected_keys = {(c.scenario_id, c.trial_id, float(rates[c.rate_index]), float(c.sigma), c.process)
                         for c in cases}
        observed_keys = set(zip(rows["scenario_id"], rows["trial_id"].astype(int), rows["rate_hz"].astype(float),
                                rows["sigma"].astype(float), rows["process"], strict=True))
        results.append(_result("case_keys_equal_enumeration", observed_keys == expected_keys,
                               {"missing": len(expected_keys - observed_keys),
                                "unexpected": len(observed_keys - expected_keys)}))
        trial_ids = sorted(rows["trial_id"].unique().tolist())
        results.append(_result("trial_ids", trial_ids == list(range(100)), {"first": trial_ids[:3],
                                                                             "last": trial_ids[-3:]}))
    results.append(_result("unique_case_keys", not rows.duplicated(CASE_KEYS).any()))
    phases = rows.groupby(["scenario_id", "trial_id"])["phase_ns"].nunique()
    results.append(_result("pairing_single_phase_per_scenario_trial", bool((phases == 1).all())))
    results.append(_result("exact_sample_counts", bool((rows["n_samples"] == 8_000_000_000 // rows["step_ns"] + 1).all())))
    results.append(_result("paired_8s_durations", bool(((rows["last_ns"] - rows["first_ns"]) == 8_000_000_000).all()
                                                       and (rows["first_ns"] == rows["phase_ns"]).all())))
    reference = pd.read_csv(e1p_rows, usecols=[*CASE_KEYS, "phase_ns", "observed_sha256"], float_precision="round_trip")
    how = "outer" if full else "left"
    merged = rows[[*CASE_KEYS, "phase_ns", "observed_sha256"]].merge(reference, on=CASE_KEYS, how=how,
                                                                     suffixes=("", "_e1p"), indicator=True)
    matched = merged["_merge"] == "both"
    same = matched & (merged["phase_ns"] == merged["phase_ns_e1p"]) & (merged["observed_sha256"]
                                                                        == merged["observed_sha256_e1p"])
    results.append(_result("pairing_with_e1p_phase_and_observed_sha256", bool(same.all()),
                           {"e1p_rows": str(e1p_rows.relative_to(ROOT)) if e1p_rows.is_relative_to(ROOT) else str(e1p_rows),
                            "cases": int(len(merged)), "matched_keys": int(matched.sum()), "identical": int(same.sum())}))
    zero = rows[rows["sigma"] == 0.0]
    identity_failures = []
    for key in result_keys():
        columns = [("__status", "__clean_status")]
        if key != "srpbme":
            columns += [("__success", "__success_clean"), ("__outcome", "__outcome_clean")]
        if key == "srpbme" or key.split("_")[0] in TIME_SCORES:
            columns.append(("__time", "__time_clean"))
        for observed, clean in columns:
            if not _same(zero[key + observed], zero[key + clean]).all():
                identity_failures.append(key + observed)
    results.append(_result("zero_noise_identity", not identity_failures, {"differing_columns": identity_failures}))
    results.append(_result("zero_noise_process_label", bool((zero["process"] == "none").all()
                                                             and (zero["nominal_weight"] == 3).all())))
    mismatches = 0
    compared = 0
    for goal in GOALS:
        strict, variant = f"cnpp_{goal}", f"cnppns_{goal}"
        for suffix in ("", "_clean"):
            status = "__status" if not suffix else "__clean_status"
            ok = rows[strict + status] == "ok"
            compared += int(ok.sum())
            for column in ("__success", "__time", "__outcome"):
                differ = ~_same(rows.loc[ok, strict + column + suffix], rows.loc[ok, variant + column + suffix])
                mismatches += int(differ.sum())
    results.append(_result("cnppns_equals_cnpp_where_cnpp_ok", mismatches == 0,
                           {"compared_values": compared, "mismatches": mismatches}))
    status_cols = [c for c in rows.columns if c.endswith(("__status", "__clean_status"))]
    failure_rows = int((rows[status_cols] != "ok").any(axis=1).sum())
    failure_cases = int(len(failures.drop_duplicates(CASE_KEYS))) if len(failures) else 0
    failure_pairs = int(sum(((rows[f"{k}__status"] != "ok") | (rows[f"{k}__clean_status"] != "ok")).sum()
                            for k in result_keys()))
    results.append(_result("failures_recorded", failure_rows == failure_cases and failure_pairs == len(failures),
                           {"rows_with_non_ok_status": failure_rows, "failure_cases": failure_cases,
                            "case_evaluation_pairs_non_ok": failure_pairs, "failure_records": int(len(failures))}))
    return results


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    alpha = 1.0 - level
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lower, upper


def _counts(series: pd.Series) -> str:
    return ";".join(f"{k}={v}" for k, v in sorted(series.fillna("none").astype(str).value_counts().to_dict().items()))


def success_summary(rows: pd.DataFrame, config: dict) -> pd.DataFrame:
    records = []
    for score in GOAL_SCORES:
        for goal in GOALS:
            key = f"{score}_{goal}"
            for (scenario_id, rate, sigma, process), g in rows.groupby(["scenario_id", "rate_hz", "sigma", "process"],
                                                                     sort=True):
                ok = g[f"{key}__status"] == "ok"
                clean_ok = g[f"{key}__clean_status"] == "ok"
                success = ok & (g[f"{key}__success"] == 1.0)
                clean_success = clean_ok & (g[f"{key}__success_clean"] == 1.0)
                n = int(len(g))
                k = int(success.sum())
                lower, upper = clopper_pearson(k, n)
                outcome = g[f"{key}__outcome"].where(ok, "status:" + g[f"{key}__status"].astype(str) + ":"
                                                     + g.get(f"{key}__diagnostics", pd.Series("", index=g.index))
                                                     .fillna("").astype(str).str.split("|").str[0])
                records.append({
                    "score": score, "benchmark": BENCHMARK_OF[score], "goal": goal,
                    "goal_offset_m": 0.0 if goal == "g0" else config["offsets"][score][goal],
                    "tol_m": config["tol"][score], "scenario_id": scenario_id, "rate_hz": rate, "sigma": sigma,
                    "process": process, "n_planned": 100, "n_rows": n, "n_ok": int(ok.sum()),
                    "status_counts": _counts(g[f"{key}__status"]), "outcome_counts": _counts(outcome),
                    "n_success": k, "success_share": k / n if n else None, "cp95_lower": lower, "cp95_upper": upper,
                    "n_clean_success": int(clean_success.sum()), "n_clean_ok": int(clean_ok.sum()),
                    "flips_clean_success_to_non_success": int((clean_success & ~success).sum()),
                    "flips_clean_non_success_to_success": int((~clean_success & success).sum()),
                })
    return pd.DataFrame.from_records(records)


def navtime_summary(rows: pd.DataFrame) -> pd.DataFrame:
    records = []
    for score in TIME_SCORES:
        for goal in GOALS:
            key = f"{score}_{goal}"
            for (scenario_id, rate, sigma, process), g in rows.groupby(["scenario_id", "rate_hz", "sigma", "process"],
                                                                     sort=True):
                h = float(g["step_ns"].iloc[0]) / 1e9
                obs_success = (g[f"{key}__status"] == "ok") & (g[f"{key}__success"] == 1.0)
                clean_success = (g[f"{key}__clean_status"] == "ok") & (g[f"{key}__success_clean"] == 1.0)
                both = obs_success & clean_success
                record: dict[str, Any] = {
                    "score": score, "goal": goal, "scenario_id": scenario_id, "rate_hz": rate, "h_s": h,
                    "sigma": sigma, "process": process, "n_planned": 100, "n_observed_success": int(obs_success.sum()),
                    "n_clean_success": int(clean_success.sum()), "n_both_success": int(both.sum()),
                    "n_excluded_non_success": int(len(g) - both.sum()), "units": "s",
                }
                arrival = g[f"arrival_s_{goal}"]
                if both.any():
                    clean = g.loc[both, f"{key}__time_clean"].to_numpy(dtype=np.float64)
                    observed = g.loc[both, f"{key}__time"].to_numpy(dtype=np.float64)
                    bias = observed - clean
                    record.update({"clean_mean_s": float(clean.mean()), "observed_mean_s": float(observed.mean()),
                                   "bias_obs_minus_clean_mean_s": float(bias.mean()),
                                   "bias_obs_minus_clean_min_s": float(bias.min()),
                                   "bias_obs_minus_clean_max_s": float(bias.max()),
                                   "n_bias_nonzero": int(np.sum(bias != 0.0))})
                    a = arrival[both]
                    if a.notna().all():
                        a = a.to_numpy(dtype=np.float64)
                        quant = clean - a
                        record.update({"analytic_arrival_mean_s": float(a.mean()),
                                       "clean_minus_analytic_mean_s": float(quant.mean()),
                                       "clean_minus_analytic_min_s": float(quant.min()),
                                       "clean_minus_analytic_max_s": float(quant.max()),
                                       "clean_minus_analytic_max_over_h": float(quant.max() / h),
                                       "observed_minus_analytic_mean_s": float((observed - a).mean())})
                    else:
                        record["analytic_arrival_note"] = "no analytic arrival (true path never strictly inside tol)"
                records.append(record)
    return pd.DataFrame.from_records(records)


def motion_efficiency_summary(rows: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (scenario_id, rate, sigma, process), g in rows.groupby(["scenario_id", "rate_hz", "sigma", "process"], sort=True):
        ok = g["srpbme__status"] == "ok"
        values = g.loc[ok, "srpbme__time"].to_numpy(dtype=np.float64)
        records.append({"scenario_id": scenario_id, "rate_hz": rate, "sigma": sigma, "process": process,
                        "n_planned": 100, "n_ok": int(ok.sum()), "units": "s",
                        "min_s": float(values.min()) if len(values) else None,
                        "max_s": float(values.max()) if len(values) else None,
                        "max_abs_minus_8_s": float(np.max(np.abs(values - 8.0))) if len(values) else None,
                        "n_differs_from_clean": int((~_same(g["srpbme__time"], g["srpbme__time_clean"])).sum())})
    return pd.DataFrame.from_records(records)


def srpb_rate_invariance(rows: pd.DataFrame) -> pd.DataFrame:
    records = []
    for goal in GOALS:
        key = f"srpb_{goal}"
        outcome = rows[f"{key}__success"].astype(str) + "/" + rows[f"{key}__status"].astype(str)
        frame = rows[["scenario_id", "trial_id", "sigma", "process"]].assign(outcome=outcome)
        distinct = frame.groupby(["scenario_id", "trial_id", "sigma", "process"])["outcome"].nunique()
        for (scenario_id, sigma, process), counts in distinct.groupby(level=["scenario_id", "sigma", "process"]):
            records.append({"score": "srpb", "goal": goal, "scenario_id": scenario_id, "sigma": sigma,
                            "process": process, "n_trials": int(len(counts)),
                            "n_trials_outcome_differs_across_rates": int((counts > 1).sum())})
    return pd.DataFrame.from_records(records)


def first_failure_code(diagnostics: str) -> str:
    """First diagnostic that is not a non-fatal note of an ok replay."""

    return next((code for code in str(diagnostics).split("|") if code and not code.startswith(NOTE_PREFIX)), "")


def failure_accounting(rows: pd.DataFrame) -> pd.DataFrame:
    records = []
    for key in result_keys():
        for (scenario_id, rate, sigma, process), g in rows.groupby(["scenario_id", "rate_hz", "sigma", "process"],
                                                                 sort=True):
            bad = (g[f"{key}__status"] != "ok") | (g[f"{key}__clean_status"] != "ok")
            if not bad.any():
                continue
            diagnostics = g.loc[bad, f"{key}__diagnostics"].fillna("").astype(str)
            records.append({"evaluation": key, "scenario_id": scenario_id, "rate_hz": rate, "sigma": sigma,
                            "process": process, "n_rows": int(len(g)), "n_non_ok": int(bad.sum()),
                            "status_counts": _counts(g[f"{key}__status"]),
                            "clean_status_counts": _counts(g[f"{key}__clean_status"]),
                            "diagnostic_counts": _counts(diagnostics.map(first_failure_code))})
    return pd.DataFrame.from_records(records)


def evaluation_table(e1g: dict, config: dict) -> pd.DataFrame:
    records = []
    for e in e1g["evaluations"]:
        key = e["key"]
        for kind, (profile_id, summary) in config["profiles"][key].items():
            records.append({"score": key, "benchmark": e["benchmark"], "kind": kind, "profile": profile_id,
                            "summary": summary, "replay": e["replay"], "units": get_profile(profile_id).units,
                            "tol_m": config["tol"].get(key), "offsets_m": json.dumps(config["offsets"].get(key),
                                                                                    sort_keys=True),
                            "params": json.dumps(e["params"], sort_keys=True), "construct": e["construct"]})
    return pd.DataFrame.from_records(records)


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
    e1g, base_config, config = load(config_path)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    block = base_config["trials"]
    trial_ids = list(range(block["main_id_start"], block["main_id_stop_inclusive"] + 1))
    tasks = [(base_config, config, scenario_id, trial)
             for scenario_id in base_config["position_branch"]["scenarios"] for trial in trial_ids]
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
    rows = rows.sort_values(CASE_KEYS, kind="mergesort")
    failures = pd.DataFrame([f for result in results for f in result["failures"]])
    gzip = {"method": "gzip", "mtime": 0}
    rows.to_csv(output / "rows.csv.gz", index=False, float_format="%.17g", compression=gzip)
    failures.to_csv(output / "failures.csv.gz", index=False, float_format="%.17g", compression=gzip)
    saved = pd.read_csv(output / "rows.csv.gz", keep_default_na=True, float_precision="round_trip", low_memory=False)
    saved_failures = pd.read_csv(output / "failures.csv.gz", float_precision="round_trip")
    checks = run_checks(base_config, saved, saved_failures)
    driver.write_json(output / "checks.json", checks)
    tables = {"evaluations.csv": evaluation_table(e1g, config), "success_summary.csv": success_summary(saved, config),
              "navtime_summary.csv": navtime_summary(saved),
              "motion_efficiency_summary.csv": motion_efficiency_summary(saved),
              "srpb_rate_invariance.csv": srpb_rate_invariance(saved), "failure_accounting.csv": failure_accounting(saved)}
    for name, table in tables.items():
        table.to_csv(output / name, index=False, float_format="%.17g")
    status_cols = [c for c in saved.columns if c.endswith("__status")]
    manifest = {
        "schema_version": 1,
        "task": "E1-G",
        "protocol": e1g["protocol_id"],
        "config": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        "protocol_sha256": driver.sha256(config_path),
        "base_protocol": str(BASE_PROTOCOL.relative_to(ROOT)),
        "base_protocol_sha256": driver.sha256(BASE_PROTOCOL),
        "package_version": __version__,
        "environment": driver.environment(),
        "master_seed": base_config["master_seed"],
        "trial_ids": [trial_ids[0], trial_ids[-1]],
        "goals": list(GOALS),
        "scores": [*GOAL_SCORES, "srpbme"],
        "tolerances_m": config["tol"],
        "offsets_m": config["offsets"],
        "counts": {"unique": int(len(saved)), "nominal": int(saved["nominal_weight"].sum()),
                   "score_goal_evaluations_per_case": len(result_keys())},
        "status_counts": {col.split("__")[0]: saved[col].value_counts().to_dict() for col in status_cols},
        "failure_records": int(len(saved_failures)),
        "checks_passed": all(c["pass"] for c in checks),
        "started_at_utc": started_at,
        "finished_at_utc": driver.utc_now(),
        "runtime_s": round(runtime, 2),
        "workers": workers,
        "command": " ".join(["scripts/run_e1g.py", *sys.argv[1:]]),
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
