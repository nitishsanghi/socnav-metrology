"""Execute protocol core-v1 stages: build paired observations and evaluate profiles.

Pairing: for one scenario and trial the phase is shared across rates, sigma
values and processes; unit errors are generated once per (scenario, trial,
process, agent) on the 100 Hz base grid and selected at each rate, then scaled
by sigma. Sigma = 0 reuses the clean baseline. Every unique case yields one row;
no row, failure or trace is dropped.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..engine import compute_fast_native
from ..models import AgentTrack, Episode
from ..parallel import resolve_workers
from . import noise, scenarios
from .protocol import PROCESS_NAMES
from .scenarios import RADIUS_M, Scenario

STAGE_BRANCH = {"e1-position": "position_branch", "e1-velocity": "scalar_speed_branch", "e3": "decision_demo"}
STAGE_SCENARIOS = {"e1-position": scenarios.POSITION_SCENARIOS, "e1-velocity": scenarios.SPEED_SCENARIOS,
                   "e3": scenarios.DECISION_SCENARIOS}


@dataclass(frozen=True)
class EvaluationSpec:
    key: str
    profile: str
    params: dict[str, Any]
    summary: str
    target: str
    extras: tuple[str, ...]


def evaluation_specs(config: Mapping[str, Any], stage: str) -> list[EvaluationSpec]:
    block = config[STAGE_BRANCH[stage]]
    specs = []
    for item in block["evaluations"]:
        target = item.get("target", "analytic_min_clearance" if stage == "e3" else "none")
        specs.append(EvaluationSpec(item["key"], item["profile"], dict(item["params"]), item["summary"], target,
                                    tuple(item.get("extra", ()))))
    return specs


def _process_names(config: Mapping[str, Any], stage: str) -> list[str]:
    block = config[STAGE_BRANCH[stage]]
    codes = [p["code"] if isinstance(p, Mapping) else int(p) for p in block["processes"]]
    return [PROCESS_NAMES[code] for code in codes]


def _sigmas(config: Mapping[str, Any], stage: str) -> list[float]:
    block = config[STAGE_BRANCH[stage]]
    return [float(s) for s in block.get("sigma_m_per_axis", block.get("sigma_mps", []))]


def _branch_code(stage: str) -> int:
    return noise.BRANCH_CODES["scalar_speed" if stage == "e1-velocity" else "position"]


def sha256_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Clean channels and analytic targets
# ---------------------------------------------------------------------------


@dataclass
class CleanChannels:
    t_ns: np.ndarray
    robot_xy: np.ndarray
    robot_yaw: np.ndarray
    person_xy: np.ndarray | None
    person_yaw: np.ndarray | None
    speed: np.ndarray | None
    goal_xy: np.ndarray
    goal_yaw: float


def clean_channels(scenario: Scenario, t_ns: np.ndarray) -> CleanChannels:
    t = scenarios.seconds(t_ns)
    robot_xy = scenario.robot.position(t)
    robot_yaw = scenarios.heading(scenario.robot, t)
    person_xy = person_yaw = None
    if scenario.person is not None:
        person_xy = scenario.person.position(t)
        person_yaw = scenarios.heading(scenario.person, t)
    speed = scenario.supplied_speed(t) if scenario.supplied_speed is not None else None
    return CleanChannels(t_ns, robot_xy, robot_yaw, person_xy, person_yaw, speed,
                         robot_xy[-1].copy(), float(robot_yaw[-1]))


def build_episode(case_id: str, clean: CleanChannels, robot_xy: np.ndarray, person_xy: np.ndarray | None,
                  speed: np.ndarray | None) -> Episode:
    robot = AgentTrack(
        agent_id="robot", role="robot", timestamps_ns=clean.t_ns, xy_m=robot_xy, yaw_rad=clean.robot_yaw,
        linear_vel_mps=speed, radius_m=RADIUS_M, goal_xy_m=clean.goal_xy, goal_yaw_rad=clean.goal_yaw,
        channel_provenance={"xy_m": "analytic+injected", "linear_vel_mps": "analytic+injected"},
    )
    humans: tuple[AgentTrack, ...] = ()
    if person_xy is not None:
        humans = (AgentTrack(agent_id="person", role="human", timestamps_ns=clean.t_ns, xy_m=person_xy,
                             yaw_rad=clean.person_yaw, radius_m=RADIUS_M),)
    return Episode(case_id, robot, humans)


def hunav_legacy_prediction(scenario_id: str, t_ns: np.ndarray, step_ns: int) -> float:
    """Closed-form HuNav avg_overacceleration for V01-V03 (independent of the port)."""

    h = step_ns / 1e9
    n = len(t_ns)
    t = scenarios.seconds(t_ns)
    if scenario_id == "V01":
        return (n - 1) * (0.1 / h) / n
    if scenario_id == "V02":
        return float(np.sum(0.01 * (2.0 * t[:-1] + h) / h) / n)
    if scenario_id == "V03":
        return 0.0
    raise ValueError(scenario_id)


def target_values(scenario: Scenario, t_ns: np.ndarray, step_ns: int, window: dict[str, float]) -> dict[str, Any]:
    h = step_ns / 1e9
    targets: dict[str, Any] = {"none": None}
    if len(t_ns) >= 4:
        mid = scenarios.seconds(t_ns[:-3]) + 1.5 * h
        jerk = scenario.robot.jerk(mid)
        targets["physical_jerk_rms_at_stencil_midpoints"] = float(np.sqrt(np.mean(np.sum(jerk**2, axis=1))))
    targets["continuous_ratio"] = window["arc"] / window["chord"]
    targets["continuous_ratio_plus_legacy_epsilon"] = (window["arc"] + 1e-5) / window["chord"]
    if scenario.analytic_min_centre_distance_m is not None:
        targets["analytic_min_clearance"] = scenario.analytic_min_centre_distance_m - 2.0 * RADIUS_M
    if scenario.branch == "scalar_speed":
        targets["legacy_formula_prediction"] = hunav_legacy_prediction(scenario.scenario_id, t_ns, step_ns)
    return targets


_WINDOW_CACHE: dict[tuple[int, int], dict[str, float]] = {}


def window_geometry(scenario: Scenario, phase: int) -> dict[str, float]:
    """Arc length and chord of the robot's window; shared by scenarios with the same robot motion."""

    key = (id(scenario.robot), int(phase))
    cached = _WINDOW_CACHE.get(key)
    if cached is not None and cached["_robot"] is scenario.robot:
        return {"arc": cached["arc"], "chord": cached["chord"]}
    t0 = phase / 1e9
    t1 = (phase + noise.WINDOW_NS) / 1e9
    start, end = scenario.robot.position(np.asarray([t0, t1]))
    result = {"arc": scenarios.arc_length(scenario.robot, t0, t1), "chord": float(np.hypot(*(end - start)))}
    if len(_WINDOW_CACHE) > 4096:
        _WINDOW_CACHE.clear()
    _WINDOW_CACHE[key] = {**result, "_robot": scenario.robot}
    return result


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class Evaluated:
    status: str
    value: float | None
    native: Any
    diagnostics: tuple[str, ...]


def evaluate(episode: Episode, spec: EvaluationSpec, validation_cache: dict | None = None) -> Evaluated:
    status, output, diagnostics = compute_fast_native(episode, spec.profile, spec.params,
                                                      validation_cache=validation_cache)
    codes = tuple(d.code for d in diagnostics)
    if output is None or status != "ok":
        return Evaluated(status, None, None, codes)
    value = output.summaries.get(spec.summary)
    if value is None:
        return Evaluated("undefined", None, output.native, (*codes, f"summary_{spec.summary}_undefined"))
    value = float(value)
    if not math.isfinite(value):
        return Evaluated("nonfinite_output", None, output.native, (*codes, f"summary_{spec.summary}_nonfinite"))
    return Evaluated("ok", value, output.native, codes)


def category(value: float | None, threshold: float, tolerance: float) -> str:
    if value is None:
        return "failed"
    if value < threshold - tolerance:
        return "below"
    if value > threshold + tolerance:
        return "above"
    return "boundary"


def _extras(spec: EvaluationSpec, clean: Evaluated, observed: Evaluated, sigma: float, process: str,
            step_ns: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    h = step_ns / 1e9
    tau = noise.PROCESS_TAU_S.get(process)
    r = 0.0 if tau is None else math.exp(-h / tau)
    for extra in spec.extras:
        if extra == "jerk_vector_error_ms":
            value = None
            if clean.native is not None and observed.native is not None and len(clean.native):
                diff = np.asarray(observed.native) - np.asarray(clean.native)
                value = float(np.mean(np.sum(diff**2, axis=1)))
            output[f"{spec.key}__jerk_vector_error_ms"] = value
            output[f"{spec.key}__jerk_vector_error_ms_pred"] = (
                2.0 * noise.predicted_difference_variance(3, sigma, r, h) if sigma > 0 else 0.0)
        elif extra == "signed_step_error_ms":
            value = None
            if clean.native is not None and observed.native is not None and len(clean.native[1]) > 1:
                diff = np.asarray(observed.native[1][1:]) - np.asarray(clean.native[1][1:])
                value = float(np.mean(diff**2))
            output[f"{spec.key}__signed_step_error_ms"] = value
            output[f"{spec.key}__signed_step_error_ms_pred"] = (
                sigma**2 * (2.0 - 2.0 * r) / h**4 if sigma > 0 else 0.0)
        else:
            raise ValueError(f"unknown extra {extra!r}")
    return output


def _native_for_trace(native: Any) -> Any:
    if isinstance(native, np.ndarray):
        return native.tolist()
    if isinstance(native, Mapping):
        return {k: _native_for_trace(v) for k, v in native.items()}
    if isinstance(native, (list, tuple)):
        return [_native_for_trace(v) for v in native]
    if isinstance(native, (np.floating, float)):
        value = float(native)
        return value if math.isfinite(value) else repr(value)
    return native


# ---------------------------------------------------------------------------
# One (scenario, trial) task: all rates x sigma x processes
# ---------------------------------------------------------------------------


def run_scenario_trial(config: Mapping[str, Any], stage: str, scenario_id: str, trial_id: int,
                       trace_trial: int) -> dict[str, Any]:
    scenario = STAGE_SCENARIOS[stage][scenario_id]
    specs = evaluation_specs(config, stage)
    sigmas = _sigmas(config, stage)
    processes = _process_names(config, stage)
    branch_code = _branch_code(stage)
    rng_code = scenario.rng_scenario_code
    phase = noise.phase_ns(rng_code, trial_id)
    window = window_geometry(scenario, phase)
    demo = config["decision_demo"]

    agents = ["robot"] if stage == "e1-velocity" else ["robot", "person"]
    n_axes = 1 if stage == "e1-velocity" else 2
    units = {
        process: {agent: noise.unit_process(branch_code, rng_code, trial_id, process, noise.AGENT_CODES[agent], n_axes)
                  for agent in agents}
        for process in processes
    }

    rows: list[dict[str, Any]] = []
    traces: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    for rate_index, (rate, step_ns) in enumerate(zip(config["sampling"]["rates_hz"], config["sampling"]["intervals_ns"],
                                                     strict=True)):
        t_ns = noise.time_grid_ns(phase, step_ns)
        clean = clean_channels(scenario, t_ns)
        targets = target_values(scenario, t_ns, step_ns, window)
        base = noise.base_indices(step_ns)
        clean_episode = build_episode(f"{scenario_id}-{trial_id}-{rate}-clean", clean, clean.robot_xy,
                                      clean.person_xy, clean.speed)
        clean_cache: dict = {}
        clean_results = {spec.key: evaluate(clean_episode, spec, clean_cache) for spec in specs}
        conditions = [(0.0, "none")] + [(s, p) for s in sigmas if s > 0 for p in processes]
        for sigma, process in conditions:
            if sigma == 0.0:
                robot_xy, person_xy, speed = clean.robot_xy, clean.person_xy, clean.speed
                observed_results = clean_results
                episode = clean_episode
            else:
                if stage == "e1-velocity":
                    robot_xy, person_xy = clean.robot_xy, clean.person_xy
                    speed = clean.speed + sigma * units[process]["robot"][base, 0]
                else:
                    robot_xy = clean.robot_xy + sigma * units[process]["robot"][base]
                    person_xy = clean.person_xy + sigma * units[process]["person"][base]
                    speed = clean.speed
                episode = build_episode(f"{scenario_id}-{trial_id}-{rate}-{sigma}-{process}", clean, robot_xy,
                                        person_xy, speed)
                observed_cache: dict = {}
                observed_results = {spec.key: evaluate(episode, spec, observed_cache) for spec in specs}
            row: dict[str, Any] = {
                "stage": stage,
                "scenario_id": scenario_id,
                "rng_scenario_code": rng_code,
                "trial_id": trial_id,
                "rate_hz": rate,
                "step_ns": step_ns,
                "n_samples": len(t_ns),
                "first_ns": int(t_ns[0]),
                "last_ns": int(t_ns[-1]),
                "phase_ns": phase,
                "sigma": sigma,
                "process": process,
                "nominal_weight": 3 if sigma == 0.0 else 1,
                "observed_sha256": sha256_arrays(robot_xy, *(a for a in (person_xy, speed) if a is not None)),
            }
            if speed is not None:
                row["negative_speed_observations"] = int(np.sum(np.asarray(speed) < 0.0))
            failed = False
            for spec in specs:
                c, o = clean_results[spec.key], observed_results[spec.key]
                target = targets.get(spec.target)
                row[f"{spec.key}__status"] = o.status
                row[f"{spec.key}__clean_status"] = c.status
                row[f"{spec.key}__clean"] = c.value
                row[f"{spec.key}__observed"] = o.value
                row[f"{spec.key}__obs_error"] = (o.value - c.value) if (o.value is not None and c.value is not None) else None
                row[f"{spec.key}__target"] = target
                row[f"{spec.key}__sampling_error"] = (c.value - target) if (c.value is not None and target is not None) else None
                row.update(_extras(spec, c, o, sigma, process, step_ns))
                if stage == "e3":
                    analytic = category(targets["analytic_min_clearance"], demo["threshold_m"], demo["boundary_tolerance_m"])
                    observed_category = category(o.value if o.status == "ok" else None, demo["threshold_m"],
                                                 demo["boundary_tolerance_m"])
                    row["analytic_category"] = analytic
                    row[f"{spec.key}__category"] = observed_category
                    row[f"{spec.key}__margin_m"] = (o.value - demo["threshold_m"]) if o.value is not None else None
                    if observed_category == "failed":
                        outcome = "failed"
                    elif analytic == "boundary":
                        outcome = f"boundary_control_{observed_category}"
                    elif observed_category == analytic:
                        outcome = "match"
                    elif observed_category == "boundary":
                        outcome = "boundary"
                    else:
                        outcome = "opposite"
                    row[f"{spec.key}__outcome"] = outcome
                if o.status != "ok" or c.status != "ok":
                    failed = True
                    row[f"{spec.key}__diagnostics"] = "|".join(o.diagnostics + c.diagnostics)
            rows.append(row)
            if failed or trial_id == trace_trial:
                key = f"{scenario_id}|{process}|{sigma}|{rate}|{trial_id}"
                traces[key] = {
                    "t_ns": t_ns,
                    "robot_xy": np.asarray(robot_xy),
                    **({"person_xy": np.asarray(person_xy)} if person_xy is not None else {}),
                    **({"speed": np.asarray(speed)} if speed is not None else {}),
                    "native": {spec.key: _native_for_trace(observed_results[spec.key].native) for spec in specs},
                    "clean_native": {spec.key: _native_for_trace(clean_results[spec.key].native) for spec in specs},
                }
            if failed:
                failures.append({k: row[k] for k in ("scenario_id", "trial_id", "rate_hz", "sigma", "process",
                                                    "phase_ns", "observed_sha256")}
                                | {k: v for k, v in row.items() if k.endswith("__status") or k.endswith("__diagnostics")})
    return {"rows": rows, "traces": traces, "failures": failures}


def _task(args: tuple[Mapping[str, Any], str, str, int, int]) -> dict[str, Any]:
    return run_scenario_trial(*args)


def run_stage(config: Mapping[str, Any], stage: str, trial_ids: list[int], *, workers: int | None = None) -> dict[str, Any]:
    """Run one stage; rows are gathered in task order, so output does not depend on ``workers``."""

    scenario_ids = list(config[STAGE_BRANCH[stage]].get("scenarios", config[STAGE_BRANCH[stage]].get("cases")))
    trace_trial = min(trial_ids)
    tasks = [(config, stage, scenario_id, trial, trace_trial) for scenario_id in scenario_ids for trial in trial_ids]
    workers = resolve_workers(len(tasks), workers)
    results: list[dict[str, Any]] = []
    if workers <= 1:
        results = [_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_task, tasks, chunksize=1))
    rows = [row for result in results for row in result["rows"]]
    traces = {key: value for result in results for key, value in result["traces"].items()}
    failures = [failure for result in results for failure in result["failures"]]
    return {"rows": rows, "traces": traces, "failures": failures}
