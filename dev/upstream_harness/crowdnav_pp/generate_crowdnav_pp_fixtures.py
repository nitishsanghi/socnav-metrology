#!/usr/bin/env python3
"""Generate CrowdNav++ golden fixtures by executing pinned upstream code.

Dev-only. Does not import socnav_metrology. Executes, at
Shuijing725/CrowdNav_Prediction_AttnGraph commit
390773137be04ed14e27620dc5fd7c5e1a5b1f62 (see crowdnav_pp_upstream.py for the
exact list), the test-phase episode scoring: CrowdSimVarNum.calc_human_future_traj
and CrowdSimVarNum.calc_reward per step, CrowdSim visibility, the
CrowdSim.configure parameter assignments, and rl/evaluation.evaluate with the
DummyVecEnv/VecPyTorch methods test.py uses, on recorded episodes replayed by a
stand-in environment.

One evaluate() run per case (test_size = number of recorded episodes). The
native outputs are split into five per-metric golden files:
  crowdnav_pp_episode_outcome, crowdnav_pp_navigation_time,
  crowdnav_pp_intrusion_ratio, crowdnav_pp_social_distance_during_intrusions,
  crowdnav_pp_path_length.

Usage:
  python dev/upstream_harness/crowdnav_pp/generate_crowdnav_pp_fixtures.py \
      --crowdnav-pp-root /path/to/CrowdNav_Prediction_AttnGraph --output-dir fixtures
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from harness_common import (  # noqa: E402
    DELTA,
    encode_float,
    generator_record,
    person_p01,
    person_p02,
    person_p03,
    robot_p01,
    robot_p05,
    sha256_file,
    utc_now,
)
import crowdnav_pp_upstream as cpp  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PROFILES = {
    "crowdnav_pp_episode_outcome": "crowdnav_pp.episode_outcome@390773137be0:contract1",
    "crowdnav_pp_navigation_time": "crowdnav_pp.navigation_time@390773137be0:contract1",
    "crowdnav_pp_intrusion_ratio": "crowdnav_pp.intrusion_ratio@390773137be0:contract1",
    "crowdnav_pp_social_distance_during_intrusions":
        "crowdnav_pp.social_distance_during_intrusions@390773137be0:contract1",
    "crowdnav_pp_path_length": "crowdnav_pp.path_length@390773137be0:contract1",
}


# ---------------------------------------------------------------------------
# Dev-only analytic motions (P04 and the P05 person are not in harness_common;
# formulas follow socnav_metrology.experiments.scenarios).
# ---------------------------------------------------------------------------


def robot_p04(t: float) -> tuple[float, float]:
    if t <= 2.0:
        x = 1.2 * t
    elif t >= 4.0:
        x = 3.6
    else:
        z = (t - 2.0) / 2.0
        x = 2.4 + 2.4 * (z - 2.5 * z**4 + 3.0 * z**5 - z**6)
    return (x, 2.0)


def person_p04(t: float) -> tuple[float, float]:
    return (4.4, 2.0 + 1.2 * (t - 5.0))


def person_p05(t: float) -> tuple[float, float]:
    return (2.2, 4.0)


SCENARIOS: dict[str, tuple[Callable[[float], tuple[float, float]], Callable[[float], tuple[float, float]],
                           tuple[float, float], float]] = {
    # id: (robot, person, goal, robot window end s)
    "p01": (robot_p01, person_p01, robot_p01(8.0), 8.5),
    "p02": (robot_p01, person_p02, robot_p01(8.0), 8.5),
    "p03": (robot_p01, person_p03, robot_p01(8.0), 8.5),
    "p04": (robot_p04, person_p04, robot_p01(8.0), 9.5),  # goal never reached: timeout
    "p05": (robot_p05, person_p05, robot_p05(8.0), 8.5),
}
HUMAN_EXTRA_S = 2.5  # human tracks extend past the robot window (largest horizon here is 2.0 s)
RATES = {  # label: (step ns, config.data.pred_timestep used)
    "2p5hz": (400_000_000, 0.4),   # pred_timestep = time_step -> pred_interval 1
    "4hz": (250_000_000, 0.25),    # native grid: pred_interval 1
    "10hz": (100_000_000, 0.25),   # native pred_timestep: 0.25 // 0.1 = 2.0 -> pred_interval 2
    "100hz": (10_000_000, 0.25),   # native pred_timestep: 0.25 // 0.01 = 24.0 -> pred_interval 24
}


def sample(fn: Callable[[float], tuple[float, float]], step_ns: int, end_s: float) -> np.ndarray:
    count = int(round(end_s * 1e9)) // step_ns + 1
    return np.asarray([fn(k * step_ns / 1e9) for k in range(count)], dtype=np.float64).reshape((-1, 2))


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def enc(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return encode_float(float(value))
    if isinstance(value, np.ndarray):
        return enc(value.tolist())
    if isinstance(value, (list, tuple)):
        return [enc(item) for item in value]
    if isinstance(value, dict):
        return {str(key): enc(item) for key, item in value.items()}
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"cannot encode {type(value)!r}")


def type_name(value: Any) -> str:
    if isinstance(value, np.generic):
        return f"numpy.{type(value).__name__}"
    return type(value).__name__


_LEAF_LIST = re.compile(r"\[\s*((?:-?[0-9][0-9.eE+-]*|null|true|false)(?:,\s*(?:-?[0-9][0-9.eE+-]*|null|true|false))*)\s*\]")


_LIST_OF_LEAF_LISTS = re.compile(r"\[\s*(\[[^\[\]\n]*\](?:,\s*\[[^\[\]\n]*\])*)\s*\]")


def compact_json(document: dict[str, Any]) -> str:
    """Indented JSON with numeric leaf lists (and lists of them, e.g. (N,2) positions) on one line."""

    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    text = _LEAF_LIST.sub(lambda m: "[" + ", ".join(p.strip() for p in m.group(1).split(",")) + "]", text)
    text = _LIST_OF_LEAF_LISTS.sub(lambda m: "[" + re.sub(r"\],\s*\[", "], [", m.group(1)) + "]", text)
    return text + "\n"


# ---------------------------------------------------------------------------
# Case construction and execution
# ---------------------------------------------------------------------------


class Case:
    def __init__(self, case_id: str, purpose: str, domain: str, step_ns: int, episodes: list[dict[str, Any]],
                 params: dict[str, Any], scenario: dict[str, Any] | None = None):
        self.case_id = case_id
        self.purpose = purpose
        self.domain = domain  # declared domain; may be overridden by observed window exhaustion
        self.step_ns = step_ns
        self.episodes = episodes
        self.params = params
        self.scenario = scenario or {}


def episode(robot_xy: np.ndarray, goal: tuple[float, float], humans: list[tuple[str, np.ndarray, float]],
            phantom: tuple[float, float] | None = None) -> dict[str, Any]:
    return {"robot_xy": np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2)), "goal": goal,
            "humans": humans, "phantom": phantom}


def default_params(time_step: float, **overrides: Any) -> dict[str, Any]:
    params = {"time_step": time_step, "time_limit": 50, "robot_radius": 0.3, "humans_config_radius": 0.3,
              "predict_steps": 5, "pred_timestep": 0.25, "sensor_range": 5.0, "robot_fov": 2.0,
              "humans_fov": 2.0, "discomfort_dist": 0.25, "kinematics": "holonomic"}
    params.update(overrides)
    return params


def input_record(case: Case) -> dict[str, Any]:
    params = case.params
    eps = []
    for ep in case.episodes:
        eps.append({
            "robot": {"xy_m": enc(ep["robot_xy"]), "radius_m": params["robot_radius"],
                      "goal_xy_m": enc(list(ep["goal"]))},
            "humans": [{"id": hid, "radius_m": radius, "xy_m": enc(xy)} for hid, xy, radius in ep["humans"]],
            "phantom_reset_robot_xy_m": None if ep["phantom"] is None else enc(list(ep["phantom"])),
        })
    return {
        "time_step_s": params["time_step"],
        "sample_step_ns": case.step_ns,
        "episodes": eps,
        "params": {
            "time_limit_s": params["time_limit"],
            "robot_radius_m": params["robot_radius"],
            "humans_config_radius_m": params["humans_config_radius"],
            "predict_steps": params["predict_steps"],
            "pred_timestep_s": params["pred_timestep"],
            "sensor_range_m": params["sensor_range"],
            "robot_fov_factor": params["robot_fov"],
            "humans_fov_factor": params["humans_fov"],
            "discomfort_dist_m": params["discomfort_dist"],
            "kinematics": params["kinematics"],
        },
        "scenario": case.scenario,
        "alignment": "robot sample j and human sample j share time j*time_step; human tracks may extend beyond "
                     "the robot track to supply ground-truth future positions",
    }


def _reported_expressions(api: cpp.Upstream) -> list[str]:
    """Source of the seven arguments of the evaluate() summary log format call (lines 153-154)."""

    source = (api.root / cpp.FILES["evaluation"][0]).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format"
                and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str)
                and node.func.value.value.startswith("Testing success rate")):
            return [ast.unparse(arg) for arg in node.args]
    raise RuntimeError("evaluate() summary format call not found")


REPORTED_NAMES = ["success_rate", "collision_rate", "timeout_rate", "nav_time", "path_length",
                  "intrusion_ratio", "social_distance"]


def execute_case(api: cpp.Upstream, case: Case, expressions: list[str]) -> dict[str, Any]:
    params = case.params
    config = cpp.make_config(time_step=params["time_step"], time_limit=params["time_limit"],
                             robot_radius=params["robot_radius"], humans_radius=params["humans_config_radius"],
                             predict_steps=params["predict_steps"], pred_timestep=params["pred_timestep"],
                             sensor_range=params["sensor_range"], robot_fov=params["robot_fov"],
                             humans_fov=params["humans_fov"], discomfort_dist=params["discomfort_dist"],
                             kinematics=params["kinematics"])
    specs = []
    for ep in case.episodes:
        humans = ep["humans"]
        if humans:
            humans_xy = np.stack([np.asarray(xy, dtype=np.float64) for _, xy, _ in humans])
        else:
            humans_xy = np.zeros((0, len(ep["robot_xy"]) + 20, 2))
        specs.append(cpp.EpisodeSpec(robot_xy=ep["robot_xy"], goal_xy=ep["goal"], humans_xy=humans_xy,
                                     humans_radius=[radius for _, _, radius in humans],
                                     phantom_reset_robot_xy=ep["phantom"]))
    result = cpp.run_evaluation(api, config, specs)
    configured = {"pred_interval": result.pred_interval, "buffer_len": result.buffer_len,
                  "time_limit": result.config_values["time_limit"], "robot_fov": result.config_values["robot_fov"]}
    steps = [[{**step, "min_dist": step["min_dist"]} for step in log] for log in result.step_log]
    record: dict[str, Any] = {"configured": configured, "warnings": result.warnings, "steps": steps,
                              "reset_log": result.reset_log}
    if result.exception is not None:
        record["exception"] = result.exception
        record["steps_before_exception"] = sum(len(log) for log in steps)
        return record
    loc = result.locals
    assert loc is not None, "evaluate() did not reach eval_envs.close()"
    reported = {}
    extra_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name, expression in zip(REPORTED_NAMES, expressions, strict=True):
            reported[name] = eval(compile(expression, "evaluation.py:153-154", "eval"), {"np": np}, loc)  # noqa: S307
        extra_warnings = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    record.update({
        "locals": {key: loc[key] for key in (
            "success", "collision", "timeout", "success_times", "collision_times", "timeout_times",
            "too_close_ratios", "min_dist", "all_path_len", "collision_cases", "timeout_cases", "stepCounter",
            "too_close", "path_len", "success_rate", "collision_rate", "timeout_rate", "avg_nav_time", "time_limit")},
        "reported_values": reported,
        "reported_expression_warnings": extra_warnings,
        "log_messages": result.log_messages,
    })
    return record


def outcome_of(steps: list[dict[str, Any]]) -> str:
    return steps[-1]["info"]


def per_episode(record: dict[str, Any], index: int, time_limit: float) -> dict[str, Any]:
    steps = record["steps"][index]
    loc = record["locals"]
    outcome = outcome_of(steps)
    labels = {"ReachGoal": "success", "Collision": "collision", "Timeout": "timeout"}
    danger = [step for step in steps if step["info"] == "Danger"]
    exhausted_nonterminal = [step["sample_index"] for step in steps[:-1] if step["future_window_exhausted"]]
    terminal_exhausted = bool(steps[-1]["future_window_exhausted"])
    return {
        "outcome": outcome,
        "label": labels[outcome],
        "terminal_step_index": steps[-1]["sample_index"],
        "step_count": len(steps),
        "terminal_global_time": steps[-1]["global_time"],
        "per_step_intrusion": [step["info"] == "Danger" for step in steps],
        "intrusion_steps": float(len(danger)),
        "min_dists": [step["min_dist"] for step in danger],
        "exhausted_nonterminal": exhausted_nonterminal,
        "terminal_exhausted": terminal_exhausted,
        "invisible_steps": [step["sample_index"] for step in steps if not all(step["visibility"])],
    }


def split_expected(case: Case, record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-metric expected records (values from the executed run only)."""

    common = {"configured": enc(record["configured"])}
    if "exception" in record:
        base = {"kind": "exception", **record["exception"], "warnings": record["warnings"],
                "steps_executed_before_exception": record["steps_before_exception"],
                "per_step_info_before_exception": [[s["info"] for s in log] for log in record["steps"]], **common}
        return {slug: dict(base) for slug in PROFILES}
    loc = record["locals"]
    n = len(case.episodes)
    eps = [per_episode(record, i, case.params["time_limit"]) for i in range(n)]
    # Cross-checks between the replay step log and evaluate()'s own locals.
    assert loc["success"] + loc["collision"] + loc["timeout"] == n
    assert sum(1 for e in eps if e["label"] == "success") == loc["success"]
    assert [e["intrusion_steps"] / e["step_count"] * 100 for e in eps] == loc["too_close_ratios"]
    assert [d for e in eps for d in e["min_dists"]] == loc["min_dist"]
    assert [r["kind"] for r in record["reset_log"]] == ["episode", "phantom"] * n
    notes = {
        "future_window_exhausted_nonterminal_steps": [e["exhausted_nonterminal"] for e in eps],
        "future_window_exhausted_at_terminal_step": [e["terminal_exhausted"] for e in eps],
        "steps_with_invisible_humans": [e["invisible_steps"] for e in eps],
    }
    success_iter = iter(loc["success_times"])
    collision_iter = iter(loc["collision_times"])
    timeout_iter = iter(loc["timeout_times"])
    recorded_times = []
    for e in eps:
        source = {"success": success_iter, "collision": collision_iter, "timeout": timeout_iter}[e["label"]]
        recorded_times.append(next(source))
    warnings_all = sorted(set(record["warnings"]) | set(record["reported_expression_warnings"]))

    def wrap(value: Any, native: dict[str, Any]) -> dict[str, Any]:
        return {"kind": "value", "value": enc(value), "native": native, "warnings": warnings_all,
                "notes": enc(notes), **common}

    single = n == 1
    out: dict[str, dict[str, Any]] = {}
    outcome_values = [{
        "outcome": e["outcome"], "success": e["label"] == "success", "collision": e["label"] == "collision",
        "timeout": e["label"] == "timeout", "terminal_step_index": e["terminal_step_index"],
        "step_count": e["step_count"],
        "collision_step_index": e["terminal_step_index"] if e["label"] == "collision" else None,
    } for e in eps]
    if single:
        out["crowdnav_pp_episode_outcome"] = wrap(outcome_values[0], {"source": "info class of the terminal step; "
                                                  "evaluate() success/collision/timeout counters"})
    else:
        out["crowdnav_pp_episode_outcome"] = wrap(
            {"per_episode": outcome_values, "success_rate": loc["success_rate"],
             "collision_rate": loc["collision_rate"], "timeout_rate": loc["timeout_rate"],
             "collision_cases": loc["collision_cases"], "timeout_cases": loc["timeout_cases"]},
            {"rates": type_name(loc["success_rate"])})
    nav_values = [{
        "outcome": e["outcome"],
        "nav_time_s": recorded_times[i] if e["label"] == "success" else None,
        "recorded_time_s": recorded_times[i],
        "terminal_global_time_s": e["terminal_global_time"],
    } for i, e in enumerate(eps)]
    nav_native = {"recorded_time_types": [type_name(t) for t in recorded_times]}
    if single:
        out["crowdnav_pp_navigation_time"] = wrap(nav_values[0], nav_native)
    else:
        out["crowdnav_pp_navigation_time"] = wrap({"per_episode": nav_values, "avg_nav_time_s": loc["avg_nav_time"]},
                                                  {**nav_native, "avg_nav_time": type_name(loc["avg_nav_time"])})
    ratio_values = [{
        "per_step_intrusion": e["per_step_intrusion"], "intrusion_steps": e["intrusion_steps"],
        "step_count": e["step_count"], "intrusion_ratio_percent": loc["too_close_ratios"][i],
    } for i, e in enumerate(eps)]
    ratio_native = {"intrusion_ratio_percent": type_name(loc["too_close_ratios"][0])}
    if single:
        out["crowdnav_pp_intrusion_ratio"] = wrap(ratio_values[0], ratio_native)
    else:
        out["crowdnav_pp_intrusion_ratio"] = wrap(
            {"per_episode": ratio_values, "mean_intrusion_ratio_percent": record["reported_values"]["intrusion_ratio"]},
            ratio_native)
    sd_values = []
    for e in eps:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean = np.mean(e["min_dists"])  # evaluation.py:154 np.mean(min_dist) on this episode's list
        sd_values.append({"per_intrusion_min_centre_distance_m": e["min_dists"], "mean_m": mean})
    sd_native = {"elements": sorted({type_name(d) for e in eps for d in e["min_dists"]}),
                 "mean": type_name(sd_values[0]["mean_m"])}
    if single:
        assert (math.isnan(sd_values[0]["mean_m"]) and math.isnan(record["reported_values"]["social_distance"])) or \
            sd_values[0]["mean_m"] == record["reported_values"]["social_distance"]
        out["crowdnav_pp_social_distance_during_intrusions"] = wrap(sd_values[0], sd_native)
    else:
        out["crowdnav_pp_social_distance_during_intrusions"] = wrap(
            {"per_episode": sd_values, "pooled_min_dist": loc["min_dist"],
             "pooled_mean_m": record["reported_values"]["social_distance"]}, sd_native)
    path_values = [{"path_length_m": loc["all_path_len"][i],
                    "phantom_reset_robot_xy_m": None if case.episodes[i]["phantom"] is None
                    else list(case.episodes[i]["phantom"])} for i in range(n)]
    path_native = {"path_length": type_name(loc["all_path_len"][0]), "numpy_version": np.__version__}
    if single:
        out["crowdnav_pp_path_length"] = wrap(path_values[0], path_native)
    else:
        out["crowdnav_pp_path_length"] = wrap(
            {"per_episode": path_values, "mean_path_length_m": record["reported_values"]["path_length"]},
            {**path_native, "mean": type_name(record["reported_values"]["path_length"])})
    # Reporting layer (all metrics): evaluate()'s formatted summary line.
    for slug in out:
        out[slug]["reporting_layer"] = {"log_messages": record["log_messages"],
                                        "reported_values_unrounded": enc(record["reported_values"])}
    return out


def observed_domain(case: Case, record: dict[str, Any]) -> str:
    if "exception" in record:
        return "outside_release_domain"
    if any(step["future_window_exhausted"] for log in record["steps"] for step in log[:-1]):
        return "outside_release_domain"
    return case.domain


# ---------------------------------------------------------------------------
# Case list
# ---------------------------------------------------------------------------


def encounter_cases() -> list[Case]:
    cases = []
    for rate, (step_ns, pred_timestep) in RATES.items():
        dt = step_ns / 1e9
        for sid, (robot_fn, person_fn, goal, robot_end) in SCENARIOS.items():
            if rate == "100hz" and sid in ("p02", "p03"):
                continue  # same robot motion as p01; kept at the other rates to bound fixture size
            robot_xy = sample(robot_fn, step_ns, robot_end)
            person_xy = sample(person_fn, step_ns, robot_end + HUMAN_EXTRA_S)
            outcome = "timeout" if sid == "p04" else "success"
            cases.append(Case(
                f"{sid}_{rate}", f"{sid.upper()} analytic encounter sampled at {rate}; goal "
                f"{'never reached (timeout at global_time >= 9 s)' if outcome == 'timeout' else 'at robot position t=8 s'}",
                "advertised", step_ns, [episode(robot_xy, goal, [("person", person_xy, 0.3)])],
                default_params(dt, time_limit=10, pred_timestep=pred_timestep),
                {"scenario": sid.upper(), "rate": rate, "robot_window_s": [0.0, robot_end],
                 "human_window_s": [0.0, robot_end + HUMAN_EXTRA_S]}))
    # Native default pred_timestep at 2.5 Hz: pred_interval = int(0.25 // 0.4) = 0.
    robot_fn, person_fn, goal, robot_end = SCENARIOS["p01"]
    cases.append(Case(
        "p01_2p5hz_default_pred_timestep", "config.data.pred_timestep=0.25 with time_step 0.4: pred_interval 0",
        "outside_release_domain", 400_000_000,
        [episode(sample(robot_fn, 400_000_000, robot_end), goal,
                 [("person", sample(person_fn, 400_000_000, robot_end + HUMAN_EXTRA_S), 0.3)])],
        default_params(0.4, time_limit=10, pred_timestep=0.25), {"scenario": "P01", "rate": "2p5hz"}))
    # P01 geometry with other lateral separations.
    for sep, rates in ((0.40, ("2p5hz", "4hz", "10hz", "100hz")), (0.60, ("4hz", "10hz"))):
        for rate in rates:
            step_ns, pred_timestep = RATES[rate]
            dt = step_ns / 1e9
            end = 6.0 if sep < 0.6 else 8.5
            robot_xy = sample(robot_p01, step_ns, end)
            person_xy = sample(lambda t, s=sep: person_p01(t, s), step_ns, 8.5 + HUMAN_EXTRA_S)
            cases.append(Case(
                f"p01geom_sep{int(round(sep * 100)):03d}cm_{rate}",
                f"P01 opposing pass with lateral centre separation {sep} m at {rate}"
                + (" (future-position intrusions, then collision)" if sep < 0.6 else " (touching pass)"),
                "advertised", step_ns, [episode(robot_xy, robot_p01(8.0), [("person", person_xy, 0.3)])],
                default_params(dt, time_limit=10, pred_timestep=pred_timestep),
                {"scenario": "P01 geometry", "separation_m": sep, "rate": rate}))
    return cases


def line(x0: float, y0: float, vx: float, vy: float, step_ns: int, end_s: float,
         stop_x: float | None = None) -> np.ndarray:
    def fn(t: float) -> tuple[float, float]:
        x = x0 + vx * t
        if stop_x is not None:
            x = max(stop_x, x)
        return (x, y0 + vy * t)

    return sample(fn, step_ns, end_s)


def synthetic_cases() -> list[Case]:
    cases = []
    q = 250_000_000
    dt = 0.25
    still = lambda end: line(0.0, 0.0, 0.0, 0.0, q, end)  # noqa: E731
    far_goal = (-10.0, 0.0)
    approach = line(3.0, 0.0, -1.0, 0.0, q, 4.0)  # x = 3 - t
    cases.append(Case(
        "approach_intrusions_then_timeout", "person walks at 1 m/s toward a stationary robot; timeout at "
        "global_time >= 2 s before contact; the timeout step also meets the danger condition (not counted)",
        "advertised", q, [episode(still(3.0), far_goal, [("person", approach, 0.3)])],
        default_params(dt, time_limit=3)))
    for label, stop in (("below_1e9", 0.6 - 1e-9), ("below_1ulp", float(np.nextafter(0.6, 0.0))), ("at", 0.6),
                        ("above_1ulp", float(np.nextafter(0.6, 1.0))), ("above_1e9", 0.6 + 1e-9)):
        track = line(3.0, 0.0, -1.0, 0.0, q, 5.0, stop_x=stop)
        cases.append(Case(
            f"stop_straddle_{label}", f"person approaches and stops at centre distance {stop!r} m: straddles the "
            "0.6 m centre threshold of the future-position intrusion test and the zero edge gap of collision",
            "advertised", q, [episode(still(3.75), far_goal, [("person", track, 0.3)])],
            default_params(dt, time_limit=4), {"stop_distance_m": stop}))
    cases.append(Case(
        "config_radius_vs_person_radius", "stationary person of radius 0.2 at centre 0.55 m: no collision (per-person "
        "radius) but intrusion (config.humans.radius 0.3)", "advertised", q,
        [episode(still(1.5), far_goal, [("person", line(0.55, 0.0, 0.0, 0.0, q, 3.0), 0.2)])],
        default_params(dt, time_limit=2)))
    cases.append(Case(
        "randomized_radius_collision", "person radius 0.45 (randomize_attributes range) at centre 0.7 m: collision "
        "at the first step", "advertised", q,
        [episode(still(1.0), far_goal, [("person", line(0.7, 0.0, 0.0, 0.0, q, 3.0), 0.45)])],
        default_params(dt)))
    cases.append(Case(
        "precedence_collision_over_goal", "robot inside the goal radius while overlapping a person: Collision",
        "advertised", q, [episode(still(1.0), (0.1, 0.0), [("person", line(0.5, 0.0, 0.0, 0.0, q, 3.0), 0.3)])],
        default_params(dt)))
    cases.append(Case(
        "precedence_timeout_over_collision", "time_limit 1: global_time 0 >= time_limit - 1 at the first step; "
        "Timeout even though a person overlaps", "advertised", q,
        [episode(still(1.0), far_goal, [("person", line(0.5, 0.0, 0.0, 0.0, q, 3.0), 0.3)])],
        default_params(dt, time_limit=1)))
    cases.append(Case(
        "start_within_goal", "robot starts within the goal radius: ReachGoal at global_time 0", "advertised", q,
        [episode(still(1.0), (0.2, 0.0), [("person", line(3.0, 0.0, 0.0, 0.0, q, 3.0), 0.3)])],
        default_params(dt)))
    tenth = 100_000_000
    cases.append(Case(
        "accumulated_time_timeout_10hz", "time_step 0.1, time_limit 2: accumulated global_time after 10 steps is "
        "0.9999999999999999 < 1, so the timeout falls one step later", "advertised", tenth,
        [episode(line(0.0, 0.0, 0.0, 0.0, tenth, 2.0), far_goal,
                 [("person", line(4.0, 0.0, 0.0, 0.0, tenth, 4.0), 0.3)])],
        default_params(0.1, time_limit=2)))
    # Robot passes a crossing point 1 s before a person does (yield-behind crossing), plus two other people.
    robot_move = line(0.0, 0.0, 1.2, 0.0, q, 5.5)
    crosser = line(2.4, 3.6, 0.0, -1.2, q, 7.0)   # crosses y=0 at t=3.0; robot passes x=2.4 at t=2.0
    far_person = line(0.0, 8.0, 0.0, 0.0, q, 7.0)  # beyond sensor range: invisible
    parallel = line(-1.0, 1.0, 1.2, 0.0, q, 7.0)   # walks alongside at 1 m lateral offset
    cases.append(Case(
        "multi_person_crossing_behind", "robot crosses ahead of a crossing person (current distance >= 0.85 m) and "
        "is flagged by the person's future positions; plus an invisible far person and a parallel walker",
        "advertised", q, [episode(robot_move, (6.0, 0.0), [("crosser", crosser, 0.3), ("far", far_person, 0.3),
                                                           ("parallel", parallel, 0.3)])],
        default_params(dt)))
    fast = line(7.2, 0.0, -6.0, 0.0, q, 4.0)
    cases.append(Case(
        "fast_person_outside_sensor_range", "person at 6 m/s: outside the 5 m sensor range for two steps, its future "
        "positions are masked to (15,15) and do not count although they pass within 0.3 m", "advertised", q,
        [episode(still(2.0), far_goal, [("person", fast, 0.3)])], default_params(dt)))
    walker = line(0.0, 0.0, 1.0, 0.0, q, 4.0)
    for kin in ("holonomic", "unicycle"):
        cases.append(Case(
            f"goal_radius_{kin}", f"{kin} kinematics goal radius ({'robot.radius 0.3' if kin == 'holonomic' else '0.6'})",
            "advertised", q, [episode(walker, (3.0, 0.0), [("person", line(0.0, 4.0, 0.0, 0.0, q, 6.0), 0.3)])],
            default_params(dt, kinematics=kin)))
    # Future windows near the end of the recording (approach_intrusions_then_timeout geometry; timeout at j=8).
    for label, samples, domain, purpose in (
            ("future_window_full", 14, "advertised", "human track covers every window including the terminal step"),
            ("future_window_terminal_only_short", 13, "advertised",
             "human track ends one sample short of the terminal step's window (outputs cannot depend on it)"),
            ("future_window_short_nonterminal", 11, "outside_release_domain",
             "human track ends before the windows of non-terminal steps j=6,7 are complete")):
        track = approach[:samples]
        cases.append(Case(
            label, purpose, domain, q, [episode(still(3.0), far_goal, [("person", track, 0.3)])],
            default_params(dt, time_limit=3), {"human_samples": samples}))
    same_span_robot = line(0.0, 0.0, 1.0, 0.0, q, 3.0)
    same_span_person = line(5.0, 0.4, -1.0, 0.0, q, 3.0)
    cases.append(Case(
        "same_span_recording", "robot and person recorded over the same span (typical dataset); the person "
        "collides at sample 10 and the windows of non-terminal steps 8-9 run past the recording",
        "outside_release_domain", q,
        [episode(same_span_robot, (3.0, 0.0), [("person", same_span_person, 0.3)])], default_params(dt)))
    cases.append(Case(
        "phantom_reset_increment", "P01 at 4 Hz; the DummyVecEnv auto-reset start (-4, 3) enters the path length",
        "advertised", q,
        [episode(sample(robot_p01, q, 8.5), robot_p01(8.0),
                 [("person", sample(person_p01, q, 11.0), 0.3)], phantom=(-4.0, 3.0))],
        default_params(dt, time_limit=10)))
    # Outside the release domain.
    cases.append(Case(
        "invisible_sentinel_phantom", "robot within 0.6 m of (15,15) while a person is invisible: the masked "
        "future positions (15,15) produce intrusions", "outside_release_domain", q,
        [episode(line(15.0, 15.5, 0.0, 0.0, q, 1.5), far_goal, [("person", line(0.0, 0.0, 0.0, 0.0, q, 3.0), 0.3)])],
        default_params(dt, time_limit=2)))
    cases.append(Case(
        "no_humans", "episode without people (upstream handles an empty human set)", "advertised", q,
        [episode(line(0.0, 0.0, 1.0, 0.0, q, 4.0), (3.0, 0.0), [])], default_params(dt)))
    cases.append(Case(
        "no_terminal_event_in_recording", "robot recording ends before goal, collision or timeout",
        "outside_release_domain", q,
        [episode(line(0.0, 0.0, 1.0, 0.0, q, 2.0), (5.0, 0.0), [("person", line(0.0, 4.0, 0.0, 0.0, q, 5.0), 0.3)])],
        default_params(dt)))
    nan_track = approach.copy()
    nan_track[3, 0] = float("nan")
    cases.append(Case(
        "nonfinite_person_position", "person x is NaN at sample 3", "outside_release_domain", q,
        [episode(still(3.0), far_goal, [("person", nan_track, 0.3)])], default_params(dt, time_limit=3)))
    return cases


def aggregate_case() -> Case:
    q = 250_000_000
    p01 = episode(sample(robot_p01, q, 8.5), robot_p01(8.0), [("person", sample(person_p01, q, 11.0), 0.3)],
                  phantom=(-4.0, 3.0))
    sep40 = episode(sample(robot_p01, q, 6.0), robot_p01(8.0),
                    [("person", sample(lambda t: person_p01(t, 0.40), q, 11.0), 0.3)], phantom=None)
    p04 = episode(sample(robot_p04, q, 9.5), robot_p01(8.0), [("person", sample(person_p04, q, 12.0), 0.3)],
                  phantom=(2.5, -1.5))
    crossing = episode(line(0.0, 0.0, 1.2, 0.0, q, 5.5), (6.0, 0.0),
                       [("crosser", line(2.4, 3.6, 0.0, -1.2, q, 7.0), 0.3)], phantom=(0.0, 0.0))
    small_person = episode(line(0.0, 0.0, 1.2, 0.0, q, 5.5), (6.0, 0.0),
                           [("small", line(3.0, 0.55, 0.0, 0.0, q, 7.0), 0.2)], phantom=None)
    return Case("aggregate_five_episodes", "one evaluate() run over five recorded episodes (success, intrusions + "
                "collision, timeout, success with 3 intrusions, success with 1 intrusion) with auto-reset starts "
                "entering the path length; unequal intrusion counts separate pooled and per-episode means",
                "advertised", q, [p01, sep40, p04, crossing, small_person], default_params(0.25, time_limit=10),
                {"episodes": ["P01 4 Hz", "P01 geometry separation 0.40 m", "P04 4 Hz", "crossing behind",
                              "passing a stationary 0.2 m-radius person at 0.55 m"]})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crowdnav-pp-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    api = cpp.load(args.crowdnav_pp_root)
    expressions = _reported_expressions(api)
    generator = generator_record(Path(__file__), ROOT)
    generator["upstream_module_sha256"] = sha256_file(HERE / "crowdnav_pp_upstream.py")
    cases = encounter_cases() + synthetic_cases() + [aggregate_case()]
    seed_diagnostic = cpp.seed_sequence_diagnostic(api)
    print(f"seed sequence: {seed_diagnostic}")
    per_metric: dict[str, list[dict[str, Any]]] = {slug: [] for slug in PROFILES}
    for case in cases:
        record = execute_case(api, case, expressions)
        domain = observed_domain(case, record)
        if domain != case.domain:
            raise RuntimeError(f"{case.case_id}: declared domain {case.domain} but observed {domain}")
        layer = ("evaluation_aggregate:rl/evaluation.evaluate" if len(case.episodes) > 1
                 else "episode:rl/evaluation.evaluate over CrowdSimVarNum.calc_reward steps")
        inputs = input_record(case)
        for slug, expected in split_expected(case, record).items():
            per_metric[slug].append({
                "fixture_id": f"{slug}__{case.case_id}__v1",
                "case_id": case.case_id,
                "purpose": case.purpose,
                "domain": domain,
                "layer": layer,
                "input": inputs,
                "expected": expected,
            })
        summary = record.get("exception", {}).get("type") or ",".join(s[-1]["info"] for s in record["steps"])
        print(f"{case.case_id}: {summary}")
    for slug, fixture_cases in per_metric.items():
        document = {
            "schema_version": 1,
            "generated_at_utc": utc_now(),
            "generator": generator,
            "profile_id": PROFILES[slug],
            "upstream": {
                "repository": cpp.REPOSITORY,
                "commit": cpp.COMMIT,
                "licence": "MIT (LICENSE, Copyright (c) 2023 Shuijing Liu)",
                "files": api.records,
                "execution_scope": "AST-extracted pinned methods/functions/statements executed inside a replay "
                                   "environment; evaluate() executed unmodified over the recorded episodes",
                "substitutes": cpp.SUBSTITUTE_NOTE,
                "reported_expressions": expressions,
            },
            "evaluation_layer_diagnostics": {
                "seed_sequence": seed_diagnostic,
                "note": "executed CrowdSimVarNum.reset under the executed evaluate()/DummyVecEnv call pattern: the "
                        "DummyVecEnv auto-reset after each terminal step consumes one test case, so evaluated "
                        "episodes use every other seed and repeat after case_size['test']/2 episodes",
            },
            "cases": fixture_cases,
        }
        path = args.output_dir / slug / "golden.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(compact_json(document), encoding="utf-8")
        print(f"{path}: {len(fixture_cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
