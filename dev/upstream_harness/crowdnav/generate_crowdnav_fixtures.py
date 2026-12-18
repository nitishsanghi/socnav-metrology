#!/usr/bin/env python3
"""Generate CrowdNav golden fixtures by executing pinned upstream code.

Dev-only. Does not import the release metric implementation. The only release
module imported is socnav_metrology.experiments.scenarios, used solely to
generate analytic P01-P05 inputs (as instructed); it is cross-checked against
the independent dev copies in harness_common.

Executes, at CrowdNav commit 20d678085c06831e658a65b9e20c8bb6f6ecdc10 (see
crowdnav_upstream.py and NOTES.md for exact files, line ranges and stand-ins):

* crowd_nav/utils/explorer.py: Explorer.__init__, Explorer.run_k_episodes, average
* crowd_sim/envs/crowd_sim.py: CrowdSim.__init__, configure, set_robot, step
* crowd_sim/envs/utils/{agent,human,robot}.py: Agent, Human, Robot classes
* crowd_sim/envs/utils/{utils,info,action,state}.py and envs/policy/policy.py: whole modules

For every case the unmodified Explorer.run_k_episodes(k, 'test', print_failure=True)
drives the unmodified CrowdSim.step. The metric values are read from the
explorer's own locals at return (sys.setprofile) and from its logging calls;
per-step info types come from a pass-through wrapper around step().

Usage:
  PYTHONPATH=src python dev/upstream_harness/crowdnav/generate_crowdnav_fixtures.py \
      --crowdnav-root /path/to/CrowdNav --output-dir fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from harness_common import (  # noqa: E402
    encode,
    generator_record,
    grid_ns,
    person_p01,
    person_p02,
    person_p03,
    robot_p01,
    robot_p05,
    sha256_file,
    utc_now,
)
from crowdnav_upstream import (  # noqa: E402
    COMMIT,
    REPOSITORY,
    EpisodeSpec,
    HumanSpec,
    RunParams,
    Upstream,
    namespace_note,
    native_type,
)

from socnav_metrology.experiments import scenarios as sc  # noqa: E402  (analytic inputs only)

ROOT = HERE.parents[2]
METRICS = ("crowdnav_collision", "crowdnav_danger_frequency", "crowdnav_danger_min_separation",
           "crowdnav_success_nav_time")
RADIUS = sc.RADIUS_M

SUBSTITUTE_NOTE = (
    "policy_factory stand-in for Agent.__init__ ('none' -> None as upstream; 'orca' -> placeholder later replaced); "
    "scripted Policy subclasses (upstream Policy base) return recorded actions (robot: ActionXY/ActionRot; humans: "
    "ActionXY); CrowdSim.reset replaced by a stand-in that loads the recorded initial state with the upstream "
    "Agent.set/Human(config,'humans')/set_policy calls and reproduces reset lines 261, 263, 274, 296-300, 307-308; "
    "for recorded trajectories (state_source=recorded_injection) a wrapper sets robot px,py(,theta) and human "
    "px,py,vx,vy from the recording before each unmodified step() call for k>=1 (state_source=simulation performs "
    "no injection); explorer logging replaced by a capture object; explorer locals captured at return with "
    "sys.setprofile. " + namespace_note()
)


# ---------------------------------------------------------------------------
# Input construction
# ---------------------------------------------------------------------------

def seconds(times_ns: list[int]) -> np.ndarray:
    return np.asarray(times_ns, dtype=np.int64).astype(np.float64) / 1e9


def check_scenarios() -> dict[str, Any]:
    """Cross-check the release scenario generator against the independent dev copies."""

    t = seconds(grid_ns(10_000_000))
    pairs = {
        "P01.robot": (sc.POSITION_SCENARIOS["P01"].robot.position(t), [robot_p01(x) for x in t]),
        "P01.person": (sc.POSITION_SCENARIOS["P01"].person.position(t), [person_p01(x) for x in t]),
        "P02.person": (sc.POSITION_SCENARIOS["P02"].person.position(t), [person_p02(x) for x in t]),
        "P03.person": (sc.POSITION_SCENARIOS["P03"].person.position(t), [person_p03(x) for x in t]),
        "P05.robot": (sc.POSITION_SCENARIOS["P05"].robot.position(t), [robot_p05(x) for x in t]),
    }
    worst = {}
    for name, (release, dev) in pairs.items():
        diff = float(np.max(np.abs(np.asarray(release) - np.asarray(dev, dtype=np.float64))))
        if diff > 1e-12:
            raise RuntimeError(f"scenario {name} disagrees with dev copy by {diff}")
        worst[name] = diff
    return {"module": "socnav_metrology.experiments.scenarios",
            "sha256": sha256_file(ROOT / "src/socnav_metrology/experiments/scenarios.py"),
            "use": "analytic P01-P05 positions/velocities/headings for inputs only",
            "dev_copy_max_abs_diff_10ms_grid": worst}


def analytic_episode(robot_motion: sc.Motion, people: list[tuple[str, sc.Motion]], step_ns: int,
                     goal: tuple[float, float], *, kinematics: str = "holonomic", label: str) -> EpisodeSpec:
    times = grid_ns(step_ns)
    t = seconds(times)
    dt = step_ns / 1e9
    robot_xy = robot_motion.position(t)
    displacement = np.diff(robot_xy, axis=0)
    theta = None
    if kinematics == "holonomic":
        actions = displacement / dt  # commanded velocity = analytic velocity averaged over the step
    else:
        theta = sc.heading(robot_motion, t)
        speed = np.hypot(displacement[:, 0], displacement[:, 1]) / dt
        rotation = np.arctan2(displacement[:, 1], displacement[:, 0]) - theta[:-1]
        actions = np.column_stack((speed, rotation))
    humans = []
    for human_id, motion in people:
        xy = motion.position(t)
        humans.append(HumanSpec(human_id, RADIUS, xy, motion.velocity(t), np.diff(xy, axis=0) / dt))
    return EpisodeSpec(robot_xy, actions, RADIUS, goal, humans, robot_theta=theta,
                       extra={"timestamps_ns": times, "motion": label})


def straight_robot(steps: int, vx: float, dt: float, *, x0: float = 0.0, y0: float = 0.0,
                   commanded_vx: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray([x0 + k * (vx * dt) for k in range(steps + 1)], dtype=np.float64)
    xy = np.column_stack((xs, np.full(steps + 1, y0)))
    cmd = vx if commanded_vx is None else commanded_vx
    return xy, np.tile([[cmd, 0.0]], (steps, 1))


def static_human(human_id: str, x: float, y: float, samples: int, radius: float = 0.25) -> HumanSpec:
    xy = np.tile([[x, y]], (samples, 1)).astype(np.float64)
    return HumanSpec(human_id, radius, xy, np.zeros((samples, 2)), np.zeros((samples - 1, 2)))


def moving_human(human_id: str, xy: np.ndarray, vxy: np.ndarray, dt: float, radius: float) -> HumanSpec:
    xy = np.asarray(xy, dtype=np.float64)
    return HumanSpec(human_id, radius, xy, np.asarray(vxy, dtype=np.float64), np.diff(xy, axis=0) / dt)


def synthetic(steps: int, vx: float, dt: float, humans: list[HumanSpec], goal: tuple[float, float], *,
              robot_radius: float = 0.25, label: str, commanded_vx: float | None = None) -> EpisodeSpec:
    xy, actions = straight_robot(steps, vx, dt, commanded_vx=commanded_vx)
    return EpisodeSpec(xy, actions, robot_radius, goal, humans, extra={"motion": label})


# ---------------------------------------------------------------------------
# Execution and fixture records
# ---------------------------------------------------------------------------

def enc(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: enc(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [enc(item) for item in value]
    if isinstance(value, str) or value is None:
        return value
    return encode(value)


def spec_input(spec: EpisodeSpec) -> dict[str, Any]:
    return {
        "robot": {
            "xy_m": enc(spec.robot_xy), "theta_rad": None if spec.robot_theta is None else enc(spec.robot_theta),
            "action": enc(spec.robot_actions), "radius_m": float(spec.robot_radius),
            "goal_xy_m": enc([float(spec.goal_xy[0]), float(spec.goal_xy[1])]),
        },
        "humans": [{"id": h.human_id, "radius_m": float(h.radius), "xy_m": enc(h.xy), "vxy_mps": enc(h.vxy)}
                   for h in spec.humans],
        **({"timestamps_ns": spec.extra["timestamps_ns"]} if "timestamps_ns" in spec.extra else {}),
        "motion": spec.extra.get("motion"),
    }


def logged_input(spec: EpisodeSpec, states: list[Any], kinematics: str) -> dict[str, Any]:
    """Port input for simulation-mode cases: the states CrowdSim.step itself logged (self.states)."""

    steps = len(states)
    robot = [s[0] for s in states]
    humans = []
    for j, h in enumerate(spec.humans):
        rows = [s[1][j] for s in states]
        humans.append({"id": h.human_id, "radius_m": float(h.radius),
                       "xy_m": enc([[r.px, r.py] for r in rows]), "vxy_mps": enc([[r.vx, r.vy] for r in rows])})
    return {
        "robot": {
            "xy_m": enc([[r.px, r.py] for r in robot]),
            "theta_rad": enc([r.theta for r in robot]) if kinematics != "holonomic" else None,
            "action": enc(spec.robot_actions[:steps]), "radius_m": float(spec.robot_radius),
            "goal_xy_m": enc([float(spec.goal_xy[0]), float(spec.goal_xy[1])]),
        },
        "humans": humans,
        "motion": spec.extra.get("motion"),
        "simulation_seed": {
            "note": "initial state and scripted actions given to the simulator; xy_m/vxy_mps/theta_rad above are "
                    "the states step() logged in self.states for the executed steps",
            "robot_xy0_m": enc(spec.robot_xy[0]), "robot_theta0_rad": None if spec.robot_theta is None else
            float(spec.robot_theta[0]), "robot_actions": enc(spec.robot_actions),
            "humans": [{"id": h.human_id, "xy0_m": enc(h.xy[0]), "vxy0_mps": enc(h.vxy[0]),
                        "actions": enc(h.actions)} for h in spec.humans],
        },
    }


def per_episode(trace: list[dict[str, Any]]) -> dict[str, Any]:
    done = bool(trace) and trace[-1]["done"]
    outcome = trace[-1]["info"] if done else None
    return {
        "outcome": outcome,
        "steps_executed": len(trace),
        "danger_steps": [s["step"] for s in trace if s["info"] == "Danger"],
        "min_dist": [s["min_dist"] for s in trace if s["info"] == "Danger"],
        "first_collision_step": trace[-1]["step"] if outcome == "Collision" else None,
        "end_time_s": trace[-1]["global_time_after"] if trace else None,
    }


def cross_check(raw: dict[str, Any], episodes: list[dict[str, Any]]) -> None:
    """The step wrapper's trace must agree with the explorer's own accounting."""

    loc = raw["locals"]
    assert loc["too_close"] == sum(len(e["danger_steps"]) for e in episodes)
    pooled = [d for e in episodes for d in e["min_dist"]]
    assert len(pooled) == len(loc["min_dist"]) and all(a is b or a == b for a, b in zip(pooled, loc["min_dist"]))
    assert loc["success_times"] == [e["end_time_s"] for e in episodes if e["outcome"] == "ReachGoal"]
    assert loc["collision_times"] == [e["end_time_s"] for e in episodes if e["outcome"] == "Collision"]
    assert loc["collision_cases"] == [i for i, e in enumerate(episodes) if e["outcome"] == "Collision"]


def metric_values(raw: dict[str, Any], episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    loc = raw["locals"]
    danger_log = next(r for r in raw["log"] if r["msg"].startswith("Frequency of being in danger"))
    frequency, average_min = danger_log["args"]
    assert frequency == loc["too_close"] / loc["num_step"]
    reported = [r["text"] for r in raw["log"]]
    return {
        "crowdnav_collision": {
            "value": {
                "episodes": [{"outcome": e["outcome"], "collision": e["outcome"] == "Collision",
                              "first_collision_step": e["first_collision_step"]} for e in episodes],
                "collision": loc["collision"], "collision_rate": loc["collision_rate"],
                "collision_cases": loc["collision_cases"], "collision_times": loc["collision_times"],
            },
            "native": {"collision_rate": native_type(loc["collision_rate"]),
                       "collision_times_element": native_type(loc["collision_times"][0]) if loc["collision_times"]
                       else None},
        },
        "crowdnav_danger_frequency": {
            "value": {
                "episodes": [{"outcome": e["outcome"], "too_close": len(e["danger_steps"]),
                              "danger_steps": e["danger_steps"], "steps_executed": e["steps_executed"]}
                             for e in episodes],
                "too_close": loc["too_close"], "num_step": loc["num_step"], "frequency": frequency,
            },
            "native": {"num_step": native_type(loc["num_step"]), "frequency": native_type(frequency)},
        },
        "crowdnav_danger_min_separation": {
            "value": {
                "episodes": [{"outcome": e["outcome"], "min_dist": e["min_dist"]} for e in episodes],
                "min_dist": loc["min_dist"], "average_min_dist": average_min,
            },
            "native": {"average_min_dist": native_type(average_min),
                       "min_dist_element": native_type(loc["min_dist"][0]) if loc["min_dist"] else None},
        },
        "crowdnav_success_nav_time": {
            "value": {
                "episodes": [{"outcome": e["outcome"], "success": e["outcome"] == "ReachGoal",
                              "end_time_s": e["end_time_s"]} for e in episodes],
                "success": loc["success"], "success_rate": loc["success_rate"],
                "success_times": loc["success_times"], "timeout": loc["timeout"],
                "timeout_times": loc["timeout_times"], "avg_nav_time_s": loc["avg_nav_time"],
            },
            "native": {"avg_nav_time_s": native_type(loc["avg_nav_time"]),
                       "success_times_element": native_type(loc["success_times"][0]) if loc["success_times"]
                       else None},
        },
        "_reported": reported,
    }


class CaseBook:
    def __init__(self, upstream: Upstream) -> None:
        self.up = upstream
        self.cases: dict[str, list[dict[str, Any]]] = {metric: [] for metric in METRICS}
        self.summary: list[dict[str, Any]] = []

    def run(self, case_id: str, purpose: str, domain: str, episodes: list[EpisodeSpec], params: RunParams,
            *, note: str | None = None) -> dict[str, Any]:
        raw = self.up.run(episodes, params)
        traces = [per_episode(t) for t in raw["traces"]]
        state_source = "recorded_injection" if params.inject_recorded_states else "simulation"
        if params.inject_recorded_states:
            episode_inputs = [spec_input(spec) for spec in episodes]
        else:
            episode_inputs = [logged_input(spec, states, params.kinematics)
                              for spec, states in zip(episodes, raw["logged_states"])]
        inputs = {
            "params": {"time_step_s": params.time_step, "sampling_interval_s": params.time_step,
                       "discomfort_dist_m": params.discomfort_dist, "time_limit_s": params.time_limit,
                       "kinematics": params.kinematics, "state_source": state_source},
            "explorer": {"k": len(episodes), "phase": params.phase, "gamma": params.gamma,
                         "print_failure": True},
            "episodes": episode_inputs,
        }
        layer = (f"explorer:Explorer.run_k_episodes(k={len(episodes)}, phase='{params.phase}') over "
                 f"CrowdSim.step ({state_source})")
        if raw["kind"] == "value":
            cross_check(raw, traces)
            values = metric_values(raw, traces)
            reported = values.pop("_reported")
            for metric in METRICS:
                expected = {"kind": "value", "value": enc(values[metric]["value"]),
                            "native": values[metric]["native"], "reported_log": reported,
                            "warnings": raw["warnings"]}
                self._add(metric, case_id, purpose, domain, layer, inputs, expected, note)
        else:
            partial = {"episodes": enc(traces), "log": [r["text"] for r in raw["log"]],
                       "explorer_locals_at_exit": enc({k: raw["locals"].get(k) for k in (
                           "too_close", "min_dist", "success_times", "collision_times", "timeout_times")})}
            expected = {key: raw[key] for key in ("kind", "type", "message", "raised_in", "raised_by", "warnings")}
            expected["partial"] = partial
            for metric in METRICS:
                self._add(metric, case_id, purpose, domain, layer, inputs, expected, note)
        self.summary.append({"case_id": case_id, "kind": raw["kind"],
                             "outcomes": [e["outcome"] for e in traces],
                             "danger": [len(e["danger_steps"]) for e in traces],
                             "min_dist": [min(e["min_dist"]) if e["min_dist"] else None for e in traces],
                             "exception": raw.get("type")})
        return raw

    def _add(self, metric: str, case_id: str, purpose: str, domain: str, layer: str, inputs: dict[str, Any],
             expected: dict[str, Any], note: str | None) -> None:
        record = {"fixture_id": f"{metric}__{case_id}__v1", "case_id": case_id, "purpose": purpose,
                  "domain": domain, "layer": layer, "input": inputs, "expected": expected}
        if note:
            record["note"] = note
        self.cases[metric].append(record)


# ---------------------------------------------------------------------------
# Case catalogue
# ---------------------------------------------------------------------------

RATES = ((400_000_000, "2p5hz"), (100_000_000, "10hz"), (10_000_000, "100hz"))


def analytic_cases(book: CaseBook) -> None:
    final = 8.0
    for sid in ("P01", "P02", "P03", "P04", "P05"):
        scenario = sc.POSITION_SCENARIOS[sid]
        goal = tuple(float(v) for v in scenario.robot.position(np.asarray([final]))[0])
        for step_ns, label in RATES:
            dt = step_ns / 1e9
            spec = analytic_episode(scenario.robot, [("person", scenario.person)], step_ns, goal,
                                    label=f"{sid} {scenario.description}; goal = robot position at t=8 s")
            book.run(f"{sid.lower()}_{label}_phase0",
                     f"{sid} ({scenario.description}) at {label.replace('p', '.')}; analytic minimum clearance "
                     "0.2 m = discomfort_dist; commanded action = Delta p / Delta t",
                     "advertised", [spec], RunParams(time_step=dt))
    # P04 with an unreachable goal and a time limit: the encounter at t=5 s is scored, episode times out.
    scenario = sc.POSITION_SCENARIOS["P04"]
    for step_ns, label in RATES:
        dt = step_ns / 1e9
        spec = analytic_episode(scenario.robot, [("person", scenario.person)], step_ns, (9.6, 2.0),
                                label="P04 smooth stop; unreachable goal (9.6, 2.0); time_limit 8")
        book.run(f"p04_timeout_{label}_phase0",
                 f"P04 at {label.replace('p', '.')} with unreachable goal and time_limit=8: Timeout when "
                 "accumulated global_time >= 7",
                 "advertised", [spec], RunParams(time_step=dt, time_limit=8))
    # P05 with unicycle (ActionRot) commanded actions.
    scenario = sc.POSITION_SCENARIOS["P05"]
    goal = tuple(float(v) for v in scenario.robot.position(np.asarray([final]))[0])
    for step_ns, label in RATES:
        dt = step_ns / 1e9
        spec = analytic_episode(scenario.robot, [("person", scenario.person)], step_ns, goal, kinematics="unicycle",
                                label="P05 arc, unicycle ActionRot(v=|dp|/dt, r=atan2(dp)-theta_k), theta = "
                                      "analytic heading")
        book.run(f"p05_unicycle_{label}_phase0",
                 f"P05 at {label.replace('p', '.')} with unicycle kinematics (ActionRot)", "advertised", [spec],
                 RunParams(time_step=dt, kinematics="unicycle"))


def gap_cases(book: CaseBook) -> None:
    robot = sc.POSITION_SCENARIOS["P01"].robot
    for separation in (0.55, 0.60, 0.65, 0.75, 0.80, 0.85):
        person = sc.linear(9.6, 2.0 + separation, -1.2, 0.0)
        cm = int(round(separation * 100))
        for step_ns, label in (RATES[1],) + ((RATES[0],) if cm in (60, 80) else ()):
            spec = analytic_episode(robot, [("person", person)], step_ns, (9.6, 2.0),
                                    label=f"P01 geometry, centre separation {separation} m (clearance "
                                          f"{separation - 0.6:+.2f} m)")
            book.run(f"p01_gap_sep{cm}cm_{label}",
                     f"opposing pass with analytic clearance {separation - 0.6:+.2f} m (straddling 0 and 0.2 m)",
                     "advertised", [spec], RunParams(time_step=step_ns / 1e9))


def synthetic_cases(book: CaseBook) -> None:
    dt = 0.25
    run = book.run
    p = RunParams(time_step=dt)
    run("touching_exact", "dyadic geometry: projected clearance exactly 0.0 is not a collision (strict < 0)",
        "advertised", [synthetic(16, 1.0, dt, [static_human("h0", 2.0, 0.5, 17)], (4.0, 0.0),
                                 label="robot x=0.25k, human static at (2, 0.5), radii 0.25")], p)
    run("overlap_exact", "dyadic geometry: negative projected clearance ends the episode as Collision",
        "advertised", [synthetic(16, 1.0, dt, [static_human("h0", 2.0, 0.375, 17)], (4.0, 0.0),
                                 label="human static at (2, 0.375)")], p)
    run("tunnelling_between_samples", "contact only between samples: endpoints touch (0 m) but the relative segment "
        "passes through the human", "advertised",
        [synthetic(8, 4.0, dt, [static_human("h0", 2.5, 0.0, 9)], (8.0, 0.0), label="robot 4 m/s, 1 m per step")], p)
    run("between_samples_minimum", "Danger min_dist is the segment minimum (0.125 m mid-step), not a sample value",
        "advertised", [synthetic(16, 1.0, dt, [static_human("h0", 1.125, 0.625, 17)], (4.0, 0.0),
                                 label="human static at (1.125, 0.625)")], p)
    run("dmin_equals_discomfort_dist", "dmin == discomfort_dist (0.25, exact) is not Danger (strict <)",
        "advertised", [synthetic(16, 1.0, dt, [static_human("h0", 2.0, 0.75, 17)], (4.0, 0.0),
                                 label="human static at (2, 0.75); discomfort_dist 0.25")],
        RunParams(time_step=dt, discomfort_dist=0.25))
    h2_xy = np.column_stack((np.full(17, 3.5), 1.0 - 0.5 * dt * np.arange(17)))
    run("multiple_humans_min_over_humans", "three humans with different radii and motion, no contact; dmin is the "
        "minimum over humans within each step", "advertised",
        [synthetic(16, 1.0, dt, [static_human("h0", 1.0, 0.7, 17, 0.3),
                                              static_human("h1", 2.0, -0.55, 17, 0.2),
                                              moving_human("h2", h2_xy, np.tile([[0.0, -0.5]], (17, 1)), dt, 0.25)],
                                 (4.0, 0.0), robot_radius=0.3, label="three humans")], p)
    run("multiple_humans_collision_masks_danger", "one human in Danger range while another collides: Collision",
        "advertised", [synthetic(16, 1.0, dt, [static_human("h0", 2.0, 0.65, 17), static_human("h1", 2.25, -0.4, 17)],
                                 (4.0, 0.0), label="h0 near, h1 colliding")], p)
    run("single_step_collision", "one recorded step; coincident-range human collides at step 0", "advertised",
        [synthetic(1, 1.0, dt, [static_human("h0", 0.1, 0.0, 2)], (4.0, 0.0), label="single step")], p)
    run("single_step_goal", "one recorded step reaching the goal", "advertised",
        [synthetic(1, 1.0, dt, [static_human("h0", 5.0, 5.0, 2)], (0.25, 0.0), label="single step")], p)
    run("single_step_timeout", "time_limit=1: Timeout at step 0 (global_time 0 >= 0) masks Danger", "advertised",
        [synthetic(1, 1.0, dt, [static_human("h0", 0.0, 0.6, 2)], (4.0, 0.0), label="single step")],
        RunParams(time_step=dt, time_limit=1))
    run("collision_at_timeout_step", "collision first occurs at the Timeout step: reported as Timeout", "advertised",
        [synthetic(12, 1.0, dt, [static_human("h0", 2.72, 0.0, 13)], (4.0, 0.0), label="time_limit 3")],
        RunParams(time_step=dt, time_limit=3))
    run("collision_and_goal_same_step", "collision and goal in the same step: Collision has precedence", "advertised",
        [synthetic(12, 1.0, dt, [static_human("h0", 2.4, 0.0, 13)], (2.0, 0.0), label="goal (2,0)")], p)
    run("danger_on_goal_step_not_counted", "Danger on the ReachGoal step is not counted", "advertised",
        [synthetic(12, 1.0, dt, [static_human("h0", 2.0, 0.65, 13)], (2.0, 0.0), label="goal (2,0)")], p)
    run("commanded_differs_from_realized", "commanded 1.0 m/s, recorded motion 0.5 m/s: collision projection and "
        "goal check use the commanded action", "advertised",
        [synthetic(16, 0.5, dt, [static_human("h0", 1.0, 0.6, 17)], (2.25, 0.0), commanded_vx=1.0,
                   label="slipping robot: recorded 0.125 m/step, commanded 0.25 m/step")], p)
    stale_y = np.asarray([0.9] * 8 + [0.9 - 0.4 * j for j in range(1, 10)], dtype=np.float64)
    stale_xy = np.column_stack((np.full(17, 2.0), stale_y))
    stale_v = np.vstack((np.zeros((1, 2)), np.diff(stale_xy, axis=0) / dt))  # backward difference (simulator state)
    run("stale_human_velocity", "human state velocity = previous step's velocity (backward difference) while the "
        "human starts moving: projection uses the stale velocity", "advertised",
        [synthetic(16, 1.0, dt, [moving_human("h0", stale_xy, stale_v, dt, 0.25)], (4.0, 0.0),
                   label="human still until k=7, then 1.6 m/s towards the path")], p)
    run("no_humans", "no humans: dmin stays inf, no Danger, average() of empty list returns int 0", "advertised",
        [synthetic(16, 1.0, dt, [], (4.0, 0.0), label="empty crowd")], p)
    par_xy = np.column_stack((0.25 * np.arange(17), np.full(17, 0.65)))
    run("zero_relative_velocity", "human moving in parallel with the robot's commanded velocity: zero-length relative "
        "segment branch", "advertised",
        [synthetic(16, 1.0, dt, [moving_human("h0", par_xy, np.tile([[1.0, 0.0]], (17, 1)), dt, 0.25)], (4.0, 0.0),
                   label="parallel human, lateral offset 0.65")], p)
    run("timeout_num_step_uses_time_limit", "Timeout episode: num_step uses time_limit/time_step (12), not steps "
        "executed (9)", "advertised",
        [synthetic(12, 1.0, dt, [static_human("h0", 1.0, 0.64, 13)], (4.0, 0.0), label="time_limit 3")],
        RunParams(time_step=dt, time_limit=3))
    run("nav_time_float_accumulation", "time_step 0.1: nav time is the float-accumulated global_time", "advertised",
        [synthetic(40, 1.0, 0.1, [static_human("h0", 1.5, 0.62, 41)], (3.0, 0.0),
                   label="dt 0.1, goal (3,0)")], RunParams(time_step=0.1))


def simulation_cases(book: CaseBook) -> None:
    scenario = sc.POSITION_SCENARIOS["P01"]
    spec = analytic_episode(scenario.robot, [("person", scenario.person)], 100_000_000, (9.6, 2.0),
                            label="P01 10 Hz simulated: humans start with zero velocity as in CrowdSim.reset")
    spec.humans[0].vxy = np.zeros_like(spec.humans[0].vxy)
    book.run("sim_p01_reset_zero_human_velocity_10hz", "no state injection: simulator integrates scripted actions; "
             "human velocity at step 0 is zero (reset convention) and later equals the previous action",
             "advertised", [spec], RunParams(time_step=0.1, inject_recorded_states=False))
    dt = 0.25
    uni = EpisodeSpec(np.asarray([[0.0, 0.0]]), np.tile([[1.0, 0.1]], (20, 1)), 0.3, (10.0, 10.0),
                      [static_human("h0", 2.3, 0.8, 21, 0.3)], robot_theta=np.asarray([6.0]),
                      extra={"motion": "unicycle ActionRot(1.0, 0.1) turning left from heading 6.0 rad"})
    book.run("sim_unicycle_turning_near_human", "no state injection: unicycle robot turning near a static human; "
             "heading starts at 6.0 rad and wraps through (theta + r) % (2*pi) in Agent.step; time_limit 4",
             "advertised", [uni],
             RunParams(time_step=dt, time_limit=4, kinematics="unicycle", inject_recorded_states=False))
    xy, actions = straight_robot(16, 1.0, dt)
    a_actions = np.vstack((np.zeros((4, 2)), np.tile([[0.0, -1.0]], (12, 1))))
    b_actions = np.tile([[0.0, 0.8]], (16, 1))
    a_xy0 = np.asarray([[2.5, 1.5]] * 17)
    b_xy0 = np.asarray([[3.5, -1.5]] * 17)
    humans = [HumanSpec("a", 0.3, a_xy0, np.zeros((17, 2)), a_actions),
              HumanSpec("b", 0.25, b_xy0, np.zeros((17, 2)), b_actions)]
    two = EpisodeSpec(xy, actions, 0.3, (4.0, 0.0), humans, extra={"motion": "two humans changing velocity"})
    book.run("sim_two_humans_changing_velocity", "no state injection: two humans whose velocities change; the "
             "projection uses each human's previous-step velocity", "advertised", [two],
             RunParams(time_step=dt, inject_recorded_states=False))


def aggregate_cases(book: CaseBook) -> None:
    dt = 0.25
    success = synthetic(8, 1.0, dt, [static_human("h0", 0.75, 0.62, 9)], (1.5, 0.0), label="success in 6 steps")
    collision = synthetic(8, 1.0, dt, [static_human("h0", 1.25, 0.3, 9)], (4.0, 0.0), label="collision")
    timeout = synthetic(12, 0.5, dt, [static_human("h0", 1.0, 0.64, 13)], (4.0, 0.0), label="slow, times out")
    params = RunParams(time_step=dt, time_limit=3)
    book.run("explorer_k3_mixed_outcomes", "k=3 episodes (success, collision, timeout): pooled danger frequency, "
             "rates, nav time over successes", "advertised", [success, collision, timeout], params)
    book.run("explorer_k2_no_success", "k=2 episodes without success: avg nav time falls back to time_limit (int)",
             "advertised", [collision, timeout], params)
    book.run("explorer_k3_success_times_order", "k=3 (success, collision, success) at dt 0.1: num_step sums "
             "success_times before collision_times", "advertised",
             [synthetic(40, 1.0, 0.1, [static_human("h0", 1.5, 0.62, 41)], (3.0, 0.0), label="success dt 0.1"),
              synthetic(40, 1.0, 0.1, [static_human("h0", 1.3, 0.2, 41)], (4.0, 0.0), label="collision dt 0.1"),
              synthetic(40, 0.7, 0.1, [static_human("h0", 1.0, 0.61, 41)], (2.1, 0.0), label="success dt 0.1")],
             RunParams(time_step=0.1))


def outside_cases(book: CaseBook) -> None:
    dt = 0.25
    book.run("recording_exhausted", "no terminal event within the recorded steps (upstream would keep simulating)",
             "outside_release_domain",
             [synthetic(4, 1.0, dt, [static_human("h0", 3.0, 3.0, 5)], (9.0, 0.0), label="4 steps, far goal")],
             RunParams(time_step=dt))
    nan_human = static_human("h0", 2.0, 0.375, 17)
    nan_human.xy[6] = [float("nan"), 0.375]
    book.run("nonfinite_human_position", "NaN human position at the collision step: comparisons with NaN are False, "
             "so the human is silently skipped for that step", "outside_release_domain",
             [synthetic(16, 1.0, dt, [nan_human], (4.0, 0.0), label="overlap_exact with NaN at k=6")],
             RunParams(time_step=dt))
    nan_action = synthetic(16, 1.0, dt, [static_human("h0", 2.0, 0.375, 17)], (4.0, 0.0),
                           label="overlap_exact with NaN commanded vx at k=6")
    nan_action.robot_actions[6, 0] = float("nan")
    book.run("nonfinite_robot_action", "NaN commanded action at the collision step: collision silently missed",
             "outside_release_domain", [nan_action], RunParams(time_step=dt))
    book.run("time_limit_zero", "time_limit=0: Timeout at step 0, timeout_times=[0], num_step 0 -> explorer "
             "ZeroDivisionError", "outside_release_domain",
             [synthetic(2, 1.0, dt, [static_human("h0", 3.0, 3.0, 3)], (9.0, 0.0), label="two steps")],
             RunParams(time_step=dt, time_limit=0))


# ---------------------------------------------------------------------------

def compact(text: str) -> str:
    """Put innermost numeric JSON arrays on one line (readability/size only; values unchanged)."""

    inner = re.compile(r"\[\s*((?:-?[0-9][0-9.eE+-]*|true|false|null)(?:,\s*(?:-?[0-9][0-9.eE+-]*|true|false|null))*)"
                       r"\s*\]")
    return inner.sub(lambda m: "[" + ", ".join(part.strip() for part in m.group(1).split(",")) + "]", text)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crowdnav-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    upstream = Upstream(args.crowdnav_root)
    scenario_check = check_scenarios()
    book = CaseBook(upstream)
    analytic_cases(book)
    gap_cases(book)
    synthetic_cases(book)
    simulation_cases(book)
    aggregate_cases(book)
    outside_cases(book)
    release_modules = sorted(m for m in sys.modules if m == "socnav_metrology" or m.startswith("socnav_metrology."))
    if any(m.startswith("socnav_metrology.metrics") for m in release_modules):
        raise RuntimeError(f"release metric implementation imported: {release_modules}")
    generator = generator_record(Path(__file__), ROOT)
    generator["standin_module"] = {"path": "dev/upstream_harness/crowdnav/crowdnav_upstream.py",
                                   "sha256": sha256_file(HERE / "crowdnav_upstream.py")}
    generator["release_modules_imported"] = release_modules
    generator["analytic_inputs"] = scenario_check
    for metric in METRICS:
        document = {
            "schema_version": 1,
            "generated_at_utc": utc_now(),
            "generator": generator,
            "upstream": {
                "repository": REPOSITORY,
                "commit": COMMIT,
                "files": upstream.records,
                "execution_scope": "Explorer.run_k_episodes driving CrowdSim.step on recorded episodes; AST-extracted "
                                   "pinned definitions and whole helper modules with documented stand-ins",
                "substitutes": SUBSTITUTE_NOTE,
            },
            "cases": book.cases[metric],
        }
        path = args.output_dir / metric / "golden.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
        path.write_text(compact(text) + "\n", encoding="utf-8")
        print(f"{path}: {len(book.cases[metric])} cases")
    if args.summary:
        args.summary.write_text(json.dumps(enc(book.summary), indent=1, allow_nan=False, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
