#!/usr/bin/env python3
"""Generate SRPB golden fixtures by executing pinned, unmodified upstream C++ code.

Dev-only. Does not import socnav_metrology. The compiled harness
(``srpb_harness.cpp`` + ``build_harness.sh``) links the pinned sources of

* rayvburn/srpb @ 92db40f9a069d8f4427a09548a32505b2ecf951d
  (srpb_evaluation metrics, Rewinder, MetricGaussian; srpb_logger RobotData),
* rayvburn/social_nav_utils @ 2da250222b9640ee99eb04b067d56d2f397f9487
  (PersonalSpaceIntrusion, Gaussians, math classes),
* rayvburn/people_msgs_utils @ 754340d96f532d00a626dfbc575786c6dae88302 (Person),

against minimal ROS 1 stand-in headers (ros_standins/). Every upstream file that
is compiled or included is checked against upstream_sources.sha256 before use.

Build configurations (see NOTES.md):
* ``host-gcc13``: robot-only metrics (velocity smoothness, heading change
  smoothness, cumulative heading change, path linear length, motion efficiency,
  goal reached). Cross-checked bitwise against ``gcc12`` and both
  legacy-angles builds.
* ``gcc12``: personal space intrusion. social_nav_utils contains a
  value-returning function without a return statement on the PSI path; only a
  pre-GCC-13 -O0 build (the upstream CMake default) forwards the intended value.
  The generator records the outcome of the same code under every diagnostic
  build configuration.

Usage:
  python dev/upstream_harness/srpb/generate_srpb_fixtures.py \
      --upstream-root /path/to/upstream-candidates --output-dir fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from harness_common import encode_float, generator_record, grid_ns, sha256_file, utc_now  # noqa: E402

ROOT = HERE.parents[2]
MANIFEST = HERE / "upstream_sources.sha256"
REPOSITORIES = {
    "srpb": ("https://github.com/rayvburn/srpb", "92db40f9a069d8f4427a09548a32505b2ecf951d"),
    "social_nav_utils": ("https://github.com/rayvburn/social_nav_utils", "2da250222b9640ee99eb04b067d56d2f397f9487"),
    "people_msgs_utils": ("https://github.com/rayvburn/people_msgs_utils", "754340d96f532d00a626dfbc575786c6dae88302"),
}
ROBOT_BUILD = "host-gcc13"
PSI_BUILD = "gcc12"
ROBOT_CROSS_BUILDS = ("gcc12", "host-gcc13-angles-legacy", "gcc12-angles-legacy")
PSI_CROSS_BUILDS = ("gcc12-angles-legacy",)
TOOLCHAIN_MATRIX_BUILDS = ("gcc12", "gcc12-angles-legacy", "host-gcc13", "host-gcc13-angles-legacy",
                           "host-gcc13-noreach-traps", "host-gcc13-snu-O3", "gcc12-snu-O3", "host-gcc13-ubsan")

# Default parameters of srpb_evaluation/src/main.cpp at the pinned commit.
DEFAULT_PARAMS = {"personal_space_threshold": 0.50, "goal_tolerance_xy": 0.2, "goal_tolerance_yaw": 0.2}

ROBOT_CHANNELS = ("x", "y", "z", "yaw", "cov_xx", "cov_xy", "cov_yx", "cov_yy", "cov_yawyaw",
                  "vx", "vy", "vz", "vth", "vcov_xx", "vcov_xy", "vcov_yx", "vcov_yy", "vcov_thth",
                  "goal_x", "goal_y", "goal_yaw", "obstacle_distance", "exec_time")
ROBOT_DEFAULTS = {name: 0.0 for name in ROBOT_CHANNELS}
PEOPLE_COLUMNS = ("t_s", "name", "x", "y", "yaw", "vx", "vy", "cov_xx", "cov_xy", "cov_yx", "cov_yy")
# Person log fields that no evaluated metric reads; fixed values fed to the Person constructor.
PERSON_FIXED = {"reliability": 1.0, "z": 0.0, "cov_yawyaw": 0.0, "vz": 0.0, "vth": 0.0, "vcov_xx": 0.0,
                "vcov_xy": 0.0, "vcov_yx": 0.0, "vcov_yy": 0.0, "vcov_thth": 0.0, "detection_id": 0,
                "track_age": 0, "matched": 1, "occluded": 0, "group": "none"}

SUBSTITUTE_NOTE = (
    "ROS 1 stand-in headers (dev/upstream_harness/srpb/ros_standins): geometry_msgs/std_msgs/people_msgs "
    "message structs with genmsg zero-initialisation and boost::array<double,36> covariances; "
    "tf2::Quaternion::setRPY and tf2::impl::getYaw copied from tf2 (reference: ROS 2 Jazzy tf2 0.36.22, "
    "identical bodies to ROS 1 geometry2); angles::normalize_angle/shortest_angular_distance/from_degrees "
    "copied from ROS angles 1.16.1 (legacy double-fmod variant cross-checked); tf2 frame transforms "
    "(only reached by the never-called Person/Group::transform) throw. RobotData and Person are built "
    "field-for-field as RobotLogger::robotFromString / PeopleLogger::personFromString build them "
    "(orientation and angular velocity through setRPY(0,0,value)); the logger's fixed 4/6-decimal text "
    "round trip is not applied except in cases named logger_text_*."
)


# ---------------------------------------------------------------------------
# Analytic encounters: dev-only copy of socnav_metrology.experiments.scenarios
# (protocol core-v1). Evaluated with the same numpy expressions.
# ---------------------------------------------------------------------------

DELTA = 0.8 / math.sqrt(2.0)


def _stack(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.column_stack((np.broadcast_to(x, np.shape(x)), np.broadcast_to(y, np.shape(x))))


def _const(t: np.ndarray, value: float) -> np.ndarray:
    return np.full(np.shape(t), value, dtype=np.float64)


class Motion:
    def __init__(self, position: Callable, velocity: Callable, stationary: bool = False, yaw_rate: float = 0.0):
        self.position = position
        self.velocity = velocity
        self.stationary = stationary
        self.yaw_rate = yaw_rate


def linear(x0: float, y0: float, vx: float, vy: float, t0: float = 0.0) -> Motion:
    return Motion(
        position=lambda t: _stack(x0 + vx * (t - t0), _const(t, y0) + vy * (t - t0)),
        velocity=lambda t: _stack(_const(t, vx), _const(t, vy)),
        stationary=(vx == 0.0 and vy == 0.0),
    )


def _stop_parts(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=np.float64)
    z = np.clip((t - 2.0) / 2.0, 0.0, 1.0)
    before = t <= 2.0
    after = t >= 4.0
    x = np.where(before, 1.2 * t, np.where(after, 3.6, 2.4 + 2.4 * (z - 2.5 * z**4 + 3.0 * z**5 - z**6)))
    v = np.where(before, 1.2, np.where(after, 0.0, 1.2 * (1.0 - 10.0 * z**3 + 15.0 * z**4 - 6.0 * z**5)))
    return x, v


SMOOTH_STOP = Motion(
    position=lambda t: _stack(_stop_parts(t)[0], _const(t, 2.0)),
    velocity=lambda t: _stack(_stop_parts(t)[1], _const(t, 0.0)),
)


def _theta(t: np.ndarray) -> np.ndarray:
    return math.pi + 0.4 * (np.asarray(t, dtype=np.float64) - 4.0)


ARC = Motion(
    position=lambda t: _stack(5.0 + 2.0 * np.cos(_theta(t)), 4.0 + 2.0 * np.sin(_theta(t))),
    velocity=lambda t: _stack(-0.8 * np.sin(_theta(t)), 0.8 * np.cos(_theta(t))),
    yaw_rate=0.4,
)
V01_ROBOT = Motion(
    position=lambda t: _stack(0.8 * t + 0.05 * t**2, _const(t, 2.0)),
    velocity=lambda t: _stack(0.8 + 0.1 * t, _const(t, 0.0)),
)
V02_ROBOT = Motion(
    position=lambda t: _stack(0.8 * t + t**3 / 300.0, _const(t, 2.0)),
    velocity=lambda t: _stack(0.8 + 0.01 * t**2, _const(t, 0.0)),
)
ROBOT_P01 = linear(0.0, 2.0, 1.2, 0.0)
POSITION_SCENARIOS = {
    "P01": (ROBOT_P01, linear(9.6, 2.8, -1.2, 0.0)),
    "P02": (ROBOT_P01, linear(4.8 + DELTA, 2.0 + DELTA, 0.0, 1.2, t0=4.0)),
    "P03": (ROBOT_P01, linear(1.6, 2.8, 0.8, 0.0)),
    "P04": (SMOOTH_STOP, linear(4.4, 2.0, 0.0, 1.2, t0=5.0)),
    "P05": (ARC, linear(2.2, 4.0, 0.0, 0.0)),
}
SPEED_SCENARIOS = {
    "V01": (V01_ROBOT, lambda t: 0.8 + 0.1 * t),
    "V02": (V02_ROBOT, lambda t: 0.8 + 0.01 * t**2),
    "V03": (ARC, lambda t: _const(t, 0.8)),
}
RATES = {"2p5hz": 400_000_000, "10hz": 100_000_000, "100hz": 10_000_000}


def heading(motion: Motion, t: np.ndarray) -> np.ndarray:
    """Yaw = atan2(vy, vx); hold the last moving heading while stopped; 0 if always stationary."""

    t = np.asarray(t, dtype=np.float64)
    if motion.stationary:
        return np.zeros(len(t))
    v = motion.velocity(t)
    speed = np.hypot(v[:, 0], v[:, 1])
    yaw = np.arctan2(v[:, 1], v[:, 0])
    moving = speed > 0.0
    if np.all(moving):
        return yaw
    last = 0.0
    output = np.empty(len(t))
    for index in range(len(t)):
        if moving[index]:
            last = yaw[index]
        output[index] = last
    return output


def seconds(timestamps_ns: Iterable[int]) -> np.ndarray:
    return np.asarray(list(timestamps_ns), dtype=np.int64).astype(np.float64) / 1e9


# ---------------------------------------------------------------------------
# Case construction.
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return encode_float(float(value))
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def robot_input(t_s: Iterable[float], channels: dict[str, Any], timestamps_ns: list[int] | None = None) -> dict[str, Any]:
    """Robot log channels: every channel is a scalar (constant) or a per-sample list."""

    t_list = [float(v) for v in t_s]
    record: dict[str, Any] = {"t_s": t_list}
    if timestamps_ns is not None:
        record["timestamps_ns"] = [int(v) for v in timestamps_ns]
    for name in ROBOT_CHANNELS:
        value = channels.get(name, ROBOT_DEFAULTS[name])
        if np.ndim(value) == 0:
            record[name] = float(value)
        else:
            values = [float(v) for v in np.asarray(value, dtype=np.float64).tolist()]
            if len(values) != len(t_list):
                raise ValueError(f"channel {name} length {len(values)} != {len(t_list)}")
            record[name] = values
    unknown = set(channels) - set(ROBOT_CHANNELS)
    if unknown:
        raise ValueError(f"unknown robot channels {sorted(unknown)}")
    return record


def _robot_value(record: dict[str, Any], name: str, index: int) -> float:
    value = record[name]
    return float(value if not isinstance(value, list) else value[index])


def people_input(rows: list[tuple]) -> dict[str, Any]:
    return {"columns": list(PEOPLE_COLUMNS),
            "rows": [[float(r[0]), str(r[1]), *[float(v) for v in r[2:]]] for r in rows],
            "fixed_fields": dict(PERSON_FIXED)}


def _hex(value: float) -> str:
    return float(value).hex()


def case_file_text(inputs: dict[str, Any]) -> str:
    lines: list[str] = []
    robot = inputs.get("robot")
    if robot is not None:
        n = len(robot["t_s"])
        lines.append(f"ROBOT {n}")
        for i in range(n):
            lines.append(" ".join([_hex(robot["t_s"][i])] + [_hex(_robot_value(robot, c, i)) for c in ROBOT_CHANNELS]))
    people = inputs.get("people")
    if people is not None:
        lines.append(f"PEOPLE {len(people['rows'])}")
        f = PERSON_FIXED
        for row in people["rows"]:
            t, name, x, y, yaw, vx, vy, cxx, cxy, cyx, cyy = row
            values = [f["reliability"], x, y, f["z"], yaw, cxx, cxy, cyx, cyy, f["cov_yawyaw"], vx, vy, f["vz"],
                      f["vth"], f["vcov_xx"], f["vcov_xy"], f["vcov_yx"], f["vcov_yy"], f["vcov_thth"]]
            lines.append(" ".join([_hex(t), name] + [_hex(v) for v in values]
                                  + [str(f["detection_id"]), str(f["track_age"]), str(f["matched"]),
                                     str(f["occluded"]), f["group"]]))
    params = inputs.get("parameters", DEFAULT_PARAMS)
    lines.append("PARAMS " + " ".join(_hex(params[k]) for k in
                                      ("personal_space_threshold", "goal_tolerance_xy", "goal_tolerance_yaw")))
    components = inputs.get("components")
    if components is not None:
        lines.append(f"COMPONENT {len(components['rows'])}")
        for row in components["rows"]:
            *reals, unify = row
            lines.append(" ".join([_hex(v) for v in reals] + [str(int(unify))]))
    return "\n".join(lines) + "\n"


def scenario_inputs(code: str, step_ns: int, *, with_people: bool = True, mirrored: bool = False,
                    separation: float | None = None, person_cov: tuple[float, float, float, float] | None = None,
                    world_frame_velocity: bool = False) -> dict[str, Any]:
    """Robot and person log channels for an analytic encounter on a phase-zero grid."""

    robot_motion, person_motion = POSITION_SCENARIOS[code]
    if separation is not None:
        person_motion = linear(9.6, 2.0 + separation, -1.2, 0.0)
    if mirrored:
        person_motion = linear(9.6, 2.0 - 0.8, -1.2, 0.0)
    times = grid_ns(step_ns)
    t = seconds(times)
    xy = robot_motion.position(t)
    yaw = heading(robot_motion, t)
    v = robot_motion.velocity(t)
    if world_frame_velocity:
        vx, vy = v[:, 0], v[:, 1]
    else:
        vx, vy = np.hypot(v[:, 0], v[:, 1]), np.zeros(len(t))
    channels = {"x": xy[:, 0], "y": xy[:, 1], "yaw": yaw, "vx": vx, "vy": vy, "vth": robot_motion.yaw_rate,
                "goal_x": float(xy[-1, 0]), "goal_y": float(xy[-1, 1]), "goal_yaw": float(yaw[-1])}
    inputs: dict[str, Any] = {
        "robot": robot_input(t, channels, times),
        "robot_velocity_frame": "world" if world_frame_velocity else "body",
        "scenario": {"code": code, "step_ns": step_ns, "phase_ns": 0, "duration_ns": 8_000_000_000,
                     "mirrored_person": mirrored, "separation_m": separation},
        "parameters": dict(DEFAULT_PARAMS),
    }
    if with_people:
        pxy = person_motion.position(t)
        pv = person_motion.velocity(t)
        pyaw = heading(person_motion, t)
        cov = person_cov or (0.0, 0.0, 0.0, 0.0)
        rows = [(t[i], "1", pxy[i, 0], pxy[i, 1], pyaw[i], pv[i, 0], pv[i, 1], *cov) for i in range(len(t))]
        inputs["people"] = people_input(rows)
        inputs["representable_in_episode_model"] = person_cov is None
    return inputs


def speed_inputs(code: str, step_ns: int) -> dict[str, Any]:
    motion, speed = SPEED_SCENARIOS[code]
    times = grid_ns(step_ns)
    t = seconds(times)
    xy = motion.position(t)
    yaw = heading(motion, t)
    channels = {"x": xy[:, 0], "y": xy[:, 1], "yaw": yaw, "vx": speed(t), "vy": 0.0, "vth": motion.yaw_rate,
                "goal_x": float(xy[-1, 0]), "goal_y": float(xy[-1, 1]), "goal_yaw": float(yaw[-1])}
    return {"robot": robot_input(t, channels, times), "robot_velocity_frame": "body",
            "scenario": {"code": code, "step_ns": step_ns, "phase_ns": 0, "duration_ns": 8_000_000_000},
            "parameters": dict(DEFAULT_PARAMS)}


def simple_robot(t: Iterable[float], **channels: Any) -> dict[str, Any]:
    return {"robot": robot_input(list(t), channels), "robot_velocity_frame": "body",
            "parameters": dict(DEFAULT_PARAMS)}


def quantize_logger_text(inputs: dict[str, Any]) -> dict[str, Any]:
    """Apply the SRPB logger's fixed-point text round trip (setprecision 4; people covariances 6)."""

    q4 = lambda v: float(f"{v:.4f}")  # noqa: E731  (iostream fixed + setprecision(4), then std::stod)
    q6 = lambda v: float(f"{v:.6f}")  # noqa: E731
    out = json.loads(json.dumps(inputs))
    robot = out["robot"]
    for name in ("t_s", *ROBOT_CHANNELS):
        value = robot[name]
        robot[name] = [q4(v) for v in value] if isinstance(value, list) else q4(value)
    robot.pop("timestamps_ns", None)
    if "people" in out:
        rows = []
        for row in out["people"]["rows"]:
            t, name, x, y, yaw, vx, vy, cxx, cxy, cyx, cyy = row
            rows.append([q4(t), name, q4(x), q4(y), q4(yaw), q4(vx), q4(vy), q6(cxx), q6(cxy), q6(cyx), q6(cyy)])
        out["people"]["rows"] = rows
    out["logger_text_quantization"] = "positions, yaw, velocities, goal and timestamps via '%.4f'; people covariances via '%.6f'"
    return out


# ---------------------------------------------------------------------------
# Harness execution.
# ---------------------------------------------------------------------------

# Robot log channels each metric class reads (by inspection of the pinned headers). Fixtures store only
# these; the others are fed as 0.0. run_metric re-executes every case with the full channel set and
# requires identical output, which verifies the read sets empirically.
READ_CHANNELS = {
    "vsm": ("vx", "vy"), "hsm": ("vth",), "chc": ("yaw",), "plen": ("x", "y"), "mef": (),
    "goal": ("x", "y", "yaw", "goal_x", "goal_y", "goal_yaw"), "psi": ("x", "y"),
}


def restrict_channels(inputs: dict[str, Any], metric: str) -> dict[str, Any]:
    out = dict(inputs)
    robot = dict(inputs["robot"])
    for name in ROBOT_CHANNELS:
        if name not in READ_CHANNELS[metric]:
            robot[name] = 0.0
    out["robot"] = robot
    out["robot_channels_not_read_fed_as_zero"] = [c for c in ROBOT_CHANNELS if c not in READ_CHANNELS[metric]]
    return out


RESULT_FIELDS = {
    "psi": ["psi.value", "psi.value_min", "psi.value_max", "psi.violations"],
    "vsm": ["vsm.value"], "hsm": ["hsm.value"], "chc": ["chc.value"], "plen": ["plen.value"], "mef": ["mef.value"],
    "goal": ["goal.value", "goal.xy_violated", "goal.yaw_violated"],
}


def _no_core() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class Harness:
    def __init__(self, build_dir: Path, workdir: Path, upstream_root: Path):
        self.build_dir = build_dir
        self.workdir = workdir
        self.counter = 0
        self.path_labels = [(str(upstream_root.resolve()), "<upstream-root>"), (str(ROOT), "<repo>")]

    def binary(self, config: str) -> Path:
        path = self.build_dir / config / "srpb_harness"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run build_harness.sh with config {config}")
        return path

    def run(self, config: str, inputs: dict[str, Any], mode: str) -> dict[str, Any]:
        self.counter += 1
        case_path = self.workdir / f"case_{self.counter:05d}.txt"
        case_path.write_text(case_file_text(inputs), encoding="utf-8")
        env = dict(os.environ, OMP_NUM_THREADS="1", ASAN_OPTIONS="detect_leaks=0",
                   UBSAN_OPTIONS="print_stacktrace=0")
        proc = subprocess.run(["taskset", "-c", "0-11", "nice", str(self.binary(config)), str(case_path), mode],
                              capture_output=True, text=True, env=env, preexec_fn=_no_core, timeout=120)
        results: dict[str, str] = {}
        stdout: list[str] = []
        for line in proc.stdout.splitlines():
            if line.startswith("@@ "):
                key, _, text = line[3:].partition(" ")
                results[key] = text
            elif line.strip():
                stdout.append(line)
        stderr = [self.sanitize(line) for line in proc.stderr.splitlines() if line.strip()][:6]
        return {"returncode": proc.returncode, "results": results, "stdout": stdout, "stderr": stderr}

    def sanitize(self, line: str) -> str:
        """Replace local absolute paths (anonymous release) with placeholders."""

        for path, label in self.path_labels:
            line = line.replace(path, label)
        return line


def _signal_name(returncode: int) -> str | None:
    # taskset/nice exec the harness, so a fatal signal is reported as a negative code.
    if returncode < 0:
        return signal.Signals(-returncode).name
    return None


def interpret(raw: dict[str, Any], metric: str) -> dict[str, Any]:
    """Convert raw harness output into the fixture 'expected' record."""

    results = raw["results"]
    sig = _signal_name(raw["returncode"])
    exception_key = f"{metric}.exception"
    if exception_key in results:
        type_name, _, message = results[exception_key].partition(" ")
        return {"kind": "exception", "type": type_name, "message": message, "stdout": raw["stdout"]}
    if metric == "psi" and "psi.uninitialised_fill_0.value" in results:
        observations = {}
        for pattern in ("0", "127"):
            observations[f"storage_fill_{pattern}"] = [
                encode_float(float(results[f"psi.uninitialised_fill_{pattern}.{name}"]))
                for name in ("value", "value_min", "value_max", "violations")]
        return {"kind": "indeterminate", "reason": "result members are never initialised when people_data is empty "
                "(constructor returns before compute()); values read are whatever the storage held",
                "observations": observations, "stdout": raw["stdout"]}
    fields = RESULT_FIELDS[metric]
    if sig is not None or raw["returncode"] != 0 or any(f not in results for f in fields):
        return {"kind": "abnormal_termination", "signal": sig, "returncode": raw["returncode"],
                "stdout": raw["stdout"], "stderr": raw["stderr"]}
    values = [float(results[f]) for f in fields]
    record: dict[str, Any] = {"kind": "value", "stdout": raw["stdout"], "warnings": []}
    if metric == "psi":
        record["native"] = {"cpp": "PersonalSpaceIntrusion getters (double)",
                            "fields": ["getValue", "getValueMin", "getValueMax", "getViolations"], "units": "%"}
        record["value"] = [encode_float(v) for v in values]
    elif metric == "goal":
        record["native"] = {"cpp": "GoalReached::getValue (double) + protected violation flags",
                            "fields": ["getValue", "tolerance_xy_violated_", "tolerance_yaw_violated_"]}
        record["value"] = [encode_float(v) for v in values]
    else:
        record["native"] = {"cpp": "double getValue()"}
        record["value"] = encode_float(values[0])
    return record


def interpret_components(raw: dict[str, Any], count: int) -> dict[str, Any]:
    results = raw["results"]
    if raw["returncode"] != 0 or f"component.{count - 1}.normalized" not in results:
        return {"kind": "abnormal_termination", "signal": _signal_name(raw["returncode"]),
                "returncode": raw["returncode"], "stdout": raw["stdout"], "stderr": raw["stderr"]}
    rows = [[encode_float(float(results[f"component.{i}.raw"])), encode_float(float(results[f"component.{i}.normalized"]))]
            for i in range(count)]
    return {"kind": "value", "native": {"cpp": "social_nav_utils::PersonalSpaceIntrusion getScale() before and after "
                                        "normalize()", "fields": ["raw", "normalized"], "shape": [count, 2]},
            "value": rows, "stdout": raw["stdout"], "warnings": []}


# ---------------------------------------------------------------------------
# Case catalogues.
# ---------------------------------------------------------------------------

Case = dict[str, Any]


def case(profile: str, case_id: str, purpose: str, domain: str, inputs: dict[str, Any], layer: str) -> Case:
    return {"fixture_id": f"{profile}__{case_id}__v1", "case_id": case_id, "purpose": purpose, "domain": domain,
            "layer": layer, "input": inputs}


def common_robot_cases(profile: str, layer: str) -> list[Case]:
    cases = []
    for code in POSITION_SCENARIOS:
        for rate, step in RATES.items():
            cases.append(case(profile, f"{code.lower()}_{rate}_phase0", f"{code} analytic robot motion at {rate}, "
                              "body-frame velocity (speed, 0), yaw from the analytic velocity", "advertised",
                              scenario_inputs(code, step, with_people=False), layer))
    for code in SPEED_SCENARIOS:
        for rate in ("10hz", "100hz"):
            cases.append(case(profile, f"{code.lower()}_{rate}_phase0", f"{code} supplied scalar speed as body-frame "
                              f"vx at {rate}", "advertised", speed_inputs(code, RATES[rate]), layer))
    return cases


def short_robot_cases(profile: str, layer: str) -> list[Case]:
    return [
        case(profile, "n2", "two samples (minimum for Rewinder::perform)", "advertised",
             simple_robot([0.0, 0.1], x=[0.0, 0.12], y=[1.0, 1.05], yaw=[0.1, 0.4], vx=[1.0, 1.3], vy=[0.0, 0.2],
                          vth=[0.0, 0.5], goal_x=0.12, goal_y=1.05, goal_yaw=0.4), layer),
        case(profile, "n1", "one sample: Rewinder::perform returns false before any handler",
             "outside_release_domain",
             simple_robot([0.0], x=[1.0], y=[2.0], yaw=[0.3], vx=[0.5], goal_x=9.0, goal_y=9.0, goal_yaw=2.0), layer),
        case(profile, "n0", "zero samples", "outside_release_domain", simple_robot([]), layer),
        case(profile, "duplicate_timestamp", "zero time step between two samples", "outside_release_domain",
             simple_robot([0.0, 0.1, 0.1, 0.2], x=[0.0, 0.1, 0.2, 0.3], yaw=[0.0, 0.1, 0.2, 0.3],
                          vx=[1.0, 1.0, 1.1, 1.1], vth=[0.0, 0.1, 0.2, 0.2]), layer),
    ]


def irregular_robot_case(profile: str, layer: str) -> Case:
    t = [0.0, 0.07, 0.21, 0.26, 0.5, 0.93, 1.0]
    return case(profile, "irregular_timestamps", "unequal positive time steps (Rewinder uses per-step dt)",
                "advertised",
                simple_robot(t, x=[0.0, 0.08, 0.25, 0.3, 0.61, 1.1, 1.18], y=[0.0, 0.01, 0.03, 0.02, 0.0, -0.05, -0.06],
                             yaw=[0.0, 0.1, 0.18, 0.15, 0.05, -0.1, -0.12], vx=[1.0, 1.15, 1.2, 1.18, 1.25, 1.1, 1.05],
                             vy=[0.0, 0.02, -0.01, 0.0, 0.03, 0.0, -0.02], vth=[0.0, 0.7, 0.4, -0.3, -0.5, -0.2, 0.0],
                             goal_x=1.18, goal_y=-0.06, goal_yaw=-0.12), layer)


def vsm_cases() -> list[Case]:
    profile, layer = "srpb_velocity_smoothness", "metric_class:srpb::evaluation::VelocitySmoothness"
    cases = common_robot_cases(profile, layer) + short_robot_cases(profile, layer) + [irregular_robot_case(profile, layer)]
    t = seconds(grid_ns(100_000_000))
    cases.append(case(profile, "holonomic_lateral_10hz", "holonomic base: body vy = 0.2 sin(2t), vx = 0.5",
                      "advertised", simple_robot(t, x=0.5 * t, vx=0.5, vy=0.2 * np.sin(2.0 * t)), layer))
    cases.append(case(profile, "p05_world_frame_velocity_10hz", "P05 with WORLD-frame velocity supplied instead of the "
                      "odometry body-frame twist SRPB logs (centripetal term appears)", "semantic_diagnostic",
                      scenario_inputs("P05", 100_000_000, with_people=False, world_frame_velocity=True), layer))
    return cases


def hsm_cases() -> list[Case]:
    profile, layer = "srpb_heading_change_smoothness", "metric_class:srpb::evaluation::HeadingChangeSmoothness"
    cases = common_robot_cases(profile, layer) + short_robot_cases(profile, layer) + [irregular_robot_case(profile, layer)]
    t = seconds(grid_ns(100_000_000))
    cases.append(case(profile, "varying_yaw_rate_10hz", "angular velocity 0.4 sin(t) (rad/s)", "advertised",
                      simple_robot(t, vth=0.4 * np.sin(t)), layer))
    cases.append(case(profile, "yaw_rate_beyond_pi_wrap", "angular velocity stored as a quaternion yaw: |w| > pi "
                      "rad/s wraps through setRPY/getYaw", "advertised",
                      simple_robot([0.0, 0.1, 0.2, 0.3], vth=[3.0, 3.3, 3.6, -3.5]), layer))
    return cases


def chc_cases() -> list[Case]:
    profile, layer = "srpb_cumulative_heading_change", "metric_class:srpb::evaluation::CumulativeHeadingChange"
    cases = common_robot_cases(profile, layer) + short_robot_cases(profile, layer) + [irregular_robot_case(profile, layer)]
    t = seconds(grid_ns(100_000_000))
    cases.append(case(profile, "zigzag_heading_10hz", "heading 0.3 sin(3t)", "advertised",
                      simple_robot(t, yaw=0.3 * np.sin(3.0 * t)), layer))
    cases.append(case(profile, "unwrapped_yaw_input_crossing_pi", "continuous (unwrapped) yaw 2.8 -> 3.6 rad; "
                      "the quaternion round trip wraps it to (-pi, pi]", "advertised",
                      simple_robot([0.0, 0.1, 0.2, 0.3, 0.4], yaw=[2.8, 3.0, 3.2, 3.4, 3.6]), layer))
    cases.append(case(profile, "wrapped_yaw_input_crossing_pi", "same heading supplied already wrapped", "advertised",
                      simple_robot([0.0, 0.1, 0.2, 0.3, 0.4],
                                   yaw=[2.8, 3.0, 3.2 - 2 * math.pi, 3.4 - 2 * math.pi, 3.6 - 2 * math.pi]), layer))
    return cases


def plen_cases() -> list[Case]:
    profile, layer = "srpb_path_linear_length", "metric_class:srpb::evaluation::PathLinearLength"
    cases = common_robot_cases(profile, layer) + short_robot_cases(profile, layer) + [irregular_robot_case(profile, layer)]
    t = seconds(grid_ns(100_000_000))
    xy = ROBOT_P01.position(t)
    cases.append(case(profile, "p01_far_origin_1e6_10hz", "P01 robot path translated by (+1e6, -1e6) m", "advertised",
                      simple_robot(t, x=xy[:, 0] + 1.0e6, y=xy[:, 1] - 1.0e6), layer))
    cases.append(case(profile, "stationary_10hz", "stationary robot", "advertised",
                      simple_robot(t, x=3.0, y=4.0), layer))
    cases.append(case(profile, "zigzag_path", "alternating lateral steps", "advertised",
                      simple_robot([0.0, 0.1, 0.2, 0.3, 0.4], x=[0.0, 0.1, 0.2, 0.3, 0.4], y=[0.0, 0.1, -0.1, 0.1, 0.0]),
                      layer))
    return cases


def mef_cases() -> list[Case]:
    profile, layer = "srpb_motion_efficiency", "metric_class:srpb::evaluation::MotionEfficiency"
    cases = common_robot_cases(profile, layer) + short_robot_cases(profile, layer) + [irregular_robot_case(profile, layer)]
    epoch_ns = [1_727_222_400_123_456_789 + k * 100_000_000 for k in range(81)]
    cases.append(case(profile, "absolute_epoch_stamps_10hz", "absolute ROS-time stamps (~1.7e9 s) as float64 seconds",
                      "advertised", {**simple_robot([ns / 1e9 for ns in epoch_ns]),
                                     "timestamps_ns_source": epoch_ns}, layer))
    return cases


def goal_cases() -> list[Case]:
    profile, layer = "srpb_goal_reached", "metric_class:srpb::evaluation::GoalReached"
    cases = common_robot_cases(profile, layer) + short_robot_cases(profile, layer) + [irregular_robot_case(profile, layer)]
    t = [0.0, 0.1, 0.2]
    base = dict(x=[0.0, 0.5, 1.0], y=[0.0, 0.0, 0.0], yaw=[0.0, 0.0, 0.0])
    for label, gx, gy, gyaw in (("xy_0p19", 1.19, 0.0, 0.0), ("xy_exactly_0p2", 1.2, 0.0, 0.0),
                                ("xy_0p21", 1.21, 0.0, 0.0), ("xy_pythagorean_0p2", 1.12, 0.16, 0.0),
                                ("yaw_0p19", 1.0, 0.0, 0.19), ("yaw_0p21", 1.0, 0.0, 0.21),
                                ("yaw_minus_0p21", 1.0, 0.0, -0.21)):
        cases.append(case(profile, f"goal_offset_{label}", f"goal offset {label} from the final pose", "advertised",
                          simple_robot(t, **base, goal_x=gx, goal_y=gy, goal_yaw=gyaw), layer))
    cases.append(case(profile, "yaw_across_pi", "final yaw 3.1, goal yaw -3.1: shortest angular distance 0.083 rad",
                      "advertised", simple_robot(t, x=[0.0, 0.5, 1.0], yaw=[3.0, 3.05, 3.1], goal_x=1.0,
                                                 goal_yaw=-3.1), layer))
    cases.append(case(profile, "goal_changes_over_time", "per-sample goal field; only the last sample's goal is used",
                      "advertised", simple_robot(t, **base, goal_x=[5.0, 5.0, 1.0], goal_y=[5.0, 5.0, 0.0],
                                                 goal_yaw=[1.0, 1.0, 0.0]), layer))
    tight = simple_robot(t, **base, goal_x=1.15, goal_y=0.0, goal_yaw=0.0)
    tight["parameters"] = {**DEFAULT_PARAMS, "goal_tolerance_xy": 0.1}
    cases.append(case(profile, "class_default_xy_tolerance_0p1", "GoalReached class default tolerance_xy=0.1 "
                      "(main.cpp passes 0.2); 0.15 m offset", "advertised", tight, layer))
    return cases


def psi_cases() -> list[Case]:
    profile, layer = "srpb_personal_space_intrusion", "metric_class:srpb::evaluation::PersonalSpaceIntrusion"
    cases = []
    for code in POSITION_SCENARIOS:
        for rate, step in RATES.items():
            cases.append(case(profile, f"{code.lower()}_{rate}_phase0", f"{code} analytic encounter at {rate}; person "
                              "velocity/heading from the analytic model; zero pose covariance", "advertised",
                              scenario_inputs(code, step), layer))
    for separation in (0.0, 0.3, 0.55, 0.8, 1.2, 2.0, 3.2, 6.0):
        cm = int(round(separation * 100))
        cases.append(case(profile, f"opposing_pass_sep{cm}cm_10hz", f"opposing pass (P01 geometry) at centre "
                          f"separation {separation} m: sweep through the Gaussian's range", "advertised",
                          scenario_inputs("P01", 100_000_000, separation=separation), layer))
    for rate in ("10hz", "100hz"):
        cases.append(case(profile, f"p01_mirrored_{rate}", "P01 with the person passing on the robot's other side "
                          "(robot behind-right of the person after the pass)", "advertised",
                          scenario_inputs("P01", RATES[rate], mirrored=True), layer))
    cases.append(case(profile, "p01_person_covariance_10hz", "P01 with constant person pose covariance "
                      "[[0.04, 0.01], [0.01, 0.09]] m^2", "advertised",
                      scenario_inputs("P01", 100_000_000, person_cov=(0.04, 0.01, 0.01, 0.09)), layer))

    # Multiple people per timestamp.
    times = grid_ns(100_000_000)
    t = seconds(times)
    base = scenario_inputs("P01", 100_000_000)
    others = [("1", POSITION_SCENARIOS["P01"][1]), ("2", POSITION_SCENARIOS["P03"][1])]
    rows = []
    for i in range(len(t)):
        for name, motion in others:
            p = motion.position(t[i:i + 1])[0]
            v = motion.velocity(t[i:i + 1])[0]
            rows.append((t[i], name, p[0], p[1], heading(motion, t[i:i + 1])[0], v[0], v[1], 0.0, 0.0, 0.0, 0.0))
    two = dict(base, people=people_input(rows))
    cases.append(case(profile, "two_people_p01_p03_10hz", "two people per timestamp (P01 and P03 persons)",
                      "advertised", two, layer))
    times = grid_ns(400_000_000)
    t = seconds(times)
    base = scenario_inputs("P01", 400_000_000)
    others = [("1", POSITION_SCENARIOS["P01"][1]), ("2", POSITION_SCENARIOS["P03"][1]), ("3", linear(4.8, 0.5, 0.0, 0.0))]
    rows = []
    for i in range(len(t)):
        for name, motion in others:
            p = motion.position(t[i:i + 1])[0]
            v = motion.velocity(t[i:i + 1])[0]
            rows.append((t[i], name, p[0], p[1], heading(motion, t[i:i + 1])[0], v[0], v[1], 0.0, 0.0, 0.0, 0.0))
    cases.append(case(profile, "three_people_2p5hz", "three people including a stationary one", "advertised",
                      dict(base, people=people_input(rows)), layer))

    # Stationary person far away: every Gaussian underflows to exactly 0.
    t = seconds(grid_ns(400_000_000))
    far = scenario_inputs("P01", 400_000_000)
    far["people"] = people_input([(ti, "1", 60.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) for ti in t])
    cases.append(case(profile, "far_stationary_person_underflow", "person ~60 m away: all Gaussians are exactly 0.0; "
                      "max_elem keeps its numeric_limits<double>::min() initialiser", "advertised", far, layer))

    # Detection gaps and the last-timestamp bookkeeping.
    gap = scenario_inputs("P01", 100_000_000)
    gap["people"]["rows"] = [r for r in gap["people"]["rows"] if not (3.0 < r[0] < 5.0)]
    gap["representable_in_episode_model"] = False
    cases.append(case(profile, "person_absent_3s_to_5s_10hz", "person not detected for 3 s < t < 5 s: those steps are "
                      "excluded from the duration", "advertised", gap, layer))
    nolast = scenario_inputs("P01", 100_000_000)
    nolast["people"]["rows"] = nolast["people"]["rows"][:-1]
    nolast["representable_in_episode_model"] = False
    cases.append(case(profile, "person_absent_at_last_timestamp_10hz", "no detection at the final robot timestamp "
                      "(no last-step carry-over)", "advertised", nolast, layer))
    two_samples = {"robot": robot_input([0.0, 0.1], {"x": [0.0, 0.12], "y": [0.0, 0.0]}),
                   "people": people_input([(0.0, "1", 1.0, 0.3, math.pi, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                           (0.1, "1", 0.9, 0.3, math.pi, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0)]),
                   "parameters": dict(DEFAULT_PARAMS), "robot_velocity_frame": "body"}
    cases.append(case(profile, "n2", "two robot samples with a person at both", "advertised", two_samples, layer))
    one = {"robot": robot_input([0.0], {"x": [0.0]}),
           "people": people_input([(0.0, "1", 0.5, 0.0, math.pi, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0)]),
           "parameters": dict(DEFAULT_PARAMS), "robot_velocity_frame": "body"}
    cases.append(case(profile, "n1", "one robot sample: Rewinder::perform returns false; statistics of an empty set",
                      "outside_release_domain", one, layer))
    empty_people = scenario_inputs("P01", 400_000_000, with_people=False)
    empty_people["people"] = people_input([])
    cases.append(case(profile, "no_people", "empty people log: the constructor skips compute()",
                      "outside_release_domain", empty_people, layer))
    desync = scenario_inputs("P01", 100_000_000)
    desync["people"]["rows"] = [[r[0] + 0.05, *r[1:]] for r in desync["people"]["rows"]]
    desync["representable_in_episode_model"] = False
    cases.append(case(profile, "people_timestamps_offset_50ms", "people stamps never equal a robot stamp",
                      "outside_release_domain", desync, layer))
    stall = scenario_inputs("P01", 100_000_000)
    stall_rows = stall["people"]["rows"]
    stall_rows.insert(20, [stall_rows[20][0] - 0.05, *stall_rows[20][1:]])
    stall["representable_in_episode_model"] = False
    cases.append(case(profile, "stray_people_timestamp_stalls_rewinder", "one extra people row whose stamp is not a "
                      "robot stamp: every later row is skipped", "outside_release_domain", stall, layer))
    cases.append(case(profile, "logger_text_p01_100hz", "P01 at 100 Hz after the SRPB logger text round trip "
                      "(4 decimals)", "semantic_diagnostic", quantize_logger_text(scenario_inputs("P01", 10_000_000)),
                      layer))
    return cases


def psi_component_cases() -> list[Case]:
    profile = "srpb_personal_space_intrusion"
    layer = "component:social_nav_utils::PersonalSpaceIntrusion(...,unify=true).normalize().getScale()"
    cases = []
    # Upstream unit-test vectors (social_nav_utils/test/test_personal_space_intrusion.cpp).
    unit = [
        [3.13779826339, 5.19603112355, 2.53422628911270, 0.127649644158897, -9.01197659836358e-08,
         -9.01197659853060e-08, 0.127649597818208, 3.00, 0.75, 1.33, 2.68779826339000, 4.74603112355000, 1],
        [3.13779826339, 5.19603112355, 2.53422628911270, 0.127649644158897, -9.01197659836358e-08,
         -9.01197659853060e-08, 0.127649597818208, 3.00, 0.75, 1.33, 3.03779826339000, 8.24603112355000, 1],
        [1.123, 7.321, 0.345678938849738, 1.321654, 0.456321, 0.456321, 0.321654, 2.00, 0.50, 1.00, 1.173, 7.821, 1],
    ]
    cases.append(case(profile, "component_upstream_unit_test_vectors", "upstream test_personal_space_intrusion.cpp "
                      "inputs (raw expected 0.122746777488856, 0.0106003940784025, 0.0956295 at 1e-5)", "advertised",
                      {"components": {"columns": ["px", "py", "pyaw", "cov_xx", "cov_xy", "cov_yx", "cov_yy",
                                                  "var_front", "var_rear", "var_side", "rx", "ry", "unify"],
                                      "rows": unit}}, layer))
    directions = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi, -3 * math.pi / 4, -math.pi / 2,
                  -math.pi / 4]
    distances = [0.0, 0.1, 0.3, 0.5, 0.8, 1.2, 2.0, 3.5, 6.0]
    for yaw_label, yaw in (("yaw0", 0.0), ("yawhalfpi", math.pi / 2), ("yawpi", math.pi), ("yawm2p5", -2.5)):
        for speed in (0.0, 0.6, 1.2):
            var_h = max(2.0 * speed, 0.5)
            rows = []
            for direction in directions:
                for d in distances:
                    angle = yaw + direction
                    rows.append([1.0, 2.0, yaw, 0.0, 0.0, 0.0, 0.0, var_h, 0.5 * var_h, (2.0 / 3.0) * var_h,
                                 1.0 + d * math.cos(angle), 2.0 + d * math.sin(angle), 1])
            cases.append(case(profile, f"component_sweep_{yaw_label}_speed{int(speed * 10):02d}",
                              f"Gaussian range sweep: person yaw {yaw_label}, speed {speed} m/s (SRPB variances), "
                              "8 directions x 9 distances", "advertised",
                              {"components": {"columns": ["px", "py", "pyaw", "cov_xx", "cov_xy", "cov_yx", "cov_yy",
                                                          "var_front", "var_rear", "var_side", "rx", "ry", "unify"],
                                              "rows": rows,
                                              "variance_rule": "var_front=max(2|v|,0.5), var_rear=var_front/2, "
                                                               "var_side=2/3 var_front"}}, layer))
    rows = []
    for direction in directions:
        for d in (0.0, 0.4, 1.0, 2.5):
            rows.append([0.5, -1.0, 0.7, 0.05, 0.012, 0.012, 0.03, 1.2, 0.6, 0.8,
                         0.5 + d * math.cos(0.7 + direction), -1.0 + d * math.sin(0.7 + direction), 1])
    cases.append(case(profile, "component_sweep_with_pose_covariance", "sweep with a non-zero person pose covariance",
                      "advertised", {"components": {"columns": ["px", "py", "pyaw", "cov_xx", "cov_xy", "cov_yx",
                                                                "cov_yy", "var_front", "var_rear", "var_side", "rx",
                                                                "ry", "unify"], "rows": rows}}, layer))
    return cases


# ---------------------------------------------------------------------------
# Provenance and main.
# ---------------------------------------------------------------------------


def verify_upstream(root: Path) -> list[dict[str, Any]]:
    records = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        actual = sha256_file(root / relative)
        if actual != digest:
            raise RuntimeError(f"upstream hash mismatch for {relative}: expected {digest}, got {actual}")
        repo = relative.split("/", 1)[0]
        records.append({"repository": REPOSITORIES[repo][0], "commit": REPOSITORIES[repo][1],
                        "path": relative.split("/", 1)[1], "sha256": digest})
    for repo, (_, commit) in REPOSITORIES.items():
        git = root / repo / ".git"
        if git.exists():
            head = subprocess.run(["git", "-C", str(root / repo), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
            if head != commit:
                raise RuntimeError(f"{repo} HEAD {head} != pinned {commit}")
    return records


def build_record(build_dir: Path, config: str) -> dict[str, Any]:
    info = {}
    for line in (build_dir / config / "build-info.txt").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        info[key] = value
    info["binary_sha256"] = sha256_file(build_dir / config / "srpb_harness")
    disassembly = build_dir / config / "disassembly_calculateGaussian_Vector2d.txt"
    if disassembly.exists():
        lines = [line.split("\t", 1)[-1].strip() for line in disassembly.read_text(encoding="utf-8").splitlines()
                 if line.startswith(" ")]
        info["return_less_overload_epilogue"] = lines[-4:]
    template = build_dir / config / "disassembly_calculateGaussian_template.txt"
    if template.exists():
        lines = [line.split("\t", 1)[-1].strip() for line in template.read_text(encoding="utf-8").splitlines()
                 if line.startswith(" ")]
        info["inner_template_epilogue"] = lines[-6:]
    return info


def run_metric(harness: Harness, cases: list[Case], metric: str, primary: str, cross: tuple[str, ...]) -> None:
    for item in cases:
        full = item["input"]
        item["input"] = restrict_channels(full, metric)
        raw = harness.run(primary, item["input"], metric)
        expected = interpret(raw, metric)
        full_expected = interpret(harness.run(primary, full, metric), metric)
        if json.dumps(full_expected, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise RuntimeError(f"{item['fixture_id']}: output depends on a channel outside READ_CHANNELS[{metric}]")
        agreements = []
        for config in cross:
            other = interpret(harness.run(config, item["input"], metric), metric)
            if json.dumps(other, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise RuntimeError(f"{item['fixture_id']}: {config} disagrees with {primary}: {other} vs {expected}")
            agreements.append(config)
        expected["executed_with"] = primary
        expected["identical_under"] = agreements
        item["expected"] = expected


def run_components(harness: Harness, cases: list[Case]) -> None:
    for item in cases:
        count = len(item["input"]["components"]["rows"])
        expected = interpret_components(harness.run(PSI_BUILD, item["input"], "psi_component"), count)
        agreements = []
        for config in PSI_CROSS_BUILDS:
            other = interpret_components(harness.run(config, item["input"], "psi_component"), count)
            if json.dumps(other, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise RuntimeError(f"{item['fixture_id']}: {config} disagrees with {PSI_BUILD}")
            agreements.append(config)
        expected["executed_with"] = PSI_BUILD
        expected["identical_under"] = agreements
        item["expected"] = expected


def toolchain_matrix(harness: Harness, component_case: Case, episode_case: Case) -> list[dict[str, Any]]:
    """Outcome of the same unmodified PSI code under every diagnostic build."""

    rows = []
    for config in TOOLCHAIN_MATRIX_BUILDS:
        comp = harness.run(config, component_case["input"], "psi_component")
        episode = harness.run(config, episode_case["input"], "psi")
        rows.append({
            "config": config,
            "component_case": component_case["case_id"],
            "component_outcome": interpret_components(comp, len(component_case["input"]["components"]["rows"])),
            "episode_case": episode_case["case_id"],
            "episode_outcome": interpret(episode, "psi"),
            "stderr_head": (comp["stderr"] + episode["stderr"])[:4],
        })
    return rows


def dump_compact(value: Any, indent: int = 0) -> str:
    """JSON with one key per line and lists of scalars on a single line (sorted keys, no NaN)."""

    pad = " " * (indent + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [f"{pad}{json.dumps(k)}: {dump_compact(value[k], indent + 1)}" for k in sorted(value)]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    if isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
            return json.dumps(value, allow_nan=False, separators=(", ", ": "))
        items = [f"{pad}{dump_compact(v, indent + 1)}" for v in value]
        return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"
    return json.dumps(value, allow_nan=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True,
                        help="directory holding srpb/, social_nav_utils/, people_msgs_utils/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    args = parser.parse_args()
    files = verify_upstream(args.upstream_root)
    generator = generator_record(Path(__file__), ROOT)
    generator["harness_cpp_sha256"] = sha256_file(HERE / "srpb_harness.cpp")
    generator["build_script_sha256"] = sha256_file(HERE / "build_harness.sh")
    generator["standins_sha256"] = {str(p.relative_to(HERE)): sha256_file(p)
                                    for p in sorted((HERE / "ros_standins").rglob("*.h"))}
    builds = {config: build_record(args.build_dir, config) for config in TOOLCHAIN_MATRIX_BUILDS}
    catalogue = {
        "srpb_velocity_smoothness": ("vsm", vsm_cases()),
        "srpb_heading_change_smoothness": ("hsm", hsm_cases()),
        "srpb_cumulative_heading_change": ("chc", chc_cases()),
        "srpb_path_linear_length": ("plen", plen_cases()),
        "srpb_motion_efficiency": ("mef", mef_cases()),
        "srpb_goal_reached": ("goal", goal_cases()),
        "srpb_personal_space_intrusion": ("psi", psi_cases()),
    }
    with tempfile.TemporaryDirectory(prefix="srpb_harness_") as tmp:
        harness = Harness(args.build_dir, Path(tmp), args.upstream_root)
        outputs = {}
        for slug, (metric, cases) in catalogue.items():
            if metric == "psi":
                run_metric(harness, cases, metric, PSI_BUILD, PSI_CROSS_BUILDS)
                components = psi_component_cases()
                run_components(harness, components)
                matrix = toolchain_matrix(harness, components[0], next(c for c in cases if c["case_id"] == "p01_10hz_phase0"))
                outputs[slug] = (cases + components, {"toolchain_matrix": matrix}, PSI_BUILD, PSI_CROSS_BUILDS)
            else:
                run_metric(harness, cases, metric, ROBOT_BUILD, ROBOT_CROSS_BUILDS)
                outputs[slug] = (cases, {}, ROBOT_BUILD, ROBOT_CROSS_BUILDS)
    for slug, (cases, extra, primary, cross) in outputs.items():
        ids = [c["fixture_id"] for c in cases]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"duplicate fixture ids in {slug}")
        for item in cases:
            item["input"] = _jsonable(item["input"])
        document = {
            "schema_version": 1,
            "generated_at_utc": utc_now(),
            "generator": generator,
            "upstream": {
                "repository": REPOSITORIES["srpb"][0],
                "commit": REPOSITORIES["srpb"][1],
                "dependencies": {k: {"repository": v[0], "commit": v[1]} for k, v in REPOSITORIES.items() if k != "srpb"},
                "files": files,
                "execution_scope": "unmodified pinned C++ sources compiled against ROS 1 stand-in headers; metric "
                                   "classes constructed with main.cpp default parameters; getters printed with %.17g",
                "substitutes": SUBSTITUTE_NOTE,
                "primary_build": primary,
                "cross_check_builds": list(cross),
                "builds": {k: builds[k] for k in (primary, *cross)},
                **extra,
            },
            "cases": cases,
        }
        path = args.output_dir / slug / "golden.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump_compact(document) + "\n", encoding="utf-8")
        kinds: dict[str, int] = {}
        for item in cases:
            kinds[item["expected"]["kind"]] = kinds.get(item["expected"]["kind"], 0) + 1
        print(f"{path}: {len(cases)} cases {kinds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
