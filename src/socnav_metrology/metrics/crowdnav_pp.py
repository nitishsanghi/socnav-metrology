"""Ports of pinned CrowdNav++ episode-score semantics (commit 390773137be0).

Our own implementation of the test-phase episode scores of
Shuijing725/CrowdNav_Prediction_AttnGraph at commit
390773137be04ed14e27620dc5fd7c5e1a5b1f62 (upstream licence: MIT, Copyright (c)
2023 Shuijing Liu; see dev/upstream_harness/crowdnav_pp/NOTES.md). No upstream
source is copied. The functions reproduce, for a recorded episode replayed on
its sampling grid (simulator ``time_step`` = sampling interval), the behaviour
of ``CrowdSimVarNum.calc_reward`` and ``calc_human_future_traj`` (test phase,
``danger_zone='future'``), ``CrowdSim.detect_visible`` and the per-episode
bookkeeping and aggregation of ``rl/evaluation.evaluate``:

* step k of an episode scores the state *before* its action (sample j = k-1);
  a step is Timeout if the accumulated ``global_time >= time_limit - 1``, else
  Collision if any person's centre distance minus the person's radius minus the
  robot radius is ``< 0``, else ReachGoal if the robot centre is ``<`` the goal
  radius from the goal, else Danger if the robot's current centre is ``<``
  ``robot_radius + config humans radius`` from any visible person's
  ground-truth future centre ``j + i*pred_interval`` (i = 1..predict_steps);
* ``global_time`` starts at the integer 0 and accumulates ``+= time_step``;
* invisible people (outside the sensor range, measured edge to edge) have their
  future centres replaced by (15, 15);
* the evaluation counts Danger steps over all steps including the terminal
  one, pools Danger ``min_dist`` values (centre distances), and accumulates path
  length over float32-transported observations, replacing the final
  displacement by the jump to the next (auto-reset) episode's start.

Arithmetic follows the same operation order and numpy/Python calls so that
values agree bitwise with the executed upstream code on the same platform.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

INVISIBLE_POSITION_M = 15.0
UNICYCLE_GOAL_RADIUS_M = 0.6
TERMINAL_INFOS = ("Timeout", "Collision", "ReachGoal")
ACCUMULATORS = ("float32", "float64")


class CrowdNavPPDomainError(ValueError):
    """Input outside the supported domain; ``code`` names the reason."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class CrowdNavPPParams:
    """Simulator/evaluation parameters (defaults: crowd_nav/configs/config.py)."""

    time_step: float
    time_limit: float = 50
    robot_radius: float = 0.3
    humans_config_radius: float = 0.3
    predict_steps: int = 5
    pred_timestep: float = 0.25
    sensor_range: float = 5.0
    robot_fov_factor: float = 2.0
    kinematics: str = "holonomic"

    @property
    def pred_interval(self) -> int:
        return native_pred_interval(self.pred_timestep, self.time_step)

    @property
    def buffer_len(self) -> int:
        return self.predict_steps * self.pred_interval

    @property
    def goal_radius(self) -> float:
        return UNICYCLE_GOAL_RADIUS_M if self.kinematics == "unicycle" else self.robot_radius

    @property
    def intrusion_threshold(self) -> float:
        return self.robot_radius + self.humans_config_radius


def native_pred_interval(pred_timestep: float, time_step: float) -> int:
    """Sample stride between ground-truth future positions.

    Python float floor division, as configured upstream: 0.25 // 0.1 == 2.0 and
    0.25 // 0.01 == 24.0 (horizons 1.0 s and 1.2 s), 0.25 // 0.4 == 0.0.
    """

    return int(pred_timestep // time_step)


@dataclass(frozen=True)
class StepRecord:
    sample_index: int
    global_time: float | int
    info: str  # Nothing | Danger | Timeout | Collision | ReachGoal
    min_danger_dist: Any  # numpy.float64 for Danger steps, else None
    visible: tuple[bool, ...]
    future_window_complete: bool


@dataclass(frozen=True)
class EpisodeTrace:
    steps: tuple[StepRecord, ...]
    params: CrowdNavPPParams
    diagnostics: tuple[str, ...] = ()

    @property
    def outcome(self) -> str:
        return self.steps[-1].info

    @property
    def terminal_index(self) -> int:
        return self.steps[-1].sample_index

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def terminal_global_time(self) -> float | int:
        return self.steps[-1].global_time


# ---------------------------------------------------------------------------
# Per-state tests
# ---------------------------------------------------------------------------


def any_collision(robot: tuple[float, float], people: Sequence[tuple[float, float]], people_radius: Sequence[float],
                  robot_radius: float) -> bool:
    """Edge gap below zero with any person, people checked in order (Python float arithmetic)."""

    rx, ry = robot
    for (px, py), radius in zip(people, people_radius):
        gap = ((px - rx) ** 2 + (py - ry) ** 2) ** (1 / 2) - radius - robot_radius
        if gap < 0:
            return True
    return False


def goal_reached(robot: tuple[float, float], goal: tuple[float, float], goal_radius: float) -> bool:
    return bool(np.linalg.norm(np.array(robot) - np.array(goal)) < goal_radius)


def person_visible(robot: tuple[float, float], robot_velocity: tuple[float, float], person: tuple[float, float],
                   robot_radius: float, person_radius: float, sensor_range: float, fov_rad: float) -> bool:
    """Robot field-of-view (heading from its velocity) and edge-to-edge sensor range test."""

    heading = np.arctan2(robot_velocity[1], robot_velocity[0])
    facing = np.array([np.cos(heading), np.sin(heading)])
    facing = facing / np.linalg.norm(facing)
    towards = np.array([person[0] - robot[0], person[1] - robot[1]])
    towards = towards / np.linalg.norm(towards)
    bearing = np.arccos(np.clip(np.dot(facing, towards), a_min=-1, a_max=1))
    in_view = np.abs(bearing) <= fov_rad / 2
    gap = np.linalg.norm([robot[0] - person[0], robot[1] - person[1]]) - robot_radius - person_radius
    return bool(in_view and gap <= sensor_range)


def future_window(people_xy: np.ndarray, sample_index: int, params: CrowdNavPPParams,
                  visible: Sequence[bool]) -> tuple[np.ndarray, bool]:
    """Ground-truth future centres (predict_steps, people, 2); missing samples are NaN."""

    stride = params.pred_interval
    count = people_xy.shape[0]
    window = np.full((params.predict_steps, count, 2), np.nan)
    complete = True
    if count == 0:  # nothing to look up: an empty window is complete
        return window, complete
    for row in range(params.predict_steps):
        index = sample_index + (row + 1) * stride
        if index < people_xy.shape[1]:
            window[row] = people_xy[:, index, :]
        else:
            complete = False
    hidden = np.logical_not(np.asarray(visible, dtype=bool)) if count else np.zeros(0, dtype=bool)
    window[:, hidden, :] = INVISIBLE_POSITION_M
    return window, complete


def future_intrusion(robot: tuple[float, float], window: np.ndarray, threshold: float) -> tuple[bool, Any]:
    """Whether the robot's current centre is closer than ``threshold`` to any future centre, and the closest."""

    distances = np.linalg.norm(window - np.array([robot[0], robot[1]]), axis=-1)
    flagged = distances < threshold
    if np.any(flagged):
        return True, np.amin(distances[flagged])
    return False, None


# ---------------------------------------------------------------------------
# Episode replay
# ---------------------------------------------------------------------------


def _as_people(people_xy: Any, count: int) -> np.ndarray:
    array = np.asarray(people_xy, dtype=np.float64)
    if count == 0:
        return np.zeros((0, array.shape[1] if array.ndim == 3 else 0, 2))
    if array.ndim != 3 or array.shape[0] != count or array.shape[2] != 2:
        raise CrowdNavPPDomainError("misaligned_tracks", "people_xy must have shape (people, samples, 2)")
    return array


def _check_static(robot: np.ndarray, goal: tuple[float, float], people: np.ndarray, radii: list[float],
                  params: CrowdNavPPParams) -> None:
    values = [params.time_step, params.time_limit, params.robot_radius, params.humans_config_radius,
              params.pred_timestep, params.sensor_range, *goal, *radii]
    if not (np.all(np.isfinite(robot)) and np.all(np.isfinite(people)) and all(math.isfinite(v) for v in values)):
        raise CrowdNavPPDomainError("nonfinite_input", "positions, radii and parameters must be finite")
    if params.robot_radius < 0 or params.humans_config_radius < 0 or any(r < 0 for r in radii):
        raise CrowdNavPPDomainError("negative_radius", "radii must be non-negative")
    if params.robot_fov_factor != 2.0:
        raise CrowdNavPPDomainError("unsupported_fov", "only config.robot.FOV = 2 (full circle) is supported")
    if params.predict_steps < 1:
        raise CrowdNavPPDomainError("invalid_predict_steps", "predict_steps must be at least 1")


def simulate_episode(robot_xy: Any, goal_xy: Sequence[float], people_xy: Any, people_radius: Sequence[float],
                     params: CrowdNavPPParams, *, strict: bool = True) -> EpisodeTrace:
    """Replay a recorded episode through the native per-step scoring until the first terminal step.

    ``robot_xy`` (N, 2) and ``people_xy`` (P, M, 2) share the sampling grid
    (sample j at time j*time_step); people tracks may extend beyond the robot's
    to supply future positions. ``strict`` rejects inputs outside the supported
    domain; ``strict=False`` reproduces upstream behaviour where it still
    produces a result (incomplete future windows count as not intruding).
    """

    robot = np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2))
    goal = (float(goal_xy[0]), float(goal_xy[1]))
    radii = [float(r) for r in people_radius]
    people = _as_people(people_xy, len(radii))
    if not (params.time_step > 0):
        raise CrowdNavPPDomainError("invalid_time_step", "time_step must be positive")
    if params.kinematics not in ("holonomic", "unicycle"):
        raise CrowdNavPPDomainError("unsupported_kinematics", params.kinematics)
    if strict:
        _check_static(robot, goal, people, radii, params)
    if params.pred_interval < 1:
        raise CrowdNavPPDomainError("pred_interval_zero", "int(pred_timestep // time_step) is 0: upstream slices "
                                    "the future buffer with step 0 (ValueError)")
    dt = params.time_step
    fov_rad = np.pi * params.robot_fov_factor
    threshold = params.intrusion_threshold
    samples = people.shape[1] if radii else None
    diagnostics: list[str] = []
    steps: list[StepRecord] = []
    global_time: float | int = 0
    robot_rows = robot.tolist()
    for j, (rx, ry) in enumerate(robot_rows):
        if samples is not None and j >= samples:
            raise CrowdNavPPDomainError("human_track_too_short", f"no person sample at robot sample {j}")
        if j == 0:
            velocity = (0, 0)
        else:
            px, py = robot_rows[j - 1]
            velocity = ((rx - px) / dt, (ry - py) / dt)
        current = [tuple(people[h, j].tolist()) for h in range(len(radii))]
        visible = tuple(person_visible((rx, ry), velocity, current[h], params.robot_radius, radii[h],
                                       params.sensor_range, fov_rad) for h in range(len(radii)))
        window, complete = future_window(people, j, params, visible)
        collision = any_collision((rx, ry), current, radii, params.robot_radius)
        reached = goal_reached((rx, ry), goal, params.goal_radius)
        danger, closest = future_intrusion((rx, ry), window, threshold)
        if global_time >= params.time_limit - 1:
            info = "Timeout"
        elif collision:
            info = "Collision"
        elif reached:
            info = "ReachGoal"
        elif danger:
            info = "Danger"
        else:
            info = "Nothing"
        steps.append(StepRecord(j, global_time, info, closest if info == "Danger" else None, visible, complete))
        if info in TERMINAL_INFOS:
            if not complete:
                diagnostics.append("future_window_incomplete_at_terminal_step")
            return EpisodeTrace(tuple(steps), params, tuple(diagnostics))
        if not complete:
            if strict:
                raise CrowdNavPPDomainError("future_window_exhausted",
                                            f"future samples missing for non-terminal sample {j}")
            diagnostics.append(f"future_window_exhausted@{j}")
        if not all(visible) and np.linalg.norm(
                np.array([INVISIBLE_POSITION_M - rx, INVISIBLE_POSITION_M - ry])) < threshold:
            if strict:
                raise CrowdNavPPDomainError("invisible_sentinel_within_threshold",
                                            f"robot within {threshold} m of the (15, 15) placeholder at sample {j}")
            diagnostics.append(f"invisible_sentinel_within_threshold@{j}")
        global_time = global_time + dt
    raise CrowdNavPPDomainError("no_terminal_event", "the robot recording ends before a timeout, collision or goal")


# ---------------------------------------------------------------------------
# Episode scores (rl/evaluation.evaluate bookkeeping)
# ---------------------------------------------------------------------------


def episode_outcome(trace: EpisodeTrace) -> dict[str, Any]:
    outcome = trace.outcome
    return {
        "outcome": outcome,
        "success": outcome == "ReachGoal",
        "collision": outcome == "Collision",
        "timeout": outcome == "Timeout",
        "terminal_step_index": trace.terminal_index,
        "step_count": trace.step_count,
        "collision_step_index": trace.terminal_index if outcome == "Collision" else None,
    }


def navigation_time(trace: EpisodeTrace) -> dict[str, Any]:
    """Success time (global_time of the goal state); the evaluation records time_limit for timeouts."""

    outcome = trace.outcome
    recorded = trace.params.time_limit if outcome == "Timeout" else trace.terminal_global_time
    return {
        "outcome": outcome,
        "nav_time_s": trace.terminal_global_time if outcome == "ReachGoal" else None,
        "recorded_time_s": recorded,
        "terminal_global_time_s": trace.terminal_global_time,
    }


def intrusion_ratio(trace: EpisodeTrace) -> dict[str, Any]:
    """Percentage of steps (terminal step included in the denominator) whose info is Danger."""

    flags = [step.info == "Danger" for step in trace.steps]
    intrusions = 0.0
    for flag in flags:
        if flag:
            intrusions = intrusions + 1
    return {
        "per_step_intrusion": flags,
        "intrusion_steps": intrusions,
        "step_count": trace.step_count,
        "intrusion_ratio_percent": intrusions / trace.step_count * 100,
    }


def social_distance_during_intrusions(trace: EpisodeTrace) -> dict[str, Any]:
    """Per-Danger-step minimum flagged centre distance and their mean (NaN without intrusions)."""

    values = [step.min_danger_dist for step in trace.steps if step.info == "Danger"]
    mean = np.mean(values) if values else np.float64(np.nan)
    return {"per_intrusion_min_centre_distance_m": values, "mean_m": mean}


def _accumulate(total: Any, increment: np.float32, accumulator: str) -> Any:
    if accumulator == "float32":
        return np.float32(total) + increment
    return float(total) + float(increment)


def evaluation_path_length(robot_xy: Any, trace: EpisodeTrace, next_reset_xy: Sequence[float] | None = None,
                           accumulator: str = "float32") -> Any:
    """Path length as rl/evaluation.evaluate accumulates it for one episode.

    Observations pass through the float32 DummyVecEnv buffer. Increments cover
    samples 0..terminal; the terminal step's increment is the jump to the next
    auto-reset start (``next_reset_xy``; ``None`` = terminal sample, i.e. a zero
    jump). ``accumulator`` selects the scalar promotion of ``0. + float32``:
    ``float32`` (NumPy >= 2, NEP 50; verified by execution) or ``float64``
    (NumPy 1.x legacy promotion, e.g. the pinned numpy 1.20.3; not executed).
    """

    if accumulator not in ACCUMULATORS:
        raise ValueError(f"accumulator must be one of {ACCUMULATORS}")
    count = trace.step_count
    observed = np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2))[:count].astype(np.float32)
    total: Any = 0.0
    last = observed[0]
    for index in range(1, count):
        total = _accumulate(total, np.linalg.norm(observed[index] - last), accumulator)
        last = observed[index]
    if next_reset_xy is None:
        reset = observed[count - 1]
    else:
        reset = np.asarray([float(next_reset_xy[0]), float(next_reset_xy[1])], dtype=np.float64).astype(np.float32)
    return _accumulate(total, np.linalg.norm(reset - last), accumulator)


@dataclass(frozen=True)
class EpisodeScores:
    outcome: str
    recorded_time: float | int
    path_length: Any
    intrusion_ratio_percent: float
    min_dists: tuple[Any, ...]


def episode_scores(robot_xy: Any, trace: EpisodeTrace, next_reset_xy: Sequence[float] | None = None,
                   accumulator: str = "float32") -> EpisodeScores:
    return EpisodeScores(
        outcome=trace.outcome,
        recorded_time=navigation_time(trace)["recorded_time_s"],
        path_length=evaluation_path_length(robot_xy, trace, next_reset_xy, accumulator),
        intrusion_ratio_percent=intrusion_ratio(trace)["intrusion_ratio_percent"],
        min_dists=tuple(social_distance_during_intrusions(trace)["per_intrusion_min_centre_distance_m"]),
    )


def aggregate_native(episodes: Sequence[EpisodeScores], time_limit: float) -> dict[str, Any]:
    """The evaluation summary over episodes (rates, nav time over successes, pooled social distance)."""

    count = len(episodes)
    success_times = [e.recorded_time for e in episodes if e.outcome == "ReachGoal"]
    pooled = [d for e in episodes for d in e.min_dists]
    return {
        "success_rate": sum(1 for e in episodes if e.outcome == "ReachGoal") / count,
        "collision_rate": sum(1 for e in episodes if e.outcome == "Collision") / count,
        "timeout_rate": sum(1 for e in episodes if e.outcome == "Timeout") / count,
        "nav_time": sum(success_times) / len(success_times) if success_times else time_limit,
        "path_length": np.mean([e.path_length for e in episodes]),
        "intrusion_ratio": np.mean([e.intrusion_ratio_percent for e in episodes]),
        "social_distance": np.mean(pooled) if pooled else np.float64(np.nan),
        "pooled_min_dist": pooled,
        "collision_cases": [k for k, e in enumerate(episodes) if e.outcome == "Collision"],
        "timeout_cases": [k for k, e in enumerate(episodes) if e.outcome == "Timeout"],
    }
