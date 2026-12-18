"""Ports of the CrowdNav episode-score contracts (vita-epfl/CrowdNav, commit 20d678085c06).

Project-authored implementation written after reading the pinned upstream
sources (MIT licence, Copyright (c) 2018 VITA lab at EPFL); see
``dev/upstream_harness/crowdnav/NOTES.md``. Nothing here imports upstream code.

Contract (recorded episode, one row per simulator step ``k``):

* the state at the start of step ``k``: robot centre ``robot_xy[k]`` (and
  heading ``robot_theta[k]`` for unicycle kinematics), human centres
  ``human_xy[j][k]`` and human *state* velocities ``human_vxy[j][k]`` (in the
  CrowdNav simulator this is the velocity of the previous step, zero after
  reset);
* the robot's commanded action for step ``k``: ``(vx, vy)`` for holonomic
  kinematics (ActionXY) or ``(v, r)`` for unicycle kinematics (ActionRot);
* ``time_step`` (the sampling interval), radii, goal, ``discomfort_dist`` and the
  integer ``time_limit``.

Per step the robot-relative motion of each human over one ``time_step`` is a
segment; its closest distance to the robot centre minus both radii is the
projected clearance. The step outcome is decided in the upstream precedence
order Timeout > Collision > ReachGoal > Danger > Nothing, and an episode ends at
its first Timeout, Collision or ReachGoal. Scalar arithmetic follows the upstream
operation order (Python float operations, ``np.linalg.norm`` of 2-tuples,
``np.cos``/``np.sin``), because threshold decisions at analytic boundaries
depend on the last bit. Sums are explicit left-to-right loops so results do not
depend on Python 3.12's compensated ``sum`` of floats.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


HOLONOMIC = "holonomic"
UNICYCLE = "unicycle"
DEFAULT_TIME_STEP_S = 0.25
DEFAULT_DISCOMFORT_DIST_M = 0.2
DEFAULT_TIME_LIMIT_S = 25
DEFAULT_RADIUS_M = 0.3

TIMEOUT = "Timeout"
COLLISION = "Collision"
REACH_GOAL = "ReachGoal"
DANGER = "Danger"
NOTHING = "Nothing"
TERMINAL = frozenset({TIMEOUT, COLLISION, REACH_GOAL})


class CrowdNavDomainError(ValueError):
    """Input outside the supported recorded-episode domain."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class StepRecord:
    index: int
    info: str
    min_dist: float | None
    global_time_before_s: float | int


@dataclass(frozen=True)
class EpisodeTrace:
    """Per-step outcomes of one recorded episode up to and including its terminal step."""

    steps: tuple[StepRecord, ...]
    end_time_s: float
    time_step: float
    time_limit: int

    @property
    def outcome(self) -> str:
        return self.steps[-1].info

    @property
    def terminal_step(self) -> int:
        return self.steps[-1].index

    @property
    def danger_steps(self) -> list[int]:
        return [step.index for step in self.steps if step.info == DANGER]

    @property
    def min_dist(self) -> list[float]:
        return [float(step.min_dist) for step in self.steps if step.info == DANGER]


# ---------------------------------------------------------------------------
# Step kernel
# ---------------------------------------------------------------------------

def point_to_segment_distance(ax: float, ay: float, bx: float, by: float, qx: float, qy: float) -> Any:
    """Distance from point q to segment a->b, with the upstream clamp and norm conventions.

    The projection parameter is clamped to [0, 1]; a zero-length segment
    (exactly equal endpoints) returns |q - a|. Norms are ``np.linalg.norm`` of
    2-tuples, as upstream, so the result is a numpy float64.
    """

    sx = bx - ax
    sy = by - ay
    if sx == 0 and sy == 0:
        return np.linalg.norm((qx - ax, qy - ay))
    t = ((qx - ax) * sx + (qy - ay) * sy) / (sx * sx + sy * sy)
    if t > 1:
        t = 1
    elif t < 0:
        t = 0
    return np.linalg.norm((ax + t * sx - qx, ay + t * sy - qy))


def _robot_velocity_terms(action: tuple[float, float], theta: float | None, kinematics: str) -> tuple[Any, Any]:
    """Commanded robot velocity components as subtracted in the relative-motion term."""

    first, second = action
    if kinematics == HOLONOMIC:
        return first, second
    heading = second + theta  # rotation + current heading
    return first * np.cos(heading), first * np.sin(heading)


def projected_clearance(rel_x: float, rel_y: float, rel_vx: Any, rel_vy: Any, time_step: float,
                        human_radius: float, robot_radius: float) -> Any:
    """Closest distance of the robot-relative human segment to the origin, minus human then robot radius."""

    end_x = rel_x + rel_vx * time_step
    end_y = rel_y + rel_vy * time_step
    return point_to_segment_distance(rel_x, rel_y, end_x, end_y, 0, 0) - human_radius - robot_radius


def _commanded_end_position(x: float, y: float, theta: float | None, action: tuple[float, float],
                            time_step: float, kinematics: str) -> np.ndarray:
    first, second = action
    if kinematics == HOLONOMIC:
        return np.array((x + first * time_step, y + second * time_step))
    heading = theta + second
    return np.array((x + np.cos(heading) * first * time_step, y + np.sin(heading) * first * time_step))


def _classify(global_time: float | int, time_limit: int, collision: bool, reaching_goal: bool, dmin: Any,
              discomfort_dist: float) -> tuple[str, Any]:
    if global_time >= time_limit - 1:
        return TIMEOUT, None
    if collision:
        return COLLISION, None
    if reaching_goal:
        return REACH_GOAL, None
    if dmin < discomfort_dist:
        return DANGER, dmin
    return NOTHING, None


def _advance_clock(global_time: float | int, time_step: float) -> float:
    """Simulator clock: repeated float addition of time_step (not step count times time_step)."""

    return global_time + time_step


def _rows(array: Any, width: int, name: str) -> list[list[float]]:
    values = np.asarray(array, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != width:
        raise CrowdNavDomainError("invalid_shape", f"{name} must have shape (n, {width})")
    return values.tolist()


def _check_finite(name: str, values: Any) -> None:
    if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
        raise CrowdNavDomainError("nonfinite_input", f"{name} contains non-finite values")


def simulate_episode(
    robot_xy: np.ndarray,
    robot_action: np.ndarray,
    human_xy: Sequence[np.ndarray],
    human_vxy: Sequence[np.ndarray],
    *,
    robot_radius: float,
    human_radius: Sequence[float],
    goal_xy: Sequence[float],
    time_step: float,
    discomfort_dist: float = DEFAULT_DISCOMFORT_DIST_M,
    time_limit: int = DEFAULT_TIME_LIMIT_S,
    kinematics: str = HOLONOMIC,
    robot_theta: np.ndarray | None = None,
) -> EpisodeTrace:
    """Replay a recorded episode through the CrowdNav step semantics.

    ``robot_action`` has one row per recorded step (K rows); state arrays need at
    least K rows (rows beyond K, e.g. the final recorded sample, are unused).
    Raises :class:`CrowdNavDomainError` outside the supported domain, including
    ``episode_not_terminated`` when no Timeout/Collision/ReachGoal occurs within
    the K recorded steps.
    """

    if kinematics not in (HOLONOMIC, UNICYCLE):
        raise CrowdNavDomainError("invalid_kinematics", f"kinematics must be {HOLONOMIC!r} or {UNICYCLE!r}")
    if isinstance(time_limit, bool) or not isinstance(time_limit, (int, np.integer)) or time_limit < 1:
        raise CrowdNavDomainError("invalid_time_limit", "time_limit must be an integer >= 1 (env.config getint)")
    time_limit = int(time_limit)
    time_step = float(time_step)
    if not math.isfinite(time_step) or time_step <= 0.0:
        raise CrowdNavDomainError("invalid_time_step", "time_step must be finite and positive")
    discomfort_dist = float(discomfort_dist)
    robot_radius = float(robot_radius)
    radii = [float(r) for r in human_radius]
    goal = [float(v) for v in goal_xy]
    actions = _rows(robot_action, 2, "robot_action")
    steps = len(actions)
    if steps < 1:
        raise CrowdNavDomainError("no_steps", "at least one commanded action is required")
    robot_rows = _rows(robot_xy, 2, "robot_xy")
    human_rows = [_rows(xy, 2, "human_xy") for xy in human_xy]
    velocity_rows = [_rows(v, 2, "human_vxy") for v in human_vxy]
    if len(human_rows) != len(radii) or len(velocity_rows) != len(radii):
        raise CrowdNavDomainError("inconsistent_humans", "human_xy, human_vxy and human_radius differ in length")
    if len(robot_rows) < steps or any(len(r) < steps for r in human_rows + velocity_rows):
        raise CrowdNavDomainError("short_track", "state arrays need at least one row per commanded action")
    thetas: list[float] | None = None
    if kinematics == UNICYCLE:
        if robot_theta is None:
            raise CrowdNavDomainError("missing_theta", "unicycle kinematics requires robot_theta")
        thetas = np.asarray(robot_theta, dtype=np.float64).reshape(-1).tolist()
        if len(thetas) < steps:
            raise CrowdNavDomainError("short_track", "robot_theta needs at least one row per commanded action")
        _check_finite("robot_theta", thetas[:steps])
    _check_finite("robot_action", actions)
    _check_finite("robot_xy", robot_rows[:steps])
    for rows, v_rows in zip(human_rows, velocity_rows):
        _check_finite("human_xy", rows[:steps])
        _check_finite("human_vxy", v_rows[:steps])
    _check_finite("scalars", [robot_radius, discomfort_dist, *radii, *goal])
    if robot_radius < 0 or any(r < 0 for r in radii):
        raise CrowdNavDomainError("negative_radius", "radii must be non-negative")

    records: list[StepRecord] = []
    global_time: float | int = 0
    goal_array = np.array((goal[0], goal[1]))
    for k in range(steps):
        rx, ry = robot_rows[k]
        theta = thetas[k] if thetas is not None else None
        action = (actions[k][0], actions[k][1])
        cmd_vx, cmd_vy = _robot_velocity_terms(action, theta, kinematics)
        dmin: Any = float("inf")
        collision = False
        for rows, v_rows, radius in zip(human_rows, velocity_rows, radii):
            hx, hy = rows[k]
            hvx, hvy = v_rows[k]
            clearance = projected_clearance(hx - rx, hy - ry, hvx - cmd_vx, hvy - cmd_vy, time_step, radius,
                                            robot_radius)
            if clearance < 0:
                collision = True
                break
            if clearance < dmin:
                dmin = clearance
        end = _commanded_end_position(rx, ry, theta, action, time_step, kinematics)
        reaching_goal = np.linalg.norm(end - goal_array) < robot_radius
        info, min_dist = _classify(global_time, time_limit, collision, reaching_goal, dmin, discomfort_dist)
        records.append(StepRecord(k, info, None if min_dist is None else float(min_dist), global_time))
        global_time = _advance_clock(global_time, time_step)
        if info in TERMINAL:
            return EpisodeTrace(tuple(records), global_time, time_step, time_limit)
    raise CrowdNavDomainError("episode_not_terminated",
                              f"no Timeout/Collision/ReachGoal within the {steps} recorded steps")


# ---------------------------------------------------------------------------
# Explorer-level aggregation (k >= 1 episodes of one run)
# ---------------------------------------------------------------------------

def _left_sum(values: Sequence[Any]) -> Any:
    total: Any = 0
    for value in values:
        total = total + value
    return total


def _mean_or_zero(values: Sequence[Any]) -> Any:
    """Mean of a non-empty list; the integer 0 for an empty list (upstream ``average``)."""

    if values:
        return _left_sum(values) / len(values)
    return 0


def _run_parameters(traces: Sequence[EpisodeTrace]) -> tuple[float, int]:
    if not traces:
        raise CrowdNavDomainError("no_episodes", "at least one episode is required")
    time_steps = {trace.time_step for trace in traces}
    limits = {trace.time_limit for trace in traces}
    if len(time_steps) != 1 or len(limits) != 1:
        raise CrowdNavDomainError("inconsistent_run", "episodes of one run share time_step and time_limit")
    return next(iter(time_steps)), next(iter(limits))


def _termination_times(traces: Sequence[EpisodeTrace]) -> tuple[list[Any], list[Any], list[int]]:
    _, time_limit = _run_parameters(traces)
    success_times = [t.end_time_s for t in traces if t.outcome == REACH_GOAL]
    collision_times = [t.end_time_s for t in traces if t.outcome == COLLISION]
    timeout_times = [time_limit for t in traces if t.outcome == TIMEOUT]
    return success_times, collision_times, timeout_times


def collision_native(traces: Sequence[EpisodeTrace]) -> dict[str, Any]:
    """Collision flag and first (terminal) collision step per episode; explorer collision rate."""

    _run_parameters(traces)
    _, collision_times, _ = _termination_times(traces)
    count = sum(1 for t in traces if t.outcome == COLLISION)
    return {
        "episodes": [{"outcome": t.outcome, "collision": t.outcome == COLLISION,
                      "first_collision_step": t.terminal_step if t.outcome == COLLISION else None} for t in traces],
        "collision": count,
        "collision_rate": count / len(traces),
        "collision_cases": [i for i, t in enumerate(traces) if t.outcome == COLLISION],
        "collision_times": collision_times,
    }


def num_step(traces: Sequence[EpisodeTrace]) -> Any:
    """Explorer denominator: (sum of success, then collision, then timeout times) / time_step.

    Timeout episodes contribute ``time_limit`` (not their executed duration);
    other episodes contribute their float-accumulated end time.
    """

    time_step, _ = _run_parameters(traces)
    success_times, collision_times, timeout_times = _termination_times(traces)
    return _left_sum(success_times + collision_times + timeout_times) / time_step


def danger_frequency_native(traces: Sequence[EpisodeTrace]) -> dict[str, Any]:
    """Danger step counts and the explorer's pooled frequency too_close / num_step."""

    too_close = sum(len(t.danger_steps) for t in traces)
    denominator = num_step(traces)
    if denominator == 0:
        raise CrowdNavDomainError("zero_num_step", "num_step is zero")
    return {
        "episodes": [{"outcome": t.outcome, "too_close": len(t.danger_steps), "danger_steps": t.danger_steps,
                      "steps_executed": len(t.steps)} for t in traces],
        "too_close": too_close,
        "num_step": denominator,
        "frequency": too_close / denominator,
    }


def danger_min_separation_native(traces: Sequence[EpisodeTrace]) -> dict[str, Any]:
    """Danger-step projected clearances and their pooled mean (integer 0 when there are none)."""

    _run_parameters(traces)
    pooled = [d for t in traces for d in t.min_dist]
    return {
        "episodes": [{"outcome": t.outcome, "min_dist": t.min_dist} for t in traces],
        "min_dist": pooled,
        "average_min_dist": _mean_or_zero(pooled),
    }


def success_nav_time_native(traces: Sequence[EpisodeTrace]) -> dict[str, Any]:
    """Success flags, success rate and mean navigation time over successful episodes.

    With no successful episode the mean navigation time is ``time_limit`` (int).
    """

    _, time_limit = _run_parameters(traces)
    success_times, _, timeout_times = _termination_times(traces)
    count = len(success_times)
    return {
        "episodes": [{"outcome": t.outcome, "success": t.outcome == REACH_GOAL, "end_time_s": t.end_time_s}
                     for t in traces],
        "success": count,
        "success_rate": count / len(traces),
        "success_times": success_times,
        "timeout": len(timeout_times),
        "timeout_times": timeout_times,
        "avg_nav_time_s": _left_sum(success_times) / count if count else time_limit,
    }


__all__ = [
    "CrowdNavDomainError", "EpisodeTrace", "StepRecord", "collision_native", "danger_frequency_native",
    "danger_min_separation_native", "num_step", "point_to_segment_distance", "projected_clearance",
    "simulate_episode", "success_nav_time_native",
]
