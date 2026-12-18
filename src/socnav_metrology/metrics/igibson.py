"""Ports of pinned iGibson CVPR 2021 Social Navigation challenge scores (commit c1bc8e8a8d26).

Upstream: https://github.com/StanfordVL/iGibson, branch ``cvpr21_challenge``,
commit ``c1bc8e8a8d269ba90fa2ef029e05c656d164e25f`` (MIT License, Copyright (c)
2017 Stanford Vision and Learning Group). This module is a project-authored
implementation written after reading ``gibson2/envs/igibson_env.py``
(``iGibsonEnv.step``), ``gibson2/tasks/social_nav_random_task.py``
(``step``, ``get_termination``), ``gibson2/tasks/task_base.py``
(``get_termination``) and ``gibson2/termination_conditions/`` (``point_goal``,
``pedestrian_collision``, ``timeout``). No upstream source is included.

Input model (a recorded episode): ``robot_xy`` has shape (N+1, 2); sample 0 is
the state after ``env.reset()`` and sample k >= 1 is the state after the k-th
``env.step()`` returns. Each pedestrian track has the same shape. One sample is
one action step; timestamps are not read by the native computation.

Native per-step order (``iGibsonEnv.step``): the termination check runs before
``task.step`` moves the pedestrians and counts the personal-space violation.
Hence, at step k:

* goal: ``||r_k - goal|| < dist_tol``;
* pedestrian collision: ``||r_k - p_{k-1}|| < pedestrian_collision_threshold``
  for any pedestrian (the robot has moved, the pedestrians have not);
* timeout: ``k >= max_step``;
* ``done`` is the OR of the conditions; ``success`` is the goal flag only, so a
  goal and a collision on the same step count as success;
* ``psc = 1.0 - V_{k-1} / max_step`` when done, else 0.0, where V_{k-1} counts
  the violations of steps 1..k-1 (the terminal step's own violation is counted
  afterwards and never enters ``psc``);
* violation: ``||r_k - p_k|| < orca_radius`` for any pedestrian (counted once
  per step).

The episode ends at the first step with ``done``. Distances use the same
per-pair expression as ``gibson2.utils.utils.l2_distance``
(``np.linalg.norm`` of a float64 difference) so threshold decisions round
identically. MaxCollision (physics contacts) and OutOfBound (base height) are
not representable from planar tracks and are taken as never firing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


# Values of gibson2/examples/configs/locobot_social_nav.yaml at the pinned commit.
NATIVE_PARAMETERS: dict[str, Any] = {
    "max_step": 500,
    "dist_tol": 0.36,
    "orca_radius": 0.5,
    "pedestrian_collision_threshold": 0.3,
}


def _distance(a: np.ndarray, b: np.ndarray) -> np.floating[Any]:
    return np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))


def _arrays(robot_xy: Any, pedestrians_xy: Sequence[Any], goal_xy: Any
            ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    robot = np.ascontiguousarray(robot_xy, dtype=np.float64)
    peds = [np.ascontiguousarray(track, dtype=np.float64) for track in pedestrians_xy]
    goal = np.ascontiguousarray(goal_xy, dtype=np.float64).reshape(-1)
    return robot, peds, goal


def validate_inputs(robot_xy: Any, pedestrians_xy: Sequence[Any], goal_xy: Any, *,
                    max_step: Any = NATIVE_PARAMETERS["max_step"],
                    dist_tol: Any = NATIVE_PARAMETERS["dist_tol"],
                    orca_radius: Any = NATIVE_PARAMETERS["orca_radius"],
                    pedestrian_collision_threshold: Any = NATIVE_PARAMETERS["pedestrian_collision_threshold"],
                    ) -> tuple[str, tuple[str, ...]]:
    """Return ("ok" | "invalid_input" | "unsupported", reasons) for the release domain."""

    invalid: list[str] = []
    unsupported: list[str] = []
    robot, peds, goal = _arrays(robot_xy, pedestrians_xy, goal_xy)
    if robot.ndim != 2 or robot.shape[1] != 2:
        invalid.append("robot_xy must have shape (N+1, 2)")
    elif robot.shape[0] < 2:
        invalid.append("at least two samples (one environment step) are required")
    if goal.shape != (2,):
        invalid.append("goal_xy must have two elements")
    if not peds:
        unsupported.append("SocialNavRandomTask always instantiates at least one pedestrian")
    for index, track in enumerate(peds):
        if track.shape != robot.shape:
            invalid.append(f"pedestrian {index} track is not synchronized with the robot track")
    arrays = [robot, goal, *peds]
    if not all(np.all(np.isfinite(array)) for array in arrays):
        invalid.append("positions and goal must be finite")
    if isinstance(max_step, bool) or not isinstance(max_step, (int, np.integer)) or max_step < 1:
        invalid.append("max_step must be a positive integer")
    for name, value in (("dist_tol", dist_tol), ("orca_radius", orca_radius),
                        ("pedestrian_collision_threshold", pedestrian_collision_threshold)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(value)) or value < 0:
            invalid.append(f"{name} must be a finite non-negative number")
    if invalid:
        return "invalid_input", tuple(invalid + unsupported)
    if unsupported:
        return "unsupported", tuple(unsupported)
    return "ok", ()


def episode_native(robot_xy: Any, pedestrians_xy: Sequence[Any], goal_xy: Any, *,
                   max_step: int = NATIVE_PARAMETERS["max_step"],
                   dist_tol: float = NATIVE_PARAMETERS["dist_tol"],
                   orca_radius: float = NATIVE_PARAMETERS["orca_radius"],
                   pedestrian_collision_threshold: float = NATIVE_PARAMETERS["pedestrian_collision_threshold"],
                   ) -> dict[str, Any]:
    """Replay a recorded episode with the pinned iGibson step and termination order.

    Returns the per-step values the environment reports (``done``, ``success``,
    ``psc``), the per-step violation flags and running count, the per-step
    PointGoal/PedestrianCollision/Timeout flags, and the final values. Inputs
    are assumed to satisfy :func:`validate_inputs`.
    """

    robot, peds, goal = _arrays(robot_xy, pedestrians_xy, goal_xy)
    available = robot.shape[0] - 1
    count = 0
    steps: dict[str, list[Any]] = {key: [] for key in (
        "done", "success", "psc", "violation", "violation_count", "point_goal", "pedestrian_collision", "timeout")}
    done = False
    for k in range(1, available + 1):
        position = robot[k]
        point_goal = bool(_distance(position, goal) < dist_tol)
        collision = any(bool(_distance(position, track[k - 1]) < pedestrian_collision_threshold) for track in peds)
        timeout = k >= max_step
        done = timeout or point_goal or collision
        psc = 1.0 - (count / max_step) if done else 0.0
        violation = any(bool(_distance(position, track[k]) < orca_radius) for track in peds)
        count += int(violation)
        for key, value in (("done", done), ("success", point_goal), ("psc", psc), ("violation", violation),
                           ("violation_count", count), ("point_goal", point_goal),
                           ("pedestrian_collision", collision), ("timeout", timeout)):
            steps[key].append(value)
        if done:
            break
    executed = len(steps["done"])
    terminating = [name for name, key in (("Timeout", "timeout"), ("PointGoal", "point_goal"),
                                          ("PedestrianCollision", "pedestrian_collision"))
                   if executed and steps[key][-1]]
    collision_step = next((index + 1 for index, flag in enumerate(steps["pedestrian_collision"]) if flag), None)
    return {
        "steps_available": available,
        "steps_executed": executed,
        "done": bool(done) if executed else False,
        "success": steps["success"][-1] if executed else None,
        "psc": steps["psc"][-1] if executed else None,
        "episode_length": executed if executed else None,
        "personal_space_violation_steps": count,
        "collision_step": collision_step,
        "terminating_conditions": terminating,
        "per_step": steps,
    }


def personal_space_violation_steps_native(robot_xy: Any, pedestrians_xy: Sequence[Any], goal_xy: Any,
                                          **parameters: Any) -> dict[str, Any]:
    """Per-step violation flags and ``task.personal_space_violation_steps`` at episode end."""

    episode = episode_native(robot_xy, pedestrians_xy, goal_xy, **parameters)
    return {"per_step_violation": episode["per_step"]["violation"],
            "personal_space_violation_steps": episode["personal_space_violation_steps"]}


def psc_native(robot_xy: Any, pedestrians_xy: Sequence[Any], goal_xy: Any, **parameters: Any) -> dict[str, Any]:
    """Final ``info['psc']`` (None when no step exists), the per-step values and ``done``."""

    episode = episode_native(robot_xy, pedestrians_xy, goal_xy, **parameters)
    return {"psc": episode["psc"], "per_step_psc": episode["per_step"]["psc"], "done": episode["done"]}


def success_native(robot_xy: Any, pedestrians_xy: Sequence[Any], goal_xy: Any, **parameters: Any) -> dict[str, Any]:
    """Final ``info['success']``, per-step values, ``done`` and ``info['episode_length']``."""

    episode = episode_native(robot_xy, pedestrians_xy, goal_xy, **parameters)
    return {"success": episode["success"], "per_step_success": episode["per_step"]["success"],
            "done": episode["done"], "episode_length": episode["episode_length"]}


def pedestrian_collision_native(robot_xy: Any, pedestrians_xy: Sequence[Any], goal_xy: Any,
                                **parameters: Any) -> dict[str, Any]:
    """Per-step PedestrianCollision flags and the 1-based step of the first collision (or None)."""

    episode = episode_native(robot_xy, pedestrians_xy, goal_xy, **parameters)
    return {"per_step_pedestrian_collision": episode["per_step"]["pedestrian_collision"],
            "collision_step": episode["collision_step"]}
