"""Ports of pinned SocNavBench metric contracts (commit 2724ea85ff22).

Each function reproduces the arithmetic of the upstream function applied to
the arrays supplied to it. SocNavBench's simulator stores trajectories as
float32 by default; these ports compute on the float64 values they receive and
that storage difference is documented in the profile records.
"""

from __future__ import annotations

from typing import Any

import numpy as np


EPSILON = 0.00001
IRREGULARITY_REGULARIZER = 1 / 1e10


def robot_jerk_native(xy: np.ndarray, dt: float) -> np.ndarray:
    """Vector third difference of positions, each difference divided by dt."""

    xy = np.asarray(xy, dtype=np.float64)
    velocity = np.diff(xy, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    return np.diff(acceleration, axis=0) / dt


def path_length_native(xy: np.ndarray) -> np.floating[Any]:
    distance_sq = np.sum(np.power(np.diff(xy, axis=0), 2), axis=1)
    return np.sum(np.sqrt(distance_sq))


def path_length_ratio_native(xy: np.ndarray, goal_xy: np.ndarray | None = None) -> np.floating[Any]:
    """``(path_length + 1e-5) / ||goal - start||``; goal defaults to the endpoint."""

    xy = np.asarray(xy, dtype=np.float64)
    goal = xy[-1, :] if goal_xy is None else np.asarray(goal_xy, dtype=np.float64)
    start = xy[0, :]
    distance = path_length_native(xy) + EPSILON
    displacement = np.linalg.norm(goal - start)
    with np.errstate(divide="ignore", invalid="ignore"):
        return distance / displacement


def path_irregularity_native(
    xy_heading: np.ndarray, goal_xy_heading: np.ndarray | None = None
) -> np.floating[Any]:
    """Mean angle between each absolute position vector and its vector to goal.

    Heading values are required by the native three-column input but are not
    used by the calculation.
    """

    trajectory = np.asarray(xy_heading, dtype=np.float64)
    goal = trajectory[-1, :] if goal_xy_heading is None else np.asarray(goal_xy_heading, dtype=np.float64)
    if trajectory.shape[-1] != 3 or goal.shape[-1] != 3:
        raise AssertionError("trajectory and goal must have three columns")
    traj_xy = trajectory[:, :-1]
    point_to_goal = np.squeeze(goal)[:-1] - traj_xy
    with np.errstate(invalid="ignore"):
        cos_theta = np.sum(point_to_goal * traj_xy, axis=1) / (
            np.linalg.norm(point_to_goal, axis=1) * np.linalg.norm(traj_xy, axis=1) + IRREGULARITY_REGULARIZER
        )
        theta = np.arccos(cos_theta)
    return np.sum(np.abs(theta)) / len(theta)


# ---------------------------------------------------------------------------
# Additional SocNavBench episode scores (metrics_sim_utils at 2724ea85ff22).
# ---------------------------------------------------------------------------


def robot_acceleration_native(xy: np.ndarray, dt: float) -> np.ndarray:
    """Vector second difference of positions, each difference divided by dt: shape (max(N-2, 0), 2)."""

    xy = np.asarray(xy, dtype=np.float64)
    velocity = np.diff(xy, axis=0) / dt
    return np.diff(velocity, axis=0) / dt


def episode_path_length_native(xy: np.ndarray) -> np.floating[Any]:
    """metrics_sim_utils.path_length: heading dropped, then the cost-function path length of the positions."""

    return path_length_native(np.asarray(xy, dtype=np.float64)[:, :2])


def closest_pedestrian_distance_native(
    robot_xy: np.ndarray,
    pedestrians_xy: list[np.ndarray],
    present: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Per-step minimum centre-to-centre distance to the pedestrians present at that step.

    Radii are not used. ``present`` (optional, one boolean array per
    pedestrian) marks steps at which a pedestrian has a row in the simulator
    data frame. A step without any pedestrian repeats the previous entry; at
    step 0 that is element -1 of the zero-initialised output, i.e. 0.0.
    """

    robot = np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2))
    tracks = [np.asarray(track, dtype=np.float64).reshape((-1, 2)) for track in pedestrians_xy]
    masks = [None] * len(tracks) if present is None else [np.asarray(mask, dtype=bool) for mask in present]
    distances = np.zeros(len(robot))
    for step in range(len(robot)):
        rows = [track[step] for track, mask in zip(tracks, masks) if mask is None or mask[step]]
        if not rows:
            distances[step] = distances[step - 1]
            continue
        offsets = robot[step] - np.vstack(rows)
        distances[step] = np.min(np.linalg.norm(offsets, axis=1))
    return distances


def closest_pedestrian_distance_episode_min(native: np.ndarray, any_present: np.ndarray | None = None) -> float | None:
    """Project summary (not upstream): minimum of the native sequence over steps with a pedestrian present.

    None when no step has a pedestrian (the native sequence is then all zeros).
    """

    native = np.asarray(native, dtype=np.float64)
    mask = np.ones(len(native), dtype=bool) if any_present is None else np.asarray(any_present, dtype=bool)
    if not np.any(mask):
        return None
    return float(np.min(native[mask]))
