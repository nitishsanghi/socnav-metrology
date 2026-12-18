"""Project-defined reference comparators.

These are declared definitions used to interpret legacy upstream behavior.
They are not upstream implementations and make no claim to be canonical.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JerkReference:
    """Third forward difference / h^3 with stencil-midpoint timestamps."""

    jerk_xy: np.ndarray  # shape (N-3, 2)
    # t_k + 3h/2 in int64 nanoseconds; for an odd step h_ns this is floor(3h/2), i.e.
    # 0.5 ns early (all core-v1 and e2-v1 grids have even h_ns). Jerk values do not
    # depend on these labels.
    midpoint_ns: np.ndarray


def jerk_vector(timestamps_ns: np.ndarray, xy: np.ndarray) -> JerkReference:
    """``ref.jerk_vector``: (x[k+3] - 3x[k+2] + 3x[k+1] - x[k]) / h^3 on a fixed grid."""

    timestamps_ns = np.asarray(timestamps_ns, dtype=np.int64)
    xy = np.asarray(xy, dtype=np.float64)
    steps = np.diff(timestamps_ns)
    if len(steps) == 0 or np.any(steps != steps[0]) or steps[0] <= 0:
        raise ValueError("ref.jerk_vector requires an exactly regular, increasing time grid")
    h_ns = int(steps[0])
    h = h_ns / 1e9
    if len(xy) < 4:
        return JerkReference(np.zeros((0, 2)), np.zeros(0, dtype=np.int64))
    third = xy[3:] - 3.0 * xy[2:-1] + 3.0 * xy[1:-2] - xy[:-3]
    midpoint = timestamps_ns[:-3] + (3 * h_ns) // 2
    return JerkReference(third / h**3, midpoint.astype(np.int64))


def jerk_vector_rms(jerk_xy: np.ndarray) -> float | None:
    """Added summary ``vector_jerk_rms = sqrt(mean(jx^2 + jy^2))``; None when empty."""

    jerk_xy = np.asarray(jerk_xy, dtype=np.float64)
    if jerk_xy.shape[0] == 0:
        return None
    return float(np.sqrt(np.mean(np.sum(jerk_xy**2, axis=1))))


def path_length(xy: np.ndarray) -> float:
    """``ref.path_length``: sum of Euclidean segment lengths."""

    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 2:
        return 0.0
    segments = np.diff(xy, axis=0)
    return float(np.sum(np.hypot(segments[:, 0], segments[:, 1])))


def path_ratio(xy: np.ndarray, goal_xy: np.ndarray | None = None) -> float | None:
    """``ref.path_ratio``: L/D with D the start-to-end (or named goal) displacement.

    Returns None (status ``undefined``) when D == 0.
    """

    xy = np.asarray(xy, dtype=np.float64)
    end = xy[-1] if goal_xy is None else np.asarray(goal_xy, dtype=np.float64)
    displacement = float(np.hypot(*(end - xy[0])))
    if displacement == 0.0:
        return None
    return path_length(xy) / displacement


def _people_arrays(people: Sequence[tuple[np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    xy = np.stack([np.asarray(p[0], dtype=np.float64) for p in people], axis=0)  # (M, N, 2)
    radii = np.asarray([float(p[1]) for p in people], dtype=np.float64)
    return xy, radii


def min_sampled(
    robot_xy: np.ndarray,
    robot_radius: float,
    people: Sequence[tuple[np.ndarray, float]],
    *,
    mode: str = "clearance",
    clip: str = "none",
) -> float | None:
    """``ref.min_sampled``: minimum over samples of centre distance or signed clearance.

    ``mode`` is ``centre`` or ``clearance``; ``clip`` is ``none`` or ``zero``.
    Returns None (status ``undefined``) when there are no people.
    """

    if not people:
        return None
    people_xy, radii = _people_arrays(people)
    robot_xy = np.asarray(robot_xy, dtype=np.float64)
    delta = people_xy - robot_xy[None, :, :]
    distance = np.hypot(delta[..., 0], delta[..., 1])
    if mode == "clearance":
        distance = distance - float(robot_radius) - radii[:, None]
    elif mode != "centre":
        raise ValueError(f"unknown mode {mode!r}")
    value = float(np.min(distance))
    if clip == "zero":
        value = max(value, 0.0)
    elif clip != "none":
        raise ValueError(f"unknown clip policy {clip!r}")
    return value


def min_segment(
    robot_xy: np.ndarray,
    robot_radius: float,
    people: Sequence[tuple[np.ndarray, float]],
    *,
    mode: str = "clearance",
    clip: str = "none",
) -> float | None:
    """``ref.min_segment``: exact minimum of the piecewise-linear relative path.

    Relative position is linear between consecutive synchronized samples. This
    is exact for that interpolant, not for arbitrary motion between samples.
    """

    if not people:
        return None
    people_xy, radii = _people_arrays(people)
    robot_xy = np.asarray(robot_xy, dtype=np.float64)
    rel = people_xy - robot_xy[None, :, :]  # (M, N, 2)
    best = np.hypot(rel[..., 0], rel[..., 1]).min(axis=1)  # endpoints
    if rel.shape[1] >= 2:
        start = rel[:, :-1, :]
        step = rel[:, 1:, :] - start
        denom = np.sum(step * step, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(denom > 0.0, -np.sum(start * step, axis=2) / denom, 0.0)
        s = np.clip(s, 0.0, 1.0)
        closest = start + s[..., None] * step
        interior = np.hypot(closest[..., 0], closest[..., 1]).min(axis=1)
        best = np.minimum(best, interior)
    if mode == "clearance":
        best = best - float(robot_radius) - radii
    elif mode != "centre":
        raise ValueError(f"unknown mode {mode!r}")
    value = float(np.min(best))
    if clip == "zero":
        value = max(value, 0.0)
    elif clip != "none":
        raise ValueError(f"unknown clip policy {clip!r}")
    return value
