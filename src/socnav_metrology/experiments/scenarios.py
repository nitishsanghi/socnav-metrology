"""Analytic trajectory generators frozen by protocol core-v1.

Every channel is evaluated directly at the requested timestamps; no sampled
clean trajectory is interpolated. Positions in metres, time in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


DELTA = 0.8 / math.sqrt(2.0)
RADIUS_M = 0.30


@dataclass(frozen=True)
class Motion:
    """Analytic motion of one agent: position, velocity, acceleration and jerk."""

    position: Callable[[np.ndarray], np.ndarray]
    velocity: Callable[[np.ndarray], np.ndarray]
    acceleration: Callable[[np.ndarray], np.ndarray]
    jerk: Callable[[np.ndarray], np.ndarray]
    stationary: bool = False


def _stack(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.column_stack((np.broadcast_to(x, np.shape(x)), np.broadcast_to(y, np.shape(x))))


def _const(t: np.ndarray, value: float) -> np.ndarray:
    return np.full(np.shape(t), value, dtype=np.float64)


def linear(x0: float, y0: float, vx: float, vy: float, t0: float = 0.0) -> Motion:
    return Motion(
        position=lambda t: _stack(x0 + vx * (t - t0), _const(t, y0) + vy * (t - t0)),
        velocity=lambda t: _stack(_const(t, vx), _const(t, vy)),
        acceleration=lambda t: _stack(_const(t, 0.0), _const(t, 0.0)),
        jerk=lambda t: _stack(_const(t, 0.0), _const(t, 0.0)),
        stationary=(vx == 0.0 and vy == 0.0),
    )


# --- P04 smooth stop -------------------------------------------------------

def _stop_parts(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=np.float64)
    z = np.clip((t - 2.0) / 2.0, 0.0, 1.0)
    before = t <= 2.0
    after = t >= 4.0
    x = np.where(before, 1.2 * t, np.where(after, 3.6, 2.4 + 2.4 * (z - 2.5 * z**4 + 3.0 * z**5 - z**6)))
    v = np.where(before, 1.2, np.where(after, 0.0, 1.2 * (1.0 - 10.0 * z**3 + 15.0 * z**4 - 6.0 * z**5)))
    a = np.where(before | after, 0.0, -18.0 * z**2 * (1.0 - z) ** 2)
    j = np.where(before | after, 0.0, -18.0 * z * (1.0 - z) * (1.0 - 2.0 * z))
    return x, v, a, j


SMOOTH_STOP = Motion(
    position=lambda t: _stack(_stop_parts(t)[0], _const(t, 2.0)),
    velocity=lambda t: _stack(_stop_parts(t)[1], _const(t, 0.0)),
    acceleration=lambda t: _stack(_stop_parts(t)[2], _const(t, 0.0)),
    jerk=lambda t: _stack(_stop_parts(t)[3], _const(t, 0.0)),
)


# --- P05 / V03 constant-speed arc ------------------------------------------

def _theta(t: np.ndarray) -> np.ndarray:
    return math.pi + 0.4 * (np.asarray(t, dtype=np.float64) - 4.0)


ARC = Motion(
    position=lambda t: _stack(5.0 + 2.0 * np.cos(_theta(t)), 4.0 + 2.0 * np.sin(_theta(t))),
    velocity=lambda t: _stack(-0.8 * np.sin(_theta(t)), 0.8 * np.cos(_theta(t))),
    acceleration=lambda t: _stack(-0.32 * np.cos(_theta(t)), -0.32 * np.sin(_theta(t))),
    jerk=lambda t: _stack(0.128 * np.sin(_theta(t)), -0.128 * np.cos(_theta(t))),
)

# --- V01 / V02 straight motions with supplied scalar speed -----------------

V01_ROBOT = Motion(
    position=lambda t: _stack(0.8 * t + 0.05 * t**2, _const(t, 2.0)),
    velocity=lambda t: _stack(0.8 + 0.1 * t, _const(t, 0.0)),
    acceleration=lambda t: _stack(_const(t, 0.1), _const(t, 0.0)),
    jerk=lambda t: _stack(_const(t, 0.0), _const(t, 0.0)),
)
V02_ROBOT = Motion(
    position=lambda t: _stack(0.8 * t + t**3 / 300.0, _const(t, 2.0)),
    velocity=lambda t: _stack(0.8 + 0.01 * t**2, _const(t, 0.0)),
    acceleration=lambda t: _stack(0.02 * t, _const(t, 0.0)),
    jerk=lambda t: _stack(_const(t, 0.02), _const(t, 0.0)),
)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    scenario_code: int
    branch: str  # position | scalar_speed | decision
    robot: Motion
    person: Motion | None
    supplied_speed: Callable[[np.ndarray], np.ndarray] | None
    analytic_min_centre_distance_m: float | None
    analytic_closest_time_s: float | None
    rng_scenario_code: int
    description: str


ROBOT_P01 = linear(0.0, 2.0, 1.2, 0.0)

POSITION_SCENARIOS: dict[str, Scenario] = {
    "P01": Scenario("P01", 1, "position", ROBOT_P01, linear(9.6, 2.8, -1.2, 0.0), None, 0.8, 4.0, 1,
                    "opposing straight pass"),
    "P02": Scenario("P02", 2, "position", ROBOT_P01, linear(4.8 + DELTA, 2.0 + DELTA, 0.0, 1.2, t0=4.0), None,
                    0.8, 4.0, 2, "perpendicular crossing"),
    "P03": Scenario("P03", 3, "position", ROBOT_P01, linear(1.6, 2.8, 0.8, 0.0), None, 0.8, 4.0, 3, "overtaking"),
    "P04": Scenario("P04", 4, "position", SMOOTH_STOP, linear(4.4, 2.0, 0.0, 1.2, t0=5.0), None, 0.8, 5.0, 4,
                    "smooth stop"),
    "P05": Scenario("P05", 5, "position", ARC, linear(2.2, 4.0, 0.0, 0.0), None, 0.8, 4.0, 5, "curved pass"),
}

SPEED_SCENARIOS: dict[str, Scenario] = {
    "V01": Scenario("V01", 101, "scalar_speed", V01_ROBOT, None, lambda t: 0.8 + 0.1 * t, None, None, 101,
                    "constant scalar acceleration"),
    "V02": Scenario("V02", 102, "scalar_speed", V02_ROBOT, None, lambda t: 0.8 + 0.01 * t**2, None, None, 102,
                    "nonzero scalar-speed curvature"),
    "V03": Scenario("V03", 103, "scalar_speed", ARC, None, lambda t: _const(t, 0.8), None, None, 103,
                    "constant-speed turn"),
}

DECISION_SCENARIOS: dict[str, Scenario] = {
    f"D{int(round(d * 100)):03d}": Scenario(
        f"D{int(round(d * 100)):03d}", 201, "decision", ROBOT_P01, linear(9.6, 2.0 + d, -1.2, 0.0), None, d, 4.0,
        201, f"opposing pass, centre separation {d:.2f} m",
    )
    for d in (0.75, 0.80, 0.85)
}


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


# np.trapezoid is NumPy >= 2.0; np.trapz is the same rule on NumPy 1.26.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def seconds(timestamps_ns: np.ndarray) -> np.ndarray:
    return np.asarray(timestamps_ns, dtype=np.int64).astype(np.float64) / 1e9


# --- Analytic targets -------------------------------------------------------

def arc_length(motion: Motion, t0: float, t1: float, samples: int = 200_001) -> float:
    """Arc length by dense trapezoidal integration of speed (smooth speed; error << 1e-9 m)."""

    t = np.linspace(t0, t1, samples)
    v = motion.velocity(t)
    return float(_trapezoid(np.hypot(v[:, 0], v[:, 1]), t))


def analytic_path_ratio(motion: Motion, t0: float, t1: float) -> float:
    start, end = motion.position(np.asarray([t0, t1]))
    return arc_length(motion, t0, t1) / float(np.hypot(*(end - start)))


def analytic_min_clearance(scenario: Scenario) -> float:
    return float(scenario.analytic_min_centre_distance_m) - 2.0 * RADIUS_M
