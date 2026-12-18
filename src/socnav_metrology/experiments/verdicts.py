"""E4 (protocol core-v2): one encounter, many verdicts.

The five core-v1 encounter geometries are re-parameterised by their true
minimum clearance g (edge to edge for two 0.30 m bodies, so the true minimum
centre distance is 0.60 m + g) and swept over a declared gap grid that starts
with overlapping bodies (g < 0) so that collision rules are compared too. Every
benchmark scores the same motion with its own native definition; the analysis
records where each one reports a collision or a personal-space intrusion.

Geometry (t in seconds, positions in metres; robot motions as in core-v1):

* opposing   robot (1.2t, 2), person (9.6 - 1.2t, 2 + c)             closest at t = 4
* crossing   robot (1.2t, 2), person (4.8 + c/sqrt2, 2 + c/sqrt2 + 1.2(t - 4))
                                                                  closest at t = 4
* overtaking robot (1.2t, 2), person (1.6 + 0.8t, 2 + c)             closest at t = 4
* stop       robot smooth stop at x = 3.6 (core-v1 P04), person (3.6 + c, 2 + 1.2(t - 5))
                                                                  closest at t = 5
* curved     robot on the core-v1 arc (centre (5, 4), radius 2), static person (3 - c, 4)
                                                                  closest at t = 4

with c = 0.60 + g. For g = 0.20 each geometry equals its core-v1 scenario.
"""

from __future__ import annotations

import math

from collections.abc import Mapping
from typing import Any

from .scenarios import ARC, ROBOT_P01, SMOOTH_STOP, Scenario, linear

CENTRE_OFFSET_M = 0.60  # two 0.30 m bodies
GAPS_M = tuple(round(-0.30 + 0.05 * i, 2) for i in range(37))  # -0.30, -0.25, ..., 1.50
TYPES = {"opposing": 1, "crossing": 2, "overtaking": 3, "stop": 4, "curved": 5}
BRANCH_CODE = 4  # noise branch for E4 (1 position, 2 scalar speed, 3 reserved)
SCENARIO_CODE_BASE = 10_000


def grid_from_spec(spec: Mapping[str, Any]) -> tuple[tuple[float, ...], int, int]:
    """Test distances, scenario-code base and per-kind code stride.

    The primary protocol (no ``grid`` key) uses GAPS_M with codes 10000 + 100 x kind + gap index. A declared
    robustness protocol may set ``verdicts.grid`` (start, step, count, scenario_code_base, kind_stride).
    """

    grid = spec.get("grid")
    if not grid:
        return GAPS_M, SCENARIO_CODE_BASE, 100
    offset = float(grid.get("offset_m", 0.0))  # R2: shifts every test distance off the thresholds
    gaps = tuple(round(float(grid["start"]) + float(grid["step"]) * i, 4) + offset for i in range(int(grid["count"])))
    return gaps, int(grid["scenario_code_base"]), int(grid["kind_stride"])


def scenario_code(kind: str, gap_index: int, base: int = SCENARIO_CODE_BASE, stride: int = 100) -> int:
    return base + stride * TYPES[kind] + gap_index


def verdict_scenario(kind: str, gap_index: int, gaps: tuple[float, ...] = GAPS_M, base: int = SCENARIO_CODE_BASE,
                     stride: int = 100) -> Scenario:
    gap = gaps[gap_index]
    c = CENTRE_OFFSET_M + gap
    code = scenario_code(kind, gap_index, base, stride)
    if kind == "opposing":
        robot, person, closest = ROBOT_P01, linear(9.6, 2.0 + c, -1.2, 0.0), 4.0
    elif kind == "crossing":
        delta = c / math.sqrt(2.0)
        robot, person, closest = ROBOT_P01, linear(4.8 + delta, 2.0 + delta, 0.0, 1.2, t0=4.0), 4.0
    elif kind == "overtaking":
        robot, person, closest = ROBOT_P01, linear(1.6, 2.0 + c, 0.8, 0.0), 4.0
    elif kind == "stop":
        robot, person, closest = SMOOTH_STOP, linear(3.6 + c, 2.0, 0.0, 1.2, t0=5.0), 5.0
    elif kind == "curved":
        robot, person, closest = ARC, linear(3.0 - c, 4.0, 0.0, 0.0), 4.0
    else:
        raise ValueError(f"unknown encounter kind {kind!r}")
    return Scenario(f"E4-{kind}-g{int(round(gap * 100)):+04d}", code, "verdict", robot, person, None, c, closest, code,
                    f"{kind} encounter, true minimum clearance {gap:.2f} m")


def all_verdict_scenarios() -> dict[str, Scenario]:
    scenarios = {}
    for kind in TYPES:
        for index in range(len(GAPS_M)):
            scenario = verdict_scenario(kind, index)
            scenarios[scenario.scenario_id] = scenario
    return scenarios


# ---------------------------------------------------------------------------
# E4 runner
# ---------------------------------------------------------------------------

from collections.abc import Mapping  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from ..engine import compute_fast_native  # noqa: E402
from ..registry import get_profile  # noqa: E402
from . import noise  # noqa: E402
from .runner import build_episode, clean_channels  # noqa: E402

VERDICT_RULES = ("value", "positive", "true", "not_null")


def active_evaluations(config: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Declared evaluations plus the optional ones whose profiles are registered as faithful."""

    active = [dict(e) for e in config["evaluations"]]
    skipped = []
    for item in config.get("optional_evaluations_if_registered", []):
        try:
            profile = get_profile(item["profile"])
        except KeyError:
            skipped.append(item["key"])
            continue
        if profile.conformance_status.startswith("faithful"):
            active.append(dict(item))
        else:
            skipped.append(item["key"])
    return active, skipped


def verdict_of(rule: str, value: Any) -> bool | None:
    if rule == "value" or value is None and rule != "not_null":
        return None
    if rule == "positive":
        return bool(float(value) > 0.0)
    if rule == "true":
        return bool(value)
    if rule == "not_null":
        return value is not None
    raise ValueError(f"unknown verdict rule {rule!r}")


def evaluate_verdicts(episode, evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cache: dict = {}
    for item in evaluations:
        status, output, diagnostics = compute_fast_native(episode, item["profile"], item.get("params"),
                                                          validation_cache=cache)
        key = item["key"]
        value = None if output is None or status != "ok" else output.summaries.get(item["summary"])
        if isinstance(value, (bool, np.bool_)):
            number = float(bool(value))
        elif value is None:
            number = None
        else:
            number = float(value)
        out[f"{key}__status"] = status
        out[f"{key}__value"] = number
        out[f"{key}__verdict"] = verdict_of(item["verdict"], value) if status == "ok" else None
        if status != "ok":
            out[f"{key}__diagnostic"] = diagnostics[0].code if diagnostics else ""
    return out


def clean_phase_ns(clean_spec: Mapping[str, Any], scenario: Scenario, step_ns: int) -> int:
    """Start of the clean time grid.

    Under core-v2 (``phase_rule: closest_approach_mod_interval``) the grid starts at the
    closest-approach time modulo the logging interval, so every clean case samples the closest approach.
    Without the rule, the fixed ``phase_ns`` is used.
    """

    if clean_spec.get("phase_rule") == "closest_approach_mod_interval":
        closest_ns = int(round(float(scenario.analytic_closest_time_s) * 1e9))
        return closest_ns % int(step_ns)
    return int(clean_spec["phase_ns"])


def run_verdict_task(args: tuple[Mapping[str, Any], list[dict[str, Any]], str, int]) -> list[dict[str, Any]]:
    """All clean rates and all noisy (rate, trial) cases for one (kind, gap)."""

    config, evaluations, kind, gap_index = args
    spec = config["verdicts"]
    gaps, code_base, stride = grid_from_spec(spec)
    scenario = verdict_scenario(kind, gap_index, gaps, code_base, stride)
    code = scenario_code(kind, gap_index, code_base, stride)
    rows = []
    base = {"kind": kind, "gap_index": gap_index, "gap_m": gaps[gap_index],
            "centre_distance_m": scenario.analytic_min_centre_distance_m, "scenario_code": code}
    rates = dict(zip(spec["rates_hz"], spec["intervals_ns"], strict=True))
    for rate, step in rates.items():
        phase = clean_phase_ns(spec["clean"], scenario, step)
        t_ns = noise.time_grid_ns(phase, step)
        clean = clean_channels(scenario, t_ns)
        episode = build_episode(f"{scenario.scenario_id}-{rate}-clean", clean, clean.robot_xy, clean.person_xy, None)
        rows.append({**base, "rate_hz": rate, "sigma": 0.0, "trial_id": -1, "phase_ns": phase,
                     **evaluate_verdicts(episode, evaluations)})
    noisy = spec["noisy"]
    sigma = float(noisy["sigma_m_per_axis"])
    trials = range(int(noisy["trials"]["start"]), int(noisy["trials"]["stop_inclusive"]) + 1)
    for trial in trials:
        phase = noise.phase_ns(code, trial)
        units = {agent: noise.unit_process(BRANCH_CODE, code, trial, noisy["process"], noise.AGENT_CODES[agent], 2)
                 for agent in ("robot", "person")}
        for rate in noisy["rates_hz"]:
            step = rates[rate]
            t_ns = noise.time_grid_ns(phase, step)
            idx = noise.base_indices(step)
            clean = clean_channels(scenario, t_ns)
            episode = build_episode(f"{scenario.scenario_id}-{rate}-{sigma}-{trial}", clean,
                                    clean.robot_xy + sigma * units["robot"][idx],
                                    clean.person_xy + sigma * units["person"][idx], None)
            rows.append({**base, "rate_hz": rate, "sigma": sigma, "trial_id": trial, "phase_ns": phase,
                         **evaluate_verdicts(episode, evaluations)})
    return rows
