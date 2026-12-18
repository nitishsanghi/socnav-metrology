#!/usr/bin/env python3
"""Generate iGibson CVPR 2021 Social Navigation fixtures by executing pinned upstream code.

Dev-only. Does not import socnav_metrology and does not import iGibson. Executes,
at StanfordVL/iGibson commit c1bc8e8a8d269ba90fa2ef029e05c656d164e25f (branch
cvpr21_challenge), the task/termination/environment methods listed in
igibson_standins.py on recorded robot and pedestrian tracks:

* iGibsonEnv.step / populate_info / reset_variables / load_miscellaneous_variables
* SocialNavRandomTask.__init__ (RVO2, pedestrian and obstacle loading replaced),
  SocialNavRandomTask.step (ORCA motion replaced by the recorded positions;
  lines 381 and 440-448 executed), SocialNavRandomTask.get_termination
* PointNavRandomTask.__init__, PointNavFixedTask.__init__/load_visualization/
  get_termination/step_visualization/step, BaseTask.__init__/get_reward/get_termination
* MaxCollision, Timeout, OutOfBound, PointGoal, PedestrianCollision (__init__ and
  get_termination), BaseTerminationCondition.__init__, utils.l2_distance

Sample convention: sample 0 is the state after env.reset(); sample k >= 1 is the
state after the k-th env.step() returns. Each sample is one action step.

Usage:
  python dev/upstream_harness/igibson/generate_igibson_fixtures.py \
      --igibson-root /path/to/iGibson-cvpr21 --output-dir fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from harness_common import (  # noqa: E402
    encode,
    generator_record,
    person_p01,
    person_p02,
    person_p03,
    robot_p01,
    robot_p05,
    sha256_file,
    utc_now,
)
from igibson_standins import (  # noqa: E402
    BRANCH,
    COMMIT,
    DELETE,
    REPOSITORY,
    STANDIN_NOTE,
    encode_tree,
    execute_episode,
    load,
)

ROOT = Path(__file__).resolve().parents[3]
PROFILES = {
    "igibson_personal_space_violation_steps": "igibson.personal_space_violation_steps@c1bc8e8a8d26:contract1",
    "igibson_psc": "igibson.psc@c1bc8e8a8d26:contract1",
    "igibson_success": "igibson.success@c1bc8e8a8d26:contract1",
    "igibson_pedestrian_collision": "igibson.pedestrian_collision@c1bc8e8a8d26:contract1",
}
LAYER = "episode:iGibsonEnv.step->SocialNavRandomTask.get_termination/step (challenge.py loop)"
SAMPLE_CONVENTION = (
    "sample 0 = state after env.reset(); sample k>=1 = state after the k-th env.step() returns (robot after the "
    "physics step, pedestrians after task.step). One sample per action step; timestamps are not read upstream."
)
RATES_NS = (400_000_000, 100_000_000, 10_000_000)  # 2.5, 10, 100 Hz
DURATION_NS = 8_000_000_000


# ---------------------------------------------------------------------------
# Dev-only analytic motion (protocol core-v1). P01/P02/P03/P05
# come from harness_common; P04 is copied here from the frozen definition.
# ---------------------------------------------------------------------------


def robot_p04(t: float) -> tuple[float, float]:
    z = min(max((t - 2.0) / 2.0, 0.0), 1.0)
    if t <= 2.0:
        x = 1.2 * t
    elif t >= 4.0:
        x = 3.6
    else:
        x = 2.4 + 2.4 * (z - 2.5 * z**4 + 3.0 * z**5 - z**6)
    return (x, 2.0)


def person_p04(t: float) -> tuple[float, float]:
    return (4.4, 2.0 + 1.2 * (t - 5.0))


def person_p05(t: float) -> tuple[float, float]:
    return (2.2, 4.0)


SCENARIOS: dict[str, tuple[Callable[[float], tuple[float, float]], Callable[[float], tuple[float, float]], str]] = {
    "p01": (robot_p01, lambda t: person_p01(t, 0.8), "opposing straight pass"),
    "p02": (robot_p01, person_p02, "perpendicular crossing"),
    "p03": (robot_p01, person_p03, "overtaking"),
    "p04": (robot_p04, person_p04, "smooth stop"),
    "p05": (robot_p05, person_p05, "curved pass"),
}


def sample(fn: Callable[[float], tuple[float, float]], step_ns: int, duration_ns: int = DURATION_NS) -> np.ndarray:
    count = duration_ns // step_ns + 1
    return np.asarray([fn((k * step_ns) / 1e9) for k in range(count)], dtype=np.float64)


def static(xy: tuple[float, float], samples: int) -> np.ndarray:
    return np.tile(np.asarray(xy, dtype=np.float64), (samples, 1))


def rate_label(step_ns: int) -> str:
    return f"h{step_ns}"


# ---------------------------------------------------------------------------
# Case construction.
# ---------------------------------------------------------------------------


def split_expected(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-profile expected blocks from one executed episode."""

    if result["kind"] != "value":
        return {slug: dict(result) for slug in PROFILES}
    rec = result["record"]
    steps = rec["per_step"]
    final = rec["final_info"]
    executed = rec["steps_executed"]
    conditions = rec["conditions"]
    episode = {
        "steps_available": rec["steps_available"],
        "steps_executed": executed,
        "done": bool(final["done"]) if final else False,
        "terminating_conditions": rec["terminating_conditions"],
        "final_info": final,
        "conditions_at_final_step": {name: [c["done"][-1], c["success"][-1]] if executed else None
                                     for name, c in conditions.items()},
        "conditions_ever_done": {name: any(c["done"]) for name, c in conditions.items()},
        "resolved_parameters": rec["resolved_parameters"],
    }
    collision_flags = conditions["PedestrianCollision"]["done"]
    first_collision = next((index + 1 for index, flag in enumerate(collision_flags) if flag), None)
    values = {
        "igibson_personal_space_violation_steps": {
            "per_step_violation": steps["personal_space_violation"],
            "personal_space_violation_steps": steps["personal_space_violation_steps"][-1] if executed else 0,
        },
        "igibson_psc": {
            "psc": final["psc"] if final else None,
            "per_step_psc": steps["psc"],
            "done": episode["done"],
        },
        "igibson_success": {
            "success": final["success"] if final else None,
            "per_step_success": steps["success"],
            "done": episode["done"],
            "episode_length": final["episode_length"] if final else None,
        },
        "igibson_pedestrian_collision": {
            "per_step_pedestrian_collision": collision_flags,
            "collision_step": first_collision,
        },
    }
    types_ = rec["native_types"]
    native = {
        "igibson_personal_space_violation_steps": {
            "per_step_violation": "list[bool]: increment of task.personal_space_violation_steps over each env.step",
            "personal_space_violation_steps": types_.get("personal_space_violation_steps", {"python_type": "int"}),
        },
        "igibson_psc": {"psc": types_.get("psc"), "per_step_psc": "list of info['psc'] returned by each env.step"},
        "igibson_success": {"success": types_.get("success"), "done": types_.get("done"),
                            "per_step_success": "list of bool(info['success']) returned by each env.step"},
        "igibson_pedestrian_collision": {
            "per_step_pedestrian_collision": "list of PedestrianCollision.get_termination()[0] per env.step",
            "collision_step": "1-based env.step index of the first True, or null",
        },
    }
    return {
        slug: {"kind": "value", "native": native[slug], "value": encode_tree(values[slug]),
               "episode": encode_tree(episode), "warnings": result["warnings"]}
        for slug in PROFILES
    }


class CaseBook:
    def __init__(self, api: dict[str, Any]):
        self.api = api
        self.cases: dict[str, list[dict[str, Any]]] = {slug: [] for slug in PROFILES}
        self.ids: set[str] = set()

    def add(self, case_id: str, purpose: str, domain: str, robot_xy: np.ndarray, pedestrians: list[np.ndarray],
            goal_xy: tuple[float, float], *, overrides: dict[str, Any] | None = None,
            timing: dict[str, Any] | None = None, scenario: str | None = None) -> None:
        if case_id in self.ids:
            raise ValueError(f"duplicate case id {case_id}")
        self.ids.add(case_id)
        result = execute_episode(self.api, robot_xy, pedestrians, np.asarray(goal_xy, dtype=np.float64), overrides)
        inputs = {
            "robot_xy_m": encode(np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2))),
            "pedestrians": [{"id": f"ped{index}", "xy_m": encode(np.asarray(track, dtype=np.float64).reshape((-1, 2)))}
                            for index, track in enumerate(pedestrians)],
            "goal_xy_m": encode(np.asarray(goal_xy, dtype=np.float64)),
            "config_overrides": {key: ("<deleted>" if value is DELETE else value)
                                 for key, value in (overrides or {}).items()},
            "sample_count": int(len(robot_xy)),
            "sample_convention": SAMPLE_CONVENTION,
        }
        if timing:
            inputs["timing"] = timing
        if scenario:
            inputs["scenario"] = scenario
        for slug, expected in split_expected(result).items():
            self.cases[slug].append({
                "fixture_id": f"{slug}__{case_id}__v1",
                "case_id": case_id,
                "purpose": purpose,
                "domain": domain,
                "layer": LAYER,
                "input": inputs,
                "expected": expected,
            })


def build_cases(api: dict[str, Any]) -> CaseBook:
    book = CaseBook(api)
    far_goal = (50.0, 50.0)

    # A. Project analytic encounters P01-P05; goal = robot position at t = 8 s.
    for name, (robot_fn, person_fn, description) in SCENARIOS.items():
        for step_ns in RATES_NS:
            robot = sample(robot_fn, step_ns)
            person = sample(person_fn, step_ns)
            goal = tuple(robot[-1])
            book.add(f"{name}_{rate_label(step_ns)}_phase0",
                     f"{name.upper()} {description} at {1e9 / step_ns:g} Hz, goal = robot position at t=8 s",
                     "advertised", robot, [person], goal,
                     timing={"sample_interval_ns": step_ns, "phase_ns": 0, "duration_ns": DURATION_NS},
                     scenario=name.upper())

    # B. Opposing pass (P01 geometry) with reduced lateral separation: synchronized violation check
    #    versus the one-step-lagged pedestrian collision check.
    for separation in (0.0, 0.25, 0.45):
        for step_ns in RATES_NS:
            robot = sample(robot_p01, step_ns)
            person = sample(lambda t, s=separation: person_p01(t, s), step_ns)
            book.add(f"pass_sep{int(round(separation * 100)):02d}cm_{rate_label(step_ns)}",
                     f"opposing pass, lateral centre separation {separation} m, {1e9 / step_ns:g} Hz",
                     "advertised", robot, [person], (9.6, 2.0),
                     timing={"sample_interval_ns": step_ns, "phase_ns": 0, "duration_ns": DURATION_NS},
                     scenario="P01 geometry, person_p01(t, separation)")

    # C. Parallel motion at a fixed synchronized gap: the collision check compares the robot with the
    #    previous-step pedestrian position, so the lag adds 1.2*dt along track.
    for gap in (0.29, 0.45):
        for step_ns in RATES_NS:
            robot = sample(robot_p01, step_ns)
            person = sample(lambda t, g=gap: (1.2 * t, 2.0 + g), step_ns)
            book.add(f"parallel_gap{int(round(gap * 100)):02d}cm_{rate_label(step_ns)}",
                     f"robot and pedestrian moving in parallel at 1.2 m/s, synchronized gap {gap} m",
                     "advertised", robot, [person], (9.6, 2.0),
                     timing={"sample_interval_ns": step_ns, "phase_ns": 0, "duration_ns": DURATION_NS})

    # D. Static gaps straddling the 0.3 m collision and 0.5 m personal-space thresholds (5 steps, far goal).
    for label, gap in (("300mm_minus_1nm", 0.3 - 1e-9), ("300mm_exact", 0.3), ("300mm_plus_1nm", 0.3 + 1e-9),
                       ("500mm_minus_1nm", 0.5 - 1e-9), ("500mm_exact", 0.5), ("500mm_plus_1nm", 0.5 + 1e-9)):
        book.add(f"static_gap_{label}", f"stationary robot at origin, stationary pedestrian at (0, {gap!r})",
                 "advertised", static((0.0, 0.0), 6), [static((0.0, gap), 6)], far_goal)
    for label, base, gap in (("300mm_at_y2p0", 2.0, 0.3), ("300mm_at_y0p1", 0.1, 0.3),
                             ("500mm_at_y0p2", 0.2, 0.5), ("500mm_at_y0p1", 0.1, 0.5)):
        book.add(f"static_nominal_{label}",
                 f"nominal gap {gap} m written as ({base} + {gap}) - {base}: float rounding decides the side",
                 "advertised", static((1.0, base), 6), [static((1.0, base + gap), 6)], far_goal)

    # E. Goal / collision interplay and the dist_tol boundary.
    line = np.asarray([(0.5 * k, 0.0) for k in range(7)], dtype=np.float64)
    book.add("goal_and_collision_same_step",
             "goal reached and pedestrian collision on the same step (step 4); samples after it are ignored",
             "advertised", line, [static((2.0, 0.2), 7)], (2.0, 0.0))
    book.add("collision_before_goal_with_prior_violation",
             "violation at step 1 (second pedestrian), collision with first pedestrian at step 3 before the goal",
             "advertised", line, [static((1.5, 0.25), 7), static((0.5, 0.4), 7)], (3.0, 0.0))
    book.add("goal_at_first_step", "robot enters dist_tol on the first step (termination is not checked at reset)",
             "advertised", np.asarray([(0.0, 0.0), (0.1, 0.0), (0.2, 0.0)]), [static((4.0, 4.0), 3)], (0.4, 0.0))
    book.add("goal_gap_360mm_exact", "robot stays exactly dist_tol (0.36 m) from the goal: strict '<' never fires",
             "advertised", static((0.0, 0.0), 6), [static((4.0, 4.0), 6)], (0.36, 0.0))
    book.add("goal_gap_360mm_minus_1nm", "robot stays 0.36 m - 1e-9 m from the goal: success at step 1",
             "advertised", static((0.0, 0.0), 6), [static((4.0, 4.0), 6)], (0.36 - 1e-9, 0.0))
    book.add("goal_nominal_360mm_at_y1p1", "goal at nominal 0.36 m written as (1.1 + 0.36) - 1.1 (rounds below)",
             "advertised", static((1.0, 1.1), 4), [static((4.0, 4.0), 4)], (1.0, 1.1 + 0.36))

    # F. Episode length versus max_step, and configuration defaults.
    near = static((0.0, 0.4), 13)
    for steps in (9, 10, 12):
        book.add(f"max_step10_recording{steps}steps",
                 f"max_step=10, pedestrian 0.4 m away at every step, recording of {steps} steps",
                 "advertised", static((0.0, 0.0), steps + 1), [near[: steps + 1]], far_goal,
                 overrides={"max_step": 10})
    book.add("dist_tol_key_absent_code_default",
             "dist_tol removed from the config: PointGoal default 0.5 m applies (challenge config uses 0.36 m)",
             "advertised", np.asarray([(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0)]), [static((4.0, 4.0), 4)],
             (0.7, 0.0), overrides={"dist_tol": DELETE})
    book.add("shorter_than_max_step_not_done", "recording ends before any termination: final info['psc'] is 0.0",
             "advertised", static((0.0, 0.0), 21), [static((0.0, 0.45), 21)], far_goal)

    # G. Multiple pedestrians.
    book.add("multi_ped_simultaneous_violation",
             "two pedestrians inside 0.5 m at every step: the step is counted once (break)", "advertised",
             static((0.0, 0.0), 5), [static((0.4, 0.0), 5), static((-0.45, 0.0), 5), static((3.0, 3.0), 5)],
             far_goal)
    book.add("multi_ped_collision_by_third",
             "collision caused by the third pedestrian in the list", "advertised", line[:5],
             [static((5.0, 5.0), 5), static((-3.0, 1.0), 5), static((1.5, -0.1), 5)], (9.0, 0.0))
    step_ns = 100_000_000
    book.add("multi_ped_p01_p02_p03_h100000000",
             "P01 robot with three pedestrians: P01 person at 0.45 m separation, P02 and P03 persons", "advertised",
             sample(robot_p01, step_ns),
             [sample(lambda t: person_p01(t, 0.45), step_ns), sample(person_p02, step_ns),
              sample(person_p03, step_ns)], (9.6, 2.0),
             timing={"sample_interval_ns": step_ns, "phase_ns": 0, "duration_ns": DURATION_NS})

    # H. Outside the release domain.
    book.add("single_sample_no_step", "only the reset state: no env.step is executed, no info exists",
             "outside_release_domain", static((0.0, 0.0), 1), [static((1.0, 0.0), 1)], far_goal)
    book.add("nonfinite_pedestrian_position", "NaN pedestrian position at sample 0 (collision check at step 1)",
             "outside_release_domain", static((0.0, 0.0), 4),
             [np.asarray([(math.nan, math.nan), (0.2, 0.0), (0.2, 0.0), (0.2, 0.0)])], far_goal)
    book.add("nonfinite_robot_position", "NaN robot position at step 1", "outside_release_domain",
             np.asarray([(0.0, 0.0), (math.nan, math.nan), (0.0, 0.0), (0.0, 0.0)]), [static((3.0, 3.0), 4)],
             (0.0, 0.1))
    book.add("max_step_zero", "max_step=0: Timeout fires at step 1 and the PSC denominator is zero",
             "outside_release_domain", static((0.0, 0.0), 3), [static((3.0, 3.0), 3)], far_goal,
             overrides={"max_step": 0})
    book.add("zero_pedestrians", "no pedestrian tracks: upstream always instantiates max(1, ...) pedestrians",
             "outside_release_domain", static((0.0, 0.0), 3), [], far_goal)
    return book


_SCALAR_LIST = re.compile(
    r"\[\s*((?:-?\d[\d.eE+-]*|true|false|null)(?:,\s*(?:-?\d[\d.eE+-]*|true|false|null))*)\s*\]")


def dumps(document: dict[str, Any]) -> str:
    """json.dumps(indent=2, sort_keys) with scalar-only lists collapsed onto one line."""

    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    compact = _SCALAR_LIST.sub(lambda m: "[" + ", ".join(part.strip() for part in m.group(1).split(",")) + "]",
                               text)
    if json.loads(compact) != json.loads(text):
        raise RuntimeError("compaction changed the document")
    return compact + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--igibson-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    api = load(args.igibson_root)
    book = build_cases(api)
    generator = generator_record(Path(__file__), ROOT)
    generator["standins_module"] = {
        "path": str((HERE / "igibson_standins.py").relative_to(ROOT)),
        "sha256": sha256_file(HERE / "igibson_standins.py"),
    }
    for slug, cases in book.cases.items():
        document = {
            "schema_version": 1,
            "generated_at_utc": utc_now(),
            "generator": generator,
            "profile_id": PROFILES[slug],
            "upstream": {
                "repository": REPOSITORY,
                "branch": BRANCH,
                "commit": COMMIT,
                "files": api["records"],
                "execution_scope": "AST-extracted pinned task, termination-condition and environment methods, "
                                   "two with declared statement ranges replaced by stand-in hooks; recorded "
                                   "robot and pedestrian tracks replace physics and ORCA",
                "substitutes": STANDIN_NOTE,
                "config": "gibson2/examples/configs/locobot_social_nav.yaml (per-case config_overrides applied)",
            },
            "sample_convention": SAMPLE_CONVENTION,
            "cases": cases,
        }
        path = args.output_dir / slug / "golden.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps(document), encoding="utf-8")
        print(f"{path}: {len(cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
