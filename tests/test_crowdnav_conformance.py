"""CrowdNav upstream conformance: golden parity, documented domains, reporting layer and mutations.

Expected values come only from dev/upstream_harness/crowdnav (execution of the
pinned CrowdNav Explorer.run_k_episodes over CrowdSim.step). Tolerances are read
from evidence/crowdnav-tolerance-predeclaration.json, declared before parity.
"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import yaml

from socnav_metrology.metrics import crowdnav


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
PREDECLARATION = ROOT / "evidence" / "crowdnav-tolerance-predeclaration.json"
DRAFTS = ROOT / "dev" / "upstream_harness" / "crowdnav" / "profile-drafts"
COMMIT = "20d678085c06831e658a65b9e20c8bb6f6ecdc10"
UPSTREAM_SHA = {
    "crowd_sim/envs/crowd_sim.py": "35ff844ba2f225fa81c64e3ae0840fb3766e795c232e387a51237315bc6ca144",
    "crowd_nav/utils/explorer.py": "0d16c42e164b72a266ddbc1cb8fcfe8e543ab8d909592728329c2696fc38d4a7",
    "crowd_sim/envs/utils/utils.py": "fbee6ffc321abbfed833d906b8c5e40a9f4d829f993edcb0ed1e6f9cb8ee7d77",
    "crowd_sim/envs/utils/agent.py": "37b90dc5d5c8ad526ddda847f5bcd07ede4cc67a29831cb31fe5db7a4c69f314",
}

METRICS: dict[str, tuple[str, Callable[[list[crowdnav.EpisodeTrace]], dict[str, Any]]]] = {
    "crowdnav_collision": ("crowdnav.collision@20d678085c06:contract1", crowdnav.collision_native),
    "crowdnav_danger_frequency": ("crowdnav.danger_frequency@20d678085c06:contract1", crowdnav.danger_frequency_native),
    "crowdnav_danger_min_separation": ("crowdnav.danger_min_separation@20d678085c06:contract1",
                                       crowdnav.danger_min_separation_native),
    "crowdnav_success_nav_time": ("crowdnav.success_nav_time@20d678085c06:contract1",
                                  crowdnav.success_nav_time_native),
}
OUTSIDE = {
    "recording_exhausted": "episode_not_terminated",
    "nonfinite_human_position": "nonfinite_input",
    "nonfinite_robot_action": "nonfinite_input",
    "time_limit_zero": "invalid_time_limit",
}
_CACHE: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(metric: str) -> dict[str, Any]:
    if metric not in _CACHE:
        _CACHE[metric] = json.loads((FIXTURES / metric / "golden.json").read_text(encoding="utf-8"))
    return _CACHE[metric]


def predeclared() -> dict[str, Any]:
    return json.loads(PREDECLARATION.read_text(encoding="utf-8"))


def tolerances(metric: str) -> tuple[float, float]:
    profile_id = METRICS[metric][0]
    record = next(p for p in predeclared()["profiles"] if p["profile_id"] == profile_id)
    return float(record["tolerances"]["atol"]), float(record["tolerances"]["rtol"])


def decode(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"nonfinite"}:
        return {"nan": math.nan, "+infinity": math.inf, "-infinity": -math.inf}[value["nonfinite"]]
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        return {key: decode(item) for key, item in value.items()}
    return value


def arr(value: Any, width: int | None = None) -> np.ndarray:
    array = np.asarray(decode(value), dtype=np.float64)
    return array.reshape((-1, width)) if width is not None else array


def episode_arrays(episode: dict[str, Any]) -> dict[str, Any]:
    robot = episode["robot"]
    return {
        "robot_xy": arr(robot["xy_m"], 2),
        "robot_action": arr(robot["action"], 2),
        "human_xy": [arr(h["xy_m"], 2) for h in episode["humans"]],
        "human_vxy": [arr(h["vxy_mps"], 2) for h in episode["humans"]],
        "robot_radius": robot["radius_m"],
        "human_radius": [h["radius_m"] for h in episode["humans"]],
        "goal_xy": arr(robot["goal_xy_m"]),
        "robot_theta": None if robot["theta_rad"] is None else arr(robot["theta_rad"]),
    }


def build_traces(inputs: dict[str, Any],
                 transform: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None
                 ) -> list[crowdnav.EpisodeTrace]:
    params = inputs["params"]
    traces = []
    for episode in inputs["episodes"]:
        arrays = episode_arrays(episode)
        if transform is not None:
            arrays = transform(arrays, params)
        robot_xy = arrays.pop("robot_xy")
        robot_action = arrays.pop("robot_action")
        human_xy = arrays.pop("human_xy")
        human_vxy = arrays.pop("human_vxy")
        traces.append(crowdnav.simulate_episode(
            robot_xy, robot_action, human_xy, human_vxy, time_step=params["time_step_s"],
            discomfort_dist=params["discomfort_dist_m"], time_limit=params["time_limit_s"],
            kinematics=params["kinematics"], **arrays))
    return traces


def compare(actual: Any, expected: Any, atol: float, rtol: float) -> tuple[bool, float, str]:
    """Exact comparison for discrete values (including int vs float type); isclose for floats."""

    worst = 0.0

    def walk(a: Any, e: Any, path: str) -> str | None:
        nonlocal worst
        if isinstance(e, dict):
            if not isinstance(a, dict) or set(a) != set(e):
                return f"{path}: keys {sorted(a) if isinstance(a, dict) else type(a)} != {sorted(e)}"
            for key in e:
                problem = walk(a[key], e[key], f"{path}.{key}")
                if problem:
                    return problem
            return None
        if isinstance(e, list):
            if not isinstance(a, list) or len(a) != len(e):
                return f"{path}: list length/type mismatch"
            for index, (x, y) in enumerate(zip(a, e, strict=True)):
                problem = walk(x, y, f"{path}[{index}]")
                if problem:
                    return problem
            return None
        if e is None or isinstance(e, (bool, str)):
            return None if (a is e or (type(a) is type(e) and a == e)) else f"{path}: {a!r} != {e!r}"
        if isinstance(e, int):
            ok = isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_)) and int(a) == e
            return None if ok else f"{path}: {a!r} != int {e!r}"
        if isinstance(e, float):
            if isinstance(a, (bool, int, np.integer)) or not isinstance(a, (float, np.floating)):
                return f"{path}: {a!r} is not a float (expected {e!r})"
            worst = max(worst, abs(float(a) - e))
            ok = math.isclose(float(a), e, rel_tol=rtol, abs_tol=atol)
            return None if ok else f"{path}: {float(a)!r} != {e!r}"
        return f"{path}: unsupported expected type {type(e)}"

    problem = walk(actual, decode(expected), "value")
    return problem is None, worst, problem or ""


def advertised(metric: str) -> list[dict[str, Any]]:
    return [c for c in load(metric)["cases"] if c["domain"] == "advertised" and c["expected"]["kind"] == "value"]


def rejected_cases(metric: str, *, patches: tuple[tuple[str, Any], ...] = (),
                   transform: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
                   function: Callable[[list[crowdnav.EpisodeTrace]], dict[str, Any]] | None = None) -> set[str]:
    atol, rtol = tolerances(metric)
    fn = function or METRICS[metric][1]
    rejected = set()
    for case in advertised(metric):
        try:
            with ExitStack() as stack:
                for target, replacement in patches:
                    stack.enter_context(mock.patch.object(crowdnav, target, replacement))
                actual = fn(build_traces(case["input"], transform))
        except (crowdnav.CrowdNavDomainError, ValueError, IndexError):
            rejected.add(case["case_id"])
            continue
        match, _, _ = compare(actual, case["expected"]["value"], atol, rtol)
        if not match:
            rejected.add(case["case_id"])
    return rejected


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Provenance and predeclaration
# ---------------------------------------------------------------------------

class CrowdNavProvenanceTests(unittest.TestCase):
    def test_fixtures_come_from_pinned_upstream_harness(self) -> None:
        reference_ids = None
        for metric in METRICS:
            with self.subTest(metric=metric):
                fixture = load(metric)
                generator = fixture["generator"]
                self.assertFalse(generator["imports_release_implementation"])
                self.assertFalse(any(m.startswith("socnav_metrology.metrics") for m in generator["release_modules_imported"]))
                self.assertEqual(fixture["upstream"]["commit"], COMMIT)
                hashes = {item["path"]: item["sha256"] for item in fixture["upstream"]["files"]}
                for path, digest in UPSTREAM_SHA.items():
                    self.assertEqual(hashes[path], digest)
                ids = [case["fixture_id"] for case in fixture["cases"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(i.startswith(f"{metric}__") and i.endswith("__v1") for i in ids))
                case_ids = [case["case_id"] for case in fixture["cases"]]
                reference_ids = reference_ids or case_ids
                self.assertEqual(case_ids, reference_ids)

    def test_inputs_identical_across_metric_files(self) -> None:
        base = {c["case_id"]: c["input"] for c in load("crowdnav_collision")["cases"]}
        for metric in METRICS:
            for case in load(metric)["cases"]:
                self.assertEqual(case["input"], base[case["case_id"]], f"{metric}/{case['case_id']}")

    def test_tolerances_predeclared_before_parity(self) -> None:
        record = predeclared()
        self.assertFalse(record["parity_tests_run_before_this_record"])
        for metric in METRICS:
            relative = f"fixtures/{metric}/golden.json"
            self.assertEqual(record["fixture_files_sha256"][relative], sha256(ROOT / relative),
                             f"{relative} changed after the tolerance declaration")

    def test_profile_drafts_match_predeclaration_and_fixtures(self) -> None:
        for metric, (profile_id, _) in METRICS.items():
            with self.subTest(metric=metric):
                draft = yaml.safe_load((DRAFTS / f"{metric}.yaml").read_text(encoding="utf-8"))
                self.assertEqual(draft["id"], profile_id)
                self.assertEqual(draft["source"]["commit"], COMMIT)
                self.assertEqual(draft["source"]["sha256"], UPSTREAM_SHA[draft["source"]["path"]])
                self.assertEqual(draft["source"]["reporting"]["sha256"], UPSTREAM_SHA["crowd_nav/utils/explorer.py"])
                self.assertEqual((draft["tolerances"]["atol"], draft["tolerances"]["rtol"]), tolerances(metric))
                advertised_ids = [c["fixture_id"] for c in load(metric)["cases"] if c["domain"] == "advertised"]
                self.assertEqual(draft["fixtures"], advertised_ids)
                self.assertEqual(draft["implementation"].split(":")[1], METRICS[metric][1].__name__)


# ---------------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------------

class CrowdNavParityTests(unittest.TestCase):
    def _check(self, metric: str) -> None:
        atol, rtol = tolerances(metric)
        fn = METRICS[metric][1]
        parity = 0
        for case in load(metric)["cases"]:
            case_id = case["case_id"]
            with self.subTest(case=case["fixture_id"]):
                if case_id in OUTSIDE:
                    self.assertEqual(case["domain"], "outside_release_domain")
                    with self.assertRaises(crowdnav.CrowdNavDomainError) as raised:
                        fn(build_traces(case["input"]))
                    self.assertEqual(raised.exception.code, OUTSIDE[case_id])
                    continue
                self.assertEqual(case["domain"], "advertised", f"{case_id} lacks an outside-domain expectation")
                self.assertEqual(case["expected"]["kind"], "value")
                actual = fn(build_traces(case["input"]))
                match, _, problem = compare(actual, case["expected"]["value"], atol, rtol)
                self.assertTrue(match, f"{case_id}: {problem}")
                parity += 1
        self.assertEqual(parity, 54)

    def test_collision_parity(self) -> None:
        self._check("crowdnav_collision")

    def test_danger_frequency_parity(self) -> None:
        self._check("crowdnav_danger_frequency")

    def test_danger_min_separation_parity(self) -> None:
        self._check("crowdnav_danger_min_separation")

    def test_success_nav_time_parity(self) -> None:
        self._check("crowdnav_success_nav_time")

    def test_outside_domain_upstream_behaviour_is_documented(self) -> None:
        cases = {c["case_id"]: c for c in load("crowdnav_collision")["cases"]}
        self.assertEqual(cases["recording_exhausted"]["expected"]["type"], "RecordingExhausted")
        self.assertEqual(cases["recording_exhausted"]["expected"]["raised_by"], "stand-in")
        self.assertEqual(cases["time_limit_zero"]["expected"]["type"], "ZeroDivisionError")
        self.assertEqual(cases["time_limit_zero"]["expected"]["raised_by"], "upstream")
        # NaN makes upstream silently skip the colliding human for one step: collision one step later than finite.
        finite = cases["overlap_exact"]["expected"]["value"]["episodes"][0]["first_collision_step"]
        for case_id in ("nonfinite_human_position", "nonfinite_robot_action"):
            self.assertEqual(cases[case_id]["expected"]["value"]["episodes"][0]["first_collision_step"], finite + 1)

    def test_reported_log_matches_port_formatting(self) -> None:
        """Reporting layer: the explorer's 2-decimal log lines reproduced from port values."""

        for case in advertised("crowdnav_success_nav_time"):
            with self.subTest(case=case["case_id"]):
                traces = build_traces(case["input"])
                success = crowdnav.success_nav_time_native(traces)
                collision = crowdnav.collision_native(traces)
                danger = crowdnav.danger_frequency_native(traces)
                separation = crowdnav.danger_min_separation_native(traces)
                log = case["expected"]["reported_log"]
                head = "has success rate: {:.2f}, collision rate: {:.2f}, nav time: {:.2f}".format(
                    success["success_rate"], collision["collision_rate"], success["avg_nav_time_s"])
                self.assertIn(head, log[0])
                self.assertEqual(log[1], "Frequency of being in danger: %.2f and average min separate distance in "
                                         "danger: %.2f" % (danger["frequency"], separation["average_min_dist"]))


# ---------------------------------------------------------------------------
# Upstream semantics recorded by the fixtures
# ---------------------------------------------------------------------------

class CrowdNavSemanticsTests(unittest.TestCase):
    def _value(self, metric: str, case_id: str) -> dict[str, Any]:
        return next(c for c in load(metric)["cases"] if c["case_id"] == case_id)["expected"]["value"]

    def test_boundary_clearance_decided_by_rounding(self) -> None:
        for sid in ("p01", "p02", "p03", "p05"):
            for rate in ("2p5hz", "10hz", "100hz"):
                value = self._value("crowdnav_danger_min_separation", f"{sid}_{rate}_phase0")
                self.assertEqual(len(value["min_dist"]), 2)
                self.assertLess(max(value["min_dist"]), 0.2)
                self.assertGreater(min(value["min_dist"]), 0.2 - 1e-15)
        for rate in ("2p5hz", "10hz", "100hz"):
            self.assertEqual(self._value("crowdnav_danger_frequency", f"p04_timeout_{rate}_phase0")["too_close"], 0)

    def test_timeout_denominator_uses_time_limit(self) -> None:
        value = self._value("crowdnav_danger_frequency", "timeout_num_step_uses_time_limit")
        self.assertEqual(value["num_step"], 12.0)
        self.assertEqual(value["episodes"][0]["steps_executed"], 9)

    def test_float_accumulated_clock(self) -> None:
        nav_time = self._value("crowdnav_success_nav_time", "nav_time_float_accumulation")["avg_nav_time_s"]
        self.assertEqual(nav_time, 2.800000000000001)
        self.assertNotEqual(nav_time, 28 * 0.1)
        self.assertLess(abs(nav_time - 28 * 0.1), 1e-12)  # value-level effect is below the declared tolerance
        self.assertEqual(self._value("crowdnav_danger_frequency", "p04_timeout_10hz_phase0")["episodes"][0]
                         ["steps_executed"], 72)

    def test_empty_danger_average_is_integer_zero(self) -> None:
        traces = build_traces(next(c for c in advertised("crowdnav_danger_min_separation")
                                   if c["case_id"] == "no_humans")["input"])
        value = crowdnav.danger_min_separation_native(traces)["average_min_dist"]
        self.assertIs(type(value), int)
        self.assertEqual(value, 0)


# ---------------------------------------------------------------------------
# Mutations: named cases must reject deliberately broken variants
# ---------------------------------------------------------------------------

def _classify_order(order: tuple[str, ...], strict_danger: bool = True):
    def classify(global_time, time_limit, collision, reaching_goal, dmin, discomfort_dist):
        flags = {
            crowdnav.TIMEOUT: global_time >= time_limit - 1,
            crowdnav.COLLISION: collision,
            crowdnav.REACH_GOAL: reaching_goal,
            crowdnav.DANGER: dmin < discomfort_dist if strict_danger else dmin <= discomfort_dist,
        }
        for name in order:
            if flags[name]:
                return name, dmin if name == crowdnav.DANGER else None
        return crowdnav.NOTHING, None

    return classify


UPSTREAM_ORDER = (crowdnav.TIMEOUT, crowdnav.COLLISION, crowdnav.REACH_GOAL, crowdnav.DANGER)


class CrowdNavMutationTests(unittest.TestCase):
    def assertRejects(self, named: set[str], rejected: set[str]) -> None:
        self.assertTrue(named <= rejected, f"not rejected: {sorted(named - rejected)}")

    def test_unmutated_port_is_accepted(self) -> None:
        for metric in METRICS:
            self.assertEqual(rejected_cases(metric), set(), metric)

    def test_endpoint_only_clearance(self) -> None:
        """Clearance at the step start instead of the minimum over the relative segment."""

        def endpoint(rel_x, rel_y, rel_vx, rel_vy, time_step, human_radius, robot_radius):
            return np.linalg.norm((rel_x, rel_y)) - human_radius - robot_radius

        patches = (("projected_clearance", endpoint),)
        self.assertRejects({"tunnelling_between_samples"}, rejected_cases("crowdnav_collision", patches=patches))
        self.assertRejects({"between_samples_minimum"},
                           rejected_cases("crowdnav_danger_min_separation", patches=patches))

    def test_centre_distance_without_radii(self) -> None:
        original = crowdnav.projected_clearance

        def no_radii(rel_x, rel_y, rel_vx, rel_vy, time_step, human_radius, robot_radius):
            return original(rel_x, rel_y, rel_vx, rel_vy, time_step, 0.0, 0.0)

        patches = (("projected_clearance", no_radii),)
        self.assertRejects({"overlap_exact", "p01_gap_sep55cm_10hz"},
                           rejected_cases("crowdnav_collision", patches=patches))
        self.assertRejects({"p01_10hz_phase0", "between_samples_minimum"},
                           rejected_cases("crowdnav_danger_min_separation", patches=patches))

    def test_touching_counted_as_collision(self) -> None:
        """Collision test <= 0 instead of < 0."""

        original = crowdnav.projected_clearance

        def non_strict(*args):
            value = original(*args)
            return -math.ulp(0.0) if value == 0 else value

        self.assertRejects({"touching_exact"},
                           rejected_cases("crowdnav_collision", patches=(("projected_clearance", non_strict),)))

    def test_danger_threshold_non_strict(self) -> None:
        patches = (("_classify", _classify_order(UPSTREAM_ORDER, strict_danger=False)),)
        self.assertRejects({"dmin_equals_discomfort_dist"}, rejected_cases("crowdnav_danger_frequency", patches=patches))

    def test_collision_precedence_over_timeout(self) -> None:
        order = (crowdnav.COLLISION, crowdnav.TIMEOUT, crowdnav.REACH_GOAL, crowdnav.DANGER)
        self.assertRejects({"collision_at_timeout_step"},
                           rejected_cases("crowdnav_collision", patches=(("_classify", _classify_order(order)),)))

    def test_goal_precedence_over_collision(self) -> None:
        order = (crowdnav.TIMEOUT, crowdnav.REACH_GOAL, crowdnav.COLLISION, crowdnav.DANGER)
        self.assertRejects({"collision_and_goal_same_step"},
                           rejected_cases("crowdnav_collision", patches=(("_classify", _classify_order(order)),)))

    def test_danger_counted_before_goal(self) -> None:
        order = (crowdnav.TIMEOUT, crowdnav.COLLISION, crowdnav.DANGER, crowdnav.REACH_GOAL)
        self.assertRejects({"danger_on_goal_step_not_counted"},
                           rejected_cases("crowdnav_danger_frequency", patches=(("_classify", _classify_order(order)),)))

    def test_realized_instead_of_commanded_robot_velocity(self) -> None:
        def realized(arrays, params):
            xy = arrays["robot_xy"]
            steps = len(arrays["robot_action"])
            if params["kinematics"] != crowdnav.HOLONOMIC or len(xy) <= steps:
                return arrays
            return {**arrays, "robot_action": (xy[1:steps + 1] - xy[:steps]) / params["time_step_s"]}

        self.assertRejects({"commanded_differs_from_realized"},
                           rejected_cases("crowdnav_success_nav_time", transform=realized))
        self.assertRejects({"commanded_differs_from_realized"},
                           rejected_cases("crowdnav_danger_min_separation", transform=realized))

    def test_forward_difference_instead_of_state_human_velocity(self) -> None:
        def forward(arrays, params):
            steps = len(arrays["robot_action"])
            if any(len(xy) <= steps for xy in arrays["human_xy"]):
                return arrays
            dt = params["time_step_s"]
            return {**arrays, "human_vxy": [(xy[1:steps + 1] - xy[:steps]) / dt for xy in arrays["human_xy"]]}

        self.assertRejects({"stale_human_velocity"}, rejected_cases("crowdnav_danger_frequency", transform=forward))

    def test_unicycle_rotation_ignored_in_projection(self) -> None:
        def heading_only(action, theta, kinematics):
            first, second = action
            if kinematics == crowdnav.HOLONOMIC:
                return first, second
            return first * np.cos(theta), first * np.sin(theta)

        self.assertRejects({"p05_unicycle_2p5hz_phase0", "sim_unicycle_turning_near_human"},
                           rejected_cases("crowdnav_danger_min_separation",
                                          patches=(("_robot_velocity_terms", heading_only),)))

    def test_timeout_counts_executed_duration(self) -> None:
        def executed(traces):
            crowdnav._run_parameters(traces)
            success = [t.end_time_s for t in traces if t.outcome == crowdnav.REACH_GOAL]
            collision = [t.end_time_s for t in traces if t.outcome == crowdnav.COLLISION]
            timeout = [t.end_time_s for t in traces if t.outcome == crowdnav.TIMEOUT]
            return success, collision, timeout

        self.assertRejects({"timeout_num_step_uses_time_limit", "single_step_timeout", "p04_timeout_10hz_phase0"},
                           rejected_cases("crowdnav_danger_frequency", patches=(("_termination_times", executed),)))

    def test_product_clock_instead_of_float_accumulation(self) -> None:
        """global_time = (k+1)*time_step instead of repeated addition.

        The nav-time values differ by ~1e-15 (below the predeclared 1e-12, see
        CrowdNavSemanticsTests.test_float_accumulated_clock); the mutant is caught
        by the exact Timeout step at 10 and 100 Hz.
        """

        def product(global_time, time_step):
            return round((global_time + time_step) / time_step) * time_step

        patches = (("_advance_clock", product),)
        named = {"p04_timeout_10hz_phase0", "p04_timeout_100hz_phase0"}
        self.assertRejects(named, rejected_cases("crowdnav_danger_frequency", patches=patches))
        self.assertRejects(named, rejected_cases("crowdnav_success_nav_time", patches=patches))

    def test_mean_of_episode_frequencies(self) -> None:
        def per_episode_mean(traces):
            value = crowdnav.danger_frequency_native(traces)
            value["frequency"] = float(np.mean([crowdnav.danger_frequency_native([t])["frequency"] for t in traces]))
            return value

        self.assertRejects({"explorer_k3_mixed_outcomes", "explorer_k3_success_times_order"},
                           rejected_cases("crowdnav_danger_frequency", function=per_episode_mean))

    def test_nav_time_over_all_episodes(self) -> None:
        def all_episodes(traces):
            value = crowdnav.success_nav_time_native(traces)
            value["avg_nav_time_s"] = sum(t.end_time_s for t in traces) / len(traces)
            return value

        self.assertRejects({"explorer_k3_mixed_outcomes", "explorer_k2_no_success"},
                           rejected_cases("crowdnav_success_nav_time", function=all_episodes))

    def test_empty_average_not_zero(self) -> None:
        def nan_mean(values):
            return sum(values) / len(values) if values else math.nan

        self.assertRejects({"no_humans", "p04_2p5hz_phase0", "dmin_equals_discomfort_dist"},
                           rejected_cases("crowdnav_danger_min_separation", patches=(("_mean_or_zero", nan_mean),)))


if __name__ == "__main__":
    unittest.main()
