"""iGibson cvpr21 social-navigation conformance: golden parity, documented domains and mutations.

Expected values come only from executing the pinned iGibson code in
dev/upstream_harness/igibson/. Tolerances come from
evidence/igibson-tolerance-predeclaration.json (recorded before parity).
The profiles are drafts (dev/upstream_harness/igibson/profile-drafts/) and are
not registered with the engine, so the port functions are called directly.
"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from collections.abc import Callable
from typing import Any

import numpy as np
import yaml
from e0_support import FIXTURES, ROOT, decode

from socnav_metrology.experiments import scenarios
from socnav_metrology.metrics import igibson

COMMIT = "c1bc8e8a8d269ba90fa2ef029e05c656d164e25f"
PREDECLARATION = ROOT / "evidence" / "igibson-tolerance-predeclaration.json"
DRAFTS = ROOT / "dev" / "upstream_harness" / "igibson" / "profile-drafts"
PORTS: dict[str, Callable[..., dict[str, Any]]] = {
    "igibson_personal_space_violation_steps": igibson.personal_space_violation_steps_native,
    "igibson_psc": igibson.psc_native,
    "igibson_success": igibson.success_native,
    "igibson_pedestrian_collision": igibson.pedestrian_collision_native,
}
# Upstream code defaults used when a config key is deleted (point_goal.py 13, timeout.py 12,
# social_nav_random_task.py 102, pedestrian_collision.py 14-15).
CODE_DEFAULTS = {"dist_tol": 0.5, "max_step": 500, "orca_radius": 0.5, "pedestrian_collision_threshold": 0.3}
OUTSIDE = {
    "single_sample_no_step": "invalid_input",
    "nonfinite_pedestrian_position": "invalid_input",
    "nonfinite_robot_position": "invalid_input",
    "max_step_zero": "invalid_input",
    "zero_pedestrians": "unsupported",
}
ADVERTISED_COUNT = 54


def load(slug: str) -> dict[str, Any]:
    return json.loads((FIXTURES / slug / "golden.json").read_text(encoding="utf-8"))


def tolerances(slug: str) -> tuple[float, float]:
    record = json.loads(PREDECLARATION.read_text(encoding="utf-8"))
    profile = next(p for p in record["profiles"] if p["file"].endswith(f"{slug}.yaml"))
    return float(profile["tolerances"]["atol"]), float(profile["tolerances"]["rtol"])


def arguments(inputs: dict[str, Any]) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, dict[str, Any]]:
    robot = np.asarray(decode(inputs["robot_xy_m"]), dtype=np.float64).reshape((-1, 2))
    peds = [np.asarray(decode(p["xy_m"]), dtype=np.float64).reshape((-1, 2)) for p in inputs["pedestrians"]]
    goal = np.asarray(decode(inputs["goal_xy_m"]), dtype=np.float64)
    params = dict(igibson.NATIVE_PARAMETERS)
    for key, value in inputs["config_overrides"].items():
        params[key] = CODE_DEFAULTS[key] if value == "<deleted>" else value
    return robot, peds, goal, params


def same(actual: Any, expected: Any, atol: float, rtol: float) -> bool:
    """Type-strict comparison: bool/int/None exact, float within the predeclared tolerance."""

    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            same(actual[key], expected[key], atol, rtol) for key in expected)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            same(a, e, atol, rtol) for a, e in zip(actual, expected, strict=True))
    if expected is None:
        return actual is None
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        return isinstance(actual, float) and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)
    raise TypeError(type(expected))


def advertised(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in fixture["cases"] if c["domain"] == "advertised"]


class ProvenanceTests(unittest.TestCase):
    def test_fixtures_come_from_pinned_upstream_harness(self) -> None:
        case_lists = []
        for slug in PORTS:
            with self.subTest(fixture=slug):
                fixture = load(slug)
                draft = yaml.safe_load((DRAFTS / f"{slug}.yaml").read_text(encoding="utf-8"))
                self.assertFalse(fixture["generator"]["imports_release_implementation"])
                self.assertEqual(fixture["upstream"]["commit"], COMMIT)
                self.assertEqual(draft["source"]["commit"], COMMIT)
                self.assertEqual(fixture["profile_id"], draft["id"])
                hashes = {item["path"]: item["sha256"] for item in fixture["upstream"]["files"]}
                self.assertEqual(hashes[draft["source"]["path"]], draft["source"]["sha256"])
                for related in draft["source"]["related"]:
                    self.assertEqual(hashes[related["path"]], related["sha256"])
                ids = [case["fixture_id"] for case in fixture["cases"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(i.startswith(f"{slug}__") and i.endswith("__v1") for i in ids))
                self.assertEqual(sorted(draft["fixtures"]), sorted(c["fixture_id"] for c in advertised(fixture)))
                case_lists.append([c["case_id"] for c in fixture["cases"]])
        self.assertTrue(all(ids == case_lists[0] for ids in case_lists))

    def test_tolerances_were_predeclared_and_not_widened(self) -> None:
        record = json.loads(PREDECLARATION.read_text(encoding="utf-8"))
        self.assertFalse(record["parity_tests_run_before_this_record"])
        for relative, digest in record["fixture_files_sha256"].items():
            with self.subTest(fixture=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest)
        for profile in record["profiles"]:
            with self.subTest(profile=profile["profile_id"]):
                path = ROOT / profile["file"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), profile["sha256"])
                draft = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(draft["tolerances"]["atol"], profile["tolerances"]["atol"])
                self.assertEqual(draft["tolerances"]["rtol"], profile["tolerances"]["rtol"])
                self.assertEqual((profile["tolerances"]["atol"], profile["tolerances"]["rtol"]), (0.0, 0.0))

    def test_analytic_inputs_match_release_scenarios(self) -> None:
        """The dev-only motion copies reproduce protocol core-v1 P01-P05 at the recorded grid."""

        fixture = load("igibson_psc")
        checked = 0
        for case in fixture["cases"]:
            name = case["input"].get("scenario")
            if name not in scenarios.POSITION_SCENARIOS:
                continue
            timing = case["input"]["timing"]
            t = scenarios.seconds(np.arange(case["input"]["sample_count"], dtype=np.int64) * timing["sample_interval_ns"])
            scenario = scenarios.POSITION_SCENARIOS[name]
            robot, peds, goal, _ = arguments(case["input"])
            np.testing.assert_allclose(robot, scenario.robot.position(t), rtol=0, atol=1e-12)
            np.testing.assert_allclose(peds[0], scenario.person.position(t), rtol=0, atol=1e-12)
            np.testing.assert_allclose(goal, scenario.robot.position(np.asarray([8.0]))[0], rtol=0, atol=1e-12)
            checked += 1
        self.assertEqual(checked, 15)

    def test_parameter_mapping_matches_executed_upstream_configuration(self) -> None:
        for case in load("igibson_psc")["cases"]:
            if case["expected"]["kind"] != "value":
                continue
            with self.subTest(case=case["case_id"]):
                _, _, _, params = arguments(case["input"])
                resolved = case["expected"]["episode"]["resolved_parameters"]
                self.assertEqual(params["dist_tol"], resolved["dist_tol"])
                self.assertEqual(params["max_step"], resolved["max_step_timeout"])
                self.assertEqual(params["max_step"], resolved["max_step_psc_denominator"])
                self.assertEqual(params["orca_radius"], resolved["orca_radius"])
                self.assertEqual(params["pedestrian_collision_threshold"], resolved["pedestrian_collision_threshold"])
                self.assertEqual(resolved["termination_condition_order"],
                                 ["MaxCollision", "Timeout", "OutOfBound", "PointGoal", "PedestrianCollision"])

    def test_unrepresentable_conditions_never_fire(self) -> None:
        for case in load("igibson_psc")["cases"]:
            if case["expected"]["kind"] == "value":
                ever = case["expected"]["episode"]["conditions_ever_done"]
                self.assertFalse(ever["MaxCollision"] or ever["OutOfBound"], case["case_id"])


class ParityTests(unittest.TestCase):
    def _check(self, slug: str) -> None:
        atol, rtol = tolerances(slug)
        fixture = load(slug)
        parity = 0
        for case in fixture["cases"]:
            with self.subTest(case=case["fixture_id"]):
                robot, peds, goal, params = arguments(case["input"])
                status, reasons = igibson.validate_inputs(robot, peds, goal, **params)
                if case["domain"] != "advertised":
                    self.assertEqual(status, OUTSIDE[case["case_id"]], reasons)
                    continue
                self.assertEqual(status, "ok", reasons)
                self.assertEqual(case["expected"]["kind"], "value")
                actual = PORTS[slug](robot, peds, goal, **params)
                self.assertTrue(same(actual, decode(case["expected"]["value"]), atol, rtol),
                                f"{case['case_id']}: {actual} != {case['expected']['value']}")
                parity += 1
        self.assertEqual(parity, ADVERTISED_COUNT)
        self.assertEqual(set(OUTSIDE), {c["case_id"] for c in fixture["cases"] if c["domain"] != "advertised"})

    def test_personal_space_violation_steps(self) -> None:
        self._check("igibson_personal_space_violation_steps")

    def test_psc(self) -> None:
        self._check("igibson_psc")

    def test_success(self) -> None:
        self._check("igibson_success")

    def test_pedestrian_collision(self) -> None:
        self._check("igibson_pedestrian_collision")

    def test_episode_termination_record(self) -> None:
        for case in advertised(load("igibson_psc")):
            with self.subTest(case=case["case_id"]):
                robot, peds, goal, params = arguments(case["input"])
                actual = igibson.episode_native(robot, peds, goal, **params)
                expected = case["expected"]["episode"]
                self.assertEqual(actual["steps_available"], expected["steps_available"])
                self.assertEqual(actual["steps_executed"], expected["steps_executed"])
                self.assertIs(actual["done"], expected["done"])
                self.assertEqual(actual["terminating_conditions"], expected["terminating_conditions"])
                final = expected["final_info"]
                self.assertEqual(actual["episode_length"], final["episode_length"])
                self.assertEqual(final["collision_step"], 0)  # no physics contacts in the stand-in


class DocumentedUpstreamBehaviourTests(unittest.TestCase):
    """Named upstream facts, read from the fixtures (i.e. from executed upstream code)."""

    def setUp(self) -> None:
        self.cases = {slug: {c["case_id"]: c["expected"] for c in load(slug)["cases"]} for slug in PORTS}

    def value(self, slug: str, case_id: str) -> Any:
        return decode(self.cases[slug][case_id]["value"])

    def test_psc_denominator_is_max_step(self) -> None:
        self.assertEqual(self.value("igibson_psc", "parallel_gap45cm_h10000000")["psc"], 1.0 - 499 / 500)
        self.assertEqual(self.value("igibson_personal_space_violation_steps", "parallel_gap45cm_h10000000")
                         ["personal_space_violation_steps"], 500)
        self.assertEqual(self.value("igibson_psc", "pass_sep00cm_h100000000")["psc"], 1.0 - 2 / 500)

    def test_terminal_step_violation_is_excluded_from_psc(self) -> None:
        for case_id in ("goal_and_collision_same_step", "static_gap_300mm_minus_1nm"):
            self.assertEqual(self.value("igibson_psc", case_id)["psc"], 1.0)
            self.assertEqual(self.value("igibson_personal_space_violation_steps", case_id)
                             ["personal_space_violation_steps"], 1)

    def test_goal_and_collision_same_step_is_success(self) -> None:
        self.assertIs(self.value("igibson_success", "goal_and_collision_same_step")["success"], True)
        self.assertEqual(self.value("igibson_pedestrian_collision", "goal_and_collision_same_step")["collision_step"], 4)
        self.assertEqual(self.cases["igibson_success"]["goal_and_collision_same_step"]["episode"]
                         ["terminating_conditions"], ["PointGoal", "PedestrianCollision"])

    def test_collision_check_lags_pedestrians_by_one_step(self) -> None:
        self.assertIsNone(self.value("igibson_pedestrian_collision", "pass_sep00cm_h400000000")["collision_step"])
        self.assertIsNone(self.value("igibson_pedestrian_collision", "parallel_gap29cm_h100000000")["collision_step"])
        self.assertEqual(self.value("igibson_pedestrian_collision", "parallel_gap29cm_h10000000")["collision_step"], 1)

    def test_psc_is_zero_when_not_done(self) -> None:
        value = self.value("igibson_psc", "shorter_than_max_step_not_done")
        self.assertIs(value["done"], False)
        self.assertEqual(set(value["per_step_psc"]), {0.0})

    def test_outside_domain_upstream_outcomes(self) -> None:
        zero = self.cases["igibson_psc"]["max_step_zero"]
        self.assertEqual((zero["kind"], zero["type"]), ("exception", "ZeroDivisionError"))
        self.assertEqual(self.cases["igibson_psc"]["zero_pedestrians"]["kind"], "not_representable")
        self.assertIsNone(self.value("igibson_psc", "single_sample_no_step")["psc"])


def replay(robot: np.ndarray, peds: list[np.ndarray], goal: np.ndarray, params: dict[str, Any], *,
           collision_lag: int = 1, psc_denominator: str = "max_step", psc_count: str = "before_terminal",
           success_rule: str = "goal", strict: bool = True, psc_when_not_done: bool = False,
           timeout_op: str = ">=", count_per_pedestrian: bool = False) -> dict[str, dict[str, Any]]:
    """Test-local replay with switchable semantics (the unmutated form must match every fixture)."""

    def below(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
        d = np.linalg.norm(a - b)
        return bool(d < threshold) if strict else bool(d <= threshold)

    max_step = params["max_step"]
    count = 0
    steps: dict[str, list[Any]] = {k: [] for k in ("done", "success", "psc", "violation", "collision")}
    done = False
    for k in range(1, len(robot)):
        goal_k = below(robot[k], goal, params["dist_tol"])
        collision = any(below(robot[k], p[k - collision_lag], params["pedestrian_collision_threshold"]) for p in peds)
        timeout = k >= max_step if timeout_op == ">=" else k > max_step
        done = timeout or goal_k or collision
        hits = [below(robot[k], p[k], params["orca_radius"]) for p in peds]
        increment = sum(hits) if count_per_pedestrian else int(any(hits))
        used = count + increment if psc_count == "including_terminal" else count
        denominator = max_step if psc_denominator == "max_step" else k
        psc = 1.0 - (used / denominator) if (done or psc_when_not_done) else 0.0
        count += increment
        success = (goal_k and not collision) if success_rule == "goal_and_no_collision" else goal_k
        for key, value in (("done", done), ("success", success), ("psc", psc), ("violation", any(hits)),
                           ("collision", collision)):
            steps[key].append(value)
        if done:
            break
    n = len(steps["done"])
    return {
        "igibson_personal_space_violation_steps": {"per_step_violation": steps["violation"],
                                                   "personal_space_violation_steps": count},
        "igibson_psc": {"psc": steps["psc"][-1] if n else None, "per_step_psc": steps["psc"],
                        "done": bool(done) if n else False},
        "igibson_success": {"success": steps["success"][-1] if n else None, "per_step_success": steps["success"],
                            "done": bool(done) if n else False, "episode_length": n if n else None},
        "igibson_pedestrian_collision": {
            "per_step_pedestrian_collision": steps["collision"],
            "collision_step": next((i + 1 for i, f in enumerate(steps["collision"]) if f), None)},
    }


class MutationTests(unittest.TestCase):
    """Each named semantic mutation must be rejected by the named fixtures."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = {slug: advertised(load(slug)) for slug in PORTS}

    def rejected(self, slug: str, **mutation: Any) -> set[str]:
        atol, rtol = tolerances(slug)
        out = set()
        for case in self.fixtures[slug]:
            robot, peds, goal, params = arguments(case["input"])
            value = replay(robot, peds, goal, params, **mutation)[slug]
            if not same(value, decode(case["expected"]["value"]), atol, rtol):
                out.add(case["case_id"])
        return out

    def test_unmutated_replay_matches_every_fixture(self) -> None:
        for slug in PORTS:
            self.assertEqual(self.rejected(slug), set(), slug)

    def test_synchronous_collision_check_is_rejected(self) -> None:
        self.assertTrue({"pass_sep00cm_h400000000", "pass_sep25cm_h400000000", "parallel_gap29cm_h100000000"}
                        <= self.rejected("igibson_pedestrian_collision", collision_lag=0))

    def test_episode_length_psc_denominator_is_rejected(self) -> None:
        self.assertTrue({"pass_sep25cm_h100000000", "collision_before_goal_with_prior_violation",
                         "parallel_gap29cm_h400000000"} <= self.rejected("igibson_psc", psc_denominator="episode"))

    def test_terminal_violation_in_psc_is_rejected(self) -> None:
        self.assertTrue({"goal_and_collision_same_step", "static_gap_300mm_minus_1nm", "multi_ped_collision_by_third"}
                        <= self.rejected("igibson_psc", psc_count="including_terminal"))

    def test_collision_overriding_success_is_rejected(self) -> None:
        self.assertEqual({"goal_and_collision_same_step"},
                         self.rejected("igibson_success", success_rule="goal_and_no_collision"))

    def test_inclusive_thresholds_are_rejected(self) -> None:
        self.assertIn("static_gap_300mm_exact", self.rejected("igibson_pedestrian_collision", strict=False))
        self.assertIn("static_gap_500mm_exact", self.rejected("igibson_personal_space_violation_steps", strict=False))
        self.assertIn("goal_gap_360mm_exact", self.rejected("igibson_success", strict=False))

    def test_psc_reported_when_not_done_is_rejected(self) -> None:
        self.assertTrue({"shorter_than_max_step_not_done", "static_gap_300mm_exact", "max_step10_recording9steps"}
                        <= self.rejected("igibson_psc", psc_when_not_done=True))

    def test_strict_timeout_is_rejected(self) -> None:
        self.assertTrue({"max_step10_recording10steps", "p01_h10000000_phase0", "parallel_gap45cm_h10000000"}
                        <= self.rejected("igibson_success", timeout_op=">"))

    def test_per_pedestrian_violation_count_is_rejected(self) -> None:
        self.assertIn("multi_ped_simultaneous_violation",
                      self.rejected("igibson_personal_space_violation_steps", count_per_pedestrian=True))


if __name__ == "__main__":
    unittest.main()


class AdapterDomainTests(unittest.TestCase):
    def test_episode_without_pedestrians_is_unsupported(self) -> None:
        import numpy as np

        from socnav_metrology.engine import compute
        from socnav_metrology.models import AgentTrack, Episode

        t_ns = np.arange(0, 2_000_000_001, 100_000_000, dtype=np.int64)
        robot = AgentTrack("robot", "robot", t_ns, np.column_stack([np.linspace(0, 2, len(t_ns)), np.zeros(len(t_ns))]),
                           yaw_rad=np.zeros(len(t_ns)), radius_m=0.3)
        episode = Episode("no-pedestrians", robot, ())
        for profile in ("igibson.personal_space_violation_steps@c1bc8e8a8d26:contract1",
                        "igibson.pedestrian_collision@c1bc8e8a8d26:contract1"):
            with self.subTest(profile=profile):
                self.assertEqual(compute(episode, profile).status, "unsupported")
