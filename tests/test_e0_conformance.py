"""E0 upstream conformance: golden parity, documented domains and mutations."""

from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

import numpy as np

from socnav_metrology.engine import compute
from socnav_metrology.metrics import socnavbench
from socnav_metrology.registry import get_profile

from e0_support import (
    HUNAV_MIN_DIST,
    HUNAV_OVERACC,
    ROOT,
    SNB_IRREG,
    SNB_JERK,
    SNB_RATIO,
    as_array,
    check_cases,
    compare_native,
    decode,
    episode_hunav_distance,
    episode_hunav_overacc,
    episode_snb_jerk,
    episode_snb_path,
    load_fixture,
    tolerances,
)


# Pinned upstream checkouts used by dev/upstream_harness (not shipped with the release).
UPSTREAM_ROOT = ROOT.parent / "upstream"
UPSTREAM_CHECKOUTS = {
    "https://github.com/robotics-upo/hunav_sim": "hunav_sim",
    "https://github.com/CMU-TBD/SocNavBench": "SocNavBench",
}

FIXTURE_FILES = {
    HUNAV_OVERACC: ["hunav_avg_overacceleration/golden.json", "hunav_avg_overacceleration/edge_domain.json"],
    HUNAV_MIN_DIST: ["hunav_minimum_distance_to_people/golden.json"],
    SNB_JERK: ["socnavbench_robot_jerk/golden.json"],
    SNB_RATIO: ["socnavbench_path_length_ratio/golden.json"],
    SNB_IRREG: ["socnavbench_path_irregularity/golden.json"],
}

# Advertised parity fixtures per profile (VS1 golden cases included for HuNav overacceleration).
# Literal counts guard against a case being dropped consistently from a fixture file and its profile.
PARITY_COUNTS = {HUNAV_OVERACC: 15, HUNAV_MIN_DIST: 17, SNB_JERK: 17, SNB_RATIO: 14, SNB_IRREG: 17}
PARITY_TOTAL = 80


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _with_params(builder):
    def build(case):
        built = builder(case["input"], case["fixture_id"])
        if built is None:
            return None
        return built, {}

    return build


def _advertised(fixture: dict) -> list[dict]:
    return [case for case in fixture["cases"] if case["domain"] == "advertised" and case["expected"]["kind"] == "value"]


def _is_advertised(case: dict) -> bool:
    # The VS1 golden file predates the domain field; all of its cases are advertised values.
    return case.get("domain", "advertised") == "advertised"


def _advertised_ids(relative: str) -> set[str]:
    return {case["fixture_id"] for case in load_fixture(relative)["cases"] if _is_advertised(case)}


def _profile_lists(profile_id: str) -> tuple[list[str], list[str]]:
    raw = get_profile(profile_id).raw
    return list(raw["fixtures"]), list(raw["conformance"]["documented_outside_domain_or_diagnostic_fixtures"])


def assert_exact_parity(test: unittest.TestCase, profile_id: str, report: dict, relative: str,
                        expected_count: int) -> None:
    """Parity cases must be exactly the file's advertised cases, listed in the profile, with a fixed count."""

    fixture = load_fixture(relative)
    to_fixture_id = {case["case_id"]: case["fixture_id"] for case in fixture["cases"]}
    parity = {to_fixture_id[case_id] for case_id, record in report.items()
              if case_id in to_fixture_id and record["outcome"] == "parity"}
    test.assertEqual(parity, _advertised_ids(relative))
    test.assertEqual(len(parity), expected_count)
    test.assertLessEqual(parity, set(_profile_lists(profile_id)[0]))


class ProvenanceTests(unittest.TestCase):
    FILES = FIXTURE_FILES

    def test_fixtures_come_from_pinned_upstream_harness(self) -> None:
        for profile_id, files in self.FILES.items():
            profile = get_profile(profile_id)
            for relative in files:
                with self.subTest(fixture=relative):
                    fixture = load_fixture(relative)
                    self.assertFalse(fixture["generator"]["imports_release_implementation"])
                    self.assertEqual(fixture["upstream"]["commit"], profile.source["commit"])
                    hashes = {item["path"]: item["sha256"] for item in fixture["upstream"].get("files", [])}
                    if hashes:
                        self.assertEqual(hashes[profile.source["path"]], profile.source["sha256"])
                    ids = [case["fixture_id"] for case in fixture["cases"]]
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertTrue(all(i.endswith("__v1") for i in ids))

    def test_recorded_generator_hashes_match_current_generator_files(self) -> None:
        """A generator edit without fixture regeneration (or the reverse) is detected."""

        for files in self.FILES.values():
            for relative in files:
                with self.subTest(fixture=relative):
                    generator = load_fixture(relative)["generator"]
                    path = ROOT / generator["path"]
                    self.assertTrue(path.is_file(), f"generator {generator['path']} is missing")
                    self.assertEqual(_sha256(path), generator["sha256"],
                                     f"{relative} was not regenerated with the current {generator['path']}")
                    if "common_module_sha256" in generator:
                        self.assertEqual(_sha256(path.parent / "harness_common.py"), generator["common_module_sha256"])

    def test_recorded_upstream_hashes_match_pinned_checkouts(self) -> None:
        if not UPSTREAM_ROOT.is_dir():
            self.skipTest(f"pinned upstream checkouts not available at {UPSTREAM_ROOT} (not part of the bundle)")
        for files in self.FILES.values():
            for relative in files:
                upstream = load_fixture(relative)["upstream"]
                checkout = UPSTREAM_ROOT / UPSTREAM_CHECKOUTS[upstream["repository"]]
                records = upstream.get("files") or [{"path": upstream["path"], "sha256": upstream["source_sha256"]}]
                for record in records:
                    with self.subTest(fixture=relative, upstream_file=record["path"]):
                        if not checkout.is_dir():
                            self.skipTest(f"{checkout} not available")
                        self.assertEqual(_sha256(checkout / record["path"]), record["sha256"])

    def test_fixture_domains_match_profile_lists(self) -> None:
        """Advertised fixture cases are exactly the profile's parity list; all others are documented."""

        total = 0
        for profile_id, files in self.FILES.items():
            with self.subTest(profile=profile_id):
                advertised, documented = _profile_lists(profile_id)
                self.assertEqual(len(advertised), len(set(advertised)))
                self.assertEqual(len(documented), len(set(documented)))
                cases = [case for relative in files for case in load_fixture(relative)["cases"]]
                self.assertEqual({c["fixture_id"] for c in cases if _is_advertised(c)}, set(advertised))
                self.assertEqual({c["fixture_id"] for c in cases if not _is_advertised(c)}, set(documented))
                for case in cases:
                    if _is_advertised(case):
                        self.assertEqual(case["expected"].get("kind", "value"), "value", case["fixture_id"])
                self.assertEqual(len(advertised), PARITY_COUNTS[profile_id])
                total += len(advertised)
        self.assertEqual(total, PARITY_TOTAL)


class HunavOverAccelerationEdgeDomainTests(unittest.TestCase):
    OUTSIDE = {
        "n1": "unsupported",
        "n0": "invalid_input",
        "duplicate_timestamp": "invalid_input",
        "decreasing_timestamp": "invalid_input",
        "negative_absolute_stamp": "unsupported",
        "stamp_beyond_int32_seconds": "unsupported",
        "nonfinite_speed": "invalid_input",
    }

    def test_edge_domain_cases(self) -> None:
        fixture = load_fixture("hunav_avg_overacceleration/edge_domain.json")
        report = check_cases(self, HUNAV_OVERACC, fixture["cases"], _with_params(episode_hunav_overacc), compute,
                             self.OUTSIDE)
        assert_exact_parity(self, HUNAV_OVERACC, report, "hunav_avg_overacceleration/edge_domain.json", 12)

    def test_vs1_golden_cases_are_parity_cases(self) -> None:
        """The three VS1 golden cases complete the profile's parity list (12 edge-domain + 3 VS1).

        They are checked here directly and are not added to e0_support.REPORTS, whose counts
        scripts/e0_semantic_table.py extends by a fixed VS1 count.
        """

        atol, rtol = tolerances(HUNAV_OVERACC)
        fixture = load_fixture("hunav_avg_overacceleration/golden.json")
        parity = set()
        for case in fixture["cases"]:
            with self.subTest(case=case["fixture_id"]):
                result = compute(episode_hunav_overacc(case["input"], case["fixture_id"]), HUNAV_OVERACC)
                self.assertEqual(result.status, "ok")
                expected = [case["expected"]["mean"], case["expected"]["signed_sequence"]]
                match, worst = compare_native(result.native_value, expected, atol, rtol)
                self.assertTrue(match, f"{case['fixture_id']}: native mismatch (max abs diff {worst})")
                parity.add(case["fixture_id"])
        self.assertEqual(len(parity), 3)
        edge = _advertised_ids("hunav_avg_overacceleration/edge_domain.json")
        self.assertFalse(parity & edge)
        self.assertEqual(parity | edge, set(_profile_lists(HUNAV_OVERACC)[0]))
        self.assertEqual(len(parity | edge), PARITY_COUNTS[HUNAV_OVERACC])

    def test_wrong_step_normalization_mutation_is_rejected(self) -> None:
        """Dividing by dt once instead of dt^2 (the VS1 normalization mutation)."""

        atol, rtol = tolerances(HUNAV_OVERACC)
        fixture = load_fixture("hunav_avg_overacceleration/golden.json")
        rejected = 0
        for case in fixture["cases"]:
            times = np.asarray(case["input"]["timestamps_ns"], dtype=np.int64)
            speed = np.asarray(case["input"]["linear_vel_mps"], dtype=np.float64)
            dt = np.diff(times) / 1e9
            steps = np.diff(speed) / dt
            mutated = [float(np.sum(np.abs(steps)) / len(speed)), [0.0, *steps.tolist()]]
            match, _ = compare_native(mutated, [case["expected"]["mean"], case["expected"]["signed_sequence"]], atol, rtol)
            rejected += not match
        self.assertEqual(rejected, len(fixture["cases"]))


class HunavMinimumDistanceTests(unittest.TestCase):
    OUTSIDE = {
        "no_people": "upstream_error",
        "person_absent_some_frames": "not_representable",
        "agents_longer_than_robot": "invalid_input",
        "agents_shorter_than_robot": "invalid_input",
        "nonfinite_position": "invalid_input",
    }

    def test_golden_cases(self) -> None:
        fixture = load_fixture("hunav_minimum_distance_to_people/golden.json")
        report = check_cases(self, HUNAV_MIN_DIST, fixture["cases"], _with_params(episode_hunav_distance), compute,
                             self.OUTSIDE)
        assert_exact_parity(self, HUNAV_MIN_DIST, report, "hunav_minimum_distance_to_people/golden.json",
                            PARITY_COUNTS[HUNAV_MIN_DIST])

    def test_empty_people_preserves_upstream_exception(self) -> None:
        fixture = load_fixture("hunav_minimum_distance_to_people/golden.json")
        case = next(c for c in fixture["cases"] if c["case_id"] == "no_people")
        self.assertEqual(case["domain"], "outside_release_domain")
        self.assertEqual(case["expected"]["type"], "ValueError")
        result = compute(episode_hunav_distance(case["input"], "no_people"), HUNAV_MIN_DIST)
        self.assertEqual(result.status, "upstream_error")
        self.assertIn("upstream_raises_on_empty_people", {d.code for d in result.diagnostics})

    def _mutation_rejections(self, mutate) -> set[str]:
        atol, rtol = tolerances(HUNAV_MIN_DIST)
        fixture = load_fixture("hunav_minimum_distance_to_people/golden.json")
        rejected = set()
        for case in _advertised(fixture):
            episode = episode_hunav_distance(case["input"], case["case_id"])
            value = mutate(episode)
            match, _ = compare_native([value], case["expected"]["value"], atol, rtol)
            if not match:
                rejected.add(case["case_id"])
        return rejected

    def test_missing_clipping_mutation_is_rejected(self) -> None:
        def unclipped(episode):
            best = math.inf
            for index, (rx, ry) in enumerate(episode.robot.xy_m.tolist()):
                for human in episode.humans:
                    px, py = human.xy_m[index]
                    best = min(best, math.hypot(rx - px, ry - py) - episode.robot.radius_m - human.radius_m)
            return best

        self.assertTrue({"overlap_clipped", "coincident_centres"} <= self._mutation_rejections(unclipped))

    def test_centre_distance_mutation_is_rejected(self) -> None:
        def centre(episode):
            return min(
                math.hypot(rx - human.xy_m[i][0], ry - human.xy_m[i][1])
                for i, (rx, ry) in enumerate(episode.robot.xy_m.tolist())
                for human in episode.humans
            )

        self.assertTrue({"single_person_positive", "multiple_people_radii", "p01_sep80cm_h10000000_phase0"}
                        <= self._mutation_rejections(centre))

    def test_float32_transport_diagnostic_shifts_clearance(self) -> None:
        fixture = load_fixture("hunav_minimum_distance_to_people/golden.json")
        by_id = {c["case_id"]: c for c in fixture["cases"]}
        f32 = by_id["float32_message_radii"]["expected"]["value"][0]
        f64 = by_id["float64_radii_same_geometry"]["expected"]["value"][0]
        self.assertLess(f32 - f64, -1e-9)  # larger than the E3 boundary tolerance
        self.assertGreater(f32 - f64, -1e-7)


class SocNavBenchJerkTests(unittest.TestCase):
    OUTSIDE = {"short_n1": "unsupported", "empty_n0": "not_representable", "nonfinite_position": "invalid_input"}

    def test_golden_cases(self) -> None:
        fixture = load_fixture("socnavbench_robot_jerk/golden.json")
        report = check_cases(self, SNB_JERK, fixture["cases"], _with_params(episode_snb_jerk), compute, self.OUTSIDE)
        assert_exact_parity(self, SNB_JERK, report, "socnavbench_robot_jerk/golden.json", PARITY_COUNTS[SNB_JERK])

    def test_translation_rotation_and_heading_semantics(self) -> None:
        fixture = {c["case_id"]: c for c in load_fixture("socnavbench_robot_jerk/golden.json")["cases"]}
        base = as_array(fixture["cubic_straight_n8"]["expected"]["value"], 2)
        heading = as_array(fixture["heading_values_changed"]["expected"]["value"], 2)
        np.testing.assert_array_equal(base, heading)
        rotated = as_array(fixture["cubic_straight_n8_rotated"]["expected"]["value"], 2)
        np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(base, axis=1), rtol=1e-9)

    def _rejections(self, mutate) -> set[str]:
        atol, rtol = tolerances(SNB_JERK)
        rejected = set()
        for case in _advertised(load_fixture("socnavbench_robot_jerk/golden.json")):
            episode = episode_snb_jerk(case["input"], case["case_id"])
            dt = case["input"]["dt_s"]
            match, _ = compare_native(mutate(episode.robot.xy_m, dt), case["expected"]["value"], atol, rtol)
            if not match:
                rejected.add(case["case_id"])
        return rejected

    def test_dt_squared_normalization_mutation_is_rejected(self) -> None:
        def mutated(xy, dt):
            return (socnavbench.robot_jerk_native(xy, dt) * dt).tolist()

        self.assertTrue({"cubic_straight_h50000000", "cubic_straight_h10000000", "p05_arc_10hz_phase0"}
                        <= self._rejections(mutated))

    def test_scalar_reduction_reporting_mutation_is_rejected(self) -> None:
        """Replacing the native vector sequence with a mean-norm scalar."""

        def mutated(xy, dt):
            jerk = socnavbench.robot_jerk_native(xy, dt)
            return float(np.mean(np.linalg.norm(jerk, axis=1))) if len(jerk) else 0.0

        advertised = {c["case_id"] for c in _advertised(load_fixture("socnavbench_robot_jerk/golden.json"))}
        self.assertEqual(self._rejections(mutated), advertised)

    def test_float32_storage_diagnostic(self) -> None:
        fixture = {c["case_id"]: c for c in load_fixture("socnavbench_robot_jerk/golden.json")["cases"]}
        f32 = as_array(fixture["p05_arc_float32_storage_h10000000"]["expected"]["value"], 2)
        f64 = as_array(fixture["p05_arc_float64_storage_h10000000"]["expected"]["value"], 2)
        self.assertEqual(fixture["p05_arc_float32_storage_h10000000"]["expected"]["native"]["dtype"], "float32")
        self.assertGreater(np.sqrt(np.mean(np.sum((f32 - f64) ** 2, axis=1))), 0.1)


class SocNavBenchPathLengthRatioTests(unittest.TestCase):
    OUTSIDE = {"detour_3col_goal_3col": "not_representable", "empty": "not_representable",
               "nonfinite_position": "invalid_input"}

    def _build(self, case):
        wrapper = "ratio" if case["layer"].startswith("episode_score_wrapper") else None
        episode, params = episode_snb_path(case["input"], case["fixture_id"], wrapper=wrapper)
        if episode is None:
            return None
        if case["case_id"] == "detour_3col_goal_3col":
            return None  # the adapter always supplies two position columns
        return episode, params

    def test_golden_cases(self) -> None:
        fixture = load_fixture("socnavbench_path_length_ratio/golden.json")
        report = check_cases(self, SNB_RATIO, fixture["cases"], self._build, compute, self.OUTSIDE)
        assert_exact_parity(self, SNB_RATIO, report, "socnavbench_path_length_ratio/golden.json",
                            PARITY_COUNTS[SNB_RATIO])

    def _rejections(self, mutate) -> set[str]:
        atol, rtol = tolerances(SNB_RATIO)
        rejected = set()
        for case in _advertised(load_fixture("socnavbench_path_length_ratio/golden.json")):
            built = self._build(case)
            episode, params = built
            goal = None if params["goal_policy"] == "endpoint" else episode.robot.goal_xy_m
            with np.errstate(divide="ignore", invalid="ignore"):
                value = mutate(episode.robot.xy_m, goal)
            actual = float(value) if math.isfinite(float(value)) else None
            match, _ = compare_native(actual, case["expected"]["value"], atol, rtol)
            if not match:
                rejected.add(case["case_id"])
        return rejected

    def test_docstring_reciprocal_mutation_is_rejected(self) -> None:
        def reciprocal(xy, goal):
            return 1.0 / socnavbench.path_length_ratio_native(xy, goal)

        self.assertTrue({"detour_2col", "p05_robot_10hz_phase0", "wrapper_goal_beyond_endpoint"}
                        <= self._rejections(reciprocal))

    def test_missing_epsilon_mutation_is_rejected(self) -> None:
        def no_epsilon(xy, goal):
            end = xy[-1] if goal is None else goal
            return socnavbench.path_length_native(xy) / np.linalg.norm(end - xy[0])

        self.assertTrue({"straight_3pt_2col", "detour_2col"} <= self._rejections(no_epsilon))


class SocNavBenchPathIrregularityTests(unittest.TestCase):
    OUTSIDE = {"two_column_input": "not_representable", "empty": "not_representable",
               "nonfinite_position": "invalid_input"}

    def _build(self, case):
        episode, params = episode_snb_path(case["input"], case["fixture_id"])
        if episode is None or case["case_id"] == "two_column_input":
            return None
        return episode, params

    def test_golden_cases(self) -> None:
        fixture = load_fixture("socnavbench_path_irregularity/golden.json")
        report = check_cases(self, SNB_IRREG, fixture["cases"], self._build, compute, self.OUTSIDE)
        assert_exact_parity(self, SNB_IRREG, report, "socnavbench_path_irregularity/golden.json",
                            PARITY_COUNTS[SNB_IRREG])

    def test_semantic_diagnostics(self) -> None:
        values = {c["case_id"]: decode(c["expected"].get("value"))
                  for c in load_fixture("socnavbench_path_irregularity/golden.json")["cases"]}
        self.assertAlmostEqual(values["straight_3pt"], 1.047202, places=6)
        self.assertAlmostEqual(values["straight_11pt"], 0.285614, places=6)
        self.assertAlmostEqual(values["straight_101pt"], 0.031125, places=6)
        self.assertNotAlmostEqual(values["straight_11pt"], values["straight_11pt_translated_y10"], places=3)
        self.assertEqual(values["straight_11pt"], values["straight_11pt_heading_changed"])
        self.assertEqual(values["single_point"], math.pi / 2)

    def _rejections(self, mutate) -> set[str]:
        atol, rtol = tolerances(SNB_IRREG)
        rejected = set()
        for case in _advertised(load_fixture("socnavbench_path_irregularity/golden.json")):
            episode, params = self._build(case)
            robot = episode.robot
            trajectory = np.column_stack((robot.xy_m, robot.yaw_rad))
            goal = None
            if params["goal_policy"] == "explicit":
                goal = np.asarray([*robot.goal_xy_m, robot.goal_yaw_rad])
            match, _ = compare_native(float(mutate(trajectory, goal)), case["expected"]["value"], atol, rtol)
            if not match:
                rejected.add(case["case_id"])
        return rejected

    def test_origin_invariant_repair_mutation_is_rejected(self) -> None:
        """A silent 'repair' using vectors relative to the start point."""

        def relative(trajectory, goal):
            shifted = trajectory.copy()
            shifted[:, :2] -= trajectory[0, :2]
            g = None if goal is None else goal.copy()
            if g is not None:
                g[:2] -= trajectory[0, :2]
            return socnavbench.path_irregularity_native(shifted, g)

        self.assertTrue({"straight_11pt_translated_y10", "straight_11pt_translated_x5", "p05_robot_10hz_phase0"}
                        <= self._rejections(relative))

    def test_per_metre_normalization_mutation_is_rejected(self) -> None:
        def per_metre(trajectory, goal):
            length = socnavbench.path_length_native(trajectory[:, :2])
            return socnavbench.path_irregularity_native(trajectory, goal) / length if length else math.inf

        self.assertTrue({"straight_3pt", "straight_11pt", "straight_101pt"} <= self._rejections(per_metre))


if __name__ == "__main__":
    unittest.main()
