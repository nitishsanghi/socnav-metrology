from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from socnav_metrology import HUNAV_OVERACCELERATION_PROFILE
from socnav_metrology.cli import main


ROOT = Path(__file__).resolve().parents[1]
P01 = ROOT / "examples" / "p01"
ALL_CORE = ",".join([
    "hunav.avg_overacceleration@35c2d81fc0e8:contract1",
    "socnavbench.robot_jerk@2724ea85ff22:contract1",
    "socnavbench.path_length_ratio@2724ea85ff22:contract1",
    "socnavbench.path_irregularity@2724ea85ff22:contract1",
    "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1",
    "ref.jerk_vector@snm:v1",
    "ref.min_sampled@snm:v1",
    "ref.min_segment@snm:v1",
])


def _run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_demo_writes_expected_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "demo"
            code, text, _ = _run(["demo", "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertIn("5 Hz: 4.166667", text)
            self.assertIn("10 Hz: 9.090909", text)
            self.assertIn("20 Hz: 19.047619", text)
            self.assertIn("same path shifted +10 m in y: 1.489462 rad", text)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            statuses = [item["status"] for item in result["results"]]
            self.assertEqual(statuses, ["ok"] * 9)
            self.assertEqual([item["profile_id"] for item in result["results"][:3]],
                             [HUNAV_OVERACCELERATION_PROFILE] * 3)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(any(manifest["external_dependencies"].values()))

    def test_compute_reads_example_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "compute"
            code, _, _ = _run(["compute", "--input", str(ROOT / "examples" / "vs1" / "tracks.csv"), "--meta",
                               str(ROOT / "examples" / "vs1" / "episode.json"), "--profiles",
                               HUNAV_OVERACCELERATION_PROFILE, "--output", str(output)])
            self.assertEqual(code, 0)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(result["results"][0]["native_value"][0], 100 / 11)

    def test_audit_all_profiles_with_params(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "audit"
            code, text, _ = _run(["audit", "--input", str(P01 / "tracks.csv"), "--meta", str(P01 / "episode.json"),
                                  "--profiles", ALL_CORE, "--params", str(P01 / "params.json"),
                                  "--output", str(output)])
            self.assertEqual(code, 0, text)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))["results"]
            self.assertTrue(all(item["status"] == "ok" for item in results))
            audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
            jerk_pair = next(c for c in audit["comparisons"]
                             if set(c["profiles"]) == {"hunav.avg_overacceleration@35c2d81fc0e8:contract1",
                                                       "socnavbench.robot_jerk@2724ea85ff22:contract1"})
            self.assertFalse(jerk_pair["interchangeable"])
            self.assertIn("input_channel", jerk_pair["differing_fields"])
            ratio = next(r for r in results if r["profile_id"].startswith("socnavbench.path_length_ratio"))
            self.assertIn("params_sha256=", ratio["signature"])
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["params"]["socnavbench.path_length_ratio@2724ea85ff22:contract1"],
                             {"goal_policy": "explicit"})

    def test_invalid_unit_and_role_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            meta = json.loads((P01 / "episode.json").read_text(encoding="utf-8"))
            meta["units"]["position"] = "mm"
            (base / "bad_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            code, _, err = _run(["compute", "--input", str(P01 / "tracks.csv"), "--meta", str(base / "bad_meta.json"),
                                 "--profiles", "ref.path_length@snm:v1", "--output", str(base / "out1")])
            self.assertEqual(code, 2)
            self.assertIn("unsupported unit", err)
            text = (P01 / "tracks.csv").read_text(encoding="utf-8").replace(",human,", ",pedestrian,")
            (base / "bad_role.csv").write_text(text, encoding="utf-8")
            code, _, err = _run(["compute", "--input", str(base / "bad_role.csv"), "--meta", str(P01 / "episode.json"),
                                 "--profiles", "ref.path_length@snm:v1", "--output", str(base / "out2")])
            self.assertEqual(code, 2)
            self.assertIn("role must be one of", err)

    def test_missing_channel_is_invalid_input_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "compute"
            code, _, _ = _run(["compute", "--input", str(ROOT / "examples" / "vs1" / "tracks.csv"), "--meta",
                               str(ROOT / "examples" / "vs1" / "episode.json"), "--profiles",
                               "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1", "--output", str(output)])
            self.assertEqual(code, 2)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))["results"][0]
            self.assertEqual(result["status"], "invalid_input")
            self.assertIsNone(result["native_value"])

    def test_nonfinite_output_is_null_with_diagnostic_exit_3(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            rows = ["episode_id,agent_id,role,timestamp_s,x_m,y_m",
                    "loop,robot,robot,0.0,0.0,0.0", "loop,robot,robot,0.1,1.0,0.0", "loop,robot,robot,0.2,0.0,0.0"]
            (base / "loop.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            shutil.copy(ROOT / "examples" / "vs1" / "episode.json", base / "meta.json")
            code, _, _ = _run(["compute", "--input", str(base / "loop.csv"), "--meta", str(base / "meta.json"),
                               "--profiles", "socnavbench.path_length_ratio@2724ea85ff22:contract1,ref.path_ratio@snm:v1",
                               "--output", str(base / "out")])
            self.assertEqual(code, 3)
            text = (base / "out" / "results.json").read_text(encoding="utf-8")
            self.assertNotIn("Infinity", text)
            self.assertNotIn("NaN", text)
            legacy, reference = json.loads(text)["results"]
            self.assertEqual(legacy["status"], "nonfinite_output")
            self.assertIsNone(legacy["native_value"])
            self.assertIn("+infinity", legacy["diagnostics"][0]["message"])
            self.assertEqual(reference["status"], "undefined")

    def test_profiles_listing(self) -> None:
        code, text, _ = _run(["profiles"])
        self.assertEqual(code, 0)
        from socnav_metrology.registry import list_profiles

        profiles = list_profiles()
        for status in ("faithful", "faithful_toolchain_dependent", "project_reference", "unavailable"):
            expected = sum(1 for p in profiles if p.conformance_status == status)
            self.assertEqual(text.count(f"\t{status}\t"), expected, status)
        self.assertEqual(len(text.strip().splitlines()), len(profiles))
        # The five core-v1 upstream profiles stay faithful.
        for profile_id in ("hunav.avg_overacceleration@35c2d81fc0e8:contract1",
                           "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1",
                           "socnavbench.robot_jerk@2724ea85ff22:contract1",
                           "socnavbench.path_length_ratio@2724ea85ff22:contract1",
                           "socnavbench.path_irregularity@2724ea85ff22:contract1"):
            self.assertIn(f"{profile_id}\tfaithful\t", text)
        self.assertIn("\tunavailable\t", text)


if __name__ == "__main__":
    unittest.main()


class NonfiniteSummaryStatusTests(unittest.TestCase):
    """A finite native output with a non-finite named summary is reported as nonfinite_output."""

    def test_nonfinite_summary_sets_status(self) -> None:
        import numpy as np

        from socnav_metrology import engine
        from socnav_metrology.adapters import AdapterOutput

        out = AdapterOutput(1.0, "scalar_float64", [], {"value": float("nan")}, "position", "test")
        native, nonfinite = engine.finite_native(out.native, "e")
        summaries, summary_nonfinite = engine.finite_native(out.summaries, "e", code="nonfinite_summary", label="named summary")
        self.assertFalse(nonfinite)
        self.assertTrue(summary_nonfinite)
        self.assertIsNone(summaries["value"])
        self.assertTrue(np.isfinite(native))
