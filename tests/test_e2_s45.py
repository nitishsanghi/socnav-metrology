"""E2/E4-R extension to THOR-MAGNI Scenarios 4 and 5 (protocol e2-v2-s45).

Checks the committed selection log against the declared rules, the protocol blocks against their parents, the
Scenario 4/5 robot-role adaptation, and that the run_e2.py parameters default to the e2-v1 behaviour. No dataset
files are needed (a small synthetic CSV stands in for a recording).
"""

from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = yaml.safe_load((ROOT / "experiments" / "e2-v2-s45.yaml").read_text(encoding="utf-8"))
SELECTION = ROOT / "evidence" / "e2-gate-selection-log-s45.csv"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_recording(root: Path, scenario_dir: str, recording: str, n: int = 1001) -> None:
    folder = root / "THOR_MAGNI" / "CSVs_Scenarios" / scenario_dir
    folder.mkdir(parents=True)
    frames = np.arange(1, n + 1)
    t = frames * 0.01
    with (folder / f"THOR-Magni_{recording}.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        for k in range(16):
            writer.writerow([f"HEADER_{k}", "x"])
        writer.writerow(["Frame", "Time", "DARKO_Robot Centroid_X", "DARKO_Robot Centroid_Y", "DARKO_Robot R0",
                         "DARKO_Robot R1", "Helmet_1 Centroid_X", "Helmet_1 Centroid_Y"])
        for f, s in zip(frames, t):
            writer.writerow([f, f"{s:.2f}", f"{1000 * s:.3f}", "0", "1", "0", f"{1000 * (10 - s):.3f}", "800"])


class SelectionLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = list(csv.DictReader(SELECTION.open()))
        self.selected = [r for r in self.rows if r["status"] == "selected"]

    def test_selected_windows_follow_the_declared_rules(self) -> None:
        self.assertEqual(len(self.selected), 36)
        by_rec: dict[str, list[dict]] = {}
        for r in self.selected:
            self.assertEqual(r["all_reasons"], "")
            self.assertEqual(r["robot_body_id"], "DARKO_Robot")
            self.assertTrue(r["focal_human_role"].startswith(("Visitors-", "Carrier-")))
            by_rec.setdefault(r["recording"], []).append(r)
        self.assertGreaterEqual(len(by_rec), 5)
        for rec, ws in by_rec.items():
            self.assertLessEqual(len(ws), 3, rec)
            frames = sorted(int(w["frame_of_min"]) for w in ws)
            self.assertTrue(all(b - a > 800 for a, b in zip(frames, frames[1:])), rec)

    def test_cap_excludes_only_after_three_selected_windows(self) -> None:
        # The cap flag appears only once a recording has 3 selected windows, so a cap of 4 followed by
        # "first three" (Scenario 3) selects the same windows as a cap of 3 here.
        seen: dict[str, int] = {}
        for r in sorted(self.rows, key=lambda r: (r["recording"], int(r["candidate_rank_in_recording"]))):
            if "S2_recording_cap_3_reached" in r["all_reasons"]:
                self.assertEqual(seen.get(r["recording"], 0), 3)
            if r["status"] == "selected":
                seen[r["recording"]] = seen.get(r["recording"], 0) + 1

    def test_runner_windows_are_ordered_and_indexed(self) -> None:
        s45 = _load("run_e2_s45", ROOT / "scripts" / "run_e2_s45.py")
        windows = s45.s45_windows()
        self.assertEqual([w["window_index"] for w in windows], list(range(1, 37)))
        keys = [(w["recording"], float(w["time_of_min_s"])) for w in windows]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual({w["scenario_dir"] for w in windows}, {"Scenario_4", "Scenario_5"})


class ProtocolTests(unittest.TestCase):
    def test_e4r_block_equals_core_v2_verdicts_real(self) -> None:
        core = yaml.safe_load((ROOT / "experiments" / "core-v2.yaml").read_text(encoding="utf-8"))["verdicts_real"]
        self.assertEqual(PROTOCOL["e4r"]["rates_hz"], core["rates_hz"])
        self.assertEqual(float(PROTOCOL["e4r"]["radius_m_assumed"].split()[0]), float(core["radius_m_assumed"].split()[0]))

    def test_e2_block_equals_e2_v1(self) -> None:
        e2 = yaml.safe_load((ROOT / "experiments" / "e2-v1.yaml").read_text(encoding="utf-8"))
        self.assertEqual(PROTOCOL["e2"]["sampling"]["rates_hz"], e2["sampling"]["rates_hz"])
        self.assertEqual(PROTOCOL["e2"]["injected_error"]["sigma_m_per_axis"], e2["injected_error"]["sigma_m_per_axis"])
        self.assertEqual(PROTOCOL["e2"]["injected_error"]["processes"], e2["injected_error"]["processes"])
        self.assertEqual(PROTOCOL["e2"]["injected_error"]["realizations_per_window"], e2["injected_error"]["realizations_per_window"])

    def test_robot_role_adaptation(self) -> None:
        gate = _load("thor_magni_gate_s45", ROOT / "dev" / "e2" / "thor_magni_gate_s45.py")
        for role in ("Differential-Autonomous HRI Verbal*", "Differential-Autonomous HRI Multimodal"):
            self.assertTrue(gate.ROBOT_ROLE_RE.match(role))
            self.assertIsNone(gate.G.ROBOT_ROLE_RE.match(role))  # the Scenario 3 rule would not find the robot
        hdr = {"BODY_NAMES": ["DARKO_Robot", "Helmet_8"], "BODY_ROLES": ["Differential-Autonomous HRI Verbal*",
               "Visitors-Alone HRI"], "BODY_NR_MARKERS": ["1", "1"], "N_BODIES": ["2"], "N_MARKERS": ["2"],
               "MARKER_NAMES": ["DARKO_Robot - 1", "Helmet_8 - 1"]}
        bodies, problems, _ = gate.classify_bodies(hdr)
        self.assertEqual(problems, [])
        self.assertEqual([b.kind for b in bodies], ["robot", "human"])


class RunE2ParameterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.run_e2 = _load("run_e2_for_test", ROOT / "scripts" / "run_e2.py")

    def test_load_window_defaults_to_scenario_3(self) -> None:
        window = {"recording": "000000_SC4A_R1", "robot_body_id": "DARKO_Robot", "focal_human_id": "Helmet_1",
                  "frame_of_min": "500"}
        with tempfile.TemporaryDirectory() as tmp:
            _synthetic_recording(Path(tmp), "Scenario_4", window["recording"])
            with self.assertRaises(FileNotFoundError):
                self.run_e2.load_window(Path(tmp), window)
            data = self.run_e2.load_window(Path(tmp), dict(window, scenario_dir="Scenario_4"))
        self.assertTrue(all(data["checks"].values()))
        self.assertEqual(len(data["t_ns"]), 801)

    def test_seed_base_defaults_to_e2_v1_and_changes_realisations(self) -> None:
        run_e2 = self.run_e2
        run_e2.RATES, run_e2.REALIZATIONS = [100], 2  # keep the test fast; the module copy is private to this test
        specs = [{"key": "ref_centre_sampled", "profile": "ref.min_sampled@snm:v1",
                  "params": {"mode": "centre", "clip": "none"}, "summary": "value"}]
        window = {"recording": "000000_SC4A_R1", "robot_body_id": "DARKO_Robot", "focal_human_id": "Helmet_1",
                  "frame_of_min": "500", "window_index": 1, "window_id": "w", "day": "000000",
                  "scenario_dir": "Scenario_4"}
        with tempfile.TemporaryDirectory() as tmp:
            _synthetic_recording(Path(tmp), "Scenario_4", window["recording"])
            default = run_e2.run_window((Path(tmp), window, specs))["rows"]
            explicit = run_e2.run_window((Path(tmp), window, specs, run_e2.SCENARIO_BASE))["rows"]
            s45 = run_e2.run_window((Path(tmp), window, specs, 4000))["rows"]
        self.assertEqual(run_e2.SCENARIO_BASE, 3000)
        self.assertEqual(default, explicit)
        observed = [r["ref_centre_sampled__observed"] for r in default if r["sigma"] > 0]
        self.assertNotEqual(observed, [r["ref_centre_sampled__observed"] for r in s45 if r["sigma"] > 0])


if __name__ == "__main__":
    unittest.main()
