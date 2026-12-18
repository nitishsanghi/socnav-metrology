#!/usr/bin/env python3
"""Turn reviewed profile drafts from the dev harnesses into bundled profile records.

The drafts carry provenance, native parameters, domain and fixture lists written
by each harness. This script adds the release fields (adapter, requirements in
the validator's format, adapter parameters and their declared policies, status)
and writes src/socnav_metrology/profiles/<name>.yaml. Native parameter values
from the draft are kept under ``native_parameters``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "socnav_metrology" / "profiles"
GOAL_POLICIES = {"default_policy": "unreachable", "policies": ["unreachable", "endpoint", "explicit"]}
GOAL_PARAM = {"default": "unreachable", "allowed": ["unreachable", "endpoint", "explicit"],
              "meaning": ("episode goal: unreachable = replay the whole recording (terminates by timeout or "
                          "collision); endpoint = last robot sample; explicit = goal_xy_m")}

BENCHMARKS = {
    "crowdnav": {
        "drafts": ROOT / "dev/upstream_harness/crowdnav/profile-drafts",
        "adapters": {"crowdnav_collision": "crowdnav_collision", "crowdnav_danger_frequency": "crowdnav_danger_frequency",
                     "crowdnav_danger_min_separation": "crowdnav_danger_min_separation",
                     "crowdnav_success_nav_time": "crowdnav_success_nav_time"},
        "requirements": {"robot_channels": ["xy_m"], "human_channels": ["xy_m", "radius_m"], "robot_radius": True,
                         "humans": "required_synchronized", "time_grid": "exactly_regular", "min_samples": 2,
                         "goal": GOAL_POLICIES},
        "parameters": {
            "goal_policy": GOAL_PARAM,
            "time_limit_s": {"default": "recording", "meaning": ("CrowdNav time limit (int s; timeout at time_limit - 1 s); "
                                                                 "recording = floor of the recording duration")},
            "discomfort_dist_m": {"default": 0.2, "meaning": "env.config discomfort_dist"},
        },
        "channel_rule": ("time step = sampling interval; robot commanded action (holonomic) for step k = (p[k+1]-p[k])/h; "
                         "pedestrian stored velocity at step k = (p[k]-p[k-1])/h, 0 at k = 0 (CrowdNav's constant-velocity "
                         "step model)"),
    },
    "igibson": {
        "drafts": ROOT / "dev/upstream_harness/igibson/profile-drafts",
        "adapters": {"igibson_personal_space_violation_steps": "igibson_personal_space_violation_steps",
                     "igibson_psc": "igibson_psc", "igibson_success": "igibson_success",
                     "igibson_pedestrian_collision": "igibson_pedestrian_collision"},
        "requirements": {"robot_channels": ["xy_m"], "human_channels": ["xy_m"], "robot_radius": False,
                         "humans": "required_synchronized", "time_grid": "strictly_increasing", "min_samples": 2,
                         "goal": GOAL_POLICIES},
        "parameters": {
            "goal_policy": GOAL_PARAM,
            "max_step": {"default": "recording", "meaning": ("episode length in action steps and PSC denominator; "
                                                             "recording = N - 1 samples; the challenge used 500")},
            "dist_tol_m": {"default": 0.36, "meaning": "PointGoal tolerance (challenge config)"},
            "orca_radius_m": {"default": 0.5, "meaning": "personal-space violation radius (centre to centre)"},
            "pedestrian_collision_threshold_m": {"default": 0.3, "meaning": "collision distance (centre to centre)"},
        },
        "channel_rule": "sample 0 = state after reset; sample k = state after action step k; timestamps are not read",
    },
    "crowdnav_pp": {
        "drafts": ROOT / "dev/upstream_harness/crowdnav_pp/profile-drafts",
        "adapters": {"crowdnav_pp_episode_outcome": "crowdnav_pp_episode_outcome",
                     "crowdnav_pp_intrusion_ratio": "crowdnav_pp_intrusion_ratio",
                     "crowdnav_pp_social_distance_during_intrusions": "crowdnav_pp_social_distance_during_intrusions",
                     "crowdnav_pp_navigation_time": "crowdnav_pp_navigation_time",
                     "crowdnav_pp_path_length": "crowdnav_pp_path_length"},
        "requirements": {"robot_channels": ["xy_m"], "human_channels": ["xy_m", "radius_m"], "robot_radius": True,
                         "humans": "required_synchronized", "time_grid": "exactly_regular", "min_samples": 2,
                         "goal": GOAL_POLICIES},
        "parameters": {
            "goal_policy": GOAL_PARAM,
            "time_limit_s": {"default": "recording", "meaning": ("time limit (s; timeout at time_limit - 1 s); recording = "
                                                                 "largest integer keeping every scored step's future "
                                                                 "window inside the recording")},
            "humans_config_radius_m": {"default": 0.3, "meaning": "config human radius used in the intrusion threshold"},
        },
        "path_parameters": {"accumulator": {"default": "float32", "allowed": ["float32", "float64"],
                                             "meaning": "0. + float32 promotion: NumPy >= 2 (float32) or NumPy 1.x (float64)"}},
        "channel_rule": ("time step = sampling interval; people's future positions at stride int(pred_timestep // h) "
                         "from their own later samples; no next-episode reset jump (terminal sample)"),
    },
    "srpb": {
        "drafts": ROOT / "dev/upstream_harness/srpb/profile-drafts",
        "adapters": {"srpb_personal_space_intrusion": "srpb_personal_space_intrusion",
                     "srpb_velocity_smoothness": "srpb_velocity_smoothness",
                     "srpb_heading_change_smoothness": "srpb_heading_change_smoothness",
                     "srpb_cumulative_heading_change": "srpb_cumulative_heading_change",
                     "srpb_path_linear_length": "srpb_path_linear_length",
                     "srpb_motion_efficiency": "srpb_motion_efficiency",
                     "srpb_goal_reached": "srpb_goal_reached"},
        "requirements": {"robot_channels": ["xy_m", "yaw_rad"], "humans": "ignored",
                         "time_grid": "strictly_increasing", "min_samples": 2},
        "overrides": {
            "srpb_personal_space_intrusion": {
                "requirements": {"robot_channels": ["xy_m"], "human_channels": ["xy_m"], "humans": "required_synchronized",
                                 "time_grid": "strictly_increasing", "min_samples": 2},
                "parameters": {"personal_space_threshold": {"default": 0.5, "meaning": "Gaussian value counted as a violation (main.cpp)"}},
                "conformance_status": "faithful_toolchain_dependent",
                "status_note": ("The pinned upstream Gaussian (social_nav_utils gaussians.cpp lines 62-68) has no return "
                                "statement, so its result is undefined behaviour. Fixtures come from a g++ 12.2.0 -O0 "
                                "build, whose values equal the upstream unit tests; g++ 13 crashes. The port reproduces "
                                "the intended computation, i.e. those values."),
            },
            "srpb_path_linear_length": {"requirements": {"robot_channels": ["xy_m"], "humans": "ignored",
                                                          "time_grid": "strictly_increasing", "min_samples": 2}},
            "srpb_motion_efficiency": {"requirements": {"robot_channels": ["xy_m"], "humans": "ignored",
                                                         "time_grid": "strictly_increasing", "min_samples": 1}},
            "srpb_goal_reached": {"requirements": {"robot_channels": ["xy_m", "yaw_rad"], "humans": "ignored",
                                                    "time_grid": "strictly_increasing", "min_samples": 2,
                                                    "goal": {"default_policy": "endpoint", "policies": ["endpoint", "explicit"],
                                                             "explicit_requires_yaw": True}},
                                   "parameters": {"goal_policy": {"default": "endpoint", "allowed": ["endpoint", "explicit"],
                                                                  "meaning": "goal = last sample (and heading) or goal_xy_m/goal_yaw_rad"}}},
        },
        "parameters": {},
        "channel_rule": ("timestamps as float seconds; robot and people velocities from positions by central differences "
                         "(numpy.gradient); people heading = direction of that velocity (0 while stationary); zero pose "
                         "covariance; robot body-frame velocity = world velocity rotated by the robot yaw; angular velocity "
                         "= gradient of the unwrapped yaw"),
    },
    "hunav_socnavbench_extra": {
        "drafts": ROOT / "dev/upstream_harness/extra-profile-drafts",
        "adapters": {n: n for n in ("hunav_intimate_space_intrusions", "hunav_personal_space_intrusions",
                                    "hunav_social_space_intrusions", "hunav_robot_on_person_collision",
                                    "hunav_person_on_robot_collision", "hunav_robot_path_length",
                                    "hunav_cumulative_heading_changes", "hunav_avg_acceleration",
                                    "socnavbench_closest_pedestrian_distance", "socnavbench_robot_acceleration",
                                    "socnavbench_path_length")},
        "requirements": {"robot_channels": ["xy_m"], "human_channels": ["xy_m", "radius_m"], "robot_radius": True,
                         "humans": "required_synchronized", "time_grid": "strictly_increasing", "min_samples": 1},
        "overrides": {
            "hunav_robot_on_person_collision": {"requirements": {"robot_channels": ["xy_m", "yaw_rad"], "human_channels": ["xy_m", "radius_m"],
                                                                 "robot_radius": True, "humans": "required_synchronized",
                                                                 "time_grid": "strictly_increasing", "min_samples": 2}},
            "hunav_person_on_robot_collision": {"requirements": {"robot_channels": ["xy_m", "yaw_rad"], "human_channels": ["xy_m", "radius_m"],
                                                                 "robot_radius": True, "humans": "required_synchronized",
                                                                 "time_grid": "strictly_increasing", "min_samples": 2}},
            "hunav_robot_path_length": {"requirements": {"robot_channels": ["xy_m"], "humans": "ignored",
                                                         "time_grid": "strictly_increasing", "min_samples": 1}},
            "hunav_cumulative_heading_changes": {"requirements": {"robot_channels": ["xy_m", "yaw_rad"], "humans": "ignored",
                                                                  "time_grid": "strictly_increasing", "min_samples": 1}},
            "hunav_avg_acceleration": {"requirements": {"robot_channels": ["xy_m", "linear_vel_mps"], "humans": "optional_synchronized",
                                                        "time_grid": "strictly_increasing", "timestamp_domain": "ros_time",
                                                        "min_samples": 2}},
            "socnavbench_closest_pedestrian_distance": {"requirements": {"robot_channels": ["xy_m"], "human_channels": ["xy_m"],
                                                                          "humans": "required_synchronized",
                                                                          "time_grid": "strictly_increasing", "min_samples": 1}},
            "socnavbench_robot_acceleration": {"requirements": {"robot_channels": ["xy_m"], "humans": "ignored",
                                                                 "time_grid": "exactly_regular", "min_samples": 2}},
            "socnavbench_path_length": {"requirements": {"robot_channels": ["xy_m"], "humans": "ignored",
                                                          "time_grid": "strictly_increasing", "min_samples": 2}},
        },
        "parameters": {},
        "channel_rule": ("HuNavSim collisions: robot and person speed = supplied linear_vel_mps when present, otherwise "
                         "|velocity| from positions by central differences; heading = supplied yaw_rad when present, "
                         "otherwise the direction of that velocity. Other scores use supplied channels only."),
    },
}


def main() -> int:
    written = []
    for bench, spec in BENCHMARKS.items():
        for name, adapter in spec["adapters"].items():
            draft_path = spec["drafts"] / f"{name}.yaml"
            record = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
            record.pop("draft", None)
            record.pop("draft_note", None)
            record["native_parameters"] = record.pop("parameters", {})
            parameters = dict(spec["parameters"])
            if name.endswith("path_length"):
                parameters.update(spec.get("path_parameters", {}))
            override = spec.get("overrides", {}).get(name, {})
            parameters.update(override.get("parameters", {}))
            record["parameters"] = parameters
            record["requirements_native"] = record.pop("requirements", {})
            record["requirements"] = override.get("requirements", spec["requirements"])
            record["adapter"] = f"socnav_metrology.adapters_ext:{adapter}"
            record["adapter_channel_rule"] = spec["channel_rule"]
            record["conformance_status"] = override.get("conformance_status", "faithful")
            if "status_note" in override:
                record["conformance_status_note"] = override["status_note"]
            record["evidence_level"] = "executed_function_check"
            record["port"] = {"revision": "contract1-r1", "package_version": "0.2.0a1"}
            record["registered_from_draft"] = str(draft_path.relative_to(ROOT))
            for bound in ("atol", "rtol"):
                if isinstance(record.get("tolerances", {}).get(bound), str):
                    record["tolerances"][bound] = float(record["tolerances"][bound])
            (OUT / f"{name}.yaml").write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True, width=110),
                                              encoding="utf-8")
            written.append(record["id"])
    print("\n".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
