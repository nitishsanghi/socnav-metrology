#!/usr/bin/env python3
"""Existing-tool comparison assets from saved research evidence plus live release-port execution.

Writes paper/tables/table3_tool_probe.csv (common fixtures: unmodified upstream, this
release port, Robot SF wrapper/mirror/vendored copy) and table3_capabilities.csv.
Probe values are read from research/refresh-2026-09-25/probe_pin_6797f6e.json; the
release-port column is computed now through the public engine on the same inputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from socnav_metrology.engine import compute  # noqa: E402
from socnav_metrology.models import AgentTrack, Episode  # noqa: E402

RATIO = "socnavbench.path_length_ratio@2724ea85ff22:contract1"
IRREG = "socnavbench.path_irregularity@2724ea85ff22:contract1"
CLEAR = "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1"


def path_episode(fixture: dict) -> Episode:
    xy = np.asarray(fixture["inputs"]["positions_xy"], dtype=float)
    heading = np.asarray(fixture["inputs"].get("heading_rad_for_upstream", np.zeros(len(xy))), dtype=float)
    t_ns = np.arange(len(xy), dtype=np.int64) * 100_000_000
    robot = AgentTrack("robot", "robot", t_ns, xy, yaw_rad=heading,
                       goal_xy_m=np.asarray(fixture["inputs"]["goal_xy"], dtype=float), goal_yaw_rad=0.0)
    return Episode("probe", robot)


def main() -> int:
    probe = json.loads((ROOT / "research/refresh-2026-09-25/probe_pin_6797f6e.json").read_text())
    rows = []
    for name, fixture in probe["path_fixtures"].items():
        episode = path_episode(fixture)
        up = fixture["upstream_socnavbench"]
        wrapper = fixture["robot_sf_cross_benchmark_wrapper"].get("row_socnavbench.path_length_ratio", {})
        mirror = fixture["robot_sf_metrics_py_mirrors"]
        vendored = fixture["robot_sf_vendored_socnavbench_copy"]
        port_ratio = compute(episode, RATIO, params={"goal_policy": "explicit"}).named_summaries.get("native_value")
        port_irreg = compute(episode, IRREG, params={"goal_policy": "explicit"}).named_summaries.get("native_value")
        rows.append({"fixture": name, "quantity": "path_length_ratio", "upstream_unmodified_E": up["path_length_ratio_with_goal"],
                     "this_release_port_E": port_ratio, "robot_sf_wrapper_E": wrapper.get("value"),
                     "robot_sf_wrapper_status": wrapper.get("status"), "robot_sf_metrics_mirror_E": mirror["socnavbench_path_length_ratio"],
                     "robot_sf_vendored_copy_E": vendored.get("path_length_ratio")})
        rows.append({"fixture": name, "quantity": "path_irregularity", "upstream_unmodified_E": up["path_irregularity"],
                     "this_release_port_E": port_irreg, "robot_sf_wrapper_E": None, "robot_sf_wrapper_status": "no row",
                     "robot_sf_metrics_mirror_E": mirror["socnavbench_path_irregularity"],
                     "robot_sf_vendored_copy_E": vendored.get("path_irregularity_xyh")})
    for item in probe["closest_distance_fixture"]:
        inputs = item["inputs"]
        robot_xy = np.asarray(inputs["robot_xy"], dtype=float)
        t_ns = np.arange(len(robot_xy), dtype=np.int64) * 100_000_000
        person_xy = np.tile(np.asarray(inputs["static_ped_xy"], dtype=float), (len(robot_xy), 1))
        episode = Episode("probe", AgentTrack("robot", "robot", t_ns, robot_xy, radius_m=inputs["robot_radius"]),
                          (AgentTrack("person", "human", t_ns, person_xy, radius_m=inputs["ped_radius"]),))
        wrapper = item["robot_sf_wrapper_row_common.closest_pedestrian_distance_m"]
        rows.append({"fixture": f"closest_ped{inputs['static_ped_xy']}_r{inputs['robot_radius']}/{inputs['ped_radius']}",
                     "quantity": "minimum clearance vs closest centre distance",
                     "upstream_unmodified_E": item["upstream_hunav_minimum_distance_to_people"],
                     "this_release_port_E": compute(episode, CLEAR).named_summaries.get("native_min_clearance"),
                     "robot_sf_wrapper_E": wrapper["value"], "robot_sf_wrapper_status": f"{wrapper['status']} ({wrapper['mapping_class']}, centre-to-centre)",
                     "robot_sf_metrics_mirror_E": None, "robot_sf_vendored_copy_E": None})
    out = ROOT / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "table3_tool_probe.csv", index=False, float_format="%.17g")
    parity = all(abs(r["this_release_port_E"] - r["upstream_unmodified_E"]) == 0.0 for r in rows)
    labels = {"detour": "detour", "straight_zero_heading": "straight", "straight_zero_heading_translated_y_plus_10": "straight +10 m"}
    fmt = lambda v: "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"  # noqa: E731
    lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "Fixture & Quantity & Upstream & Ours & Robot SF wrapper & Vendored\\\\", "\\midrule"]
    for r in rows[:6]:
        quantity = "ratio" if r["quantity"] == "path_length_ratio" else "irregularity"
        lines.append(f"{labels[r['fixture']]} & {quantity} & {fmt(r['upstream_unmodified_E'])} & {fmt(r['this_release_port_E'])} & "
                     f"{fmt(r['robot_sf_wrapper_E'])} & {fmt(r['robot_sf_vendored_copy_E'])}\\\\")
    for r, item in zip(rows[6:], probe["closest_distance_fixture"], strict=True):
        radii = f"$r$={item['inputs']['robot_radius']:g}/{item['inputs']['ped_radius']:g}"
        lines.append(f"closest person ({radii}) & clearance / centre & {fmt(r['upstream_unmodified_E'])} & "
                     f"{fmt(r['this_release_port_E'])} & {fmt(r['robot_sf_wrapper_E'])} & --\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table3_probe.tex").write_text("\n".join(lines) + "\n")
    capabilities = yaml.safe_load((ROOT / "research/tool-capabilities.yaml").read_text())
    pd.DataFrame(capabilities["tools"]).to_csv(out / "table3_capabilities.csv", index=False)
    print(table.to_string(), "\nrelease port equals unmodified upstream on all probe fixtures:", parity)
    return 0 if parity else 1


if __name__ == "__main__":
    raise SystemExit(main())
