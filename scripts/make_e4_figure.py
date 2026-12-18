#!/usr/bin/env python3
"""Figure 4 (E4/E4-R): where each benchmark reports an intrusion or a collision for the same encounter.

  python scripts/make_e4_figure.py --e4 results/core-v2/e4 --e4r results/core-v2/e4r --output paper

Reads saved E4/E4-R tables only. Panel (a): for every verdict definition, the
true closest centre distances at which it is reported in the clean sweep (the
dark band is the opposing pass at 10 Hz; the light band spans all encounter
kinds and logging rates). Panel (b): share of noisy trials reporting the
verdict against the true gap at 2.5 and 100 Hz (opposing pass).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
INTRUSION = "#2a78d6"
COLLISION = "#eb6834"
LIGHT = {INTRUSION: "#bcd6f3", COLLISION: "#f7cdb4"}
HATCH = "////"  # collision rules are hatched in panel (a)
ORDER = [  # (key, label, kind)
    ("hunav_personal", "HuNavSim personal zone (edge < 1.2 m)", "intrusion"),
    ("srpb_violation", "SRPB Gaussian > 0.5", "intrusion"),
    ("hunav_intimate", "HuNavSim intimate zone (edge < 0.45 m)", "intrusion"),
    ("crowdnav_danger", "CrowdNav danger (swept edge < 0.2 m)", "intrusion"),
    ("igibson_violation", "iGibson PSC violation (centre < 0.5 m)", "intrusion"),
    ("crowdnav_pp_intrusion", "CrowdNav++ intrusion (future centre < 0.6 m)", "intrusion"),
    ("hunav_collision", "HuNavSim collision (edge < 0.02 m)", "collision"),
    ("crowdnav_collision", "CrowdNav collision (swept edge < 0)", "collision"),
    ("crowdnav_pp_collision", "CrowdNav++ collision (edge < 0)", "collision"),
    ("igibson_collision", "iGibson collision (centre < 0.3 m)", "collision"),
]
NOISY_SHOWN = ("hunav_intimate", "srpb_violation", "crowdnav_danger", "igibson_violation")
SHOWN_RATE_HZ = 10.0  # clean panel (a) dark band


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.edgecolor": INK_2,
                         "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2, "axes.linewidth": 0.6,
                         "axes.titlesize": 7, "axes.titleweight": "bold", "legend.fontsize": 6,
                         "pdf.fonttype": 42, "svg.hashsalt": "snm"})


def flagged_centres(rows: pd.DataFrame, key: str) -> np.ndarray:
    col = f"{key}__verdict"
    return np.sort(rows.loc[rows[col] == True, "centre_distance_m"].to_numpy())  # noqa: E712


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e4", type=Path, default=ROOT / "results" / "core-v2" / "e4")
    parser.add_argument("--e4r", type=Path, default=ROOT / "results" / "core-v2" / "e4r")
    parser.add_argument("--output", type=Path, default=ROOT / "paper")
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "core-v2.yaml")
    args = parser.parse_args()
    style()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    radius = float(config["verdicts"]["radius_m"])
    rows = pd.read_csv(args.e4 / "rows.csv.gz", float_precision="round_trip")
    noisy = pd.read_csv(args.e4 / "e4_noisy_verdict_rates.csv", float_precision="round_trip")
    present = [(k, label, kind) for k, label, kind in ORDER if f"{k}__verdict" in rows.columns]
    clean = rows[rows["sigma"] == 0.0]
    shown = clean[(clean["kind"] == "opposing") & (clean["rate_hz"] == SHOWN_RATE_HZ)]

    fig = plt.figure(figsize=(7.0, 2.45), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.6])
    ax = fig.add_subplot(grid[0, 0])
    touch = 2 * radius
    records = []
    for index, (key, label, kind) in enumerate(present):
        y = len(present) - 1 - index
        colour = INTRUSION if kind == "intrusion" else COLLISION
        everywhere = flagged_centres(clean, key)
        typical = flagged_centres(shown, key)
        hatch = HATCH if kind == "collision" else None  # shape cue besides colour
        if len(everywhere):
            ax.barh(y, everywhere.max() - clean["centre_distance_m"].min() + 0.025, left=clean["centre_distance_m"].min() - 0.025,
                    height=0.62, color=LIGHT[colour], edgecolor=INK_2 if hatch else "none", linewidth=0, hatch=hatch)
        if len(typical):
            ax.barh(y, typical.max() - shown["centre_distance_m"].min() + 0.025, left=shown["centre_distance_m"].min() - 0.025,
                    height=0.38, color=colour, edgecolor="white" if hatch else "none", linewidth=0, hatch=hatch)
        records.append({"key": key, "label": label, "kind": kind,
                        "opposing_10hz_largest_centre_m": float(typical.max()) if len(typical) else None,
                        "any_kind_rate_largest_centre_m": float(everywhere.max()) if len(everywhere) else None})
    ax.axvline(touch, color=INK_2, linestyle="--", linewidth=0.7)
    ax.text(touch + 0.02, -0.55, "bodies touch", color=INK_2, fontsize=5.5, va="bottom")
    ax.set_yticks(range(len(present)), [label for _, label, _ in reversed(present)], fontsize=5.6)
    ax.set_xlabel("true closest centre distance (m)")
    ax.set_xlim(clean["centre_distance_m"].min() - 0.05, clean["centre_distance_m"].max() + 0.05)
    ax.set_title("(a) Where each rule reports (clean)", loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    ax = fig.add_subplot(grid[0, 1])
    colours = {"hunav_intimate": "#0f7f8c", "srpb_violation": "#1baf7a", "crowdnav_danger": "#b5527a",
               "igibson_violation": "#8a5cc2"}  # distinct from panel (a) intrusion/collision colours
    markers = {"hunav_intimate": "o", "srpb_violation": "s", "crowdnav_danger": "^", "igibson_violation": "D"}
    names = {"hunav_intimate": "HuNavSim intimate", "srpb_violation": "SRPB", "crowdnav_danger": "CrowdNav danger",
             "igibson_violation": "iGibson PSC"}
    rates = config["verdicts"]["noisy"]["rates_hz"]
    for key in NOISY_SHOWN:
        sub = noisy[(noisy["evaluation"] == key) & (noisy["kind"] == "opposing")]
        if sub.empty:
            continue
        for rate, ls in ((rates[0], ":"), (rates[-1], "-")):
            part = sub[sub["rate_hz"] == rate].sort_values("gap_m")
            ax.plot(part["gap_m"] + touch, part["share"] * 100, linestyle=ls, color=colours[key], linewidth=1.0,
                    marker=markers[key], markersize=2.6, markevery=3, markerfacecolor="white" if rate == rates[0] else colours[key],
                    label=names[key] if rate == rates[-1] else None)
    ax.axvline(touch, color=INK_2, linestyle="--", linewidth=0.7)
    ax.set_xlabel("true closest centre distance (m)")
    ax.set_ylabel("trials reporting (%)")
    ax.set_title("(b) 5 cm tracking error", loc="left")
    ax.set_ylim(-3, 103)
    ax.grid(color=GRID, linewidth=0.5)
    ax.legend(frameon=False, fontsize=4.8, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.24), handlelength=1.4, columnspacing=0.8)

    out = args.output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig4_e4_verdicts.pdf", metadata={"CreationDate": None, "Creator": "socnav-metrology make_e4_figure.py"})
    fig.savefig(out / "fig4_e4_verdicts.png", dpi=300, metadata={"Software": "socnav-metrology make_e4_figure.py"})
    plt.close(fig)
    table = pd.DataFrame(records)
    table.to_csv(out / "fig4_e4_verdicts_thresholds.csv", index=False, float_format="%.17g")
    widest = table.dropna(subset=["any_kind_rate_largest_centre_m"])
    intrusion = widest[widest["kind"] == "intrusion"]
    alt = ("Two panels. (a) For each benchmark's intrusion and collision rule, horizontal bars mark the true closest "
           "centre distances at which the same analytic encounters are reported: dark for an opposing pass at 10 Hz, "
           "light across five encounter kinds and seven logging rates; collision rules are hatched. Intrusion rules start at very different "
           f"distances, from {intrusion['any_kind_rate_largest_centre_m'].max():.2f} m down to "
           f"{intrusion['any_kind_rate_largest_centre_m'].min():.2f} m, the latter only when the bodies overlap. "
           "(b) With 5 cm tracking error the share of trials reporting a verdict changes gradually around each "
           "threshold and differs between 2.5 and 100 Hz.")
    (out / "fig4_e4_verdicts.txt").write_text(alt + "\n")
    manifest = {"inputs_sha256": {str(p): sha256(p) for p in (args.e4 / "rows.csv.gz", args.e4 / "e4_noisy_verdict_rates.csv",
                                                             args.config)},
                "outputs": ["fig4_e4_verdicts.pdf", "fig4_e4_verdicts.png", "fig4_e4_verdicts.txt",
                            "fig4_e4_verdicts_thresholds.csv"],
                "shown_rate_hz": SHOWN_RATE_HZ,
                "rule": "figure consumes saved E4/E4-R tables only; no value typed by hand"}
    (out / "fig4_e4_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
