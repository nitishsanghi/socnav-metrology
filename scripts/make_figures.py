#!/usr/bin/env python3
"""Paper figures and tables from saved result tables only.

  python scripts/make_figures.py --results results/core-v1 --output paper

Inputs (never recomputed here): <results>/e0/semantic_diagnostics.csv,
<results>/e0/table1_profiles.csv and <results>/analysis/*.csv. No experiment is
run and no number is typed in by hand; every plotted value is read from those
tables, and each figure's metadata records the input hashes.

Display choices were fixed before plotting:
* Figure 2 shows sigma = 0.05 (the middle non-zero level) for all three noise
  processes, on declared scenarios: P05 for vector jerk (the only position
  scenario with constant non-zero physical jerk), V01 for HuNav, P01 for path
  ratio, irregularity and clearance. All scenarios, sigma levels and processes
  are in the saved CSV tables.
* Figure 3 shows every rate and every sigma/process for the two non-boundary
  E3 geometries; the boundary control (D080) is in the released tables
  (results/core-v1/analysis/e3_decision_summary.csv and
  paper/tables/table2_e3_boundary_control.csv), not in the paper.
Specification values shown in figures (threshold, clearances, trial count, the
physical arc jerk) are read from the protocol file, and quoted results from the
saved tables; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Palette validated with the dataviz validator (light mode, all pairs): blue, orange, aqua.
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
PROCESS_STYLE = {
    "iid": {"color": "#2a78d6", "marker": "o", "linestyle": "-", "label": "independent"},
    "exp_tau0.2": {"color": "#eb6834", "marker": "s", "linestyle": "--", "label": "correlated, τ = 0.2 s"},
    "exp_tau1": {"color": "#1baf7a", "marker": "^", "linestyle": ":", "label": "correlated, τ = 1 s"},
}
CLEAN_STYLE = {"color": INK_2, "marker": "D", "linestyle": "-.", "label": "σ = 0"}
RATES = [2.5, 5, 10, 20, 25, 50, 100]
SIGMA_SHOWN = 0.05
PROTOCOL: dict = {}


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style() -> None:
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "text.color": INK, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
        "lines.markersize": 3.6, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    })


def rate_axis(ax, *, log_y: bool = False) -> None:
    ax.set_xscale("log")
    ax.set_xticks([2.5, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["2.5", "5", "10", "20", "50", "100"])
    ax.set_xticks([25], minor=True)
    ax.set_xticklabels([""], minor=True)
    ax.set_xlabel("logging rate (Hz)")
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_series(ax, frame: pd.DataFrame, style_: dict, *, y: str = "bias", ci: bool = True) -> None:
    frame = frame.sort_values("rate_hz")
    x = frame["rate_hz"].to_numpy()
    values = frame[y].to_numpy()
    kwargs = {k: style_[k] for k in ("color", "marker", "linestyle")}
    ax.plot(x, values, label=style_["label"], markeredgecolor="white", markeredgewidth=0.4, **kwargs)
    if ci and f"{y}_lo" in frame and frame[f"{y}_lo"].notna().all():
        ax.fill_between(x, frame[f"{y}_lo"], frame[f"{y}_hi"], color=style_["color"], alpha=0.14, linewidth=0)


def figure1(e0: pd.DataFrame, e1v_sampling: pd.DataFrame, path: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05), constrained_layout=True)
    # (a) HuNav over-acceleration grows with logging rate on zero-jerk motion.
    ax = axes[0]
    vs1 = e0[e0["group"] == "hunav_rate"].copy()
    vs1 = vs1[vs1["case_id"].str.startswith("linear_acceleration")]
    vs1["rate_hz"] = vs1["case_id"].str.extract(r"_(\d+)hz").astype(float)
    ax.plot(vs1["rate_hz"], vs1["release_value"], color="#2a78d6", marker="o", linestyle="-",
            label="E0: 1 + t, 1 s")
    v01 = e1v_sampling[(e1v_sampling["scenario_id"] == "V01")].sort_values("rate_hz")
    ax.plot(v01["rate_hz"], v01["clean_mean"], color="#eb6834", marker="s", linestyle="--",
            label="E1-V: 0.8 + 0.1t, 8 s")
    rate_axis(ax, log_y=True)
    ax.set_ylabel("reported value (legacy m/s³ label)")
    ax.set_title("(a) HuNav avg_overacceleration;\nphysical jerk is 0 for both motions", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6)
    # (b) SocNavBench path irregularity on one straight physical path.
    ax = axes[1]
    order = ["straight_3pt", "straight_11pt", "straight_101pt", "straight_11pt_rotated",
             "straight_11pt_heading_changed", "straight_11pt_translated_x5", "straight_11pt_translated_y10"]
    labels = {"straight_3pt": "3 samples", "straight_11pt": "11 samples", "straight_101pt": "101 samples",
              "straight_11pt_rotated": "11, rotated 1.1 rad", "straight_11pt_heading_changed": "11, heading changed",
              "straight_11pt_translated_x5": "11, shifted +5 m in x", "straight_11pt_translated_y10": "11, shifted +10 m in y"}
    irr = e0[e0["group"].str.startswith("irregularity")].set_index("case_id").loc[order]
    ypos = np.arange(len(order))[::-1]
    ax.hlines(ypos, 0, irr["release_value"], color=GRID, linewidth=1.0)
    ax.plot(irr["release_value"], ypos, "o", color="#2a78d6", markeredgecolor="white", markeredgewidth=0.4)
    for yv, value in zip(ypos, irr["release_value"], strict=True):
        ax.text(value + 0.04, yv, f"{value:.3f}", va="center", fontsize=6, color=INK_2)
    ax.set_yticks(ypos, [labels[c] for c in order])
    ax.set_xlabel("path_irregularity output (rad)")
    ax.set_xlim(0, 1.85)
    ax.set_title("(b) SocNavBench path_irregularity;\none straight path (0,0)→(2,0)", loc="left")
    ax.grid(True, axis="x", color=GRID, linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    # (c) SocNavBench vector jerk under float32 trajectory storage.
    ax = axes[2]
    jerk = e0[e0["group"] == "jerk_storage"].set_index("case_id")
    width = 0.36
    for offset, dtype, colour, hatch in ((-width / 2, "float64", "#2a78d6", ""), (width / 2, "float32", "#eb6834", "////")):
        values = [jerk.loc[f"p05_arc_{dtype}_storage_h{step}", "upstream_value"] for step in (50000000, 10000000)]
        bars = ax.bar(np.arange(2) + offset, values, width=width, color=colour, hatch=hatch, edgecolor="white",
                      linewidth=0.8, label=f"{dtype} storage")
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.3f}", ha="center", fontsize=6,
                    color=INK_2)
    arc_jerk = float(PROTOCOL["generators"]["P05"]["physical_jerk_magnitude_mps3"])
    ax.axhline(arc_jerk, color=INK_2, linestyle="--", linewidth=0.8, label=f"physical |j| = {arc_jerk:g}")
    ax.set_xticks(range(2), ["20 Hz", "100 Hz"])
    ax.set_ylabel("RMS of robot_jerk vectors (m/s³)")
    ax.set_ylim(0, 0.78)
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.set_title("(c) SocNavBench robot_jerk,\nP05 arc (upstream-executed)", loc="left")
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "Creator": "socnav-metrology make_figures.py"})
    fig.savefig(path.with_suffix(".png"), metadata={"Software": "socnav-metrology make_figures.py"})
    plt.close(fig)
    return {"panels": ["(a) HuNav avg_overacceleration vs rate on zero-jerk motion: E0 fixtures and E1-V sigma=0 clean V01",
                       "(b) SocNavBench path_irregularity on one straight path: sample count, frame translation/rotation, heading column",
                       "(c) SocNavBench robot_jerk RMS on the P05 arc: upstream-executed float64 vs float32 trajectory storage"],
            "alt_text": ("Three panels. (a) HuNav's reported over-acceleration rises roughly in proportion to logging rate for two "
                         "constant-acceleration speed profiles whose physical jerk is zero. (b) SocNavBench path irregularity for "
                         "the same straight path changes with the number of samples and with translation of the coordinate origin, "
                         "but not with rotation about the origin or with the unused heading column. (c) SocNavBench vector-jerk RMS "
                         f"on a constant-speed arc matches the physical {PROTOCOL['generators']['P05']['physical_jerk_magnitude_mps3']:g} "
                         "m/s^3 with float64 storage, and at 100 Hz rises to "
                         "several times that value when positions are stored as float32, as the simulator's trajectory class does "
                         "by default.")}


def figure2(obs: pd.DataFrame, samp: pd.DataFrame, path: Path) -> dict:
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.15), constrained_layout=True)
    panels = [
        (axes[0, 0], "e1-position", "P05", "snb_jerk", True, "(a) SocNavBench jerk, arc",
         "jerk RMS: mean error, clean (m/s³)"),
        (axes[0, 1], "e1-velocity", "V01", "hunav_overacc", True, "(b) HuNavSim jerk-style score,\nspeed ramp",
         "mean error, clean (score units)"),
        (axes[0, 2], "e1-position", "P01", "snb_ratio", True, "(c) SocNavBench path ratio,\nopposing pass",
         "mean error (ratio)"),
        (axes[1, 1], "e1-position", "P01", "hunav_min", False, "(e) HuNavSim clearance, opposing\npass: tracking error",
         "mean error (m)"),
        (axes[1, 2], "e1-position", "P01", "snb_irreg", False, "(f) SocNavBench irregularity,\nopposing pass", "mean error (rad)"),
    ]
    for ax, stage, scenario, key, log_y, title, ylabel in panels:
        frame = obs[(obs["stage"] == stage) & (obs["scenario_id"] == scenario) & (obs["evaluation"] == key)
                    & (obs["sigma"] == SIGMA_SHOWN)]
        for process, st in PROCESS_STYLE.items():
            plot_series(ax, frame[frame["process"] == process], st)
        rate_axis(ax, log_y=log_y)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        if not log_y:
            ax.axhline(0, color=INK_2, linewidth=0.6)
    # Reference magnitudes on panels (a) and (b): the clean (sigma = 0) value of the same metric.
    clean_a = samp[(samp["stage"] == "e1-position") & (samp["scenario_id"] == "P05") & (samp["evaluation"] == "snb_jerk")]
    axes[0, 0].plot(clean_a.sort_values("rate_hz")["rate_hz"], clean_a.sort_values("rate_hz")["clean_mean"],
                    color=INK_2, marker="D", linestyle="-.", label="clean value (σ = 0)")
    clean_b = samp[(samp["stage"] == "e1-velocity") & (samp["scenario_id"] == "V01")]
    axes[0, 1].plot(clean_b.sort_values("rate_hz")["rate_hz"], clean_b.sort_values("rate_hz")["clean_mean"],
                    color=INK_2, marker="D", linestyle="-.", label="clean value (σ = 0)")
    # (d) Sampling-reference error of clearance at sigma = 0: sampled (HuNav) vs piecewise-linear segment reference.
    ax = axes[1, 0]
    for key, st in (("hunav_min", {"color": "#2a78d6", "marker": "o", "linestyle": "-", "label": "HuNavSim (at samples)"}),
                    ("ref_min_segment", {"color": "#eb6834", "marker": "s", "linestyle": "--", "label": "between-sample minimum"})):
        frame = samp[(samp["stage"] == "e1-position") & (samp["scenario_id"] == "P01") & (samp["evaluation"] == key)]
        plot_series(ax, frame, st)
    rate_axis(ax)
    ax.axhline(0, color=INK_2, linewidth=0.6)
    ax.set_title("(d) Clearance, opposing pass:\nlogging rate only (σ = 0)", loc="left")
    ax.set_ylabel("mean error (m)")
    ax.legend(frameon=False, loc="upper right")
    handles = [plt.Line2D([], [], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], label=st["label"])
               for st in PROCESS_STYLE.values()]
    handles.append(plt.Line2D([], [], color=INK_2, marker="D", linestyle="-.", label="clean value (σ = 0)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False,
               title=f"position σ = {SIGMA_SHOWN} m per axis (a, c, e, f) or speed σ = {SIGMA_SHOWN} m/s (b); "
                     f"shaded bands: 95% bootstrap intervals over {PROTOCOL['trials']['main_id_stop_inclusive'] - PROTOCOL['trials']['main_id_start'] + 1} trials",
               title_fontsize=6.5)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "Creator": "socnav-metrology make_figures.py"})
    fig.savefig(path.with_suffix(".png"), metadata={"Software": "socnav-metrology make_figures.py"})
    plt.close(fig)
    return {"panels": ["(a) snb_jerk vector_jerk_rms observation bias, P05, sigma=0.05 m, three processes, plus sigma=0 clean value",
                       "(b) HuNav avg_overacceleration observation bias, V01, sigma=0.05 m/s, plus sigma=0 clean value",
                       "(c) snb_ratio observation bias, P01, sigma=0.05 m",
                       "(d) sampling-reference error bias of HuNav clearance and project segment reference, P01, sigma=0",
                       "(e) HuNav clearance observation bias, P01, sigma=0.05 m",
                       "(f) snb_irreg observation bias, P01, sigma=0.05 m"],
            "declared_selection": "sigma=0.05 for all processes; scenarios P05 (jerk), V01 (HuNav), P01 (others); full tables in results/core-v1/analysis",
            "alt_text": ("Six panels of error against logging rate on a logarithmic rate axis. The RMS of SocNavBench's jerk vectors "
                         "(a summary added by this project) shows observation-error bias that grows by orders of magnitude with rate "
                         "and exceeds its clean value at every rate; HuNav's speed-difference quantity does the same from about "
                         "5-10 Hz upward, while at 2.5 Hz its bias is below its clean value; slowly correlated errors (tau = 1 s) "
                         "grow less than i.i.d. errors. Path-length-ratio bias "
                         "also grows with rate. Minimum clearance has a positive sampling bias at low rates that the piecewise-linear "
                         "segment reference removes for this straight pass, while added position error lowers the sampled minimum more "
                         "as rate increases. Path irregularity changes little.")}


def figure3(dec: pd.DataFrame, path: Path) -> dict:
    demo = PROTOCOL["decision_demo"]
    low, _, high = (float(c) for c in demo["analytic_clearances_m"])
    threshold = float(demo["threshold_m"])
    trials = PROTOCOL["trials"]["main_id_stop_inclusive"] - PROTOCOL["trials"]["main_id_start"] + 1
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95), constrained_layout=True, sharey=True)
    combos = [("D075", "hunav_min", f"(a) {low:.2f} m (below);\nHuNav sampled"),
              ("D075", "ref_min_segment", f"(b) {low:.2f} m (below);\nsegment reference"),
              ("D085", "hunav_min", f"(c) {high:.2f} m (above);\nHuNav sampled"),
              ("D085", "ref_min_segment", f"(d) {high:.2f} m (above);\nsegment reference")]
    for ax, (scenario, key, title) in zip(axes, combos, strict=True):
        frame = dec[(dec["scenario_id"] == scenario) & (dec["evaluation"] == key)].copy()
        frame["flips"] = frame["n_opposite"]
        frame["flips_lo"] = frame["flip_lo"] * 100
        frame["flips_hi"] = frame["flip_hi"] * 100
        plot_series(ax, frame[frame["sigma"] == 0.0], CLEAN_STYLE, y="flips")
        for process, st in PROCESS_STYLE.items():
            plot_series(ax, frame[(frame["sigma"] == SIGMA_SHOWN) & (frame["process"] == process)], st, y="flips")
        rate_axis(ax)
        ax.set_ylim(-3, 103)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(f"trials in the opposite category\n(of {trials}; threshold {threshold:.2f} m)")
    handles = [plt.Line2D([], [], color=CLEAN_STYLE["color"], marker="D", linestyle="-.", label="σ = 0")]
    handles += [plt.Line2D([], [], color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                           label=f"σ = {SIGMA_SHOWN} m, {st['label']}") for st in PROCESS_STYLE.values()]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "Creator": "socnav-metrology make_figures.py"})
    fig.savefig(path.with_suffix(".png"), metadata={"Software": "socnav-metrology make_figures.py"})
    plt.close(fig)
    rate_min = float(PROTOCOL["sampling"]["rates_hz"][0])
    clean_low = dec[(dec["scenario_id"] == "D075") & (dec["evaluation"] == "hunav_min") & (dec["sigma"] == 0.0)
                    & (dec["rate_hz"] == rate_min)]
    clean_low_flips = int(clean_low["n_opposite"].iloc[0])
    return {"panels": ["opposite-category counts vs rate for D075 and D085 under HuNav sampled clearance and the segment reference"],
            "alt_text": ("Four panels of decision flips against logging rate. With no added error, sampled clearance puts "
                         f"{clean_low_flips} of {trials} trials of the {low:.2f} m case above the {threshold:.2f} m threshold at "
                         f"{rate_min:g} Hz and none at higher rates, while the segment reference has no flips. With {SIGMA_SHOWN} m "
                         f"added position error, flips of the {low:.2f} m case fall with rate and flips of the {high:.2f} m case rise "
                         "with rate, most strongly for i.i.d. errors. Bands are 95% bootstrap intervals, which have zero width at 0 or "
                         f"{trials} flips (exact binomial intervals are in the released tables). HuNav's clearance is clipped at 0 and "
                         "the project's sampled reference is not, but both give the same categories, because clipping only changes "
                         "values that are already below the threshold.")}


def tables(e0_table: pd.DataFrame, dec: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t1 = e0_table[["profile_id", "family", "native_channels", "time_source", "units", "aggregation",
                   "parity_fixtures", "documented_outside_domain_fixtures", "max_abs_diff", "conformance_status"]]
    t1.to_csv(out / "table1_profiles.csv", index=False)
    short = {"hunav.avg_overacceleration@35c2d81fc0e8:contract1": ("HuNav", "avg\\_overacceleration"),
             "socnavbench.robot_jerk@2724ea85ff22:contract1": ("SocNavBench", "robot\\_jerk"),
             "socnavbench.path_length_ratio@2724ea85ff22:contract1": ("SocNavBench", "path\\_length\\_ratio"),
             "socnavbench.path_irregularity@2724ea85ff22:contract1": ("SocNavBench", "path\\_irregularity"),
             "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1": ("HuNav", "minimum\\_distance\\_to\\_people")}
    channel_text = {"linear_vel_mps, timestamps_ns": "supplied scalar speed; message stamps",
                    "xy_m, timestamps_ns": "positions; fixed simulator $\\Delta t$",
                    "xy_m": "positions (goal optional)",
                    "xy_m, yaw_rad": "positions; heading column (unused)",
                    "xy_m, radius_m, person_xy_m, person_radius_m": "robot and person positions, radii"}
    output_text = {"hunav.avg_overacceleration@35c2d81fc0e8:contract1": "[mean, signed list]; $\\sum|\\Delta s|/\\Delta t^2$ over $N{-}1$ steps, $\\div N$",
                   "socnavbench.robot_jerk@2724ea85ff22:contract1": "$(N{-}3)\\times 2$ vectors, $\\Delta^3 x/\\Delta t^3$",
                   "socnavbench.path_length_ratio@2724ea85ff22:contract1": "scalar $(L+10^{-5})/D$",
                   "socnavbench.path_irregularity@2724ea85ff22:contract1": "scalar mean angle to goal (rad)",
                   "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1": "[min clearance], clipped at 0 (m)"}
    lines = ["\\begin{tabularx}{\\textwidth}{@{}l l X X r@{}}", "\\toprule",
             "Benchmark & Function & Native input channels & Native output & Parity fixtures\\\\", "\\midrule"]
    for _, row in t1.iterrows():
        bench, function = short[row["profile_id"]]
        lines.append(f"{bench} & \\texttt{{{function}}} & {channel_text[row['native_channels']]} & "
                     f"{output_text[row['profile_id']]} & {row['parity_fixtures']}\\\\")
    lines += ["\\bottomrule", "\\end{tabularx}"]
    (out / "table1_profiles.tex").write_text("\n".join(lines) + "\n")
    t2 = dec.copy()
    t2["condition"] = np.where(t2["sigma"] == 0, "σ=0", "σ=0.05 " + t2["process"])
    wide = t2.pivot_table(index=["scenario_id", "analytic_category", "evaluation", "condition"], columns="rate_hz",
                          values="n_opposite", aggfunc="first")
    boundary = t2[t2["scenario_id"] == "D080"].pivot_table(index=["evaluation", "condition"], columns="rate_hz",
                                                           values=["n_category_below", "n_category_boundary",
                                                                   "n_category_above"], aggfunc="first")
    wide.to_csv(out / "table2_e3_flips.csv")
    boundary.to_csv(out / "table2_e3_boundary_control.csv")
    dec.to_csv(out / "table2_e3_full.csv", index=False, float_format="%.17g")
    return {"table1": "table1_profiles.{csv,tex}", "table2": "table2_e3_{flips,boundary_control,full}.csv"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "core-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "paper")
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "core-v1.yaml")
    args = parser.parse_args()
    PROTOCOL.update(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    style()
    inputs = {
        "e0_semantic": args.results / "e0" / "semantic_diagnostics.csv",
        "e0_table1": args.results / "e0" / "table1_profiles.csv",
        "observation": args.results / "analysis" / "observation_error_summary.csv",
        "sampling": args.results / "analysis" / "sampling_reference_error_summary.csv",
        "decisions": args.results / "analysis" / "e3_decision_summary.csv",
    }
    e0 = read_table(inputs["e0_semantic"])
    obs = read_table(inputs["observation"])
    samp = read_table(inputs["sampling"])
    dec = read_table(inputs["decisions"])
    figures_dir = args.output / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "fig1_e0_semantics": figure1(e0, samp[samp["stage"] == "e1-velocity"], figures_dir / "fig1_e0_semantics"),
        "fig2_e1_sensitivity": figure2(obs, samp, figures_dir / "fig2_e1_sensitivity"),
        "fig3_e3_decisions": figure3(dec, figures_dir / "fig3_e3_decisions"),
    }
    table_meta = tables(read_table(inputs["e0_table1"]), dec, args.output / "tables")
    for name, info in meta.items():
        (figures_dir / f"{name}.txt").write_text(info["alt_text"] + "\n")
    manifest = {
        "schema_version": 1, "task": "figures",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join(sys.argv), "script_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(args.config),
        "inputs_sha256": {k: sha256(v) for k, v in inputs.items()},
        "environment": {"matplotlib": version("matplotlib"), "pandas": version("pandas"), "numpy": version("numpy")},
        "figures": meta, "tables": table_meta,
        "outputs_sha256": {str(p.relative_to(args.output)): sha256(p)
                           for p in sorted((args.output / "figures").glob("*")) + sorted((args.output / "tables").glob("*"))
                           if p.suffix in {".pdf", ".png", ".csv", ".tex", ".txt"}},
        "rule": "figures consume saved tables only; no experiment is rerun and no value is entered by hand",
    }
    (args.output / "figures" / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"figures": list(meta), "tables": table_meta}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
