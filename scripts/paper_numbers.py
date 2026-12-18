#!/usr/bin/env python3
"""Generate LaTeX number macros for the paper from saved evidence and results.

Every numerical statement in paper/main.tex uses a macro defined here. Each
macro is traced to a source file, a row selector and a column in
paper/generated/numbers-trace.json. No value is typed by hand.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "core-v1"
TRACE: dict[str, dict] = {}
MACROS: dict[str, str] = {}
TEXT_MODE = {"ProtoRates", "ProtoSigmas", "ProtoSpeedSigmas", "ProtoTaus", "FootRadii", "NativeRates"}  # lists must be able to break after commas


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def define(name: str, value, text: str, source: Path, selector: str) -> None:
    assert name.isalpha(), name
    MACROS[name] = text
    TRACE[name] = {"text": text, "value": value if not hasattr(value, "item") else value.item(),
                   "source": str(source.relative_to(ROOT)), "source_sha256": sha(source), "selector": selector}


def fmt_int(value) -> str:
    return f"{int(value):,}".replace(",", "{,}")


def one(frame: pd.DataFrame, **conditions) -> pd.Series:
    selected = frame
    for key, value in conditions.items():
        selected = selected[selected[key] == value]
    if len(selected) != 1:
        raise ValueError(f"selector {conditions} matched {len(selected)} rows")
    return selected.iloc[0]


def pct_text(value: float) -> str:
    return f"{value:.0f}"


def clean_disagreement_pct(path: Path, column: str, rates: list[float] | None = None) -> tuple[float, int, int]:
    table = pd.read_csv(path, float_precision="round_trip")
    if rates is not None:
        table = table[table["rate_hz"].isin(rates)]
    count, total = int(table[column].sum()), int(table["n_encounters"].sum())
    return 100 * count / total, count, total


def run_e4_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_e4", ROOT / "scripts" / "run_e4.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_hunav_personal(frame: pd.DataFrame) -> pd.DataFrame:
    """HuNavSim's intrusion verdict widened to its personal zone (intimate or personal band, i.e. within 1.2 m of edge)."""
    out = frame.copy()
    a, b = frame["hunav_intimate__verdict"], frame["hunav_personal__verdict"]
    out["hunav_intimate__verdict"] = ((a == True) | (b == True)).where(a.notna() & b.notna())  # noqa: E712
    return out


def secondary_macros(v2: Path) -> None:
    import yaml

    run_e4 = run_e4_module()
    # Benchmark survey and the second bounded search.
    survey_path = ROOT / "research" / "benchmark-survey-2026-09-30.json"
    survey = json.loads(survey_path.read_text())
    define("BenchSurveyCount", survey["benchmarks_surveyed"], str(survey["benchmarks_surveyed"]), survey_path,
           "benchmarks_surveyed")
    log2_path = ROOT / "research" / "search-2026-10-02" / "search-log-2026-10-02.csv"
    log2 = pd.read_csv(log2_path)
    failed = log2["result_count_or_status"].astype(str).str.contains(r"HTTP (?:301|403|404)|fail|interstitial", case=False)
    define("SearchQueriesTwo", int((~failed).sum()), str(int((~failed).sum())), log2_path,
           "rows whose request succeeded (excludes the 301, 403, 404 and interstitial failures)")

    # E4 grid and HuNavSim personal-zone variant.
    v2_path = ROOT / "experiments" / "core-v2.yaml"
    grid = yaml.safe_load(v2_path.read_text())["verdicts"]["gaps_m"]
    define("EfourGapMin", grid["start"], f"{grid['start']:.2f}", v2_path, "verdicts.gaps_m.start (edge gap, m)")
    define("EfourGapMinAbs", -grid["start"], f"{-grid['start']:.2f}", v2_path, "-verdicts.gaps_m.start (overlap, m)")
    define("EfourGapMax", grid["stop"], f"{grid['stop']:.2f}", v2_path, "verdicts.gaps_m.stop (edge gap, m)")
    define("EfourStepCm", grid["step"] * 100, f"{grid['step'] * 100:.0f}", v2_path, "verdicts.gaps_m.step (cm)")
    rows_path = v2 / "e4" / "rows.csv.gz"
    rows = pd.read_csv(rows_path, float_precision="round_trip")
    clean = rows[rows["sigma"] == 0.0]
    personal = run_e4.disagreement(with_hunav_personal(clean), run_e4.INTRUSION_KEYS)
    value = 100 * personal.sum() / len(clean)
    define("EfourIntrusionPersonalPct", value, pct_text(value), rows_path,
           "clean rows; intrusion disagreement with HuNavSim's verdict = intimate or personal zone; percent of encounters")
    collision_count = int(run_e4.disagreement(clean, run_e4.COLLISION_KEYS).sum())
    define("EfourCollisionDisagree", collision_count, fmt_int(collision_count), rows_path, "clean rows; collision disagreement")
    e4r_rows_path = v2 / "e4r" / "rows.csv.gz"
    e4r_rows = pd.read_csv(e4r_rows_path, float_precision="round_trip")
    shown = json.loads((ROOT / "paper" / "figures" / "fig4_e4_manifest.json").read_text())["shown_rate_hz"]
    at = e4r_rows[e4r_rows["rate_hz"] == shown]
    value = int(run_e4.disagreement(with_hunav_personal(at), run_e4.INTRUSION_KEYS).sum())
    define("EfourRDisagreePersonal", value, str(value), e4r_rows_path,
           f"rate {shown:g} Hz; intrusion disagreement with HuNavSim's verdict = intimate or personal zone (windows)")

    # Recorded windows: robot nearly stationary, closest point off the window centre.
    facts_path = ROOT / "results" / "e2-v1" / "window_facts.csv"
    facts = pd.read_csv(facts_path, float_precision="round_trip")
    define("EtwoStationary", int(facts["robot_stationary"].sum()), str(int(facts["robot_stationary"].sum())), facts_path,
           "sum(robot_stationary)")
    off = facts[~facts["centre_is_window_minimum"]]
    define("EtwoOffCentre", len(off), str(len(off)), facts_path, "windows with centre_is_window_minimum False")
    e2s_path = ROOT / "results" / "e2-v1" / "summary.csv"
    e2s = pd.read_csv(e2s_path, float_precision="round_trip")
    dec = e2s[(e2s["evaluation"] == "ref_centre_sampled") & (e2s["sigma"] == 0.0)]["max_decimation_difference"]
    gap_mm = float(dec.max() * 1000)
    define("EtwoOffCentreMaxMm", gap_mm, f"{gap_mm:.1f}", e2s_path,
           "ref_centre_sampled, sigma 0: max over rates of max_decimation_difference (mm)")

    # Step-size robustness: primary 5 cm plus declared 10, 2 and 1 cm grids.
    step_runs = {"primary": (v2_path, v2 / "e4")}
    for tag in ("10cm", "2cm", "1cm"):
        step_runs[tag] = (ROOT / "experiments" / f"core-v2-robustness-{tag}.yaml", v2 / f"e4-robustness-{tag}")
    steps, intr, coll = [], [], []
    for tag, (proto_path, folder) in step_runs.items():
        proto = yaml.safe_load(proto_path.read_text())
        g = proto["verdicts"].get("grid") or proto["verdicts"]["gaps_m"]
        steps.append(float(g["step"]))
        intr.append(clean_disagreement_pct(folder / "e4_clean_disagreement.csv", "intrusion_disagree")[0])
        coll.append(clean_disagreement_pct(folder / "e4_clean_disagreement.csv", "collision_disagree")[0])
    src = v2 / "e4-robustness-1cm" / "e4_clean_disagreement.csv"
    define("EfourStepFineCm", min(steps) * 100, f"{min(steps) * 100:.0f}", ROOT / "experiments" / "core-v2-robustness-1cm.yaml",
           "smallest declared grid step (cm)")
    define("EfourStepCoarseCm", max(steps) * 100, f"{max(steps) * 100:.0f}", ROOT / "experiments" / "core-v2-robustness-10cm.yaml",
           "largest declared grid step (cm)")
    define("EfourStepIntrusionMinPct", min(intr), pct_text(min(intr)), src, "min intrusion disagreement % over 10/5/2/1 cm grids")
    define("EfourStepIntrusionMaxPct", max(intr), pct_text(max(intr)), src, "max intrusion disagreement % over 10/5/2/1 cm grids")
    define("EfourStepCollisionMinPct", min(coll), pct_text(min(coll)), src, "min collision disagreement % over 10/5/2/1 cm grids")
    define("EfourStepCollisionMaxPct", max(coll), pct_text(max(coll)), src, "max collision disagreement % over 10/5/2/1 cm grids")

    # Shifted test distances (R2): collision verdicts sit on exact touching ties.
    shift_path = ROOT / "experiments" / "core-v2-shift-plus.yaml"
    offset = float(yaml.safe_load(shift_path.read_text())["verdicts"]["grid"]["offset_m"])
    exponent = int(round(math.log10(offset)))
    assert abs(offset - 10.0 ** exponent) < 1e-15, offset
    define("EfourShiftOffset", offset, f"10^{{{exponent}}}", shift_path, "verdicts.grid.offset_m (plus; minus is the negative)")
    sc = [clean_disagreement_pct(v2 / d / "e4_clean_disagreement.csv", "collision_disagree")[0]
          for d in ("e4-shift-minus", "e4", "e4-shift-plus")]
    si = [clean_disagreement_pct(v2 / d / "e4_clean_disagreement.csv", "intrusion_disagree")[0]
          for d in ("e4-shift-minus", "e4", "e4-shift-plus")]
    src = v2 / "e4-shift-plus" / "e4_clean_disagreement.csv"
    define("EfourShiftCollisionMinPct", min(sc), pct_text(min(sc)), src, "min collision disagreement % over shift -, 0, +")
    define("EfourShiftCollisionMaxPct", max(sc), pct_text(max(sc)), src, "max collision disagreement % over shift -, 0, +")
    define("EfourShiftIntrusionMinPct", min(si), pct_text(min(si)), src, "min intrusion disagreement % over shift -, 0, +")
    define("EfourShiftIntrusionMaxPct", max(si), pct_text(max(si)), src, "max intrusion disagreement % over shift -, 0, +")

    # Person-on-robot collision (declared check core-v2-porc).
    porc_path = v2 / "e4-porc" / "rows.csv.gz"
    porc = pd.read_csv(porc_path, float_precision="round_trip")
    porc = porc[porc["sigma"] == 0.0]
    value = 100 * run_e4.disagreement(porc, run_e4.COLLISION_KEYS + ("hunav_person_collision",)).sum() / len(porc)
    define("EfourPorcCollisionPct", value, pct_text(value), porc_path,
           "clean rows; collision disagreement % with HuNavSim's person-on-robot collision as a further rule")

    # CrowdNav++ at 2.5 Hz with pred_timestep 0.4 s.
    cn_proto = ROOT / "experiments" / "core-v2-cnpp-2p5.yaml"
    cn_eval = [e for e in yaml.safe_load(cn_proto.read_text())["evaluations"] if e["key"] == "crowdnav_pp_intrusion"][0]
    define("EfourCnppPredStep", cn_eval["params"]["pred_timestep_s"], f"{cn_eval['params']['pred_timestep_s']:g}", cn_proto,
           "crowdnav_pp_intrusion params.pred_timestep_s")
    cn_dis = v2 / "e4-cnpp-2p5" / "e4_clean_disagreement.csv"
    _, with_cn, n_cn = clean_disagreement_pct(cn_dis, "intrusion_disagree")
    _, without_cn, _ = clean_disagreement_pct(v2 / "e4" / "e4_clean_disagreement.csv", "intrusion_disagree", [2.5])
    define("EfourCnppTwoFiveDisagree", with_cn, str(with_cn), cn_dis, "intrusion_disagree at 2.5 Hz with CrowdNav++ scored")
    define("EfourTwoFiveDisagree", without_cn, str(without_cn), v2 / "e4" / "e4_clean_disagreement.csv",
           "intrusion_disagree at 2.5 Hz (CrowdNav++ unsupported, left out)")
    define("EfourTwoFiveEncounters", n_cn, str(n_cn), cn_dis, "n_encounters at 2.5 Hz")
    cn_thr_path = v2 / "e4-cnpp-2p5" / "e4_clean_thresholds.csv"
    cn_thr = pd.read_csv(cn_thr_path, float_precision="round_trip")
    radius = float(yaml.safe_load(v2_path.read_text())["verdicts"]["radius_m"])
    onset = float(cn_thr.loc[cn_thr["evaluation"] == "crowdnav_pp_intrusion", "largest_flagged_gap_m"].max()) + 2 * radius
    define("EfourCnppTwoFiveOnset", onset, f"{onset:.2f}", cn_thr_path,
           "crowdnav_pp_intrusion: max largest_flagged_gap_m + 2 x radius (centre distance, m)")

    # SRPB smoothed person velocity (R3).
    sm_proto = ROOT / "experiments" / "core-v2-srpb-smooth.yaml"
    sm_eval = [e for e in yaml.safe_load(sm_proto.read_text())["evaluations"] if e["key"] == "srpb_violation"][0]
    define("SrpbSmoothWindow", sm_eval["params"]["person_velocity_window_s"], f"{sm_eval['params']['person_velocity_window_s']:g}",
           sm_proto, "srpb_violation params.person_velocity_window_s")
    noisy = {}
    for d in ("e4", "e4-srpb-smooth"):
        t = pd.read_csv(v2 / d / "e4_noisy_verdict_rates.csv", float_precision="round_trip")
        t = t[t["evaluation"] == "srpb_violation"]
        noisy[d] = (int(t["n_verdict"].sum()), int(t["n_valid"].sum()))
    sm_rates = v2 / "e4-srpb-smooth" / "e4_noisy_verdict_rates.csv"
    drop = 100 * (noisy["e4"][0] - noisy["e4-srpb-smooth"][0]) / noisy["e4"][0]
    define("SrpbSmoothNoisyDropPct", drop, pct_text(drop), sm_rates,
           "100 x (primary - smoothed) / primary, sum of srpb_violation n_verdict over noisy cases")
    ta = pd.read_csv(v2 / "e4" / "e4_clean_thresholds.csv", float_precision="round_trip")
    tb = pd.read_csv(v2 / "e4-srpb-smooth" / "e4_clean_thresholds.csv", float_precision="round_trip")
    key = ["evaluation", "kind", "rate_hz"]
    m = ta[ta["evaluation"] == "srpb_violation"].merge(tb[tb["evaluation"] == "srpb_violation"], on=key, suffixes=("_a", "_b"))
    clean_changed = int((m["n_flagged_a"] != m["n_flagged_b"]).sum()
                        + (m["largest_flagged_gap_m_a"].fillna(-9) != m["largest_flagged_gap_m_b"].fillna(-9)).sum())
    define("SrpbSmoothCleanChanged", clean_changed, str(clean_changed), v2 / "e4-srpb-smooth" / "e4_clean_thresholds.csv",
           "srpb_violation clean threshold rows that differ from the primary (0 = no clean verdict moved)")

    # Native replay step (R4).
    ns_proto = ROOT / "experiments" / "core-v2-native-step.yaml"
    ns_evals = {e["key"]: e for e in yaml.safe_load(ns_proto.read_text())["evaluations"]}
    define("NativeStepCrowdnav", ns_evals["crowdnav_danger"]["params"]["replay_step_s"],
           f"{ns_evals['crowdnav_danger']['params']['replay_step_s']:g}", ns_proto, "crowdnav_danger params.replay_step_s")
    define("NativeStepIgibson", ns_evals["igibson_violation"]["params"]["replay_step_s"],
           f"{ns_evals['igibson_violation']['params']['replay_step_s']:g}", ns_proto, "igibson_violation params.replay_step_s")
    ns_thr = pd.read_csv(v2 / "e4-native-step" / "e4_clean_thresholds.csv", float_precision="round_trip")
    both = sorted(set.intersection(*[set(ns_thr[(ns_thr["evaluation"] == k) & (ns_thr["n_unsupported"] == 0)]["rate_hz"])
                                     for k in ("crowdnav_danger", "crowdnav_collision", "igibson_violation", "igibson_collision")]))
    ns_dis = v2 / "e4-native-step" / "e4_clean_disagreement.csv"
    _, ns_count, ns_n = clean_disagreement_pct(ns_dis, "intrusion_disagree", both)
    _, pr_count, _ = clean_disagreement_pct(v2 / "e4" / "e4_clean_disagreement.csv", "intrusion_disagree", both)
    define("NativeRates", both, " and ".join(f"{r:g}" for r in both), ns_dis, "rates where CrowdNav and iGibson both thin exactly")
    define("NativeEncounters", ns_n, str(ns_n), ns_dis, "n_encounters at those rates")
    define("NativeDisagree", ns_count, str(ns_count), ns_dis, "intrusion_disagree at those rates, native step")
    define("NativePrimaryDisagree", pr_count, str(pr_count), v2 / "e4" / "e4_clean_disagreement.csv",
           "intrusion_disagree at those rates, logging-interval replay (primary)")

    # Clock offset between robot and person logs.
    lag_proto = ROOT / "experiments" / "core-v2-lag.yaml"
    lags = [int(x) for x in yaml.safe_load(lag_proto.read_text())["lags_ms"] if int(x) != 0]
    small, large = min(abs(x) for x in lags), max(abs(x) for x in lags)
    define("LagMin", small, str(small), lag_proto, "smallest nonzero |lag| (ms)")
    define("LagMax", large, str(large), lag_proto, "largest |lag| (ms)")
    lag_rows_path = v2 / "lag" / "rows.csv.gz"
    lr = pd.read_csv(lag_rows_path, float_precision="round_trip")
    vcols = [c for c in lr.columns if c.endswith("__verdict")]
    key = ["kind", "gap_index", "rate_hz"]
    zero = lr[lr["lag_ms"] == 0].set_index(key)[vcols]
    shares = {}
    for lag, group in lr[lr["lag_ms"] != 0].groupby("lag_ms"):
        g = group.set_index(key)[vcols]
        z = zero.reindex(g.index)
        changed = ((g != z) & g.notna() & z.notna()).any(axis=1)
        shares[int(lag)] = 100 * changed.sum() / len(g)
    lo = min(v for k, v in shares.items() if abs(k) == small)
    hi = max(v for k, v in shares.items() if abs(k) == large)
    define("LagChangedPctMin", lo, pct_text(lo), lag_rows_path, f"min over lag = +/-{small} ms of % encounters with any verdict changed vs lag 0")
    define("LagChangedPctMax", hi, pct_text(hi), lag_rows_path, f"max over lag = +/-{large} ms of % encounters with any verdict changed vs lag 0")
    cc_path = v2 / "lag" / "lag_clearance_change.csv"
    cc = pd.read_csv(cc_path, float_precision="round_trip")
    ref = cc[(cc["value"] == "ref_segment") & (cc["lag_ms"].abs() == large)]
    cross = float(ref[ref["kind"] == "crossing"]["max_abs_change_m"].max()) * 100
    other = float(ref[ref["kind"] != "crossing"]["max_abs_change_m"].max()) * 100
    define("LagCrossClearCm", cross, f"{cross:.1f}", cc_path, f"ref_segment, crossing, |lag| {large} ms: max_abs_change_m (cm)")
    define("LagOtherClearCm", other, f"{other:.1f}", cc_path, f"ref_segment, other kinds, |lag| {large} ms: max_abs_change_m (cm)")

    # Robot footprint on the recorded windows.
    fp_proto = ROOT / "experiments" / "core-v2-e4r-footprint.yaml"
    radii = [float(r["value"]) for r in yaml.safe_load(fp_proto.read_text())["robot_radii_m"]]
    define("FootRadii", radii, ", ".join(f"{r:.2f}" for r in radii[:-1]) + f" and {radii[-1]:.2f}", fp_proto, "robot_radii_m")
    fp_path = v2 / "e4r-footprint" / "e4r_footprint_verdict_counts.csv"
    fp = pd.read_csv(fp_path, float_precision="round_trip")
    fp = fp[fp["rate_hz"] == shown]
    for key_, name in (("hunav_personal", "HunavPersonal"), ("hunav_intimate", "HunavIntimate")):
        vals = fp[fp["evaluation"] == key_]["n_verdict"]
        define(f"Foot{name}Min", int(vals.min()), str(int(vals.min())), fp_path, f"{key_} at {shown:g} Hz; min n_verdict over radii")
        define(f"Foot{name}Max", int(vals.max()), str(int(vals.max())), fp_path, f"{key_} at {shown:g} Hz; max n_verdict over radii")
    fpd_path = v2 / "e4r-footprint" / "e4r_footprint_disagreement.csv"
    fpd = pd.read_csv(fpd_path, float_precision="round_trip")
    vals = fpd[fpd["rate_hz"] == shown]["intrusion_disagree"]
    define("FootDisagreeMin", int(vals.min()), str(int(vals.min())), fpd_path, f"intrusion_disagree at {shown:g} Hz; min over radii")
    define("FootDisagreeMax", int(vals.max()), str(int(vals.max())), fpd_path, f"intrusion_disagree at {shown:g} Hz; max over radii")

    # THOR-MAGNI Scenarios 4 and 5.
    s45_manifest = ROOT / "results" / "e2-v2-s45" / "manifest.json"
    s45m = json.loads(s45_manifest.read_text())
    define("SffWindows", s45m["windows"], str(s45m["windows"]), s45_manifest, "windows")
    define("SffRecordings", s45m["recordings"], str(s45m["recordings"]), s45_manifest, "recordings")
    s45_path = ROOT / "results" / "e2-v2-s45" / "summary.csv"
    s45 = pd.read_csv(s45_path, float_precision="round_trip")
    for rate, label in ((2.5, "TwoFive"), (100.0, "Hundred")):
        row = one(s45, evaluation="snb_jerk", rate_hz=rate, sigma=0.0, process="none")
        define(f"SffJerk{label}", row["median_recorded_value"], f"{row['median_recorded_value']:.2f}" if rate < 50 else
               f"{row['median_recorded_value']:.0f}", s45_path, f"snb_jerk {rate} Hz sigma=0; median_recorded_value")
        row = one(s45, evaluation="ref_centre_sampled", rate_hz=rate, sigma=0.05, process="iid")
        define(f"SffDrop{label}", -row["mean_window_bias"] * 100, f"{-row['mean_window_bias'] * 100:.1f}", s45_path,
               f"ref_centre_sampled {rate} Hz sigma=0.05 iid; -mean_window_bias (cm)")
    s45_facts_path = ROOT / "results" / "e2-v2-s45" / "window_facts.csv"
    s45f = pd.read_csv(s45_facts_path, float_precision="round_trip")
    define("SffStationary", int(s45f["robot_stationary"].sum()), str(int(s45f["robot_stationary"].sum())), s45_facts_path,
           "sum(robot_stationary)")
    for path, name in ((s45_facts_path, "SffMedianClosest"), (facts_path, "EtwoMedianClosest")):
        value = float(pd.read_csv(path, float_precision="round_trip")["clean_min_distance_m"].median())
        define(name, value, f"{value:.2f}", path, "median clean_min_distance_m (centre distance, m)")
    s45r_path = v2 / "e4r-s45" / "e4r_verdict_counts.csv"
    s45r = pd.read_csv(s45r_path).set_index(["rate_hz", "evaluation"])
    for key_, name in (("hunav_personal", "HunavPersonal"), ("hunav_intimate", "HunavIntimate"), ("srpb_violation", "Srpb")):
        value = int(s45r.loc[(shown, key_), "n_verdict"])
        define(f"SffR{name}", value, str(value), s45r_path, f"{key_} at {shown:g} Hz; n_verdict")
    for folder, prefix in (("e4r", "EfourRDisagree"), ("e4r-s45", "SffRDisagree")):
        rng_path = v2 / folder / "e4r_disagreement.csv"
        col = pd.read_csv(rng_path)["intrusion_disagree"]
        define(f"{prefix}Min", int(col.min()), str(int(col.min())), rng_path, "min intrusion_disagree over logging rates (windows)")
        define(f"{prefix}Max", int(col.max()), str(int(col.max())), rng_path, "max intrusion_disagree over logging rates (windows)")
    s45d_path = v2 / "e4r-s45" / "e4r_disagreement.csv"
    value = int(pd.read_csv(s45d_path).set_index("rate_hz").loc[shown, "intrusion_disagree"])
    define("SffRDisagree", value, str(value), s45d_path, f"intrusion_disagree at {shown:g} Hz (windows)")

    # E1 extended to nine more scores: path length on P01 at sigma 0.05 iid.
    x_eval_path = v2 / "e1x" / "evaluations.csv"
    xe = pd.read_csv(x_eval_path)
    n_scores = int(xe["profile"].nunique())
    define("EonexScores", n_scores, str(n_scores), x_eval_path, "unique profiles evaluated")
    xo_path = v2 / "e1x" / "observation_error_summary.csv"
    xo = pd.read_csv(xo_path, float_precision="round_trip")
    for rate, label, fmt in ((2.5, "TwoFive", "{:.2f}"), (100.0, "Hundred", "{:.0f}")):
        row = one(xo, scenario_id="P01", evaluation="hunav_length", rate_hz=rate, sigma=0.05, process="iid")
        define(f"EonexPathBias{label}", row["bias"], fmt.format(row["bias"]), xo_path,
               f"P01 hunav_length {rate} Hz sigma=0.05 iid; bias (m)")
        if rate == 2.5:
            define("EonexPathTrue", row["target_mean"], f"{row['target_mean']:.1f}", xo_path, "P01 hunav_length target_mean (m)")
    # E1 extended to goal and time scores (E1-G): rate alone flips any-sample goal tests; noise flips CrowdNav success.
    g_path = v2 / "e1g" / "success_summary.csv"
    g = pd.read_csv(g_path, float_precision="round_trip")
    stand = g[(g["scenario_id"] == "P04") & (g["goal"] == "dp2") & (g["sigma"] == 0.02) & (g["process"] == "iid")]
    cn, ig = stand[stand["score"] == "cn"].set_index("rate_hz"), stand[stand["score"] == "ig"].set_index("rate_hz")
    assert (cn["n_success"] == ig["n_success"]).all(), "CrowdNav and iGibson differ; sentence assumes equal counts"
    outside_cm = float((cn["goal_offset_m"] - cn["tol_m"]).iloc[0] * 100)
    define("EonegOutsideCm", outside_cm, f"{outside_cm:.0f}", g_path, "P04 goal dp2: (goal_offset_m - tol_m) x 100 (cm)")
    define("EonegSigma", 0.02, "0.02", g_path, "sigma of the selected rows")
    define("EonegStandLow", int(cn.loc[2.5, "n_success"]), str(int(cn.loc[2.5, "n_success"])), g_path,
           "cn and ig, P04 dp2 sigma 0.02 iid, 2.5 Hz: n_success")
    full = cn[cn["n_success"] == cn["n_planned"]].index
    assert all(r in full for r in cn.index if r >= full.min()), "not monotone"
    define("EonegStandFullRate", float(full.min()), f"{full.min():g}", g_path, "lowest rate with n_success = n_planned")
    define("EonegTrials", int(cn["n_planned"].iloc[0]), str(int(cn["n_planned"].iloc[0])), g_path, "n_planned")
    walk = g[(g["scenario_id"] == "P01") & (g["goal"] == "g0") & (g["sigma"] == 0.05) & (g["process"] == "iid") & (g["score"] == "cn")]
    walk = walk.set_index("rate_hz")
    define("EonegCnLow", int(walk.loc[2.5, "n_success"]), str(int(walk.loc[2.5, "n_success"])), g_path,
           "cn, P01 g0 sigma 0.05 iid, 2.5 Hz: n_success")
    define("EonegCnHigh", int(walk.loc[100.0, "n_success"]), str(int(walk.loc[100.0, "n_success"])), g_path,
           "cn, P01 g0 sigma 0.05 iid, 100 Hz: n_success (the rest end in Collision)")

def main() -> int:
    # --- E0 ---------------------------------------------------------------
    e0_report_path = RESULTS / "e0" / "e0-conformance-report.json"
    e0 = json.loads(e0_report_path.read_text())
    table1_path = RESULTS / "e0" / "table1_profiles.csv"
    table1 = pd.read_csv(table1_path, float_precision="round_trip")
    define("ParityFixturesTotal", int(table1["parity_fixtures"].sum()), fmt_int(table1["parity_fixtures"].sum()),
           table1_path, "sum(parity_fixtures)")
    define("OutsideDomainFixturesTotal", int(table1["documented_outside_domain_fixtures"].sum()),
           fmt_int(table1["documented_outside_domain_fixtures"].sum()), table1_path,
           "sum(documented_outside_domain_fixtures)")
    max_diff = float(table1["max_abs_diff"].max())
    define("ParityMaxAbsDiff", max_diff, f"{max_diff:g}", table1_path, "max(max_abs_diff)")
    define("ConformanceTests", e0["tests_run"], str(e0["tests_run"]), e0_report_path, "tests_run")

    sem_path = RESULTS / "e0" / "semantic_diagnostics.csv"
    sem = pd.read_csv(sem_path, float_precision="round_trip")
    names = {"linear_acceleration_5hz": "HunavFiveHz", "linear_acceleration_10hz": "HunavTenHz",
             "linear_acceleration_20hz": "HunavTwentyHz", "straight_3pt": "IrrThreePt", "straight_11pt": "IrrElevenPt",
             "straight_101pt": "IrrHundredOnePt", "straight_11pt_translated_y10": "IrrShiftY",
             "straight_11pt_translated_x5": "IrrShiftX", "detour_2col": "RatioDetour",
             "wrapper_goal_beyond_endpoint": "RatioAspirational"}
    for case_id, macro in names.items():
        row = one(sem, case_id=case_id)
        define(macro, row["upstream_value"], f"{row['upstream_value']:.6f}", sem_path, f"case_id={case_id}; upstream_value")
    for case_id, macro in (("p05_arc_float64_storage_h10000000", "JerkFsixtyfourHundred"),
                           ("p05_arc_float32_storage_h10000000", "JerkFthirtytwoHundred"),
                           ("p05_arc_float32_storage_h50000000", "JerkFthirtytwoTwenty")):
        row = one(sem, case_id=case_id)
        define(macro, row["upstream_value"], f"{row['upstream_value']:.3f}", sem_path, f"case_id={case_id}; upstream_value (RMS)")
    f32 = one(sem, case_id="float32_message_radii")["upstream_value"]
    f64 = one(sem, case_id="float64_radii_same_geometry")["upstream_value"]
    shift = f32 - f64
    define("RadiusShift", shift, f"{shift:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}",
           sem_path, "float32_message_radii.upstream_value - float64_radii_same_geometry.upstream_value")
    f32v = one(sem, case_id="float32_message_speeds_100hz")["upstream_value"]
    f64v = one(sem, case_id="float64_speeds_100hz")["upstream_value"]
    define("SpeedFthirtytwoRel", (f32v - f64v) / f64v, f"{(f32v - f64v) / f64v:.1e}".replace("e-0", "\\times10^{-")
           .replace("e-", "\\times10^{-") + "}", sem_path, "(float32 - float64)/float64 for 100 Hz speeds")

    # --- Experiment counts and runs ----------------------------------------
    for stage, prefix in (("e1-position", "EonePos"), ("e1-velocity", "EoneVel"), ("e3", "Ethree")):
        path = RESULTS / stage / "manifest.json"
        manifest = json.loads(path.read_text())
        define(f"{prefix}Nominal", manifest["counts"]["nominal"], fmt_int(manifest["counts"]["nominal"]), path,
               "counts.nominal")
        define(f"{prefix}Unique", manifest["counts"]["unique"], fmt_int(manifest["counts"]["unique"]), path,
               "counts.unique")
        define(f"{prefix}Failures", manifest["failure_records"], str(manifest["failure_records"]), path,
               "failure_records")
        define(f"{prefix}Runtime", manifest["runtime_s"], f"{manifest['runtime_s']:.1f}", path, "runtime_s")
    totals = [json.loads((RESULTS / s / "manifest.json").read_text())["counts"] for s in ("e1-position", "e1-velocity", "e3")]
    define("CoreNominal", sum(t["nominal"] for t in totals), fmt_int(sum(t["nominal"] for t in totals)),
           RESULTS / "e3" / "manifest.json", "sum of counts.nominal over e1-position, e1-velocity, e3 manifests")
    define("CoreUnique", sum(t["unique"] for t in totals), fmt_int(sum(t["unique"] for t in totals)),
           RESULTS / "e3" / "manifest.json", "sum of counts.unique over e1-position, e1-velocity, e3 manifests")

    gen_path = ROOT / "evidence" / "e1-001-generator-validation.json"
    gen = json.loads(gen_path.read_text())
    define("GenChecks", gen["n_checks"], str(gen["n_checks"]), gen_path, "n_checks")
    define("GenMaxZ", gen["max_abs_z"], f"{gen['max_abs_z']:.2f}", gen_path, "max_abs_z")

    # --- E1 summaries ---------------------------------------------------------
    obs_path = RESULTS / "analysis" / "observation_error_summary.csv"
    obs = pd.read_csv(obs_path, float_precision="round_trip")
    samp_path = RESULTS / "analysis" / "sampling_reference_error_summary.csv"
    samp = pd.read_csv(samp_path, float_precision="round_trip")
    row = one(obs, stage="e1-position", scenario_id="P05", evaluation="snb_jerk", rate_hz=100.0, sigma=0.05, process="iid")
    define("JerkBiasHundred", row["bias"], f"{row['bias']:.2e}".replace("e+0", "\\times10^{").replace("e+", "\\times10^{") + "}",
           obs_path, "e1-position P05 snb_jerk 100 Hz sigma=0.05 iid; bias")
    row = one(obs, stage="e1-position", scenario_id="P05", evaluation="snb_jerk", rate_hz=2.5, sigma=0.05, process="iid")
    define("JerkBiasTwoFive", row["bias"], f"{row['bias']:.1f}", obs_path, "e1-position P05 snb_jerk 2.5 Hz sigma=0.05 iid; bias")
    row = one(obs, stage="e1-position", scenario_id="P05", evaluation="snb_jerk", rate_hz=100.0, sigma=0.05, process="exp_tau1")
    define("JerkBiasHundredTauOne", row["bias"], f"{row['bias']:.2e}".replace("e+0", "\\times10^{").replace("e+", "\\times10^{") + "}",
           obs_path, "e1-position P05 snb_jerk 100 Hz sigma=0.05 exp_tau1; bias")
    row = one(obs, stage="e1-velocity", scenario_id="V01", evaluation="hunav_overacc", rate_hz=100.0, sigma=0.05, process="iid")
    define("HunavBiasHundred", row["bias"], f"{row['bias']:.0f}", obs_path, "e1-velocity V01 100 Hz sigma=0.05 iid; bias")
    row = one(samp, stage="e1-velocity", scenario_id="V01", evaluation="hunav_overacc", rate_hz=100.0)
    define("HunavCleanHundred", row["clean_mean"], f"{row['clean_mean']:.2f}", samp_path, "e1-velocity V01 100 Hz sigma=0; clean_mean")
    row = one(samp, stage="e1-velocity", scenario_id="V01", evaluation="hunav_overacc", rate_hz=2.5)
    define("HunavCleanTwoFive", row["clean_mean"], f"{row['clean_mean']:.3f}", samp_path, "e1-velocity V01 2.5 Hz sigma=0; clean_mean")
    row = one(obs, stage="e1-position", scenario_id="P01", evaluation="snb_ratio", rate_hz=100.0, sigma=0.05, process="iid")
    define("RatioBiasHundred", row["bias"], f"{row['bias']:.2f}", obs_path, "e1-position P01 snb_ratio 100 Hz sigma=0.05 iid; bias")
    row = one(obs, stage="e1-position", scenario_id="P01", evaluation="snb_ratio", rate_hz=2.5, sigma=0.05, process="iid")
    define("RatioBiasTwoFive", row["bias"], f"{row['bias']:.3f}", obs_path, "e1-position P01 snb_ratio 2.5 Hz sigma=0.05 iid; bias")
    row = one(samp, stage="e1-position", scenario_id="P01", evaluation="hunav_min", rate_hz=2.5)
    define("ClearSampTwoFive", row["bias"] * 100, f"{row['bias'] * 100:.1f}", samp_path,
           "e1-position P01 hunav_min 2.5 Hz sigma=0; bias (converted to cm)")
    row = one(samp, stage="e1-position", scenario_id="P01", evaluation="ref_min_segment", rate_hz=2.5)
    define("ClearSegTwoFive", abs(row["bias"]), f"{abs(row['bias']):.0e}".replace("e-", "\\times10^{-") + "}",
           samp_path, "e1-position P01 ref_min_segment 2.5 Hz sigma=0; |bias| in m")
    row = one(obs, stage="e1-position", scenario_id="P01", evaluation="hunav_min", rate_hz=100.0, sigma=0.05, process="iid")
    define("ClearObsHundred", row["bias"] * 100, f"{row['bias'] * 100:.1f}", obs_path,
           "e1-position P01 hunav_min 100 Hz sigma=0.05 iid; bias (cm)")
    row = one(obs, stage="e1-position", scenario_id="P01", evaluation="hunav_min", rate_hz=100.0, sigma=0.05, process="exp_tau1")
    define("ClearObsHundredTauOne", row["bias"] * 100, f"{row['bias'] * 100:.1f}", obs_path,
           "e1-position P01 hunav_min 100 Hz sigma=0.05 exp_tau1; bias (cm)")
    irr = obs[(obs["stage"] == "e1-position") & (obs["evaluation"] == "snb_irreg") & (obs["sigma"] == 0.05)]
    define("IrrBiasMaxAbs", float(irr["bias"].abs().max()), f"{irr['bias'].abs().max():.3f}", obs_path,
           "e1-position snb_irreg sigma=0.05 all scenarios/rates/processes; max |bias|")
    moving = irr[irr["scenario_id"] != "P04"]
    define("IrrBiasMaxAbsMoving", float(moving["bias"].abs().max()), f"{moving['bias'].abs().max():.3f}", obs_path,
           "e1-position snb_irreg sigma=0.05 scenarios other than P04; max |bias|")
    clear100 = obs[(obs["stage"] == "e1-position") & (obs["evaluation"] == "hunav_min") & (obs["sigma"] == 0.05)
                   & (obs["rate_hz"] == 100.0) & (obs["process"] == "iid")]
    define("ClearObsHundredMinAll", float(clear100["bias"].min() * 100), f"{clear100['bias'].min() * 100:.1f}", obs_path,
           "e1-position hunav_min 100 Hz sigma=0.05 iid all scenarios; min bias (cm)")
    define("ClearObsHundredMaxAll", float(clear100["bias"].max() * 100), f"{clear100['bias'].max() * 100:.1f}", obs_path,
           "e1-position hunav_min 100 Hz sigma=0.05 iid all scenarios; max bias (cm)")
    model_path = RESULTS / "analysis" / "noise_model_checks.csv"
    model = pd.read_csv(model_path, float_precision="round_trip")
    for quantity, prefix in (("snb_jerk__jerk_vector_error_ms", "ModelJerk"), ("hunav_overacc__signed_step_error_ms", "ModelHunav")):
        sel = model[model["quantity"] == quantity]
        define(f"{prefix}Min", float(sel["ratio_mean"].min()), f"{sel['ratio_mean'].min():.2f}", model_path,
               f"quantity={quantity}; min(ratio_mean) over scenario x rate x sigma x process")
        define(f"{prefix}Max", float(sel["ratio_mean"].max()), f"{sel['ratio_mean'].max():.2f}", model_path,
               f"quantity={quantity}; max(ratio_mean)")

    # --- E3 -------------------------------------------------------------------
    dec_path = RESULTS / "analysis" / "e3_decision_summary.csv"
    dec = pd.read_csv(dec_path, float_precision="round_trip")
    picks = {
        "FlipLowSampledCleanTwoFive": dict(scenario_id="D075", evaluation="hunav_min", rate_hz=2.5, sigma=0.0, process="none"),
        "FlipLowSegmentCleanTwoFive": dict(scenario_id="D075", evaluation="ref_min_segment", rate_hz=2.5, sigma=0.0, process="none"),
        "FlipHighIidHundred": dict(scenario_id="D085", evaluation="hunav_min", rate_hz=100.0, sigma=0.05, process="iid"),
        "FlipHighTauOneHundred": dict(scenario_id="D085", evaluation="hunav_min", rate_hz=100.0, sigma=0.05, process="exp_tau1"),
        "FlipHighIidTwoFive": dict(scenario_id="D085", evaluation="hunav_min", rate_hz=2.5, sigma=0.05, process="iid"),
        "FlipLowIidHundred": dict(scenario_id="D075", evaluation="hunav_min", rate_hz=100.0, sigma=0.05, process="iid"),
        "FlipLowIidTwoFive": dict(scenario_id="D075", evaluation="hunav_min", rate_hz=2.5, sigma=0.05, process="iid"),
        "FlipLowTauOneHundred": dict(scenario_id="D075", evaluation="hunav_min", rate_hz=100.0, sigma=0.05, process="exp_tau1"),
        "FlipHighSegIidHundred": dict(scenario_id="D085", evaluation="ref_min_segment", rate_hz=100.0, sigma=0.05, process="iid"),
    }
    for macro, selector in picks.items():
        row = one(dec, **selector)
        define(macro, int(row["n_opposite"]), str(int(row["n_opposite"])), dec_path,
               "; ".join(f"{k}={v}" for k, v in selector.items()) + "; n_opposite of 100")
    row = one(dec, scenario_id="D085", evaluation="hunav_min", rate_hz=100.0, sigma=0.05, process="iid")
    define("FlipHighIidHundredLo", row["flip_lo"] * 100, f"{row['flip_lo'] * 100:.0f}", dec_path, "same row; flip_lo x 100")
    define("FlipHighIidHundredExactLo", row["flip_exact_lo"] * 100, f"{row['flip_exact_lo'] * 100:.1f}", dec_path,
           "same row; Clopper-Pearson flip_exact_lo x 100")
    hunav_nonboundary = dec[(dec["evaluation"] == "hunav_min") & (dec["analytic_category"] != "boundary")]
    flip_max = int(hunav_nonboundary["n_opposite"].max())
    define("FlipMax", flip_max, str(flip_max), dec_path,
           "max n_opposite over all non-boundary hunav_min conditions (D075/D085, all rates, sigma, processes)")
    row = one(dec, scenario_id="D080", evaluation="hunav_min", rate_hz=2.5, sigma=0.0, process="none")
    define("BoundarySampledAbove", int(row["n_category_above"]), str(int(row["n_category_above"])), dec_path,
           "D080 hunav_min 2.5 Hz sigma=0; n_category_above")
    row = one(dec, scenario_id="D080", evaluation="ref_min_segment", rate_hz=2.5, sigma=0.0, process="none")
    define("BoundarySegmentBoundary", int(row["n_category_boundary"]), str(int(row["n_category_boundary"])), dec_path,
           "D080 ref_min_segment 2.5 Hz sigma=0; n_category_boundary")
    fsum = dec[(dec["sigma"] == 0.0) & (dec["scenario_id"].isin(["D075", "D085"]))]
    define("CleanFlipsAboveTwoFive", int(fsum[fsum["rate_hz"] > 2.5]["n_opposite"].sum()),
           str(int(fsum[fsum["rate_hz"] > 2.5]["n_opposite"].sum())), dec_path,
           "sigma=0, D075/D085, all evaluations, rates > 2.5 Hz; sum(n_opposite)")

    # --- Release / research ---------------------------------------------------
    install_path = ROOT / "evidence" / "release-clean-install-2026-10-02-py311.json"
    install = json.loads(install_path.read_text())
    define("DemoRuntime", install["demo"]["elapsed_s"], f"{install['demo']['elapsed_s']:.2f}", install_path,
           "demo.elapsed_s (final release wheel, fresh Python 3.11 environment, runtime dependencies only)")
    probe_path = ROOT / "research" / "refresh-2026-09-25" / "probe_pin_6797f6e.json"
    probe = json.loads(probe_path.read_text())
    vend = probe["path_fixtures"]["detour"]["robot_sf_vendored_socnavbench_copy"]["path_length_ratio"]
    define("VendoredDetourRatio", vend, f"{vend:.6f}", probe_path, "path_fixtures.detour.robot_sf_vendored_socnavbench_copy.path_length_ratio")
    log_path = ROOT / "research" / "search-update-log.csv"
    log = pd.read_csv(log_path)
    failed = (log["excluded_summary"].astype(str).str.contains("request failed")
              | log["result_count"].astype(str).str.contains("rate_limited|error"))
    probes = log["query"].astype(str).str.contains("connectivity probe")
    successful = int((~(failed | probes)).sum())
    define("SearchQueries", successful, str(successful), log_path,
           "rows whose request succeeded (excludes failed requests and connectivity probes)")
    define("SearchRequestsLogged", len(log), str(len(log)), log_path, "all logged requests")

    # --- Optional E2 (recorded motion, experiments/e2-v1.yaml) ---------------
    e2_manifest_path = ROOT / "results" / "e2-v1" / "manifest.json"
    if e2_manifest_path.exists():
        e2m = json.loads(e2_manifest_path.read_text())
        define("EtwoWindows", e2m["windows"], str(e2m["windows"]), e2_manifest_path, "windows")
        define("EtwoRecordings", e2m["recordings"], str(e2m["recordings"]), e2_manifest_path, "recordings")
        define("EtwoDays", e2m["days"], str(e2m["days"]), e2_manifest_path, "days")
        centre_min = e2m["windows"] - e2m["windows_centre_not_minimum"]
        define("EtwoCentreIsMin", centre_min, str(centre_min), e2_manifest_path,
               "windows - windows_centre_not_minimum (windows whose centre sample is the clean window minimum)")
        define("EtwoRows", e2m["rows"], fmt_int(e2m["rows"]), e2_manifest_path, "rows")
        gate_path = ROOT / "evidence" / "e2-gate-assessment.json"
        gate = json.loads(gate_path.read_text())
        thr = gate["rules"]["minimum_detection"]["threshold_m"]
        define("EtwoGateDistance", thr, f"{thr:g}", gate_path, "rules.minimum_detection.threshold_m")
        e2s_path = ROOT / "results" / "e2-v1" / "summary.csv"
        e2s = pd.read_csv(e2s_path, float_precision="round_trip")
        for rate, label in ((2.5, "TwoFive"), (100.0, "Hundred")):
            row = one(e2s, evaluation="snb_jerk", rate_hz=rate, sigma=0.0, process="none")
            define(f"EtwoJerkRecorded{label}", row["median_recorded_value"], f"{row['median_recorded_value']:.2f}" if rate < 50 else
                   f"{row['median_recorded_value']:.0f}", e2s_path, f"snb_jerk {rate} Hz sigma=0; median_recorded_value")
            row = one(e2s, evaluation="ref_centre_sampled", rate_hz=rate, sigma=0.05, process="iid")
            define(f"EtwoCentreBias{label}", row["mean_window_bias"] * 100, f"{row['mean_window_bias'] * 100:.1f}", e2s_path,
                   f"ref_centre_sampled {rate} Hz sigma=0.05 iid; mean_window_bias (cm)")
            define(f"EtwoCentreBias{label}Lo", row["mean_bias_lo"] * 100, f"{row['mean_bias_lo'] * 100:.1f}", e2s_path,
                   "same row; mean_bias_lo (cm)")
            define(f"EtwoCentreBias{label}Hi", row["mean_bias_hi"] * 100, f"{row['mean_bias_hi'] * 100:.1f}", e2s_path,
                   "same row; mean_bias_hi (cm)")
            # Magnitudes for "lowered by X cm (interval A to B)": X = -bias, A = -hi, B = -lo.
            define(f"EtwoCentreDrop{label}", -row["mean_window_bias"] * 100, f"{-row['mean_window_bias'] * 100:.1f}",
                   e2s_path, "same row; -mean_window_bias (cm), reduction in measured centre distance")
            define(f"EtwoCentreDrop{label}Lo", -row["mean_bias_hi"] * 100, f"{-row['mean_bias_hi'] * 100:.1f}", e2s_path,
                   "same row; -mean_bias_hi (cm)")
            define(f"EtwoCentreDrop{label}Hi", -row["mean_bias_lo"] * 100, f"{-row['mean_bias_lo'] * 100:.1f}", e2s_path,
                   "same row; -mean_bias_lo (cm)")
        e2_window = e2m["window_duration_s"]
        define("EtwoWindowSeconds", e2_window, f"{e2_window:g}", e2_manifest_path,
               "window_duration_s (801 native 100 Hz frames, both endpoints; experiments/e2-v1.yaml windows.window)")
        row = one(e2s, evaluation="snb_jerk", rate_hz=100.0, sigma=0.05, process="iid")
        define("EtwoJerkBiasHundred", row["mean_window_bias"], f"{row['mean_window_bias']:.2e}".replace("e+0", "\\times10^{")
               .replace("e+", "\\times10^{") + "}", e2s_path, "snb_jerk 100 Hz sigma=0.05 iid; mean_window_bias")

    # --- core-v2: E0 across six benchmarks, E4 and E4-R ---------------------------
    v2 = ROOT / "results" / "core-v2"
    bench_path = v2 / "e0" / "benchmarks.csv"
    if bench_path.exists():
        bench = pd.read_csv(bench_path)
        define("BenchCount", len(bench), str(len(bench)), bench_path, "rows (benchmarks)")
        define("ProfileCount", int(bench["profiles"].sum()), str(int(bench["profiles"].sum())), bench_path, "sum(profiles)")
        define("FixturesAll", int(bench["advertised_fixtures"].sum()), fmt_int(bench["advertised_fixtures"].sum()),
               bench_path, "sum(advertised_fixtures)")
        report_path = v2 / "e0" / "report.json"
        report = json.loads(report_path.read_text())
        tests = sum(m["tests_run"] for m in report["modules"].values() if m.get("present"))
        define("ConformanceTestsAll", tests, str(tests), report_path, "sum of tests_run over conformance modules")
    e4_path = v2 / "e4" / "manifest.json"
    if e4_path.exists():
        e4m = json.loads(e4_path.read_text())
        define("EfourCases", e4m["rows"], fmt_int(e4m["rows"]), e4_path, "rows (clean + noisy cases)")
        define("EfourEncounters", e4m["summary"]["clean_encounters"], fmt_int(e4m["summary"]["clean_encounters"]), e4_path,
               "summary.clean_encounters")
        pct = 100 * e4m["summary"]["intrusion_disagreements_clean"] / e4m["summary"]["clean_encounters"]
        define("EfourIntrusionDisagreePct", pct, f"{pct:.0f}", e4_path,
               "100 x intrusion_disagreements_clean / clean_encounters")
        define("EfourIntrusionDisagree", e4m["summary"]["intrusion_disagreements_clean"],
               fmt_int(e4m["summary"]["intrusion_disagreements_clean"]), e4_path, "summary.intrusion_disagreements_clean")
        pct = 100 * e4m["summary"]["collision_disagreements_clean"] / e4m["summary"]["clean_encounters"]
        define("EfourCollisionDisagreePct", pct, f"{pct:.0f}", e4_path,
               "100 x collision_disagreements_clean / clean_encounters")
        fig4_manifest_path = ROOT / "paper" / "figures" / "fig4_e4_manifest.json"
        shown_rate = json.loads(fig4_manifest_path.read_text())["shown_rate_hz"]
        define("EfourShownRate", shown_rate, f"{shown_rate:g}", fig4_manifest_path, "shown_rate_hz")
        thr_path = ROOT / "paper" / "figures" / "fig4_e4_verdicts_thresholds.csv"
        thr = pd.read_csv(thr_path, float_precision="round_trip").set_index("key")
        names = {"srpb_violation": "Srpb", "crowdnav_danger": "Crowdnav", "igibson_violation": "Igibson",
                 "crowdnav_pp_intrusion": "CrowdnavPP", "hunav_intimate": "HunavIntimate", "hunav_personal": "HunavPersonal",
                 "crowdnav_collision": "CrowdnavColl", "igibson_collision": "IgibsonColl", "hunav_collision": "HunavColl",
                 "crowdnav_pp_collision": "CrowdnavPPColl"}
        for key, name in names.items():
            if key in thr.index and pd.notna(thr.loc[key, "any_kind_rate_largest_centre_m"]):
                value = float(thr.loc[key, "any_kind_rate_largest_centre_m"])
                define(f"Efour{name}Max", value, f"{value:.2f}", thr_path,
                       f"{key}: largest true centre distance reported, any encounter kind and rate (clean)")
            if key in thr.index and pd.notna(thr.loc[key, "opposing_10hz_largest_centre_m"]):
                value = float(thr.loc[key, "opposing_10hz_largest_centre_m"])
                define(f"Efour{name}Opp", value, f"{value:.2f}", thr_path,
                       f"{key}: largest true centre distance reported, opposing pass at 10 Hz (clean)")
        intr = thr[thr["kind"] == "intrusion"]["any_kind_rate_largest_centre_m"].dropna()
        define("EfourIntrusionMax", float(intr.max()), f"{intr.max():.2f}", thr_path, "max over intrusion rules")
        define("EfourIntrusionMin", float(intr.min()), f"{intr.min():.2f}", thr_path, "min over intrusion rules")
        status = e4m["status_counts"].get("crowdnav_pp_intrusion", {})
        define("EfourCrowdnavPPUnsupported", int(status.get("unsupported", 0)), fmt_int(status.get("unsupported", 0)),
               e4_path, "status_counts.crowdnav_pp_intrusion.unsupported")
    e4r_path = v2 / "e4r" / "e4r_verdict_counts.csv"
    if e4r_path.exists():
        e4r = pd.read_csv(e4r_path)
        shown_rate = json.loads((ROOT / "paper" / "figures" / "fig4_e4_manifest.json").read_text())["shown_rate_hz"]
        at10 = e4r[e4r["rate_hz"] == shown_rate].set_index("evaluation")
        for key, name in (("srpb_violation", "Srpb"), ("hunav_personal", "HunavPersonal"), ("hunav_intimate", "HunavIntimate"),
                          ("crowdnav_danger", "Crowdnav"), ("igibson_violation", "Igibson"),
                          ("crowdnav_pp_intrusion", "CrowdnavPP")):
            if key in at10.index:
                value = int(at10.loc[key, "n_verdict"])
                define(f"EfourR{name}", value, str(value), e4r_path, f"{key} at 10 Hz; n_verdict of 39 windows")
        dis_path = v2 / "e4r" / "e4r_disagreement.csv"
        dis = pd.read_csv(dis_path).set_index("rate_hz")
        value = int(dis.loc[shown_rate, "intrusion_disagree"])
        define("EfourRDisagree", value, str(value), dis_path, f"intrusion_disagree at {shown_rate:g} Hz (windows)")

    # --- core-v2 declared secondary checks, survey and search records ---------------------------------
    secondary_macros(v2)

    # --- Frozen protocol parameters (specification values, traced to the protocol file) ---
    import yaml

    proto_path = ROOT / "experiments" / "core-v1.yaml"
    proto = yaml.safe_load(proto_path.read_text())
    rates = proto["sampling"]["rates_hz"]
    define("ProtoRates", rates, ", ".join(f"{r:g}" for r in rates), proto_path, "sampling.rates_hz")
    define("ProtoRateMin", rates[0], f"{rates[0]:g}", proto_path, "sampling.rates_hz[0]")
    define("ProtoRateMax", rates[-1], f"{rates[-1]:g}", proto_path, "sampling.rates_hz[-1]")
    sig = proto["position_branch"]["sigma_m_per_axis"]
    define("ProtoSigmas", sig, ", ".join(f"{s:g}" for s in sig), proto_path, "position_branch.sigma_m_per_axis")
    define("ProtoSigmaShown", sig[2], f"{sig[2]:g}", proto_path, "position_branch.sigma_m_per_axis[2] (figure level)")
    taus = [p_["tau_s"] for p_ in proto["position_branch"]["processes"] if p_["kind"] == "exponential"]
    define("ProtoTaus", taus, " and ".join(f"{x:g}" for x in taus), proto_path, "position_branch.processes[].tau_s")
    trials = proto["trials"]["main_id_stop_inclusive"] - proto["trials"]["main_id_start"] + 1
    define("ProtoTrials", trials, str(trials), proto_path, "trials main id range")
    define("ProtoWindow", proto["sampling"]["window_duration_s"], f"{proto['sampling']['window_duration_s']:g}", proto_path,
           "sampling.window_duration_s")
    define("ProtoThreshold", proto["decision_demo"]["threshold_m"], f"{proto['decision_demo']['threshold_m']:.2f}", proto_path,
           "decision_demo.threshold_m")
    define("ProtoTolerance", proto["decision_demo"]["boundary_tolerance_m"], "10^{-9}", proto_path,
           "decision_demo.boundary_tolerance_m")
    define("ProtoRadius", proto["geometry"]["radius_m"], f"{proto['geometry']['radius_m']:.2f}", proto_path, "geometry.radius_m")
    # E4 settings come from the protocol that produced E4 (core-v2), not from core-v1.
    v2_path = ROOT / "experiments" / "core-v2.yaml"
    v2p = yaml.safe_load(v2_path.read_text())
    noisy = v2p["verdicts"]["noisy"]
    e4_trials = int(noisy["trials"]["stop_inclusive"]) - int(noisy["trials"]["start"]) + 1
    define("EfourTrials", e4_trials, str(e4_trials), v2_path, "verdicts.noisy.trials range")
    define("EfourSigma", noisy["sigma_m_per_axis"], f"{noisy['sigma_m_per_axis']:g}", v2_path, "verdicts.noisy.sigma_m_per_axis")
    define("EfourRateMin", noisy["rates_hz"][0], f"{noisy['rates_hz'][0]:g}", v2_path, "verdicts.noisy.rates_hz[0]")
    define("EfourRateMax", noisy["rates_hz"][-1], f"{noisy['rates_hz'][-1]:g}", v2_path, "verdicts.noisy.rates_hz[-1]")
    define("EfourRadius", v2p["verdicts"]["radius_m"], f"{v2p['verdicts']['radius_m']:.2f}", v2_path, "verdicts.radius_m")
    real_radius = float(str(v2p["verdicts_real"]["radius_m_assumed"]).split()[0])
    define("EfourRRadius", real_radius, f"{real_radius:.2f}", v2_path, "verdicts_real.radius_m_assumed")
    cl = proto["decision_demo"]["analytic_clearances_m"]
    define("ProtoClearLow", cl[0], f"{cl[0]:.2f}", proto_path, "decision_demo.analytic_clearances_m[0]")
    define("ProtoClearMid", cl[1], f"{cl[1]:.2f}", proto_path, "decision_demo.analytic_clearances_m[1]")
    from socnav_metrology.experiments.scenarios import POSITION_SCENARIOS, RADIUS_M

    e1_clearances = {round(s_.analytic_min_centre_distance_m - 2 * RADIUS_M, 12) for s_ in POSITION_SCENARIOS.values()}
    if len(e1_clearances) != 1:
        raise ValueError(f"E1 scenarios do not share one true clearance: {e1_clearances}")
    e1_clear = e1_clearances.pop()
    define("EoneTrueClearance", e1_clear, f"{e1_clear:.2f}", ROOT / "src/socnav_metrology/experiments/scenarios.py",
           "P01-P05 analytic_min_centre_distance_m - 2 x RADIUS_M (all equal)")
    define("ProtoClearHigh", cl[2], f"{cl[2]:.2f}", proto_path, "decision_demo.analytic_clearances_m[2]")
    define("ProtoSpeedSigmas", proto["scalar_speed_branch"]["sigma_mps"],
           ", ".join(f"{s:g}" for s in proto["scalar_speed_branch"]["sigma_mps"]), proto_path, "scalar_speed_branch.sigma_mps")
    define("ProtoPhysicalArcJerk", proto["generators"]["P05"]["physical_jerk_magnitude_mps3"],
           f"{proto['generators']['P05']['physical_jerk_magnitude_mps3']:g}", proto_path,
           "generators.P05.physical_jerk_magnitude_mps3")

    out = ROOT / "paper" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by scripts/paper_numbers.py from saved evidence. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{name}}}{{{text}}}" if name in TEXT_MODE else
              f"\\newcommand{{\\{name}}}{{\\ensuremath{{{text}}}}}" for name, text in sorted(MACROS.items())]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "numbers-trace.json").write_text(json.dumps(TRACE, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(MACROS)} macros")
    return 0


if __name__ == "__main__":
    sys.exit(main())
