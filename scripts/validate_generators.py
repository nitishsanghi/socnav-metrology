#!/usr/bin/env python3
"""Validate the core-v1 observation-error generators with independent seeds.

Design declared before this script was first run: validation master seeds 7001 (position
branch streams) and 7002 (scalar-speed branch streams), M = 4000 realizations,
pass iff every moment check has |z| <= 4 against its Monte Carlo standard error.
The study master seed 20260925 is never used for these statistical checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.experiments import noise  # noqa: E402
from socnav_metrology.experiments.protocol import load_protocol  # noqa: E402
from socnav_metrology.experiments.runner import run_scenario_trial  # noqa: E402

POSITION_SEED = 7001
SPEED_SEED = 7002
M = 4000
Z_LIMIT = 4.0
PROCESSES = ["iid", "exp_tau0.2", "exp_tau1"]
STEPS_NS = [400_000_000, 200_000_000, 100_000_000, 50_000_000, 40_000_000, 20_000_000, 10_000_000]


def realizations(master_seed: int, branch_code: int, process: str, agent_code: int, n_axes: int) -> np.ndarray:
    return np.stack([
        noise.unit_process(branch_code, 1 if branch_code == 1 else 101, trial, process, agent_code, n_axes,
                           master_seed=master_seed)
        for trial in range(M)
    ])  # (M, 801, n_axes)


def rho_at(process: str, h: float) -> float:
    tau = noise.PROCESS_TAU_S[process]
    return 0.0 if tau is None else math.exp(-h / tau)


def check(name: str, estimate: float, expected: float, se: float, **meta: object) -> dict[str, object]:
    z = (estimate - expected) / se
    return {"check": name, "estimate": estimate, "expected": expected, "mc_se": se, "z": z,
            "pass": bool(abs(z) <= Z_LIMIT), **meta}


def difference(errors: np.ndarray, order: int, stride: int, start: int) -> np.ndarray:
    """k-th forward difference of the rate-selected samples beginning at base index ``start``."""

    idx = start + stride * np.arange(order + 1)
    coefficients = {1: [-1, 1], 2: [1, -2, 1], 3: [-1, 3, -3, 1]}[order]
    return sum(c * errors[:, i] for c, i in zip(coefficients, idx, strict=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "e1-001-generator-validation.json")
    args = parser.parse_args()
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    checks: list[dict[str, object]] = []

    for process in PROCESSES:
        robot = realizations(POSITION_SEED, 1, process, 0, 2)
        person = realizations(POSITION_SEED, 1, process, 1, 2)
        x = robot[:, :, 0]
        # Stationary mean and variance at start, one step, middle and end of the base grid.
        for k in (0, 1, 400, 800):
            checks.append(check("mean", float(np.mean(x[:, k])), 0.0, 1 / math.sqrt(M), process=process, index=k))
            checks.append(check("variance", float(np.mean(x[:, k] ** 2)), 1.0, math.sqrt(2 / M), process=process,
                                index=k))
        # Temporal correlation at the actual interval of every rate.
        for step in STEPS_NS:
            h = step / 1e9
            stride = step // noise.BASE_STEP_NS
            r = rho_at(process, h)
            for start in (0, 400 - stride):
                estimate = float(np.mean(x[:, start] * x[:, start + stride]))
                checks.append(check("lag_correlation", estimate, r, math.sqrt((1 + r * r) / M), process=process,
                                    rate_hz=1 / h, start=start))
            # Finite-difference variance polynomials (unit sigma), per axis.
            for order in (1, 2, 3):
                if stride * order > 800:
                    continue
                d = difference(x, order, stride, 0) / h**order
                expected = noise.predicted_difference_variance(order, 1.0, r, h)
                checks.append(check(f"difference_variance_order{order}", float(np.mean(d**2)), expected,
                                    math.sqrt(2 / M) * expected, process=process, rate_hz=1 / h))
        # Cross-axis and cross-agent independence.
        for k in (0, 400):
            checks.append(check("cross_axis_correlation", float(np.mean(robot[:, k, 0] * robot[:, k, 1])), 0.0,
                                1 / math.sqrt(M), process=process, index=k))
            checks.append(check("cross_agent_correlation", float(np.mean(robot[:, k, 0] * person[:, k, 0])), 0.0,
                                1 / math.sqrt(M), process=process, index=k))
        # Scalar-speed branch: HuNav signed term Δs/h^2 variance sigma^2 (2 - 2 rho)/h^4.
        speed = realizations(SPEED_SEED, 2, process, 0, 1)[:, :, 0]
        for step in STEPS_NS:
            h = step / 1e9
            stride = step // noise.BASE_STEP_NS
            r = rho_at(process, h)
            term = (speed[:, stride] - speed[:, 0]) / h**2
            expected = (2 - 2 * r) / h**4
            checks.append(check("hunav_signed_term_variance", float(np.mean(term**2)), expected,
                                math.sqrt(2 / M) * expected, process=process, rate_hz=1 / h))
        checks.append(check("speed_variance", float(np.mean(speed[:, 400] ** 2)), 1.0, math.sqrt(2 / M),
                            process=process, index=400))

    # Deterministic checks with the study generators.
    deterministic: dict[str, bool] = {}
    a = noise.unit_process(1, 3, 17, "exp_tau1", 0, 2)
    b = noise.unit_process(1, 3, 17, "exp_tau1", 0, 2)
    deterministic["seed_replay_bitwise"] = bool(np.array_equal(a, b))
    deterministic["distinct_trials_differ"] = not np.array_equal(a, noise.unit_process(1, 3, 18, "exp_tau1", 0, 2))
    deterministic["distinct_agents_differ"] = not np.array_equal(a, noise.unit_process(1, 3, 17, "exp_tau1", 1, 2))
    deterministic["validation_seed_differs_from_study_seed"] = not np.array_equal(
        a, noise.unit_process(1, 3, 17, "exp_tau1", 0, 2, master_seed=POSITION_SEED))
    deterministic["phase_replay"] = noise.phase_ns(4, 55) == noise.phase_ns(4, 55)

    config = load_protocol(ROOT / "experiments" / "core-v1.yaml")
    identity: dict[str, object] = {}
    for stage, scenario_id in (("e1-position", "P05"), ("e1-velocity", "V02"), ("e3", "D080")):
        result = run_scenario_trial(config, stage, scenario_id, 10_000, trace_trial=-1)
        rows = result["rows"]
        zero = [r for r in rows if r["sigma"] == 0.0]
        errors = [v for r in zero for k, v in r.items() if k.endswith("__obs_error")]
        phases = {r["phase_ns"] for r in rows}
        counts_ok = all(r["n_samples"] == 8_000_000_000 // r["step_ns"] + 1 and
                        r["last_ns"] - r["first_ns"] == 8_000_000_000 for r in rows)
        identity[stage] = {
            "scenario": scenario_id,
            "zero_noise_rows": len(zero),
            "zero_noise_errors_all_exactly_zero": all(e == 0.0 for e in errors) and len(errors) > 0,
            "single_shared_phase": len(phases) == 1,
            "sample_counts_and_durations_exact": counts_ok,
            "rows": len(rows),
            "failures": len(result["failures"]),
        }
        deterministic[f"{stage}_zero_noise_identity"] = identity[stage]["zero_noise_errors_all_exactly_zero"]
        deterministic[f"{stage}_pairing_shared_phase"] = identity[stage]["single_shared_phase"]
        deterministic[f"{stage}_exact_counts_durations"] = counts_ok

    failed = [c for c in checks if not c["pass"]]
    report = {
        "schema_version": 1,
        "task": "generator validation",
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_s": round(time.perf_counter() - started, 2),
        "command": "python scripts/validate_generators.py",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "noise_module_sha256": hashlib.sha256((ROOT / "src/socnav_metrology/experiments/noise.py").read_bytes()).hexdigest(),
        "package_version": __version__,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "design": {"validation_master_seeds": {"position": POSITION_SEED, "scalar_speed": SPEED_SEED},
                   "realizations": M, "z_limit": Z_LIMIT, "study_seed_used_for_statistics": False},
        "n_checks": len(checks),
        "n_failed": len(failed),
        "max_abs_z": max(abs(c["z"]) for c in checks),
        "failed_checks": failed,
        "checks": checks,
        "deterministic_checks": deterministic,
        "zero_noise_and_pairing": identity,
        "result": "pass" if not failed and all(deterministic.values()) else "fail",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"result": report["result"], "n_checks": len(checks), "n_failed": len(failed),
                      "max_abs_z": report["max_abs_z"], "deterministic": deterministic,
                      "runtime_s": report["runtime_s"]}, indent=1))
    return 0 if report["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
