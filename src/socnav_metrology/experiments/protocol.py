"""Load, validate and enumerate protocol core-v1.

Validation is semantic: counts, grids, codes and evaluations are recomputed
from their factors and compared with the frozen plan's declared values.
Declared totals are never edited to match an implementation.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..registry import get_profile
from . import noise
from .scenarios import DECISION_SCENARIOS, POSITION_SCENARIOS, RADIUS_M, SPEED_SCENARIOS

# Values frozen in the study design; the YAML must agree with these.
V6 = {
    "rates_hz": [2.5, 5, 10, 20, 25, 50, 100],
    "intervals_ns": [400_000_000, 200_000_000, 100_000_000, 50_000_000, 40_000_000, 20_000_000, 10_000_000],
    "sample_counts": [21, 41, 81, 161, 201, 401, 801],
    "position": {"scenario_codes": {"P01": 1, "P02": 2, "P03": 3, "P04": 4, "P05": 5},
                 "sigma": [0.0, 0.02, 0.05, 0.10], "nominal": 42_000, "unique": 35_000},
    "scalar_speed": {"scenario_codes": {"V01": 101, "V02": 102, "V03": 103},
                     "sigma": [0.0, 0.02, 0.05, 0.10], "nominal": 25_200, "unique": 21_000},
    "decision": {"scenario_code": 201, "separations": [0.75, 0.80, 0.85], "clearances": [0.15, 0.20, 0.25],
                 "sigma": [0.0, 0.05], "nominal": 12_600, "unique": 8_400, "threshold": 0.20, "tolerance": 1e-9},
    "totals": {"nominal": 79_800, "unique": 64_400},
    "processes": [(1, "iid", None), (2, "exponential", 0.2), (3, "exponential", 1.0)],
    "pilot_ids": list(range(10_000, 10_010)),
}
PROCESS_NAMES = {1: "iid", 2: "exp_tau0.2", 3: "exp_tau1"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Case:
    """One unique condition-realization (after zero-noise deduplication)."""

    branch: str  # position | scalar_speed | decision
    scenario_id: str
    rng_scenario_code: int
    rate_index: int
    sigma: float
    process: str  # iid | exp_tau0.2 | exp_tau1 | none (sigma = 0)
    trial_id: int

    @property
    def nominal_weight(self) -> int:
        """Number of nominal process labels represented by this unique case."""

        return 3 if self.sigma == 0.0 else 1


def process_codes(block: Mapping[str, Any]) -> list[int]:
    """Process codes of a branch as declared in the protocol (dict entries or bare codes)."""

    return [int(p["code"]) if isinstance(p, Mapping) else int(p) for p in block["processes"]]


def _branch_cases(branch: str, scenarios: list[tuple[str, int]], sigmas: list[float], rates: int,
                  trial_ids: list[int], processes: list[int]) -> Iterator[Case]:
    for (scenario_id, code), rate_index, trial in itertools.product(scenarios, range(rates), trial_ids):
        for sigma in sigmas:
            if sigma == 0.0:
                yield Case(branch, scenario_id, code, rate_index, 0.0, "none", trial)
            else:
                for process_code in processes:
                    yield Case(branch, scenario_id, code, rate_index, float(sigma), PROCESS_NAMES[process_code], trial)


def enumerate_cases(config: Mapping[str, Any], stage: str, *, pilot: bool = False) -> list[Case]:
    trials = config["trials"]
    trial_ids = list(trials["pilot_ids"]) if pilot else list(range(trials["main_id_start"],
                                                                     trials["main_id_stop_inclusive"] + 1))
    rates = len(config["sampling"]["rates_hz"])
    if stage == "e1-position":
        branch = config["position_branch"]
        scenarios = [(s, branch["scenario_codes"][s]) for s in branch["scenarios"]]
        return list(_branch_cases("position", scenarios, branch["sigma_m_per_axis"], rates, trial_ids,
                                  process_codes(branch)))
    if stage == "e1-velocity":
        branch = config["scalar_speed_branch"]
        scenarios = [(s, branch["scenario_codes"][s]) for s in branch["scenarios"]]
        return list(_branch_cases("scalar_speed", scenarios, branch["sigma_mps"], rates, trial_ids,
                                  process_codes(branch)))
    if stage == "e3":
        demo = config["decision_demo"]
        scenarios = [(case, demo["scenario_code"]) for case in demo["cases"]]
        return list(_branch_cases("decision", scenarios, demo["sigma_m_per_axis"], rates, trial_ids,
                                  process_codes(demo)))
    raise ValueError(f"unknown stage {stage!r}")


def count_cases(cases: list[Case]) -> dict[str, int]:
    return {"unique": len(cases), "nominal": sum(case.nominal_weight for case in cases)}


def validate_protocol(config: Mapping[str, Any], *, root: Path | None = None,
                      schema_path: Path | None = None) -> list[str]:
    """Return a list of validation errors (empty when the protocol is valid)."""

    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    if schema_path is not None:
        try:
            import json

            import jsonschema

            jsonschema.validate(config, json.loads(Path(schema_path).read_text(encoding="utf-8")))
        except ImportError:
            errors.append("jsonschema is not installed; schema validation was not performed")
        except Exception as exc:  # jsonschema.ValidationError
            errors.append(f"schema: {exc.__class__.__name__}: {str(exc).splitlines()[0]}")

    check(config.get("protocol_id") == "core-v1", "protocol_id must be core-v1")
    check(config.get("master_seed") == noise.MASTER_SEED, "master seed must be 20260925")

    sampling = config["sampling"]
    check(sampling["rates_hz"] == V6["rates_hz"], "rates differ from the frozen design")
    check(sampling["intervals_ns"] == V6["intervals_ns"], "intervals differ from the frozen design")
    check(sampling["sample_counts"] == V6["sample_counts"], "sample counts differ from the frozen design")
    for rate, step, count in zip(sampling["rates_hz"], sampling["intervals_ns"], sampling["sample_counts"], strict=True):
        check(round(1e9 / rate) == step, f"interval for {rate} Hz is not 1e9/rate")
        check(sampling["window_duration_ns"] % step == 0 and sampling["window_duration_ns"] // step + 1 == count,
              f"sample count for {rate} Hz does not include both endpoints of the 8 s window")
        check(step % noise.BASE_STEP_NS == 0, f"{rate} Hz is not a subset of the 100 Hz base grid")
    check(sampling["phase_ns_inclusive"] == [0, noise.PHASE_HIGH_EXCLUSIVE_NS - 1], "phase range differs from v6")
    check(sampling["base_grid_samples"] == noise.BASE_SAMPLES, "base grid must have 801 samples")
    check(sampling.get("base_grid_step_ns") == noise.BASE_STEP_NS, "base grid step must be 10 ms (the code constant)")
    check(config["trials"]["pilot_ids"] == V6["pilot_ids"], "pilot IDs must be 10000-10009")
    check(config["geometry"]["radius_m"] == 0.30, "core footprint radius must be 0.30 m")

    for key, scenarios, spec, sigma_key in (
        ("position_branch", POSITION_SCENARIOS, V6["position"], "sigma_m_per_axis"),
        ("scalar_speed_branch", SPEED_SCENARIOS, V6["scalar_speed"], "sigma_mps"),
    ):
        branch = config[key]
        check(branch["scenario_codes"] == spec["scenario_codes"], f"{key} scenario codes differ from v6")
        check(branch[sigma_key] == spec["sigma"], f"{key} sigma grid differs from v6")
        check([(p["code"], p["kind"], p.get("tau_s")) for p in branch["processes"]] == V6["processes"],
              f"{key} processes differ from v6")
        check(branch["nominal_realizations"] == spec["nominal"], f"{key} nominal count differs from v6")
        check(branch["unique_realizations_after_zero_noise_deduplication"] == spec["unique"],
              f"{key} unique count differs from v6")
        for scenario_id, code in branch["scenario_codes"].items():
            check(scenarios[scenario_id].scenario_code == code, f"generator code mismatch for {scenario_id}")

    # Fields the runner does not read from the file must still agree with the code constants.
    check(config["position_branch"].get("branch_code") == noise.BRANCH_CODES["position"],
          "position branch code must equal the code constant (1)")
    check(config["scalar_speed_branch"].get("branch_code") == noise.BRANCH_CODES["scalar_speed"],
          "scalar-speed branch code must equal the code constant (2)")
    demo = config["decision_demo"]
    spec = V6["decision"]
    check(demo.get("branch_code") == noise.BRANCH_CODES["position"], "decision branch code must be the position code (1)")
    check(process_codes(demo) == [1, 2, 3], "decision processes must be [1, 2, 3] as in v6")
    check(list(demo.get("radii_m", [])) == [RADIUS_M, RADIUS_M], "decision radii must equal the core footprint radius")
    check(demo["scenario_code"] == spec["scenario_code"], "decision RNG group must be 201")
    check(demo["centre_separations_m"] == spec["separations"], "decision separations differ from v6")
    check(demo["analytic_clearances_m"] == spec["clearances"], "decision clearances differ from v6")
    check(demo["sigma_m_per_axis"] == spec["sigma"], "decision sigma grid differs from v6")
    check(demo["threshold_m"] == spec["threshold"] and demo["boundary_tolerance_m"] == spec["tolerance"],
          "decision threshold or tolerance differs from v6")
    for case_id, separation, clearance in zip(demo["cases"], spec["separations"], spec["clearances"], strict=True):
        scenario = DECISION_SCENARIOS[case_id]
        check(abs(scenario.analytic_min_centre_distance_m - separation) < 1e-12, f"{case_id} separation mismatch")
        check(abs(separation - 0.60 - clearance) < 1e-12, f"{case_id} clearance mismatch")

    # Evaluations: every profile exists, is faithful or a project reference, and params resolve.
    for key in ("position_branch", "scalar_speed_branch", "decision_demo"):
        keys = [e["key"] for e in config[key]["evaluations"]]
        check(len(keys) == len(set(keys)), f"{key} evaluation keys must be unique")
        for evaluation in config[key]["evaluations"]:
            try:
                profile = get_profile(evaluation["profile"])
            except KeyError:
                errors.append(f"{key}: unknown profile {evaluation['profile']}")
                continue
            check(profile.conformance_status in {"faithful", "project_reference"},
                  f"{key}: {profile.profile_id} is {profile.conformance_status}, not faithful or a project reference")
            declared = profile.raw.get("parameters") or {}
            for name, value in evaluation["params"].items():
                check(name in declared and value in declared[name].get("allowed", [value]),
                      f"{key}: invalid parameter {name}={value!r} for {profile.profile_id}")

    # Dry-run enumeration must reproduce every declared count.
    totals = {"nominal": 0, "unique": 0}
    for stage, declared in (("e1-position", V6["position"]), ("e1-velocity", V6["scalar_speed"]),
                            ("e3", V6["decision"])):
        counts = count_cases(enumerate_cases(config, stage))
        check(counts == {"nominal": declared["nominal"], "unique": declared["unique"]},
              f"{stage} enumeration {counts} differs from declared {declared['nominal']}/{declared['unique']}")
        totals["nominal"] += counts["nominal"]
        totals["unique"] += counts["unique"]
    check(totals == V6["totals"], f"core totals {totals} differ from 79800/64400")
    check(config["core_totals"] == {"nominal_realizations": 79_800,
                                    "unique_realizations_after_zero_noise_deduplication": 64_400,
                                    "excludes": config["core_totals"].get("excludes")},
          "declared core totals differ from 79800/64400")
    check(config["optional_e2"]["admitted"] is False or config["optional_e2"].get("admission_evidence"),
          "E2 cannot be admitted without admission evidence")
    return errors


def dry_run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Counts per stage for main and pilot trials, without computing metrics."""

    report: dict[str, Any] = {}
    for stage in ("e1-position", "e1-velocity", "e3"):
        main = enumerate_cases(config, stage)
        pilot = enumerate_cases(config, stage, pilot=True)
        report[stage] = {
            "main": count_cases(main),
            "pilot": count_cases(pilot),
            "main_trial_ids": [min(c.trial_id for c in main), max(c.trial_id for c in main)],
            "pilot_trial_ids": sorted({c.trial_id for c in pilot}),
        }
    report["core_totals_main"] = {
        "nominal": sum(report[s]["main"]["nominal"] for s in ("e1-position", "e1-velocity", "e3")),
        "unique": sum(report[s]["main"]["unique"] for s in ("e1-position", "e1-velocity", "e3")),
    }
    return report
