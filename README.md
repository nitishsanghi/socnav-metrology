# socnav-metrology

`socnav-metrology` audits explicitly versioned social-navigation metric
implementations. It reproduces selected metric functions from six benchmarks
(HuNavSim, SocNavBench, CrowdNav, CrowdNav++, iGibson Social Nav and SRPB) at
pinned revisions as executable contracts, reports what each one actually computes
(input channel, definition and thresholds, reference point, time source, native output, aggregation), replays declared
observation changes (logging rate, position error, supplied-speed error, clock offset between logs) through
the same contract on fixed motion, and compares the benchmarks' intrusion and
collision verdicts on the same encounter.

It is the code artifact for the HRI 2027 Code short contribution *Same Metric,
Different Number: Auditing Social-Navigation Metric Implementations*
(doi:[10.1145/3833868.3874652](https://doi.org/10.1145/3833868.3874652)); see section 7 for how to cite it.

> Scope: selected implementations at pinned revisions, under the specified
> observation models. The tool audits how metrics are computed; it does not
> validate them as measures of comfort, safety or legibility.

## 1. System requirements

| Item | Requirement | Tested |
|---|---|---|
| Operating system | Any OS with CPython (pure-Python wheel) | Ubuntu 24.04.5 LTS (Linux x86_64) |
| Python | 3.11 or newer | 3.11.16 (clean venv) and 3.12.3 |
| Runtime dependencies | NumPy >= 1.26, PyYAML >= 6.0 | NumPy 2.4.6, PyYAML 6.0.3 (`constraints-release.txt`) |
| Paper/figure reproduction (optional) | SciPy, pandas, Matplotlib, jsonschema | versions in `constraints-dev.txt` |
| Hardware | No GPU, ROS, simulator, network or dataset needed for the demo | x86_64 CPU; demo < 1 s (`evidence/release-clean-install-2026-10-02-py311.json`) |

The optional recorded-motion check (E2) needs the official THÖR-MAGNI v1.1
archive (1.1 GB, CC BY 4.0), which is not redistributed here.

**Exact reproduction across platforms.** The saved results were produced on Ubuntu
24.04 (glibc 2.39) on an x86_64 CPU without AVX-512, where they regenerate byte for
byte. Other CPUs and C libraries can change floating-point results in the last bit
(about 1e-15): NumPy and OpenBLAS switch to AVX-512 routines on CPUs that have them,
and other glibc versions can round `sin`, `cos` and `hypot` differently. This can flip
a comparison that falls exactly on a threshold, so some exact-equality tests fail and
regenerated files are not byte-identical. On a CPU with AVX-512, set

```bash
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
export OPENBLAS_CORETYPE=Haswell
```

The CI workflow runs the tests this way on Ubuntu 24.04.

## 2. Installation

Clone the repository (or unzip the archived release), open a terminal in its top folder and run every command in
this README from there. Installing downloads NumPy and PyYAML from PyPI once; after that nothing needs the network.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
# or, from the archived release, the prebuilt wheel:
python -m pip install dist/socnav_metrology-0.2.0a1-py3-none-any.whl
# research extras used for the paper (analysis, figures, schema validation):
python -m pip install -r constraints-dev.txt   # or: python -m pip install '.[paper,dev]'
```

`snm --version` should print `snm 0.2.0a1`.

## 3. Demo (under five minutes; about one second)

```bash
snm demo --output results/demo
```

Expected output (the two result paths vary):

```text
hunav.avg_overacceleration@35c2d81fc0e8:contract1
5 Hz: 4.166667
10 Hz: 9.090909
20 Hz: 19.047619
  (supplied speed s(t)=1+t over 1 s: physical jerk is 0; this is HuNav's legacy quantity)

socnavbench.path_irregularity@2724ea85ff22:contract1
path (0,0)->(2,0), 11 samples: 0.285614 rad
same path shifted +10 m in y: 1.489462 rad

hunav.minimum_distance_to_people@35c2d81fc0e8:contract1
  P01 opposing pass (core-v1 trial 0), analytic minimum clearance 0.200 m
2.5 Hz: clean 0.2025 m; with 0.05 m i.i.d. position error 0.2112 m
100 Hz: clean 0.2000 m; with 0.05 m i.i.d. position error 0.1189 m

results: results/demo/results.json
manifest: results/demo/manifest.json
```

The demo shows (1) HuNav's over-acceleration rising with logging rate on motion
whose physical jerk is zero, (2) SocNavBench's path irregularity changing when the
same path is translated, and (3) HuNav's sampled clearance on a fixed encounter
moving in opposite directions under sampling and under added position error. It
writes `results.json` (finite JSON, one result per computation) and
`manifest.json`.

## 4. Instructions for use

### 4.1 Input format

A tracks CSV with one row per agent sample and a metadata JSON:

| Column | Required | Meaning |
|---|---|---|
| `episode_id`, `agent_id`, `role` | yes | one episode per file; role `robot` (exactly one) or `human` |
| `timestamp_s` | yes | decimal seconds, parsed directly to int64 nanoseconds (round-half-even) |
| `x_m`, `y_m` | yes | 2-D position (m) |
| `yaw_rad`, `linear_vel_mps`, `vx_mps`, `vy_mps` | per profile | heading (rad), supplied scalar speed (m/s), velocity components |
| `radius_m`, `goal_x_m`, `goal_y_m`, `goal_yaw_rad` | per profile | constant per track |

Metadata `units` must declare at least `position` and `time` and be SI (`m`, `s`, `m/s`, `rad`).
Timestamps must be plain decimal numerals. Validation rejects duplicate
or non-increasing timestamps, unknown units or roles, missing required channels,
non-finite values and unsynchronised tracks. Nothing is interpolated, gap-filled
or clipped. Examples: `examples/vs1/` (HuNav speed ramp) and `examples/p01/`
(robot and person, all channels).

### 4.2 Commands

```bash
snm profiles                      # list bundled profile records and their status
snm compute --input examples/p01/tracks.csv --meta examples/p01/episode.json \
  --profiles socnavbench.path_length_ratio@2724ea85ff22:contract1,ref.path_ratio@snm:v1 \
  --output results/compute
snm audit --input examples/p01/tracks.csv --meta examples/p01/episode.json \
  --profiles hunav.avg_overacceleration@35c2d81fc0e8:contract1,socnavbench.robot_jerk@2724ea85ff22:contract1 \
  --output results/audit
# with parameters (every profile named in the params file must be requested):
snm audit --input examples/p01/tracks.csv --meta examples/p01/episode.json \
  --profiles socnavbench.path_length_ratio@2724ea85ff22:contract1,ref.path_ratio@snm:v1,ref.min_sampled@snm:v1,hunav.minimum_distance_to_people@35c2d81fc0e8:contract1 \
  --params examples/p01/params.json --output results/audit-params
```

The first `audit` prints, among its results,
`hunav.avg_overacceleration@35c2d81fc0e8:contract1 vs socnavbench.robot_jerk@2724ea85ff22:contract1: not interchangeable (differs in: quantity, input_channel, units, aggregation, time_source)`.

`audit` additionally writes `audit.json`, stating for every pair of requested
profiles in the same family whether they are interchangeable and which semantic
fields differ. `--params` takes a JSON object `{profile_id: {parameter: value}}`
(for example `goal_policy: explicit` for SocNavBench path metrics).

Exit codes: `0` all results `ok`; `2` input or configuration invalid; `3`
computation finished with `undefined`, `unsupported`, `upstream_error` or
`nonfinite_output` results; `1` internal error (status `internal_error`: an
exception in release code, as opposed to `upstream_error`, which a port raises
because the pinned upstream code raises). Every declared channel must be finite,
even one a legacy function does not read (stricter than upstream). Non-finite native elements are
emitted as `null` with their position and class in `diagnostics`; no value is
substituted.

Python API: `socnav_metrology.engine.compute(episode, profile_id, params=...)`
and `audit(...)` on the typed `Episode`/`AgentTrack` model in
`socnav_metrology.models`.

### 4.3 Profiles

`snm profiles` lists every bundled record with its status. Six benchmarks are covered, each pinned to one commit:

| Benchmark (commit, licence) | Profiles | What the records cover |
|---|---|---|
| HuNavSim (`35c2d81`, MIT) | `hunav.*` | over-acceleration (supplied speed), minimum distance to people, and the extra scores listed by `snm profiles` |
| SocNavBench (`2724ea85`, MIT) | `socnavbench.*` | robot jerk, path length ratio, path irregularity, and the extra scores listed by `snm profiles` |
| CrowdNav (`20d6780`, MIT) | `crowdnav.*` | collision, danger frequency, minimum separation in danger, success and navigation time (episode replay) |
| CrowdNav++ (`3907731`, MIT) | `crowdnav_pp.*` | episode outcome, intrusion ratio, social distance during intrusions, navigation time, path length |
| iGibson Social Nav (`c1bc8e8`, MIT) | `igibson.*` | personal-space violation steps, PSC, success, pedestrian collision |
| SRPB (`92db40f`, BSD-3) | `srpb.*` | personal-space intrusion (asymmetric Gaussian), velocity and heading-change smoothness, cumulative heading change, path length, motion efficiency, goal reached |
| project references | `ref.*@snm:v1` | jerk vector, path length and ratio, sampled and between-sample minimum distance |

`faithful` means every advertised fixture generated by executing the unmodified pinned upstream code matched the port
within tolerances declared before the comparison (exact or 1e-12). `faithful_toolchain_dependent`
(`srpb.personal_space_intrusion`) means upstream behaviour is compiler-dependent (a function without a return statement);
the port follows the values that match the upstream unit tests. Each record in `src/socnav_metrology/profiles/` lists the
source file hashes and lines, caller and reporting layer, supported domain, documented behaviour outside it, tolerances,
and (for the 0.2 benchmarks) the adapter rule that derives inputs a trajectory does not store (commanded action,
pedestrian stored velocity, episode goal and length). Contracts are function/episode level on the values supplied;
upstream float32 storage/transport is documented as a separate diagnostic. The five core-v1 upstream profiles have 80
upstream-generated parity fixtures (maximum absolute difference 0); `scripts/e0_benchmarks_report.py` reports the counts
for all benchmarks.

### 4.3.1 Notes on specific scores and replay rules

- **CrowdNav++.** The prediction step is exposed as `pred_timestep_s` (default 0.25 s, upstream's value). With the
  default, logs whose interval exceeds 0.25 s are `unsupported`, as upstream raises; the robustness check
  `experiments/core-v2-cnpp-2p5.yaml` scores 2.5 Hz logs with 0.4 s, the setting of the 2.5 Hz fixtures. The episode
  replay sets the time limit to the largest whole number of seconds that keeps every scored step's prediction window
  inside the recording, and upstream stops one second before that limit, so CrowdNav++ path
  length and navigation time cover only that part of a log. Path length therefore differs between rates on the same
  motion (E1-X); this is a consequence of the replay rule, not a CrowdNav++ finding. Episodes without people are scored
  like upstream's no-humans case.
- **CrowdNav and iGibson** are replayed at the logging interval by default; `replay_step_s` (seconds) replays at a
  native step by thinning the log when that step is a whole multiple of the interval, and returns `unsupported`
  otherwise (`experiments/core-v2-native-step.yaml`). iGibson `max_step: challenge` uses the challenge's episode length.
- **SRPB** receives person velocities differenced between neighbouring samples; `person_velocity_window_s` differences
  over a wider window instead (`experiments/core-v2-srpb-smooth.yaml`). SRPB's cumulative heading change does not
  unwrap angles (upstream behaviour): each crossing of ±π adds about 2π.
- **HuNavSim collisions** compare the two agents' speeds; derived speeds are rounded to 1e-9 m/s so that equal speeds
  stay equal. At equal speeds in different directions HuNavSim counts no collision.
- **CrowdNav danger minimum separation (E1-X2).** The E1 encounters pass at exactly CrowdNav's 0.2 m discomfort
  distance, so whether a step counts is decided by floating-point rounding; this is a property of the test design,
  not a finding about CrowdNav.
- **Non-finite summaries.** A result whose summary value is not finite has status `nonfinite_output` (the value is
  `null` with a note), never `ok`.
- **Platform.** Exact parity (atol 0) was verified on Linux x86_64 with the pinned NumPy; other platforms or BLAS
  builds may differ in the last bits for functions whose tolerance is exact. On Debian 12 (glibc 2.36) the upper
  confidence bound `share_hi` in `e4_noisy_verdict_rates.csv` differed from the Ubuntu 24.04 files by 2.2e-16 in 4 of
  5,550 rows; no count, share or number in the paper changed. SRPB's harness uses ROS message and
  helper stand-ins (versions and licences in `THIRD_PARTY_NOTICES.md` and `dev/upstream_harness/srpb/NOTES.md`).
- **Counts.** Conformance tests are reported per benchmark module, so a test shared by two modules counts twice
  (unique tests are fewer); out-of-domain cases are likewise counted per profile or per unique input. The full test
  suite count is from `python -m pytest -q tests`. Manifest field names (for example `rows`, `windows`) are the
  runners' names for the quantities the protocols describe.

### 4.3.2 Intrusion and collision rules side by side

Each benchmark's rule as its code computes it at the audited commit (default settings). "Edge" means distance between
body surfaces (centre distance minus both radii); "centre" means distance between centres. Hall's proxemic zones, for
comparison, are intimate below 0.45 m, personal 0.45-1.2 m and social 1.2-3.6 m between bodies.

| Benchmark | Its name for the rule | Threshold and reference point | Denominator of the reported score | Relation to Hall's zones |
|---|---|---|---|---|
| HuNavSim | intimate / personal / social space intrusions | edge < 0.45 m / 0.45-1.2 m / 1.2-3.6 m | percent of robot samples (samples without people included) | Hall's limits |
| CrowdNav | danger (discomfort) | edge, swept over the step with the commanded action, < 0.2 m | share of steps | inside the intimate zone |
| iGibson Social Nav | personal-space violation (PSC) | centre < 0.5 m (`orca_radius`) | fixed 500 steps | inside the intimate zone for any body radii |
| CrowdNav++ | intrusion (danger, test phase) | robot centre within robot radius + person radius of a person's predicted future positions | percent of steps | not a fixed distance to the person's current position |
| SRPB | personal-space intrusion | person-centred asymmetric Gaussian, front variance max(2 x speed, 0.5), counted above 0.5 | time-weighted mean over steps with detections | moves with the person's speed and direction |

| Benchmark | Collision rule |
|---|---|
| HuNavSim | edge < 0.02 m; who collided is decided from speeds and headings (no collision counted at equal speeds in different directions) |
| CrowdNav | swept edge distance < 0 |
| CrowdNav++ | edge < 0 |
| iGibson Social Nav | centre < 0.3 m, using the pedestrians' positions of the previous step |

### 4.4 Reproducing the paper

```bash
python -m pip install -r constraints-dev.txt && python -m pip install -e .
python scripts/reproduce_paper.py --config experiments/core-v1.yaml --stage all-core --output results/core-v1
python scripts/build_paper.py --skip-pdf     # tables, figures, number macros, paper checks
python scripts/build_paper.py                # also the PDF: needs LuaLaTeX and latexmk (TeX Live 2025 or later)
```

Stages: `e0` (conformance report), `e1-position`, `e1-velocity`, `e3` (add
`--pilot` for trial IDs 10000–10009; this repository keeps each pilot's checks and
manifest but not its per-trial data, which this flag regenerates), `analysis`, `figures`, `all-core`. The
experiment stages take a few seconds each on a multi-core CPU and are
byte-for-byte reproducible. `figures` and the paper build read saved tables only.
Every number in `paper/main.tex` is a generated macro traced in
`paper/generated/numbers-trace.json`.

E4 (protocol `experiments/core-v2.yaml`, one encounter scored by every benchmark's intrusion and collision rule):

```bash
python scripts/run_e4.py --output results/core-v2/e4
python scripts/run_e4.py --real --data-dir /path/to/extracted_v1.1 --output results/core-v2/e4r   # recorded windows
python scripts/e0_benchmarks_report.py --output results/core-v2/e0
python scripts/make_benchmark_table.py && python scripts/make_e4_figure.py
```

Robustness checks of core-v2:

```bash
for c in robustness-10cm robustness-2cm robustness-1cm cnpp-2p5 porc shift-plus shift-minus srpb-smooth native-step; do
  python scripts/run_e4.py --config experiments/core-v2-$c.yaml --output results/core-v2/e4-$c; done
python scripts/run_e4.py --real --config experiments/core-v2-srpb-smooth.yaml --data-dir DATA --output results/core-v2/e4r-srpb-smooth
python scripts/run_e4.py --real --config experiments/core-v2-native-step.yaml --data-dir DATA --output results/core-v2/e4r-native-step
python scripts/run_lag.py --output results/core-v2/lag                          # clock offset
python scripts/run_e4r_footprint.py --data-dir DATA --output results/core-v2/e4r-footprint
python scripts/run_e1x.py --output results/core-v2/e1x                          # E1 for nine more scores
python scripts/run_e1x.py --config experiments/core-v2-e1x2.yaml --output results/core-v2/e1x2
python scripts/run_e1g.py --output results/core-v2/e1g                          # goal and time scores
python scripts/run_e2_s45.py --data-dir DATA --output results/e2-v2-s45         # THOR-MAGNI Scenarios 4 and 5
python scripts/run_e4r_s45.py --data-dir DATA --output results/core-v2/e4r-s45
```

To keep the repository small, the large per-case tables and traces of the 2 cm and 1 cm step checks, E1-X, E1-X2,
E1-G and Scenarios 4 and 5 are not shipped; their manifests and summary tables are, and the commands above regenerate
them byte-for-byte.

The optional recorded-motion check (not part of `all-core`):

```bash
# download THOR_MAGNI.zip v1.1 from https://doi.org/10.5281/zenodo.10554472 and extract it
python scripts/reproduce_paper.py --config experiments/core-v1.yaml --stage e2 \
  --data-dir /path/to/extracted_v1.1 --output results/e2-v1
```

E2 uses the settings in `experiments/e2-v1.yaml`; its data check is `evidence/e2-gate-assessment.json`.

The shipped `results/e2-v1/` contains its manifest and summaries; the 28 MB
per-case table is regenerated by the command above. Window selection is in
`evidence/e2-gate-selection-log.csv` and `dev/e2/thor_magni_gate.py`.

### 4.5 Tests and conformance

```bash
python -m pytest -q tests            # or: python -m unittest discover -s tests
python scripts/e0_benchmarks_report.py --output results/core-v2/e0   # all 36 scores, 1,365 expected answers
python scripts/e0_conformance_report.py                              # per-case detail for the first five scores
```

Two tests are skipped unless the original benchmark sources are checked out next to this folder.

**Rebuilding the expected answers from the original code.** The files under `fixtures/` were produced by running each
benchmark's original code at the commit listed in section 4.3. To rebuild them, fetch that repository at that commit
and run the matching script (never the release code). Write to a scratch folder and compare the `cases` of each
`golden.json` with the shipped file; fields that record the environment (for example `pandas_version`) may differ.

```bash
OUT=/tmp/expected
# HuNavSim (35c2d81): 2 + 8 scores
python dev/upstream_harness/generate_hunav_fixtures.py --hunav-root /path/to/hunav_sim --output-dir $OUT
python dev/upstream_harness/generate_hunav_avg_overacceleration.py \
  --source /path/to/hunav_sim/hunav_evaluator/hunav_evaluator/hunav_metrics.py \
  --output $OUT/hunav_avg_overacceleration/golden.json
python dev/upstream_harness/generate_hunav_extra_fixtures.py --hunav-root /path/to/hunav_sim --output-dir $OUT \
  --angles-module /path/to/angles/__init__.py      # the ROS `angles` Python module (not checked in a clean container yet)
# SocNavBench (2724ea85): 3 + 3 scores
python dev/upstream_harness/generate_socnavbench_fixtures.py --socnavbench-root /path/to/SocNavBench --output-dir $OUT
python dev/upstream_harness/generate_socnavbench_extra_fixtures.py --socnavbench-root /path/to/SocNavBench --output-dir $OUT
# CrowdNav (20d6780): 4 scores;  CrowdNav++ (3907731): 5 scores
python dev/upstream_harness/crowdnav/generate_crowdnav_fixtures.py --crowdnav-root /path/to/CrowdNav --output-dir $OUT
python dev/upstream_harness/crowdnav_pp/generate_crowdnav_pp_fixtures.py \
  --crowdnav-pp-root /path/to/CrowdNav_Prediction_AttnGraph --output-dir $OUT
# iGibson (c1bc8e8, branch cvpr21_challenge; needs the full checkout including its LICENSE file): 4 scores
python dev/upstream_harness/igibson/generate_igibson_fixtures.py --igibson-root /path/to/iGibson --output-dir $OUT
# SRPB (92db40f): 7 scores. --upstream-root is a folder holding srpb/, social_nav_utils/ (2da2502) and
# people_msgs_utils/ (754340d). Needs Docker with an image providing Debian g++ 12.2.0 (set SRPB_GCC12_IMAGE,
# for example gcc:12), g++-13 with the undefined-behaviour and address sanitizer runtimes, Eigen3 and Boost
# headers, and objdump. The harness pins its processes to CPUs 0-11 (taskset in build_harness.sh and
# generate_srpb_fixtures.py); edit those lines on a machine with fewer CPUs. Details: dev/upstream_harness/srpb/NOTES.md
python dev/upstream_harness/srpb/generate_srpb_fixtures.py --upstream-root /path/to/srpb-root \
  --output-dir $OUT --build-dir /tmp/srpb-build
```

The HuNavSim (two scores), SocNavBench, CrowdNav and CrowdNav++ commands above were rerun in a clean Debian 12
container on 19 November 2026 and gave expected answers identical to the shipped ones (17 scores).

### 4.6 Adding a profile (another benchmark or version)

1. Pin the upstream repository and full commit; record the file's SHA-256 and the
   function's lines, caller and reporting layer.
2. Add cases to a generator in `dev/upstream_harness/` that executes the pinned
   function and writes `fixtures/<profile>/golden.json`. Include edge cases and
   documented out-of-domain behaviour; the release code must never produce
   expected values.
3. Write the port in `src/socnav_metrology/metrics/`, an adapter in
   `src/socnav_metrology/adapters.py` and a record in
   `src/socnav_metrology/profiles/` (channels, time source, native output,
   supported domain, and `atol`/`rtol` with a rationale declared before parity).
4. Add parity and mutation tests (see `tests/test_e0_conformance.py`) and
   promote the record to `faithful` only when every advertised fixture passes.
   A changed upstream revision or port behaviour gets a new identity.

## 5. Project structure

```text
src/socnav_metrology/   package: data model, validation, profiles, ports, references, engine, reports, CLI,
                        experiments (analytic generators, noise, protocol, runner, analysis)
dev/                    upstream conformance harness and E2 gate script (development only)
fixtures/               upstream-generated golden fixtures
experiments/            experiment settings core-v1 (with schema), e2-v1, e2-v2-s45, core-v2 (E4) and its robustness checks
results/                saved rows, traces and tables of core-v1 and core-v2; E2 summaries
paper/                  LaTeX source, generated figures, tables and number macros
evidence/               test tolerances, conformance report, recorded-data window selection, install check
research/               inputs of paper numbers and tables (search logs, benchmark survey, Robot SF probe, tool comparison)
```

## 6. Licence, maintenance and responsible use

- Code: MIT (`LICENSE`). Third-party attribution: `THIRD_PARTY_NOTICES.md`
  (HuNavSim, SocNavBench, CrowdNav, CrowdNav++ and iGibson are MIT-licensed, SRPB is BSD-3-Clause; no
  benchmark source code is redistributed; the copied ROS helper functions used by the SRPB harness keep their
  BSD-3-Clause, zlib and Apache-2.0 notices; THÖR-MAGNI is CC BY 4.0 and not redistributed).
- Community: the code has not yet had community input; please report problems on the repository's issue tracker.
- Maintenance: semantic versioning. Any change in upstream
  revision or port behaviour creates a new contract identity; earlier profiles,
  fixtures and hashes are kept. Contributions: `CONTRIBUTING.md`. CI
  configuration: `.github/workflows/ci.yml`.
- Responsible use: results are properties of implementations under stated
  inputs. Threshold categories are evaluation labels, not safety classes;
  injected errors are declared scenarios, not tracker calibrations; constructed
  near-threshold cases show possibility, not prevalence.
- The use of generative AI in this work is described in the paper.

## 7. Citation

If you use this tool, please cite the paper and the archived release:

```bibtex
@inproceedings{sanghi2027samemetric,
  author    = {Sanghi, Nitish},
  title     = {Same Metric, Different Number: Auditing Social-Navigation Metric Implementations},
  booktitle = {Proceedings of the 2027 ACM/IEEE International Conference on Human-Robot Interaction (HRI '27)},
  year      = {2027},
  publisher = {ACM},
  doi       = {10.1145/3833868.3874652}
}
```

Archived release: https://doi.org/10.5281/zenodo.25318194 (repository: https://github.com/nitishsanghi/socnav-metrology).
