# Extra HuNavSim / SocNavBench scores: harness notes

Dev-only. Eleven draft profiles whose expected values come from running the
unmodified pinned upstream functions. Nothing here is registered: drafts live in
`extra-profile-drafts/`, and the lead integrates adapters and registration.

| Profile slug (fixture dir) | Upstream function | Port (`src/socnav_metrology/metrics/`) | Cases (advertised) |
|---|---|---|---|
| hunav_intimate_space_intrusions | intimate_space_intrusions | hunav.intimate_space_intrusions_native | 63 (56) |
| hunav_personal_space_intrusions | personal_space_intrusions | hunav.personal_space_intrusions_native | 63 (56) |
| hunav_social_space_intrusions | social_space_intrusions | hunav.social_space_intrusions_native | 63 (56) |
| hunav_robot_on_person_collision | robot_on_person_collision | hunav.robot_on_person_collision_native | 63 (56) |
| hunav_person_on_robot_collision | person_on_robot_collision | hunav.person_on_robot_collision_native | 63 (56) |
| hunav_robot_path_length | robot_path_length (dispatch key `path_length`) | hunav.robot_path_length_native | 26 (24) |
| hunav_cumulative_heading_changes | cumulative_heading_changes | hunav.cumulative_heading_changes_native | 28 (25) |
| hunav_avg_acceleration | avg_acceleration | hunav.avg_acceleration_native | 34 (26) |
| socnavbench_robot_acceleration | metrics_sim_utils.robot_acceleration | socnavbench.robot_acceleration_native | 32 (27) |
| socnavbench_path_length | metrics_sim_utils.path_length | socnavbench.episode_path_length_native | 28 (22) |
| socnavbench_closest_pedestrian_distance | metrics_sim_utils.closest_pedestrian_distance | socnavbench.closest_pedestrian_distance_native | 24 (20) |

Profile ids: `hunav.<function>@35c2d81fc0e8:contract1`, `socnavbench.<function>@2724ea85ff22:contract1`.

## Regenerate / verify

```
/usr/bin/python3 dev/upstream_harness/generate_hunav_extra_fixtures.py --hunav-root ../upstream/hunav_sim --output-dir fixtures
/usr/bin/python3 dev/upstream_harness/generate_socnavbench_extra_fixtures.py --socnavbench-root ../upstream/SocNavBench --output-dir fixtures
PYTHONPATH=src .venv/bin/python -m pytest tests/test_e0_extra_conformance.py
```

Fixtures were generated with Python 3.12.3, numpy 2.2.6, pandas 3.0.3
(`/usr/bin/python3`). Regenerating them changes their SHA-256, which
`tests/test_e0_extra_conformance.py` checks against
`evidence/e0-extra-tolerance-predeclaration.json`; a regeneration therefore
needs a new, dated predeclaration record.

## What is executed

All sources are SHA-256 checked before AST extraction; decorators are removed
and annotations are not evaluated.

HuNav (`hunav_evaluator/hunav_evaluator/hunav_metrics.py`, sha256 `899896e9...`):
`SpaceType`, `indicator_function_space`, `euclidean_distance`, `agent_distance`,
`space_intrusions` and the three band wrappers, `collisions` and its two
wrappers, `robot_path_length`, `cumulative_heading_changes`, `avg_acceleration`.
The wrappers are the functions called (they call the helpers internally).

`cumulative_heading_changes` uses `shortest_angular_distance` from the ROS
`angles` Python package (`from angles import normalize_angle,
shortest_angular_distance`). The harness executes `normalize_angle_positive`,
`normalize_angle` and `shortest_angular_distance` from the installed ROS 2
Jazzy `angles` 1.16.1 module
(`/opt/ros/jazzy/lib/python3.12/site-packages/angles/__init__.py`, sha256
`67cfe4be...`). HuNav at this commit targets ROS 2 Humble (angles 1.15.x).
This harness did not check that the Python helpers are the same in both
releases (no Humble copy was available offline). The logic is
`(to - from) % (2*pi)`, then subtract 2 pi when the result exceeds pi.

SocNavBench (commit 2724ea85): `metrics_sim_utils.robot_acceleration`,
`path_length` and `closest_pedestrian_distance`, which are the episode-score
wrappers dispatched by `Simulator.generate_episode_score_report`.
`cost_functions.path_length` is called by the path_length wrapper and is also
run directly for two cost-function-layer diagnostics. Other executed code:
the `Trajectory.position_nk2/heading_nk1/position_and_heading_nk3` accessors;
`simulator_helper.sim_states_to_dataframe`, which builds `sim_df` the way
`Simulator.simulate` does before scoring; and `SimState.get_pedestrians/
get_robots/get_all_agents`.

Inspected, not executed: `hunav_evaluator_node.py` (reporting layer and
`check_data` truncation), `hunav_msgs/msg/Agent.msg` (yaw, radius and
linear_vel are float32), `simulators/simulator.py`, `agents/robot_agent.py`
(robot name `robot_agent`) and SocNavBench `environment.yml` (pins pandas
1.1.5 and numpy 1.19.2).

## Stand-ins

- **HuNav**: the ROS time and message substitutes are the ones in
  `harness_common` (integer-nanosecond rclpy Humble `Time`/`Duration`, int32
  and uint32 stamp assertions). `Agent` namespaces carry `position.position.x/y`,
  `radius`, `yaw` and `linear_vel` as float64 Python floats. `Agents` carries
  `header.stamp` and the people present at that sample.
- **SocNavBench**: `sim_df` is not hand-built. For each step the harness makes
  a `{sim_step: SimState}` dict. Each `SimState` runs the pinned getters and
  holds `AgentState` stand-ins (`name`, `current_config`, `radius`), with the
  pedestrians first and then `robot_agent`. `current_config` is a one-row
  Trajectory stub. The pinned `sim_states_to_dataframe` then builds the frame
  with the columns `sim_step, agent_name, x, y, theta`. Under pandas 3.0.3
  the dtypes are int64 / str / float64 / float64 / float64, and each case
  records them. The function's internal `from simulators.simulator import
  Simulator` resolves to a placeholder class, so the `isinstance(sim, dict)`
  branch is used, as in the simulator.
- **Analytic inputs**: these come from
  `socnav_metrology.experiments.scenarios` (imported; it imports only numpy).
  From `experiments/verdicts.py` only the E4 geometry definitions are
  AST-extracted: `CENTRE_OFFSET_M`, `GAPS_M`, `TYPES`, `SCENARIO_CODE_BASE`,
  `scenario_code` and `verdict_scenario`. The module is not imported because
  its runner half imports the engine and registry. The geometry is
  cross-checked in two ways:
  - against the independent `harness_common` copies (difference at most 1e-12);
  - the local `encounter(kind, gap)` formula is bitwise equal to
    `verdict_scenario` on all 5 x 31 E4 grid points.

  Each generator records the modules it imported and fails if any
  `socnav_metrology.metrics`, `engine`, `adapters`, `registry` or `validation`
  module is loaded.

## Cases

- P01–P05 analytic encounters at 2.5, 10 and 100 Hz, phase 0.
  - Proximity and CPD cases use the robot and the person.
  - Kinematic cases use the robot only.
  - yaw is `scenarios.heading` (atan2(vy, vx), held while stopped, 0 for
    static agents). linear_vel is the analytic speed |v|.
- Opposing-pass gap sweep at 10 Hz, with t = 4 s on the grid. The true edge
  gaps are -0.05, 0, 0.01, 0.02, 0.03, 0.40, 0.45, 0.50, 1.15, 1.20, 1.25,
  3.55, 3.60 and 3.65 m.
- The other E4 kinds (crossing, overtaking, stop, curved) at gaps 0 and
  -0.05 m.
- Overtaking at -0.05 m at 2.5 and 100 Hz.
- A stationary robot.
- Multiple people with radii 0.30, 0.25 and 0.40.
- A single sample.
- No people.
- Exact band and threshold edges, using zero radii and axis-aligned offsets
  (the computed distance equals the offset, checked).
- Ten one-sample contacts covering every branch of the collision attribution
  rule. The equal-|angle| geometry was chosen so that
  `|alpha| == |alpha2|` holds bitwise (checked).
- Kinematic extras:
  - V01/V02 supplied speeds;
  - detour, translation and 1e6 m far-origin paths;
  - rotation in place, ±pi wraps, exact half turns and unwrapped yaw;
  - irregular steps, steps of at least 1 s, epoch stamps and negative
    speeds;
  - a 1000095866 ns step, where ns/1e9 differs by one ulp from
    sec + nanosec/1e9.
- SocNavBench-only cases:
  - a constant-acceleration quadratic;
  - translation, rotation and heading-invariance cases;
  - N = 3 and N = 2;
  - the cost-function layer;
  - multiple pedestrians and coincident centres;
  - pedestrians absent in mid-episode, in the first steps, or on alternating
    steps.
- Outside the release domain, with upstream behaviour recorded:
  - absent frames and unequal list lengths;
  - NaN positions, yaw or speed;
  - zero samples;
  - duplicate, decreasing, negative and beyond-int32 stamps;
  - N = 1 for the SocNavBench wrappers.
- Semantic diagnostics: float32 message fields (HuNav) and float32 Trajectory
  storage (SocNavBench).

## Channels and parameters

- Intrusions: robot/person `xy_m` and radii. No parameters; the band limits
  0.45, 1.2 and 3.6 m are hard-coded.
- Collisions: `xy_m`, `yaw_rad`, `linear_vel_mps` and radius for the robot
  and every person. The contact threshold is 0.02 m (hard-coded).
  - **Data-model gap**: `data.py` loads yaw and speed for any agent, but
    `experiments/runner.build_episode` supplies no person `linear_vel_mps`,
    and no robot `linear_vel_mps` for the P and E4 scenarios.
  - The collision profiles cannot run on those episodes until a speed channel
    with recorded provenance is added.
  - HuNav compares speeds signed.
- Path length: `xy_m`. Heading changes: `yaw_rad`. avg_acceleration:
  `linear_vel_mps` plus ROS-time stamps (`timestamp_domain: ros_time`,
  min_samples 2).
- SocNavBench acceleration: `xy_m` on an exactly regular grid (dt =
  step/1e9). Path length: `xy_m` with min_samples 2. Closest pedestrian
  distance: robot and pedestrian `xy_m`; radii are not used (centre to
  centre).
  - **Data-model gap**: per-step pedestrian presence (prerecorded agents that
    enter or leave) cannot be represented with complete tracks. The port takes
    an optional presence mask so that the carry-forward rule can be
    reproduced.

## Quirks recorded by the fixtures

1. **Band edges are decided by rounding.** Opposing gaps of 0.45 m and
   1.20 m compute as 0.4499999999999998 and 1.1999999999999997, so they fall
   in the intimate and personal bands. 3.60 m computes as 3.6000000000000005
   and is not social with float64 radii. With float32 radii the same sample
   is social. Clipping at 0 never changes band membership.
2. **Equal speeds suppress collision attribution.** Contacts with equal
   signed speeds are not counted unless `|alpha| == |alpha2|` holds exactly.
   So the P01 opposing and P02 crossing overlaps, both at 1.2 m/s, report 0
   collisions while intimate intrusion is reported. Equal angles with unequal
   speeds also count nothing.
3. **`alpha2` uses `atan2(forward, lateral)`**, with the arguments swapped
   relative to `alpha`. As a result attribution depends on the side:
   - a person hitting the robot's left side counts as person-on-robot;
   - the right side counts as robot-on-person;
   - a person running into the robot from behind counts as robot-on-person.
4. **Collision counts are per sample and per person**, so they grow with the
   rate. overtaking -0.05 m gives 3, 15 and 143 person-on-robot contacts at
   2.5, 10 and 100 Hz. The flags are per sample, so the count can exceed the
   flag sum (three_people: `[2, [1, 0]]`).
5. **`cumulative_heading_changes` returns the int `0` for N < 2**, because the
   accumulator is an integer. Exact ±pi steps count pi, and a 2 pi step
   counts 0.
6. **avg_acceleration divides N-1 terms by N.** Its dt path
   (`Duration.nanoseconds / 1e9`) differs from avg_overacceleration's
   `float(sec + nanosec/1e9)` in the same file. The difference is one ulp for
   some steps, which the tests check bitwise. Decreasing stamps yield
   negative-dt values instead of an exception.
7. **SocNavBench wrappers raise IndexError for N = 1** (`np.squeeze` leaves a
   1-D array). `cost_functions.path_length` returns 0.0 for the same input.
   For N = 0 the wrappers return an empty (0, 2) array and 0.0.
8. **closest_pedestrian_distance** has three quirks:
   - with no pedestrian at a step it repeats the previous value;
   - at step 0 it reads `cpd[-1]` of `np.zeros`, which is 0.0, so leading
     absent steps and an episode with no pedestrians report 0 m;
   - the added summary `episode_min_centre_distance`
     (`closest_pedestrian_distance_episode_min`) therefore uses only the
     steps where a pedestrian is present, and is null when there are none.
9. **pandas**: the harness uses 3.0.3, while upstream pins 1.1.5. With
   float64 inputs the x/y columns are float64 under both versions. With the
   simulator's float32 SystemConfig values, pandas 3 keeps float32 columns;
   the pandas 1.1.5 behaviour was not verified. No float32 CPD case is
   advertised.

## Tolerances and results

- `evidence/e0-extra-tolerance-predeclaration.json` was written before
  parity was run. It sets atol = rtol = 1e-12 for every profile, and discrete
  values are compared exactly: counts, flags, the int-vs-float type, lengths
  and shapes.
- Result: all 424 advertised cases agree bitwise (max abs diff 0).
- After the declaration and the parity run, only the drafts' prose was corrected: the band drafts'
  `nonfinite_position` wording (a NaN person is always ignored because `min(m, nan)` returns `m`) and
  their `draft_note`. The tolerance blocks and fixture lists did not change, but the
  `draft_file_sha256_at_declaration` entries in the predeclaration refer to the earlier text. Where the
  port can represent an outside-domain or diagnostic input, it also
  reproduces the upstream value or exception type.
