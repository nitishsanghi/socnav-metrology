# CrowdNav++ upstream harness notes

Benchmark: CrowdNav++, from Liu et al., "Intention Aware Robot Crowd Navigation with Attention-Based Interaction Graph".
Repository: https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph
Pinned commit: `390773137be04ed14e27620dc5fd7c5e1a5b1f62` (2024-12-09). Local clone:
`../upstream-candidates/CrowdNav_Prediction_AttnGraph` (clean working tree).
Licence: MIT, Copyright (c) 2023 Shuijing Liu (`LICENSE` sha256 `80bac5b7…a139`).
`src/socnav_metrology/metrics/crowdnav_pp.py` is our own implementation of the upstream semantics.
No upstream source is copied into `src/`, and the attribution above covers the reproduced behaviour.

Regenerate the fixtures (dev only; imports no `socnav_metrology`, torch, gym, baselines or rvo2):

```
OMP_NUM_THREADS=1 taskset -c 0-11 nice .venv/bin/python dev/upstream_harness/crowdnav_pp/generate_crowdnav_pp_fixtures.py \
    --crowdnav-pp-root ../upstream-candidates/CrowdNav_Prediction_AttnGraph --output-dir fixtures
```

Regenerating changes `generated_at_utc`, and with it the fixture hashes recorded in
`evidence/crowdnav_pp-tolerance-predeclaration.json`. Any regeneration therefore needs a new predeclaration
before parity is run again.

## 1. What is executed

Every file is SHA-256 checked before its AST is used. Line ranges are those recorded in each fixture's
`upstream.files`.

| file | sha256 | use | executed definitions (lines) |
|---|---|---|---|
| `crowd_sim/envs/crowd_sim_var_num.py` | `6ce1e254…1a737a` | executed | `CrowdSimVarNum.calc_human_future_traj` 152-228; `CrowdSimVarNum.calc_reward` 465-561; `CrowdSimVarNum.reset` 303-363 (seed diagnostic only) |
| `crowd_sim/envs/crowd_sim.py` | `096f694c…d0973d` | executed | `CrowdSim.detect_visible` 513-552; `CrowdSim.get_num_human_in_fov` 558-572; the `self.<attr> = …` statements of `CrowdSim.configure` for time_limit 93, time_step 94, rewards 97-100, robot_fov 122, human_fov 123, predict_steps 156, pred_interval 180, buffer_len 181, case_capacity 103, case_size 104-105, case_counter 111 |
| `crowd_sim/envs/utils/info.py` | `ed0363b0…6d6209` | executed | Timeout, ReachGoal, Danger, Collision, OutRoad, Nothing |
| `crowd_sim/envs/utils/state.py` | `c16f9771…5eecad` | executed | FullState, ObservableState, JointState (10-36) |
| `crowd_sim/envs/utils/action.py` | `643a2ebf…7ed5b` | executed | ActionXY, ActionRot |
| `crowd_sim/envs/utils/agent.py` | `a2afb760…92da822` | executed | `Agent.get_position` 110-111, `get_goal_position` 117-118, `get_observable_state_list` 81-82, `get_full_state_list` 103-104, `get_full_state_list_noV` 106-107 |
| `rl/evaluation.py` | `1d939d54…b9ce35` | executed | `evaluate` 7-161 (unmodified: the test-episode loop, per-episode bookkeeping, aggregation and summary log) |
| `rl/networks/dummy_vec_env.py` | `c9313348…328f45` | executed | `DummyVecEnv.step_async/step_wait/reset/_save_obs/_obs_from_buf` (31-79): float32 observation buffer and auto-reset |
| `rl/vec_env/util.py` | `1e42beda…4c994` | executed | `copy_obs_dict`, `dict_to_obs`: the repository's vendored copy, standing in for `baselines.common.vec_env.util` |
| `rl/networks/envs.py` | `9c179722…f847` | executed | `VecPyTorch.reset/step_async/step_wait` (200-224) |
| `crowd_sim/envs/crowd_sim_pred.py` | `5a3d9dad…9854` | inspected | `CrowdSimPred.step` (100-213) fixes the call order the replay reproduces. `CrowdSimPred.calc_reward` (216-233) only adds a reward term; `episode_info` comes from `CrowdSimVarNum.calc_reward` |
| `crowd_sim/envs/crowd_sim_pred_real_gst.py` | `80a7c8f3…d870c` | inspected | `calc_reward` (97-101) calls `CrowdSimVarNum.calc_reward` unchanged |
| `crowd_nav/configs/config.py` | `656edb96…742389` | inspected | defaults; byte-identical to `trained_models/GST_predictor_rand/configs/config.py`. Metric parameters are equal in all shipped trained-model configs; `my_model` uses unicycle kinematics |
| `test.py` | `749b0187…8d8889` | inspected | caller: `make_vec_envs(..., 1 process)` → DummyVecEnv + VecPyTorch; config loaded from the model directory; `evaluate(..., test_size=500)` |
| `requirements.txt` | `c3a52ade…c9151` | inspected | `numpy==1.20.3` |

The summary-line arguments of `evaluate()` (lines 153-154: `success_rate, collision_rate, timeout_rate,
avg_nav_time, np.mean(all_path_len), np.mean(too_close_ratios), np.mean(min_dist)`) are read from the AST
and evaluated against the captured locals of `evaluate()`. The fixtures therefore also carry the unrounded
reported values next to the `{:.2f}` log line.

## 2. Stand-ins and why they are faithful

- **Replay environment** (replaces `CrowdSimPred.step` and `CrowdSimVarNum.reset`). It keeps the upstream
  test-phase order exactly:
  1. `calc_human_future_traj('truth')`, executed.
  2. `calc_reward(action, danger_zone='future')`, executed.
  3. Move the robot and people to the next recorded sample.
  4. `global_time += time_step`.
  5. Visibility via the executed `get_num_human_in_fov`, as in `generate_ob`.
  6. Return `{'robot_node': robot.get_full_state_list_noV()}`.

  Reset sets `global_time = 0` (an int, as upstream), the robot velocity to (0, 0) and `theta = pi/2`, and
  loads the recorded initial state. On the terminal step the robot is not moved: the DummyVecEnv discards
  that observation and resets.
- **Replay people** (replace the ORCA policy and `Agent.one_step_lookahead` inside the executed lookahead).
  `act_joint_state`/`one_step_lookahead` return the recorded sample `i` steps ahead, so the executed code
  builds `human_future_traj` rows `0..buffer_len` and then subsamples them with `[::pred_interval]`.
  - This is faithful to the *intent* of the 'truth' method: robot.visible = False (default), so people
    ignore the robot. FOV is 2π, so every person sees every other.
  - It is not identical to the simulator. Upstream's lookahead simulates each person's policy from the
    current state and ignores goal changes inside the window (`random_goal_changing` at
    `global_time % 5 == 0`, end-goal regeneration). For a recorded episode the recorded future is the
    only ground truth.
  - Samples past the end of a recording are returned as NaN and flagged. NaN rows never satisfy `<`.
- **Robot/person velocities.** Displacement divided by `time_step`, standing in for `Agent.step`'s
  `vx = action.vx`. Velocities only enter `detect_visible`'s heading, which cannot matter at FOV = 2π, and
  the unused vx/vy columns of `human_future_traj`.
- **Action.** `config.robot.policy = 'orca'` selects `evaluate()`'s no-network branch. Its zero action is
  converted to `ActionXY(0, 0)`, or `ActionRot(0, 0)` for unicycle, which affects only the reward.
- **torch**: a numpy-backed tensor offering the handful of operations `evaluate()`/`VecPyTorch` call.
  **baselines `bench.Monitor`**: a pass-through adding `info['episode']` on done, used only for the
  printed mean reward. **`DummyVecEnv.__init__`**: the buffers are built directly, with `robot_node` float32
  of shape (1, 1, 7), following `Box(shape=(1,7), dtype=np.float32)` at crowd_sim_pred.py:46.
- `evaluate()`'s locals are captured when it calls `eval_envs.close()` (its last statement). No upstream
  code is modified.

## 3. Mapping a recorded episode to the native computation

- The simulator `time_step` equals the sampling interval, as float `step_ns / 1e9`. Robot sample `j` is the
  state scored at evaluation step `j+1`, before that step's action. Person sample `j` has the same time.
- **predict_steps → sampling interval (decision).** The native configuration expression is kept:
  `pred_interval = int(config.data.pred_timestep // time_step)` (executed, crowd_sim.py:180). Future row
  `i` (1..predict_steps) is person sample `j + i*pred_interval`. `pred_timestep` is a declared parameter:
  - At the native 4 Hz grid (0.25 s), pred_interval = 1 and the horizon is 1.25 s.
  - At 10 Hz with the default 0.25 s, `0.25 // 0.1 = 2.0`, so the horizon is 1.0 s.
  - At 100 Hz, `0.25 // 0.01 = 24.0` (floating point), so the horizon is 1.2 s, not 1.25 s.
  - At 2.5 Hz, `0.25 // 0.4 = 0`: upstream raises `ValueError: slice step cannot be zero`
    (fixture `p01_2p5hz_default_pred_timestep`). The 2.5 Hz advertised cases therefore declare
    `pred_timestep = time_step = 0.4`, giving pred_interval 1 and a 2.0 s horizon.
- **Future samples.** Every non-terminal step needs person samples up to `j + predict_steps*pred_interval`,
  so person tracks must extend beyond the robot's last non-terminal sample. The terminal step's window
  cannot affect any output, because terminal infos take precedence over Danger.

## 4. Required input channels, parameters, data-model gaps

- Channels: robot `xy_m`, robot `radius_m`, robot `goal_xy_m`, and per person `xy_m` and `radius_m`
  (constant). Timestamps are on a uniform grid.
- Parameters, with defaults from config.py:
  - `time_limit` (50)
  - `humans_config_radius` (config.humans.radius 0.3, used for the intrusion threshold)
  - `predict_steps` (5)
  - `pred_timestep` (0.25)
  - `sensor_range` (5, edge-to-edge)
  - `robot_fov_factor` (2, i.e. full circle; the only supported value)
  - `kinematics` (holonomic: goal radius = robot radius; unicycle: 0.6 m)
  - path length only: `next_reset_xy` (auto-reset start; default = terminal sample, a zero jump) and
    `accumulator` (float32 | float64)
- **Gaps in the current data model** (flagged; nothing changed in `src/` models or adapters):
  1. The existing adapters require identical robot and person timestamp arrays. CrowdNav++ needs person
     tracks that run past the robot's terminal sample on the same grid, or an Episode long enough for the
     windows.
  2. `time_limit`, `kinematics`, the config humans radius, `pred_timestep` and `sensor_range` are
     simulator parameters, not channels. No adapter exists yet (the profile drafts have `adapter: null`).
  3. The next episode's start (the auto-reset jump) is not a property of a recorded episode.
  4. People appearing or disappearing (`human_num_range > 0`) cannot be represented with complete tracks.
  5. FOV < 2π would need the robot's action velocity (holonomic) or heading (unicycle).

## 5. Supported domain and documented outside-domain behaviour

Fixtures: 51 cases per metric file × 5 files. Per file, 45 cases are advertised and 6 are outside the
domain.

| case | upstream (executed) | release |
|---|---|---|
| `p01_2p5hz_default_pred_timestep` | ValueError in `calc_human_future_traj` | `pred_interval_zero` (always) |
| `no_terminal_event_in_recording` | would keep stepping (replay RecordingExhausted) | `no_terminal_event` (always) |
| `future_window_short_nonterminal`, `same_span_recording` | NaN rows never flag, so truncated windows are silently used (min distances 0.5/0.5/0.5 instead of 0.5/0.25/0.0) | strict: `future_window_exhausted`; `strict=False` reproduces |
| `invisible_sentinel_phantom` | an invisible person's future becomes (15,15), so the robot at (15,15.5) gets phantom intrusions | strict: `invisible_sentinel_within_threshold`; `strict=False` reproduces |
| `nonfinite_person_position` | a NaN person is invisible and never collides | strict: `nonfinite_input`; `strict=False` reproduces |

`no_humans` is advertised: upstream handles an empty set, since `np.logical_not([])` is an empty boolean
mask.

## 6. Quirks and bugs found

1. **Pre-action state.** Each step scores the state before its action. The move made on the terminal step
   is never scored.
2. **Precedence.** Timeout > Collision > ReachGoal > Danger > Nothing.
   - Timeout triggers at `global_time >= time_limit - 1`, i.e. one second early; `time_limit = 1` times
     out at the first step (`precedence_timeout_over_collision`).
   - A robot inside the goal radius that also overlaps a person counts as a Collision.
3. **Accumulated time.** `global_time` starts at int 0 and accumulates `+= time_step`.
   - Nav time is e.g. 7.799999999999988 s (10 Hz) or 8.000000000000002 s (2.5 Hz), not j·dt.
   - With `time_limit = 2` at 10 Hz the timeout falls at step 12 (g = 1.0999999999999999), not 11.
   - P04's timeout step at 10 and 100 Hz differs from what j·dt would give.
4. **Intrusion (Danger) definition.** The robot's *current* centre is compared with visible people's
   *future* centres. The test is a strict `<` against robot radius + `config.humans.radius`, so it
   compares centre distances, not edge gaps.
   - Collision instead uses each person's own radius. With `randomize_attributes` (radii 0.3–0.5,
     the default GST_predictor_rand config) the collision and intrusion radii therefore differ
     (`config_radius_vs_person_radius`).
   - All of P01–P05 (0.8 m closest approach) have zero intrusions.
   - Under the training-phase 'circle' zone (edge gap < 0.25 at the current state), 35 of 44
     single-episode fixtures would score differently.
5. **Terminal step handling.** The terminal step is never a Danger step, even when the condition holds
   (`approach_intrusions_then_timeout`), but it is counted in the ratio's denominator.
6. **Visibility.** People whose edge gap exceeds 5 m are masked to (15,15).
   - A fast person whose true future passes within 0.3 m is not counted while it is out of range
     (`fast_person_outside_sensor_range`).
   - The (15,15) placeholder can itself create intrusions (§5).
   - A person exactly at the robot centre is "invisible" (0/0 gives NaN). This is irrelevant in
     practice, because that state collides.
7. **Social distance during intrusions.** For each Danger step this is the minimum flagged *centre*
   distance, so it lies in [0, 0.6). It is not an edge gap.
   - The reported value pools all Danger steps of all episodes (`np.mean(min_dist)`). This is a
     step-weighted mean, not a mean of episode means (`aggregate_five_episodes`).
   - It is NaN with a RuntimeWarning when there are no intrusions; the log prints `nan`.
8. **Path length** (executed through DummyVecEnv and VecPyTorch):
   - (a) Positions pass through the float32 observation buffer, and the increments are float32 norms.
   - (b) On the terminal step the DummyVecEnv auto-reset observation replaces the final displacement, so
     the last increment is the jump from the last scored sample to the *next* episode's random start.
     This is the spurious reset increment (verified: `phantom_reset_increment`, 9.6 → 23.24 m).
     In `test.py` runs this jump is of the order of the arena size, per episode.
   - (c) `path_len = 0. + float32` accumulates in float32 under NumPy ≥ 2 (NEP 50; executed here on
     2.4.6). It accumulates in float64 under the pinned numpy 1.20.3 (legacy promotion; not executable
     offline).
   - (d) The accumulator dtype matters only on non-collinear paths: 4.5e-8 m (P05, 4 Hz), 5.6e-7 m
     (10 Hz), 1.4e-5 m (100 Hz). Straight monotone paths telescope exactly in float32.
   - The port reproduces (a)–(c) with `next_reset_xy=None`, giving the per-episode path without the
     spurious jump, and `accumulator='float32'`, which is fixture-verified.
9. **Seed reuse (executed).** `CrowdSimVarNum.reset` runs under the executed evaluate()/DummyVecEnv call
   pattern, with `test_size = 500`, seed 425 and `case_size['test'] = 500`.
   - The auto-reset consumes one test case per episode, so the 500 evaluated episodes use only 250
     distinct seeds (1425, 1427, …, 1923).
   - Episodes 250–499 repeat the seeds of episodes 0–249.
   - Whether the repeats are identical episodes (deterministic policy and ORCA) was not verified; that
     needs the full simulator.
10. `evaluation.py:135` contains `isinstance(infos[0]['info'] is None)`, which would raise TypeError. It is
    unreachable, because episodes end only on the three terminal infos.
11. **Port bug found by parity and fixed.** With zero people, `future_window` reported an incomplete window
    and strict mode raised. Upstream scores such episodes normally.
12. **Environment dependence.** The goal test, the visibility range test and the float32 path increments
    use 1-D `np.linalg.norm`, which goes through BLAS dot and may use FMA. Values agree bitwise with the
    port on this platform, but a different BLAS could move exact boundary cases by one ulp.

## 7. Parity and mutation evidence

- Tolerances were declared before any parity run (`evidence/crowdnav_pp-tolerance-predeclaration.json`):
  - outcome, navigation time, intrusion ratio: atol = rtol = 0
  - social distance and path length: 1e-12
  - discrete fields exact
- `tests/test_crowdnav_pp_conformance.py`: all 45 advertised cases per metric match with max |diff| = 0.0.
  The 4 outside-domain value cases also match with `strict=False`, and the 2 upstream exceptions map to
  release domain errors.
- Also checked:
  - per-step visibility and window-exhaustion notes
  - `pred_interval`/`buffer_len`
  - native dtypes (path length numpy.float32, distances numpy.float64)
  - the `{:.2f}` summary line
  - equality of the P01–P05 inputs with `socnav_metrology.experiments.scenarios`
- Named mutations rejected: current instead of future positions; training-phase edge-gap zone;
  per-person radius threshold; `<=` threshold; edge gap reported as social distance; Danger counted on
  the terminal step; ratio denominator without the terminal step; j·dt instead of accumulated time;
  timeout at `time_limit`; goal checked before collision; scoring the post-action state; visibility mask
  ignored; rounded instead of floored stride; float64 path without observation transport; final
  displacement instead of the reset jump; float64 accumulator (curved paths); mean of episode means.

## 8. Open items

- The numpy 1.20.3 float64 accumulation is inferred (NEP 50 documentation) and not executed.
- Cross-BLAS ulp sensitivity (§6.12) is unmeasured.
- Seed-repeat determinism (§6.9) is unverified.
- The lookahead-vs-recorded-future assumption (§2) is untested against a simulator run.
- No release adapter or profile has been installed yet. The drafts live in `profile-drafts/`.
