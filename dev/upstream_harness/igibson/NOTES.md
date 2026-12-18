# iGibson CVPR 2021 Social Navigation: upstream harness notes

## Pin

- Repository: https://github.com/StanfordVL/iGibson, branch `cvpr21_challenge`
- Commit: `c1bc8e8a8d269ba90fa2ef029e05c656d164e25f` (2021-02-16)
- Licence: MIT, Copyright (c) 2017 Stanford Vision and Learning Group (`LICENSE`
  sha256 `9b5f3a90e4f4ef2b270cd39f7786547d874085823132bf1fe12ee3cd236fa6ed`)
- The local checkout used is a sparse, `blob:none` partial clone. Run every git
  command in it with `GIT_NO_LAZY_FETCH=1`: a plain `git status` there made a
  promisor fetch of two `.gitignore` blobs during this work.
  `gibson2/utils/utils.py` is outside the sparse set. The harness reads its blob
  (`cef4bad3b9200a3d67c85a2ffcd51faa305a9ad1`) from the local object store with
  lazy fetching disabled, then checks its SHA-256.
- iGibson, PyBullet, the renderer and RVO2 are not installed and are not imported.

## Files (SHA-256 of content at the commit)

| File | SHA-256 | Use |
|---|---|---|
| gibson2/tasks/social_nav_random_task.py | 20154c20445785fccf8bc9a603e5a4e5260ed3adb9f67064c350621895b21324 | executed (spliced `__init__` 19-147, spliced `step` 374-448, `get_termination` 538-557) |
| gibson2/tasks/point_nav_fixed_task.py | 649e8267936477e3a2b30e9caf215efb202d7e7120f76fc6220c9f00768df2b7 | executed: `__init__` 25-54, `load_visualization` 56-96, `get_termination` 154-168, `step_visualization` 225-248, `step` 250-259 |
| gibson2/tasks/point_nav_random_task.py | cbcaa84fdf293d4be63a181cc9558823d86ca35ee45fcd5f85d9ac5fab1c2705 | executed: `__init__` 14-17 (no `get_termination`/`step` override) |
| gibson2/tasks/task_base.py | f9630ebc98ffe2e0b8b5c8886b40778bceefc4c111faa96430ae063037e417ee | executed: `__init__` 11-15, `get_reward` 35-50, `get_termination` 52-71 |
| gibson2/termination_conditions/termination_condition_base.py | b5492afeed7c2a57be7b884fc099ed5d23c445df2fd63e47b2a10b577b709463 | executed: `__init__` 11-12 |
| gibson2/termination_conditions/max_collision.py | bd92e91b054695abb91938940123c12141b60851e359a56470817d54634f332d | executed: `__init__` 11-14, `get_termination` 16-27 |
| gibson2/termination_conditions/timeout.py | d3ab37cf8dc5fdd151490c1f3bc358355718fc6b95d238d7e20c07befbc87e8f | executed: `__init__` 10-12, `get_termination` 14-25 |
| gibson2/termination_conditions/out_of_bound.py | 0708ece86eeac8c0dde07aad6259c0778f46e4422f694ee9c928e9d99aeb7340 | executed: `__init__` 11-14, `get_termination` 16-33 |
| gibson2/termination_conditions/point_goal.py | 53de7d1897fc8ee84cbc31f2d671bd762cc6289e50ecf33856022a3cb2dd5206 | executed: `__init__` 11-13, `get_termination` 15-28 |
| gibson2/termination_conditions/pedestrian_collision.py | d2352db522f923911b4624ffe5609e1c3badcc81761ff6070e64480c5b5dea58 | executed: `__init__` 12-15, `get_termination` 17-34 |
| gibson2/envs/igibson_env.py | d1f0fe91c401473423fa80a9f98a2c23350aff4c376b6ae061e58c8bcc6d3394 | executed: `load_miscellaneous_variables` 202-209, `populate_info` 276-281, `step` 283-315, `reset_variables` 414-421 |
| gibson2/utils/utils.py | b7f5716611aa436ed8b77250827e6cfe55da465109db3ddbc81d173019f623e6 | executed: `l2_distance` 100-102 |
| gibson2/examples/configs/locobot_social_nav.yaml | a56fc1b8ca16c7046ad4e7bc1dd787f89e56063789f0be4b2b43fe03328266b8 | parsed (yaml FullLoader, as `parse_config`) |
| gibson2/challenge/challenge.py | 026bc074ddc32341a13bf97cab2a8b0a995f89cef47e000e8399cdacd1fb046a | inspected: loop 58-66, aggregation 68-75 |
| gibson2/objects/pedestrian.py | 3e759179aaf4395d97a097dd23b6bf45562b75921685ab332140d73fc4ea37b6 | inspected: `visual_only=True` default (line 13) |

The harness checks every hash before it executes anything. All working-tree
files were also confirmed to equal their blobs at the commit (`git hash-object`).

## How it executes

Methods are extracted with `harness_common.extract_functions` and bound to
stand-in classes that keep the upstream hierarchy (Base, then PointNavFixed,
then PointNavRandom, then SocialNavRandom; each termination condition subclasses
BaseTerminationCondition). That way the `super(...)` calls run as written. Two
methods run with whole-statement ranges replaced by a single hook call each.
The statements executed and the ranges replaced are recorded in every
fixture's `upstream.files`.

| Method | Replaced lines | Hook |
|---|---|---|
| `SocialNavRandomTask.__init__` | 105-112 (`rvo2.PyRVOSimulator`) | `orca_sim = None` |
| | 117 (`load_pedestrians`) | one pedestrian stand-in per recorded track, at sample 0 |
| | 121 (`load_obstacles`) | no-op |
| `SocialNavRandomTask.step` | 382-437 (ORCA motion, back-off, waypoints) | place each pedestrian at its recorded position for `env.current_step` |

Lines 381 (`super().step`, path length) and 440-448 (the personal-space
violation block) of `step` run unmodified. Lines 27-31 of `__init__` (the
pedestrian count from the floor map) also run unmodified. The scene stand-in
supplies `P*800+400` free pixels, which makes the formula
`max(1, int(pixels/100/8))` yield P.

The episode loop follows `challenge.py` lines 58-66: call `env.step(None)`
until `done`, and also stop when the recording runs out of samples. A
transparent proxy on each termination condition logs `(done, success)`. The
harness reads per-step violation flags as increments of
`task.personal_space_violation_steps` after each `env.step`.

## Stand-ins and faithfulness

- Physics (`run_simulation`, lines 242-251) is replaced by setting the robot to
  the recorded sample `env.current_step` and returning no contact links.
  Pedestrians are visual-only upstream, so they can never produce contacts.
  Robot-scene contacts are not representable, so `collision_step` stays 0 and
  `MaxCollision` never fires. Under the challenge config it could not fire
  before `Timeout` anyway: it needs `collision_step > 500`, and `Timeout` fires
  at step 500.
- Robot `get_position()` returns float64 `[x, y, 0.0]`. Pedestrian
  `get_position()` returns the `(x, y, 0.0)` tuple last set. `Object.get_position`
  is outside the sparse checkout, and a tuple is assumed from PyBullet's
  `getBasePositionAndOrientation`. Either container gives the same float64
  values after `np.array` inside `l2_distance`.
- The scene is an `InteractiveIndoorScene` stand-in with
  `get_floor_height() == 0.0`, so `OutOfBound` runs its check on z = 0 and
  never fires.
- Reward functions return 0.0 (they do not affect done, success or PSC).
  `get_state` returns `{}`.
- The reset replaces `reset_agent`/`reset_pedestrians` with direct placement
  at sample 0 and sets `target_pos = [gx, gy, 0]`, `path_length = 0.0`,
  `robot_pos = initial_pos[:2]` and `personal_space_violation_steps = 0`. It
  then runs the pinned `reset_variables`. `geodesic_dist` is the float64
  straight-line distance. It enters only SPL, which is not recorded.
- `offline_eval` is False (from the yaml). `challenge.py` sets it True at run
  time, which changes only STL and episode sampling. STL is out of scope.
- Recorded pedestrian positions replace ORCA. Native pedestrians come from
  RVO2, whose single-precision `Vector2` would quantize positions to float32.
  That is not verified from pinned source, and this contract consumes the
  supplied float64 values.

## Input model and channels

- `robot_xy_m` has shape (N+1, 2). Sample 0 is the state after `env.reset()`.
  Sample k (k >= 1) is the state after the k-th `env.step()` returns: the robot
  after physics, the pedestrians after `task.step`.
- `pedestrians[j].xy_m` has shape (N+1, 2), synchronized with the robot track.
- `goal_xy_m` is `task.target_pos[:2]`.
- One sample is one action step. Timestamps are not read upstream; the
  challenge `action_timestep` is 0.1 s.

## Parameters

| Parameter | Challenge config | Code default | Where read |
|---|---|---|---|
| `max_step` | 500 (yaml 48) | 500 | timeout.py 12; social_nav_random_task.py 546 (PSC denominator) |
| `dist_tol` | 0.36 (yaml 47) | 0.5 | point_goal.py 13 |
| `orca_radius` | 0.5 (yaml 34) | 0.5 | social_nav_random_task.py 102 |
| `pedestrian_collision_threshold` | 0.3 (yaml 35) | 0.3 | pedestrian_collision.py 14-15 |
| `max_collisions_allowed` | 500 (yaml 49) | 500 | max_collision.py 13-14 (never fires, see above) |

## Native semantics at step k

This follows the order of `iGibsonEnv.step`:

1. `current_step = k`.
2. Physics moves the robot to r_k.
3. `get_termination` runs the conditions in the order MaxCollision, Timeout,
   OutOfBound, PointGoal, PedestrianCollision, and ORs both `done` and
   `success`:
   - goal: `||r_k - goal|| < dist_tol`;
   - collision: any `||r_k - p_{k-1}|| < pedestrian_collision_threshold`, where
     p_{k-1} is the pedestrians' position before this step's move;
   - timeout: `k >= max_step`.
   - `psc = 1.0 - V_{k-1}/max_step` if done, else 0.0.
4. `task.step`: pedestrians move to p_k. If any `||r_k - p_k|| < orca_radius`,
   V is incremented once for the step.
5. The episode ends at the first step with `done`, and the challenge adds that
   step's info.

## Quirks (with fixture evidence)

1. **PSC denominator is `max_step`, not the episode length.** An episode that
   ends at step K has PSC >= 1 - (K-1)/500. With a violation at every step up
   to timeout, PSC is 1 - 499/500 = 0.0020000000000000018, never 0
   (`parallel_gap45cm_h10000000`).
2. **PSC excludes the terminal step's violation.** It is counted after the
   termination check. `static_gap_300mm_minus_1nm` and
   `goal_and_collision_same_step` both have PSC 1.0 with a count of 1.
3. **PSC is 0.0 unless done.** A recording that ends before termination
   reports 0.0 (`shorter_than_max_step_not_done`, `max_step10_recording9steps`).
4. **The collision check lags the pedestrians by one step.** It pairs the
   robot at step k with pedestrians at step k-1:
   - A head-on pass at 0 m lateral separation gives no collision at 2.5 Hz,
     because the lag is 0.48 m (`pass_sep00cm_h400000000`).
   - A parallel 0.29 m gap collides at step 1 at 100 Hz but never at 10 Hz
     (`parallel_gap29cm_*`).
   - The violation check is synchronized.
5. **Goal and collision on the same step count as success**
   (`goal_and_collision_same_step`). `BaseTask` ORs `success`, and only
   `PointGoal` returns success.
6. **Every comparison is a strict `<`.** Exact-threshold gaps do not fire
   (`static_gap_*_exact`, `goal_gap_360mm_exact`). Nominal thresholds written
   in offset coordinates are decided by rounding (`static_nominal_*`,
   `goal_nominal_360mm_at_y1p1`). P01 at 10 Hz succeeds at step 77, where the
   goal distance is 0.35999999999999943.
7. **`Timeout` counts steps.** 500 steps is 50 s at 0.1 s per step, but 5 s at
   100 Hz. That is why P01, P02, P03 and P05 at 100 Hz end by timeout.
8. **Termination is not checked at reset.** A robot inside `dist_tol` succeeds
   at step 1 (`goal_at_first_step`). On that step, SPL divides by
   `path_length == 0.0` and numpy emits a RuntimeWarning, which the fixture
   records. The same warning appears for stationary robots.
9. **`dist_tol` defaults differ.** The code default is 0.5 m and the challenge
   config sets 0.36 m (`dist_tol_key_absent_code_default`).
10. **`max_step = 0`** raises ZeroDivisionError in `get_termination` (line 545).
11. **Zero pedestrians cannot be represented.** Upstream always instantiates
    `max(1, ...)` pedestrians.
12. **NaN positions are silently ignored.** NaN comparisons are False
    (`nonfinite_*`).
13. **`info['success']` type varies.** It is `numpy.bool_` or `bool` depending
    on the `or` chain.

## Domain

Supported inputs:

- at least 2 samples;
- one or more complete, synchronized pedestrian tracks;
- finite positions;
- `max_step` a positive int;
- thresholds finite and non-negative.

Outside the domain, the port's `validate_inputs` status is:

| Case | Status |
|---|---|
| `single_sample_no_step` | `invalid_input` |
| `nonfinite_*` | `invalid_input` |
| `max_step_zero` | `invalid_input` |
| `zero_pedestrians` | `unsupported` |

Pedestrian tracks with unequal lengths also get `invalid_input`.

## Fixtures

There are four files: `fixtures/igibson_{personal_space_violation_steps,psc,success,pedestrian_collision}/golden.json`.
Each contains the same 59 cases, 54 advertised and 5 outside the release
domain, with metric-specific `expected.value` and a shared `expected.episode`
termination record. Cases:

- P01-P05 at 2.5, 10 and 100 Hz, with the goal at the robot's t = 8 s
  position;
- the opposing pass at separations 0, 0.25 and 0.45 m, at each rate;
- parallel gaps of 0.29 and 0.45 m, at each rate;
- static gaps straddling 0.3 and 0.5 m (±1e-9 m and exact), plus nominal
  offsets;
- goal/collision ordering and the `dist_tol` boundary;
- `max_step = 10` with 9, 10 and 12 steps;
- a `dist_tol` code-default case and a not-done case;
- three multi-pedestrian cases;
- five outside-domain cases.

Scalar-only lists are written on one line; `dumps` checks that this
compaction does not change the parsed document.

Regenerate (deterministic apart from `generated_at_utc`):

```
GIT_NO_LAZY_FETCH=1 OMP_NUM_THREADS=1 python dev/upstream_harness/igibson/generate_igibson_fixtures.py \
    --igibson-root ../upstream-candidates/iGibson-cvpr21 --output-dir fixtures
```

## Tolerances

These were declared in `evidence/igibson-tolerance-predeclaration.json`
before parity. Every value is compared exactly, with atol = rtol = 0:

- Decisions (booleans, counts, step indices) use the same per-pair
  `np.linalg.norm(a - b)` expression and strict `<`.
- PSC is `1.0 - int/int`, which IEEE-754 rounds correctly.

## Not covered

- STL (needs ORCA reference timesteps from the episode files) and SPL/path
  length (need the scene geodesic). The upstream `info['path_length']` is also
  set before `task.step` adds the last segment.
- ORCA pedestrian behaviour, back-off stopping, and robot-scene physics contacts.
- The draft profiles are not registered and have no Episode adapter.
  `THIRD_PARTY_NOTICES.md` has no iGibson entry yet; the MIT notice is carried
  in the port docstring and here.
