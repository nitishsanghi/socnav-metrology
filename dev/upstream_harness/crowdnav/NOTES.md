# CrowdNav upstream harness: notes

Dev-only harness that executes the pinned, unmodified CrowdNav episode-scoring code on
recorded episodes and writes `fixtures/crowdnav_<metric>/golden.json`. The release port
(`src/socnav_metrology/metrics/crowdnav.py`) is a project-authored implementation that
does not import or contain upstream code. CrowdNav is MIT-licensed; its notice is in
`THIRD_PARTY_NOTICES.md`.

## Pin

- Repository: https://github.com/vita-epfl/CrowdNav
- Commit: `20d678085c06831e658a65b9e20c8bb6f6ecdc10` (2021-10-02), local clone
  `../upstream-candidates/CrowdNav`
- Licence: MIT, `Copyright (c) 2018 VITA lab at EPFL` (LICENSE sha256
  `7cdb8444870153776a3ca245a717e662353afca4e8f7e2166d551b90fe86170d`)

Every file below is hash-checked by `crowdnav_upstream.py` before use; a mismatch aborts.

| File | SHA-256 | Use |
|---|---|---|
| `crowd_sim/envs/crowd_sim.py` | `35ff844ba2f225fa81c64e3ae0840fb3766e795c232e387a51237315bc6ca144` | executed: `CrowdSim.__init__` 16-49, `configure` 51-79, `set_robot` 81-82, `step` 317-420 (AST-extracted methods) |
| `crowd_sim/envs/utils/utils.py` | `fbee6ffc321abbfed833d906b8c5e40a9f4d829f993edcb0ed1e6f9cb8ee7d77` | executed whole module 1-26 (`point_to_segment_dist` 4-26) |
| `crowd_sim/envs/utils/info.py` | `af1928ae2c266689b655741630d9bcf65213a486e9557b7a1003ba1762c4c7ec` | executed whole module 1-38 |
| `crowd_sim/envs/utils/action.py` | `643a2ebf410f503e8d667baa154d12254eaa9efcbbb45cd1ab265fb31887ed5b` | executed whole module 1-4 (`ActionXY`, `ActionRot`) |
| `crowd_sim/envs/utils/state.py` | `271274f00b1e0f91d884e5d57328625b2667a66688e9f635ad372e956717ecc7` | executed whole module 1-50 |
| `crowd_sim/envs/policy/policy.py` | `4cb90a9397a19ddf611724daf5cc66b6d170d441a4f6ba8e6a1313eee9ad4314` | executed whole module 1-49 (`Policy` base) |
| `crowd_sim/envs/utils/agent.py` | `37b90dc5d5c8ad526ddda847f5bcd07ede4cc67a29831cb31fe5db7a4c69f314` | executed: class `Agent` 10-138 |
| `crowd_sim/envs/utils/human.py` | `f32dcc2317f733546928efc8153ef20b82aef7debb438690c78c1d778550c754` | executed: class `Human` 5-17 |
| `crowd_sim/envs/utils/robot.py` | `98a588c58d24d9b48098d1bc2eb546748832fd3bcd6b41099350be7f58e7cd08` | executed: class `Robot` 5-14 |
| `crowd_nav/utils/explorer.py` | `0d16c42e164b72a266ddbc1cb8fcfe8e543ab8d909592728329c2696fc38d4a7` | executed: `Explorer.__init__` 8-15, `Explorer.run_k_episodes` 21-90, `average` 128-132 |
| `crowd_nav/configs/env.config` | `05f69dccb55fec4b776c97c7cd367840e12ac3d6259313ce4f84c50950670f0c` | parsed with `configparser.RawConfigParser` (as `test.py` 62-63), then overridden per case |
| `crowd_nav/test.py` | `5dbce739cb8731ca1cc82d695df7fe54b09fcb0e3db84d136944efafea9b2b97` | inspected: caller (`Explorer(..., gamma=0.9)` line 73, `run_k_episodes(..., print_failure=True)` line 109, robot setup 70-72) |
| `crowd_sim/envs/policy/policy_factory.py` | `99fd44993c5da55dbeb5fdd2c2790171875bbd9c646c416be312102dde386f11` | inspected (`'none'` -> `None`, lines 5-12) |
| `crowd_sim/envs/policy/orca.py` | `f03ebf27a180605a9393b0fa1dcf6b639f76a2ec5bbe4a665f34d93b1a00b980` | inspected (`kinematics = 'holonomic'`, line 59) |

`CrowdSim.reset` (251-312) was inspected and replaced by a stand-in (below).

## What runs, end to end

`generate_crowdnav_fixtures.py` -> `Upstream.run(episodes, params)` (in `crowdnav_upstream.py`):

1. `config = RawConfigParser(); config.read(env.config)`; set `env.time_step`,
   `env.time_limit`, `reward.discomfort_dist` for the case.
2. `env = CrowdSimRecorded()` (upstream `__init__`), `env.configure(config)` (upstream),
   `robot = Robot(config, 'robot')` (upstream), `robot.set_policy(scripted)` (upstream
   `Agent.set_policy`), `env.set_robot(robot)` (upstream). These mirror `test.py` 62-72.
3. `Explorer(env, robot, None, gamma=0.9).run_k_episodes(k, 'test', print_failure=True)`
   (upstream, `test.py` 73/109). Inside it, per episode: `env.reset` (stand-in), then the
   upstream loop `robot.act(ob)` (upstream `Robot.act` -> `JointState` -> scripted
   `predict`) and `env.step(action)`, which is a pass-through wrapper around the unmodified
   `CrowdSim.step`: humans act (upstream `Human.act`), collision detection 331-351,
   human-human check, goal check 364-366 with upstream `Agent.compute_position`, outcome
   precedence 368-389, state log, upstream `Agent.step` for robot and humans, and
   `global_time += time_step`. The explorer then does its own accounting and logging.
4. Values: the explorer returns `None` and only logs, so the harness takes its locals at
   return with `sys.setprofile` (`success_times`, `collision_times`, `timeout_times`,
   `success`, `collision`, `timeout`, `too_close`, `min_dist`, `success_rate`,
   `collision_rate`, `avg_nav_time`, `num_step`, `collision_cases`). `frequency` and
   `average_min_dist` are the exact arguments of the explorer's `logging.info` call. Per-step
   info types come from the step wrapper, which records the `info` object returned by the
   unmodified `step`. The generator asserts that this trace agrees with the explorer's own
   counters (too_close, pooled min_dist, success/collision times and cases).
5. The formatted log lines (2 decimals, the paper-reported form) are stored as
   `expected.reported_log`; the test reproduces them from port values.

## Stand-ins and why they are faithful

- **`policy_factory` for `Agent.__init__`**: `'none'` returns `None` exactly as upstream;
  `'orca'` returns a placeholder `Policy` subclass (`kinematics='holonomic'`, orca.py 59).
  It is replaced through the upstream `set_policy` before any step, so it is never executed.
- **Scripted policies**: subclasses of the executed upstream `Policy`. `predict` returns the
  recorded action (upstream `ActionXY`/`ActionRot` namedtuples) and sets `last_state` as
  `ORCA.predict` does. They stand in for a planner and for ORCA/rvo2. The upstream
  `Robot.act`/`Human.act` wrappers, including the `JointState` type assertions, still run.
  If the recording runs out, the robot policy raises `RecordingExhausted`. That exception
  comes from the stand-in; upstream would keep simulating.
- **`reset` stand-in**: replaces random scenario generation and seeding. It reproduces
  lines 261 (`global_time = 0`), 263 (`human_times`), 274 (`robot.set(...)` with the
  recorded pose and goal, initial velocity 0, heading pi/2 for holonomic as upstream), 296-298
  (agent and policy `time_step`), 300 (`states = list()`) and 307-308 (initial observation).
  Humans are built with `Human(config, 'humans')` and upstream `Agent.set(..., radius=r)`,
  as in `generate_circle_crossing_human` (156, 175).
- **State injection** (`state_source = recorded_injection`, the recorded-trajectory
  contract): before step k >= 1 the wrapper places robot `px, py` (and `theta` for unicycle)
  and human `px, py, vx, vy` at the recorded state, using upstream `set_position` and
  `set_velocity`. `step()` itself is unmodified. The injection is validated by the three
  `sim_*` cases, which inject nothing: upstream integrates its own actions, the port consumes
  the states `step()` logged itself (`self.states`), and the results match bitwise.
- **Logging**: `crowd_sim` uses the real `logging` module, which is silent at the default
  level. The explorer's `logging` is a capture object that %-formats exactly as logging
  would.
- **Not imported**: `gym` (only the `CrowdSim` base class; the executed methods do not use
  it), `rvo2` (ORCA and `get_human_times`), `matplotlib` (render) and `torch` (only
  `update_memory`, which does not run because `update_memory=False`).
- `gamma = 0.9` (test.py 73) only affects the logged total reward, which is not a fixture
  output.

## Inputs, channels and data-model gaps

Per step k (0-based), the port (`simulate_episode`) needs:

| Channel | Notes |
|---|---|
| robot centre `xy_m[k]` | state at step start; the final recorded sample is unused |
| **robot commanded action[k]** | holonomic `(vx, vy)` or unicycle `(v, r)`. **The current data model has no commanded-action channel.** `AgentTrack` lacks it, and plan v6 defers it with CrowdNav. Needs provenance `commanded`. |
| robot heading `theta[k]` | unicycle only (`r` is relative to it) |
| human centres `xy_m[k]` and **state velocity** `vxy[k]` | `AgentTrack.velocity_xy_mps` can carry it. CrowdNav's state velocity is the *previous* step's velocity, zero after reset, so backward-difference and instantaneous velocities give different results. |
| radii | robot and each human (defaults 0.3 / 0.3) |
| goal `xy` | constant |
| parameters | `time_step` = sampling interval (default 0.25), `discomfort_dist` (0.2), integer `time_limit` (25), `kinematics` (holonomic). The data model has no fields for `time_limit`, `kinematics` or run grouping (k episodes). |

Analytic inputs: P01-P05 come from `socnav_metrology.experiments.scenarios`, as instructed.
This is the only release module imported; `socnav_metrology.metrics` is never imported, and
the generator asserts that. The fixtures record scenarios.py sha256 `e89fb4aa…` (git HEAD).
A concurrent edit later produced `4263518b…` (it removes an unused `hold_from` keyword and
adds a `trapz` fallback). Regenerating with it gives identical cases. Positions were
cross-checked against the independent dev copies in `harness_common` (max diff 0.0).

Grids are `grid_ns(step)` from 0 to 8 s at 2.5, 10 and 100 Hz, phase 0. The commanded
holonomic action is `(p[k+1]-p[k])/dt`, i.e. the analytic velocity averaged over the step.
For unicycle, `v = |dp|/dt` and `r = atan2(dp) - theta_k`, with the analytic heading.
Human velocity is analytic (constant for every P-scenario human). The goal is the robot's
t = 8 s position; P04 therefore reaches its goal early, so a `p04_timeout_*` variant uses an
unreachable goal and `time_limit = 8`.

## Supported domain

k >= 1 episodes of one run with shared `time_step` and `time_limit`; one action per step;
state rows >= actions; finite values; non-negative radii; integer `time_limit >= 1`; a
Timeout, Collision or ReachGoal within the recorded steps. Outside the domain (fixtures with
`domain: outside_release_domain`, mapped to `CrowdNavDomainError` codes):

| Case | Upstream | Port |
|---|---|---|
| `recording_exhausted` | would continue (stand-in raises `RecordingExhausted`) | `episode_not_terminated` |
| `nonfinite_human_position` | NaN compares False: the human is silently skipped and the collision comes one step late | `nonfinite_input` |
| `nonfinite_robot_action` | same silent skip | `nonfinite_input` |
| `time_limit_zero` | Timeout at step 0, then `ZeroDivisionError` (`num_step = 0`) | `invalid_time_limit` |

Non-uniform sampling cannot be represented (single `time_step`); an adapter must reject it.

## Fixtures

Four files, each with the same 58 cases (54 advertised, 4 outside the domain), about
1.4 MB each; as in the existing schema, inputs are embedded per case:

- P01-P05 at 2.5, 10 and 100 Hz (15); P04 with timeout (3); P05 unicycle (3).
- Gap sweep, P01 geometry, clearance -0.05/0.00/+0.05/0.15/0.20/0.25 m at 10 Hz, plus
  0.00 and 0.20 at 2.5 Hz (8).
- Synthetic dyadic cases (19): touching, overlap, tunnelling, between-sample minimum,
  dmin == discomfort_dist, multiple humans (min over humans; collision masking danger),
  single-step collision/goal/timeout, collision on the timeout step, collision and goal in
  the same step, danger on the goal step, commanded != realized, stale human velocity, no
  humans, zero relative velocity, timeout denominator, float-accumulated nav time.
- Simulation mode with no injection (3): P01 with zero initial human velocity, a unicycle
  whose heading wraps past 2*pi, and two humans changing velocity.
- Explorer aggregates (3): k=3 mixed outcomes, k=2 with no success, k=3 at dt 0.1.
- Outside the domain (4).

Parity (first run after the predeclaration): all 4 x 54 advertised cases are bitwise
equal (max abs diff 0.0 even with atol = rtol = 0), and the discrete outputs are exact.
The fixtures were generated on Python 3.11.16 with numpy 2.4.6. The same bitwise result
holds when the port runs under system Python 3.12.3 with numpy 2.2.6, where all 30 tests
also pass.

Tolerances (atol = rtol = 1e-12 for floats, exact for discrete outputs) were declared in
`evidence/crowdnav-tolerance-predeclaration.json` at 2026-09-30T11:57:37Z, before any
parity run. After the declaration and before the first parity run, the port was refactored
to move the clock increment into `_advance_clock`, so the product-clock mutation could be
expressed. Port sha256 at declaration: `515c54d2…`; final: `05d2d88d…`. The arithmetic did
not change.

## Quirks and bugs observed in upstream

1. **Asymmetric velocities in the projection.** The robot uses the *current* commanded
   action; each human uses its *state* velocity, which is the previous step's action and zero
   right after reset. A human who starts moving is projected as static for one step
   (`stale_human_velocity`: Collision at step 8 with no Danger at step 7).
2. **Precedence Timeout > Collision > ReachGoal > Danger.** A collision on the Timeout
   step is not counted (`collision_at_timeout_step`). Collision beats a simultaneous goal.
   Danger on the goal step is dropped (`danger_on_goal_step_not_counted`).
3. **The goal test uses the commanded end position** `p + a*dt`, not the next recorded
   position (`commanded_differs_from_realized`). The goal tolerance is the robot radius
   (strict `<`).
4. **Time-limit inconsistency.** Timeout fires when `global_time >= time_limit - 1`, but the
   explorer counts `time_limit` for Timeout episodes in `num_step`, and uses `time_limit` as
   the nav-time fallback (an int). Example: `timeout_num_step_uses_time_limit` has
   `num_step = 12.0` with 9 steps executed.
5. **Float-accumulated clock.** `global_time` is built by repeated addition: 28 x 0.1 gives
   2.800000000000001 (not 2.8000000000000003), and P01 at 10 Hz has
   `num_step = 77.99999999999987`. P04 with time limit 8 times out at step 71 at 10 Hz
   (70 x 0.1 = 6.999999999999991 < 7) and at step 701 at 100 Hz. The value-level nav-time
   effect (~1e-15) is below the 1e-12 tolerance; only the Timeout step flip exposes it.
6. **Analytic boundaries are decided by rounding.** P01/P02/P03/P05 have an analytic minimum
   clearance exactly equal to `discomfort_dist` (0.2). They register 2 Danger steps with dmin
   0.19999999999999984 (P02 at 10 Hz: 0.19999999999999962), while P04 (same analytic
   clearance) registers none. Separation 0.60 m (analytic touch) gives 1.1e-16, not a
   collision. These decisions depend on the last bits of `np.linalg.norm` (BLAS dot), so
   another platform could flip them. Parity is established on Python 3.11.16, numpy 2.4.6,
   x86_64.
7. **`average([])` returns the integer 0.** Episodes with no Danger report an average
   separation of 0.00, which is indistinguishable from touching.
8. **Pooled aggregates.** Frequency = pooled `too_close` / pooled `num_step`, and
   `num_step` sums success, then collision, then timeout times. Upstream uses the builtin
   `sum`. On Python >= 3.12 that is Neumaier-compensated for floats (`sum([0.1]*10)`: 3.11
   gives 0.9999999999999999, 3.12 gives 1.0). Running upstream under 3.12 can therefore
   change multi-episode `num_step` and `avg_nav_time` in the last bits. The port sums
   explicitly left to right, which matches the fixtures and 3.11.
9. **Silent NaN handling.** NaN comparisons are False, so non-finite inputs skip a human or
   the goal for that step without an error.
10. The collision loop `break`s at the first colliding human. The remaining humans are not
    examined, which has no effect on explorer outputs because Collision is terminal.
    Human-human collisions are only `logging.debug`.
11. `run_k_episodes` returns nothing. Published numbers are the 2-decimal log values. The
    danger line is logged only for phase `val` or `test`.
12. With the goal at the stopping point (P04), ReachGoal fires during deceleration (at about
    3.2 / 2.9 / 2.84 s), before the encounter at 5 s, so that encounter is never scored.

## Reproduce

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 taskset -c 0-11 nice .venv/bin/python \
  dev/upstream_harness/crowdnav/generate_crowdnav_fixtures.py \
  --crowdnav-root ../upstream-candidates/CrowdNav --output-dir fixtures
PYTHONPATH=src OMP_NUM_THREADS=1 taskset -c 0-11 nice .venv/bin/python -m pytest -q \
  tests/test_crowdnav_conformance.py
```

Regeneration is deterministic apart from `generated_at_utc`, the generator hashes and the
scenarios sha. Any regeneration changes the fixture sha256 values recorded in the
predeclaration, and the provenance test will flag it.

## Integration notes for the lead

- Drafts are in `profile-drafts/`, one per metric, with `adapter: null`. An adapter needs the
  commanded-action channel, human state velocity with provenance, `time_limit`, `kinematics`
  and run grouping.
- The test reads tolerances from the predeclaration JSON, not from the registry. Switch it to
  `get_profile` once the profiles are bundled.
- `scripts/e0_conformance_report.py` hashes every `fixtures/**/*.json`, so it will now pick
  up the CrowdNav fixtures.
- Add CrowdNav's MIT notice to `THIRD_PARTY_NOTICES.md`.
