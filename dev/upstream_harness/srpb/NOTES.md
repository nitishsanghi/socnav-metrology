# SRPB upstream harness: notes

Dev-only. This harness compiles and executes the pinned, unmodified SRPB C++ metric code and records its outputs
as golden fixtures (`fixtures/srpb_<metric>/golden.json`). The Python port is
`src/socnav_metrology/metrics/srpb.py`, the parity and mutation tests are `tests/test_srpb_conformance.py`, the
tolerances are `evidence/srpb-tolerance-predeclaration.json` and the draft profiles are in `profile-drafts/`
(not registered).

## 1. Upstream pins and licence

| repository | commit | role |
|---|---|---|
| https://github.com/rayvburn/srpb (branch melodic-devel) | `92db40f9a069d8f4427a09548a32505b2ecf951d` (2024-08-27) | metric classes, Rewinder, MetricGaussian, RobotData |
| https://github.com/rayvburn/social_nav_utils | `2da250222b9640ee99eb04b067d56d2f397f9487` (2024-01-28) | personal-space Gaussian, 2x2 math classes |
| https://github.com/rayvburn/people_msgs_utils | `754340d96f532d00a626dfbc575786c6dae88302` (2023-08-05) | `Person` |

All three are BSD-3-Clause (Copyright (c) 2022-2023 Jaroslaw Karwowski). The port is an independent
reimplementation with an attribution note in its module docstring. **For the lead:** add a BSD-3 attribution
entry to `THIRD_PARTY_NOTICES.md`. I did not edit that file because the task allowed new files only.

## 2. Upstream files compiled or inspected (SHA-256)

Before anything is compiled, `build_harness.sh` checks every entry with `sha256sum -c upstream_sources.sha256`.
`generate_srpb_fixtures.py` checks them again, verifies each repository's `git HEAD`, and records the list in
every fixture (`upstream.files`). "Included header" means the header is reached from a compiled translation
unit (the list was taken from `g++ -M`).

| file (relative to the upstream-candidates root) | role | SHA-256 |
|---|---|---|
| `people_msgs_utils/CMakeLists.txt` | inspected (build flags) | `973dbff16e35e121af441573a4587406348851303f546ea99e367462ab0f5037` |
| `people_msgs_utils/include/people_msgs_utils/group.h` | compiled (included header) | `e398a7bc13d9dbdf909b1681dfff1bba38b48523bd6f5ad98aee9517f6aa2e76` |
| `people_msgs_utils/include/people_msgs_utils/person.h` | compiled (included header) | `13aea7b282732e10f14c90862a5586a2b9f1a64492da3e82c257a96c3895fcd9` |
| `people_msgs_utils/include/people_msgs_utils/utils.h` | compiled (included header) | `888ced0bba0b5ad099554d3414c9b13cca8cec4b7c290c638c4b28f8c9992b3b` |
| `people_msgs_utils/LICENSE` | inspected | `de0515d0e4d9d28b2e813aaf851a174ec0d6e920dd2629a243b5887c38246409` |
| `people_msgs_utils/src/group.cpp` | compiled (translation unit) | `58f51626b883095a7e86dd8145f6cc6e10c50ad5138a008ee33a0260bddef8c1` |
| `people_msgs_utils/src/person.cpp` | compiled (translation unit) | `140bd4473435d4b1746aea9fb9a771efec3d49c8a65a07a35523c9397c230bed` |
| `people_msgs_utils/src/utils.cpp` | compiled (translation unit) | `ffb55dc577449f8d5a2ec8101b017b745aff8a2916b8a2950ffd4dfae4a15fe1` |
| `social_nav_utils/CMakeLists.txt` | inspected (build flags) | `0030f2c0b8926dbe93d862e0063f1d2e08019a995855c3899515606cb8ae3b17` |
| `social_nav_utils/include/social_nav_utils/distance_vector.h` | compiled (included header) | `5ef10262bbe41bae45f83329b16e3ccfd53255d231e21f1c6fc96ff8ff987eb5` |
| `social_nav_utils/include/social_nav_utils/ellipse_fitting.h` | compiled (included header) | `954f72d25d651f0d27cfd64069333c468e58ae712b0a47fd3c130e8572e7c488` |
| `social_nav_utils/include/social_nav_utils/gaussians.h` | compiled (included header) | `61f80018dcbcacce4b577c658fb17c48b8590b01d9df23ca6ef681df727d342f` |
| `social_nav_utils/include/social_nav_utils/math/core.h` | compiled (included header) | `3570c814f0dcaf554dd3d769008b65598e878e1a2ab62d88a0258c85a3453eac` |
| `social_nav_utils/include/social_nav_utils/math/matrix.h` | compiled (included header) | `30c0c3eca5bd7189d4dd560cdfa1e982e725ec5fd089e8b6fbe57595625783e5` |
| `social_nav_utils/include/social_nav_utils/math/rotation.h` | compiled (included header) | `a1a72619d676b0e8e12d1d391e5b74755dad2c0db9dfe9840c7a1964dd42452a` |
| `social_nav_utils/include/social_nav_utils/math/row_vector3.h` | compiled (included header) | `35b300a0a9435801030409a4c58898bebaab6b55a3ea1e6851f07d23a2c6ccfb` |
| `social_nav_utils/include/social_nav_utils/math/row_vector.h` | compiled (included header) | `1b0af0b75438d4516ee386f29b7aeb95d5c4bcfd6d02a1cecdd348177ed127df` |
| `social_nav_utils/include/social_nav_utils/math/vector3.h` | compiled (included header) | `6498858464bbf4d562b27e11d4d8b28a5b08ead087c9c5743c603e02b1c75af2` |
| `social_nav_utils/include/social_nav_utils/math/vector.h` | compiled (included header) | `84bc9bb02a2231f7903df78609e8fc2a20912fdfe39e4951547f3fd727a90394` |
| `social_nav_utils/include/social_nav_utils/personal_space_intrusion.h` | compiled (included header) | `51669e740dd7983d7ca8b28ffb096290bc03bb58fbe6f38be7e324897bf23045` |
| `social_nav_utils/include/social_nav_utils/relative_location.h` | compiled (included header) | `5833b936e92ece57027d6c16325d71592539abb6c9cba4360c195685c4660021` |
| `social_nav_utils/LICENSE` | inspected | `d03b4913ff50c8857ff056b1fe0728cd4ff130f3502433dc14cd2102beb354e5` |
| `social_nav_utils/src/ellipse_fitting.cpp` | compiled (translation unit) | `d627c1272e66376ef6b8b7947a5f72f4eee1a5f3d4a3475a301d7590265fdd43` |
| `social_nav_utils/src/gaussians.cpp` | compiled (translation unit) | `46a18e348969b7b15533736c6ef208f69ff2d0c9d3ab4d4cd002c4ec2191da8e` |
| `social_nav_utils/src/personal_space_intrusion.cpp` | compiled (translation unit) | `0d03ad8052dbb1e094ccf78b64ac73f95dff4bd9677a29729a7e12395a71effd` |
| `srpb/srpb_evaluation/CMakeLists.txt` | inspected (build flags) | `18e71d42c24f601bcd5a481306b8247d985baaeef0e23a9cd0275b42f1cbbed9` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metric_gaussian.h` | compiled (included header) | `7a716cbb465be20ed9253f8c9bb681238d83b94b92121a015fd6c537b2d9b55e` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metric.h` | compiled (included header) | `eecd23ba710426439a79c1372c0a3e2110f3d37144ada139d16b2064f44d1ae7` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metrics/cumulative_heading_change.h` | compiled (included header) | `3c0eb0b26accf690c6d11c3050201cd1069df7e2ff8f0a9b66bb835f94f35ffa` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metrics/goal_reached.h` | compiled (included header) | `b6a8275154af88c48cd46fcaf7a95c1d2eed25ab056c49bdeadedb775d98fb4b` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metrics/heading_change_smoothness.h` | compiled (included header) | `efe19c625e74680d38ce9f013be9c758a055bb2e91b25975ba7f5c8934be176d` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metrics/motion_efficiency.h` | compiled (included header) | `2749bfcde5b3d1cdc9e5e605bd71cfba681d3011476c0ccfa6845edb6292ce42` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metrics/path_linear_length.h` | compiled (included header) | `e5f71e2bceadb4b163b3d3cd7d05fa363da9e715ec2c232ff9934e6af366acb6` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metrics/personal_space_instrusion.h` | compiled (included header) | `1ec545f0f3befc90bb13cb92e1bcb74d1dba94dd0acf226d88403b63620024be` |
| `srpb/srpb_evaluation/include/srpb_evaluation/metrics/velocity_smoothness.h` | compiled (included header) | `11313161693a7c1f7f091ad5cb2e02cc979047228b0612b011ee604351370063` |
| `srpb/srpb_evaluation/include/srpb_evaluation/rewinder.h` | compiled (included header) | `6cb2eddca8604c2b45849ba6a363ddfcd75ebd501ea217676deacb579c823027` |
| `srpb/srpb_evaluation/include/srpb_evaluation/utils.h` | inspected | `5a6e5cc511a729139a364bc19a7a3d9daec87700e656e127695fb16efaea1a0b` |
| `srpb/srpb_evaluation/LICENSE` | inspected | `d03b4913ff50c8857ff056b1fe0728cd4ff130f3502433dc14cd2102beb354e5` |
| `srpb/srpb_evaluation/src/main.cpp` | inspected (default parameters; does not compile) | `76dcf746b66ee27fa0832c902b1d1bafb2fe16a7c23bc84e00261d550c7e9955` |
| `srpb/srpb_evaluation/src/metric_gaussian.cpp` | compiled (translation unit) | `cc5cedbc702f5c44788c087ed740744e06afda10cf6206f5d099fdd242dff92e` |
| `srpb/srpb_evaluation/src/rewinder.cpp` | compiled (translation unit) | `16e072a1d7399a06c0a465c35017803119edfc0fb2c57e6f9434da67a00ab2d7` |
| `srpb/srpb_evaluation/src/utils.cpp` | inspected (results-file rounding) | `6c13c1821cbced74d3574867d53b62f141dca4a0edc3b94cc4e8a93030efab0e` |
| `srpb/srpb_logger/include/srpb_logger/people_logger.h` | inspected | `4318541932b2a6dffdf576af1d82901057fc5668604578edd9296e8c48ea5de3` |
| `srpb/srpb_logger/include/srpb_logger/robot_data.h` | compiled (included header) | `e6faa89f197ad8c8bb093d4b29028ae91bf2b03c992c03056ef5b31fd5776426` |
| `srpb/srpb_logger/include/srpb_logger/robot_logger.h` | inspected | `bbaba539b83046686770d62184009911b1dbf819a603f2050c59b007f2a0553e` |
| `srpb/srpb_logger/src/people_logger.cpp` | inspected (object construction mirrored) | `1c53aa28a6606afd18ae301dfb89e0410e761c8b820ab4c85128c96016f9dedc` |
| `srpb/srpb_logger/src/robot_logger.cpp` | inspected (object construction mirrored) | `02564f7fa8cbd02be8d1d62ce5c42cada39f807e4aed2a371800347ad3dda915` |

The ROS node code is not compiled: `benchmark_logger.h`, `robot_logger.cpp` and `people_logger.cpp` need roscpp,
tf2_ros, boost::bind and subscribers. `srpb_evaluation/src/utils.cpp` is not needed; the metric headers are
header-only. `srpb_evaluation/src/main.cpp` is replaced by `srpb_harness.cpp` (see section 10.13).

## 3. ROS 1 stand-ins (`ros_standins/`) and why they are faithful

Only the types and functions that the compiled sources reach are provided.

* `geometry_msgs/{Point,Quaternion,Vector3,Pose,PoseWithCovariance(Stamped),PoseStamped,PointStamped,Transform(Stamped)}.h`,
  `std_msgs/Header.h`, `people_msgs/{Person,People}.h`: plain structs with the ROS 1 genmsg field layout and
  zero initialisation. ROS 1 zeroes `Quaternion.w`; ROS 2 would set it to 1. Covariance is
  `boost::array<double, 36>`, the type ROS 1 generates, so `.at()`, `.assign()` and `.fill()` behave identically.
  No arithmetic lives in these headers.
* `ros/standin_transitive_std.h`: the pinned SRPB sources use `std::cout`, `std::array` and `std::setw` without
  including `<iostream>`, `<array>` or `<iomanip>`. In a real ROS 1 build those arrive transitively through the
  message headers (`ros/serialization.h` -> `ros/time.h`). The shim only includes standard headers.
* `tf2/LinearMath/Quaternion.h`: `setRPY` is copied verbatim from tf2 (Bullet-derived code). It keeps the
  multiplication order, so `x` and `y` are signed zeros for roll = pitch = 0.
* `tf2/impl/utils.h`: `getYaw` is copied verbatim from tf2 (`sarg` branches, then
  `atan2(2(xy+wz), w^2+x^2-y^2-z^2)`). `toQuaternion` copies the components without normalising, as
  `tf2_geometry_msgs::fromMsg` does.
* `angles/angles.h`: `from_degrees`, `normalize_angle(_positive)` and `shortest_angular_distance` are copied from
  ROS angles 1.16.1. I could not verify which body the ROS 1 Melodic release (the SRPB branch target) ships. The
  legacy double-`fmod` variant can be selected with `-DSRPB_STANDIN_ANGLES_LEGACY`. The `*-angles-legacy`
  builds produce bitwise-identical output for every fixture case, and the generator enforces this.
* `tf2_geometry_msgs/tf2_geometry_msgs.h`, `tf2/convert.h`, `tf2/LinearMath/Transform.h`: `doTransform`, `fromMsg`
  and `transformCovariance` are reached only by `Person::transform` and `Group::transform`, which belong to the
  logger callbacks and are never called during evaluation. They exist so that `person.cpp` and `group.cpp`
  compile unmodified. Every body throws `std::logic_error`, so a stand-in can never return a made-up value.

Reference copies (local ROS 2 Jazzy install, used only as the source of the copied bodies):
`/opt/ros/jazzy/include/angles/angles/angles.h` `6972d2fd0fda27ca42ab9271859004256f55dd58521711138b30df581ab9c5cf`,
`tf2/tf2/impl/utils.hpp` `97e7a13f95d4d43541d86753fc8e41112e8243a1afdbbf20d34f8bbbc0c87c3f`,
`tf2/tf2/LinearMath/Quaternion.hpp` `cf3fbf86b281f8c1965c3acc5f165061a0f31b2da4ef2d51613394186a1cfc60`,
`tf2/tf2/utils.hpp` `0bbc84831edcf383afd5347f288a3a7a839995004b5621f4c91bf534a91e5591`
(tf2 0.36.22, angles 1.16.1). The stand-in SHA-256 values are recorded in each fixture (`generator.standins_sha256`).

## 4. Harness (`srpb_harness.cpp`) and build (`build_harness.sh`)

`RobotData` and `people_msgs_utils::Person` are built field for field as `RobotLogger::robotFromString`
(robot_logger.cpp 98-166) and `PeopleLogger::personFromString` (people_logger.cpp 136-218) build them from a log
line:
* orientation, robot angular velocity and goal orientation go through `setRPY(0, 0, value)`;
* covariances sit at the upstream indices;
* the robot's unknown z/roll/pitch variances are set to 1e6.

The logger parsers themselves are not called (section 10.12). Inputs are read with `strtod` on hex floats, so they
are exact. Outputs are printed with `%.17g`, which round-trips exactly. The metric classes are constructed with
the `main.cpp` defaults. A read-only subclass exposes GoalReached's protected violation flags.

Flags per package follow the pinned CMakeLists:
* social_nav_utils and people_msgs_utils: `-std=c++17` with no build type, which means -O0.
* srpb_evaluation and the harness (standing in for `main.cpp`): `SET(CMAKE_BUILD_TYPE Release)`, i.e.
  `-O3 -DNDEBUG -std=c++17`.
* No `-march` is set, so there is no FMA contraction on baseline x86-64.

| config | compiler | used for |
|---|---|---|
| `host-gcc13` | Ubuntu g++ 13.3.0 | primary for the 6 robot-only metrics |
| `gcc12` | Debian g++ 12.2.0 (a local Debian image providing g++ 12.2.0), `-static-libstdc++`, run on the host (host glibc 2.39 libm) | primary for PSI; cross-check for the robot metrics |
| `*-angles-legacy` | as above plus legacy `normalize_angle` | cross-checks (all identical) |
| `host-gcc13-noreach-traps`, `host-gcc13-snu-O3`, `gcc12-snu-O3`, `host-gcc13-ubsan` | diagnostic | PSI toolchain matrix (section 10.1) |

Rebuild everything the generator needs:
```
dev/upstream_harness/srpb/build_harness.sh <upstream-candidates-root> host-gcc13 gcc12 host-gcc13-angles-legacy \
  gcc12-angles-legacy host-gcc13-noreach-traps host-gcc13-snu-O3 gcc12-snu-O3 host-gcc13-ubsan
PYTHONPATH=src .venv/bin/python dev/upstream_harness/srpb/generate_srpb_fixtures.py \
  --upstream-root <upstream-candidates-root> --output-dir fixtures
```
All compiler processes run under `taskset -c 0-11 nice`, with at most two at a time. Containers use
`--network none --cpuset-cpus=0-1`. The build script's default configuration list is only
`host-gcc13 gcc12`, so the full command above is required. Rerunning the generator to a scratch directory
reproduced every fixture byte for byte, apart from `generated_at_utc`.

## 5. Fixture generation and checks

There are 228 cases across 7 files. Every robot-metric case is executed with `host-gcc13` and must be bitwise
identical under `gcc12`, `host-gcc13-angles-legacy` and `gcc12-angles-legacy`. Every PSI case is executed with
`gcc12` and must be identical under `gcc12-angles-legacy`. Fixtures store only the robot channels that the metric
reads (`READ_CHANNELS`); unread channels are fed as 0.0. The generator re-runs every case with the full channel
set and requires identical output. The PSI outputs of the primary build were identical across 5 repeated runs of
all 51 cases with ASLR enabled.

Case catalogue:
* P01-P05 at 2.5, 10 and 100 Hz (phase 0, 8 s), built from a dev copy of `socnav_metrology.experiments.scenarios`
  (the tests check it bitwise against the release module). V01-V03 are included for the robot metrics.
* PSI: an opposing-pass separation sweep over 0, 0.3, 0.55, 0.8, 1.2, 2.0, 3.2 and 6.0 m; a mirrored P01; a
  constant pose covariance; 2 and 3 people; a stationary far person (underflow); detection gaps; a missing last
  detection; n = 2; and 13 component cases. The component cases cover the upstream unit-test vectors plus
  4 yaws x 3 speeds x 8 directions x 9 distances, and a covariance sweep: 899 Gaussian evaluations in total.
* Short sequences, duplicate or irregular stamps, goal boundaries, yaw wrap, far origin and epoch stamps.
* Out of domain: n0, n1, duplicate stamps, no people, desynchronised or stray people stamps.
* Semantic diagnostics: world-frame velocity; the logger 4-decimal text round trip.

Expected-value kinds:
* `value`: 226 cases.
* `exception`: MotionEfficiency with n0 (`std::runtime_error`).
* `indeterminate`: PSI with no people. The getters read uninitialised members; zero-filled storage gives
  `[0,0,0,0]` and 0x7f-filled storage gives `1.38e308`.

## 6. Input channels and data-model gaps

| metric | channels read (upstream getter) | in the current `AgentTrack`/`Episode` model? |
|---|---|---|
| all | robot stamps as float64 seconds (`t = ns / 1e9`) | yes (`timestamps_ns`) |
| PSI | robot x,y; person x, y, yaw, vx, vy (world frame) and pose covariance xx, xy, yx, yy; people rows matched to robot stamps by exact float64 equality; missing detections allowed | robot/person xy: yes. Person yaw: `yaw_rad` (optional). Person velocity: `velocity_xy_mps` (its frame is undocumented; SRPB needs world frame). **Person pose covariance: missing.** **Per-sample person presence (detection gaps): not representable** |
| VelocitySmoothness | robot **body-frame** linear velocity vx, vy (odometry twist) | **missing**. `velocity_xy_mps` is not body frame, and `linear_vel_mps` covers only vx for a non-holonomic base |
| HeadingChangeSmoothness | robot **angular velocity** (twist.angular.z) | **missing** |
| CumulativeHeadingChange | robot yaw | `yaw_rad` |
| PathLinearLength | robot x,y | `xy_m` |
| MotionEfficiency | stamps | yes |
| GoalReached | final x, y, yaw and the goal logged with the final sample | `goal_xy_m` and `goal_yaw_rad` (constant per track; SRPB logs a per-sample goal and reads the last) |

Fixture choices for the analytic encounters:
* Robot body velocity = (`np.hypot` of the analytic velocity, 0), with angular velocity 0.4 rad/s on the arc (P05,
  V03) and 0 otherwise.
* Robot yaw = atan2 of the analytic velocity, held while stopped.
* Person yaw = atan2(vy, vx), or 0 when stationary. Person velocity is analytic and in the world frame.
* Person pose covariance is 0 unless a case states otherwise. SRPB does not require a non-zero covariance,
  because the personal-space covariance keeps the sum invertible.
* Goal = the final analytic pose.

## 7. Parameters (from `main.cpp` at the pinned commit)

* `personal_space_threshold` = 0.50, with `max_method` = true (the class default).
* `goal_tolerance_xy` = 0.2 and `goal_tolerance_yaw` = 0.2. The GoalReached class default for xy is 0.1; fixture
  `class_default_xy_tolerance_0p1` covers it.
* Unused here: person_occupancy_radius 0.28, robot_circumradius 0.275 and robot_max_speed 0.55 (heading-direction
  disturbance); oscillation thresholds; group_space_threshold 0.5.
* PSI variances follow SRPB's Kirby-style rule: var_front = max(2|v|, 0.5), var_side = 2/3 var_front,
  var_rear = var_front / 2 (units m^2).

## 8. Domain (for the draft profiles)

Advertised inputs:
* N >= 2 strictly increasing float64 stamps and finite channels.
* For PSI, at least one people row whose stamp equals a robot stamp, and a covariance that stays invertible after
  the personal-space term is added.

Outside the domain, the upstream outcome is recorded as it occurs (NaN, inf, exception, indeterminate, stall).

## 9. Port numerics

`std::hypot` must be ported as `numpy.hypot`, which calls glibc `hypot`. `math.hypot` differed from glibc in
139 of 200,000 random pairs. `std::pow` must be ported as `math.pow`; `numpy.power` differed in 76 of 200,000.
`math.exp`, `sin`, `cos`, `atan2` and `fmod` matched glibc in every sample, both as scalars and through numpy
arrays. In the -O0 objects `sqrt(2*M_PI)` is folded at compile time (correctly rounded), while `pow` and `exp`
are runtime libm calls. Division and power go through IEEE helpers, so a zero divisor gives inf or NaN rather than
a Python exception. Result: all 226 value cases agree bitwise (maximum absolute difference 0.0).

## 10. Quirks and bugs found (pinned code)

1. **Return-less function on the PSI path (undefined behaviour).** In `social_nav_utils/src/gaussians.cpp`,
   lines 62-64 (Eigen overload) and 66-68 (Vector2d overload) call the 4-argument template and drop its result.
   `calculateGaussianAsymmetrical<Vector2d,Matrix2d>` (gaussians.h 110-139) calls the Vector2d overload three
   times for every PSI evaluation. Observed behaviour of the same unmodified code (fixture
   `upstream.toolchain_matrix` records component and episode outcomes):
   * g++ 12 -O0: the inner template leaves its result bits in RAX (`movq %xmm0,%rax`) and the overload returns
     `movq %rax,%xmm0`, so the intended value comes back by accident. It matches the upstream unit tests
     (0.122746777488856, 0.0106003940784025 and 0.0956295 at 1e-5). These are the fixture values.
   * g++ 13 -O0: `ud2` gives SIGILL, the effect of GCC 13's `-funreachable-traps` default at -O0.
   * g++ 13 -O0 `-fno-unreachable-traps`: the Ubuntu stack protector leaves RAX = 0, so every Gaussian is NaN and
     the episode gives `[NaN, inf, 2.2e-306, 0]`.
   * g++ 13 -O3: control falls into another function, which aborts with "stack smashing detected".
   * g++ 12 -O3: control falls into an Eigen cold path, which throws `std::bad_alloc` and terminates.
   * UBSan: gaussians.cpp:66:8 "execution reached the end of a value-returning function without returning a value".
   * An ad-hoc g++ 12 -O0 ASan build (scratch only, not in the fixtures) forwards the bare exponential. Raw
     component values changed (up to 7.7x relative); normalised values and episode metrics changed by at most
     2.4e-16 and 3.3e-16 relative, because the normalisation cancels the dropped factor. 11 of 50 runs segfaulted
     non-deterministically.

   The authors' platform (ROS Melodic, Ubuntu 18.04, g++ 7.5, Ubuntu's default stack protector, -O0 by default)
   could not be tested here. The draft profile status is `draft_toolchain_dependent`.
2. **`RelativeLocation::isFront()` is `std::abs(getAngle() <= M_PI_2)`.** The `abs` is applied to a bool, so
   "front" is every relative angle in (-pi, pi/2], and the rear variance applies only behind-left, (pi/2, pi].
   The non-unified branch uses the same `<= M_PI_2` split. Mirrored encounters differ: `p01_10hz_phase0` gives
   13.96 % and `p01_mirrored_10hz` gives 16.35 % with the same closest approach. The symmetric-repair mutation
   is rejected.
3. **Last-sample carry-over in PSI.** The next-timestamp handler is not called at the last robot sample, so
   `timed_gaussian` is not reset. The last sample's Gaussians are appended to the previous step's container,
   which is stored a second time with the previous dt. The previous values are counted twice in the violation
   share, and the duration includes that dt twice. The same handler pattern exists in FormationSpaceIntrusion and
   HeadingDirectionDisturbance, which I did not execute.
4. **Rewinder reads `people_data_.end()`.** `allPeopleInTimestepCheckedFun` (rewinder.cpp:111, called from
   the loop condition at 127) dereferences `it_ppl_` before testing `allPeopleCheckedFun()`. The result is
   unaffected because the OR is true anyway. ASan with `-D_GLIBCXX_SANITIZE_VECTOR` reports `container-overflow`
   on `person_absent_at_last_timestamp_10hz` (ad-hoc build).
5. **Rewinder stall.** A people row whose stamp is not a robot stamp is never consumed, so every later row is
   ignored (`stray_people_timestamp_stalls_rewinder`, `people_timestamps_offset_50ms`). Synchronisation depends
   on exact float64 equality of stamps.
6. **`max_elem` starts at `numeric_limits<double>::min()`** (the smallest positive normal, not `lowest()`). An
   episode whose Gaussians all underflow reports `getValueMax` = 2.2250738585072014e-306 %, and with no
   statistics at all (n1, desynchronised stamps) `getValueMin` = +inf and `getViolations` = NaN.
7. **PSI with an empty people log** returns from the constructor before `compute()`, so all getters read
   uninitialised doubles.
8. **Short logs.** `Rewinder::perform` refuses N < 2, which gives:
   * VelocitySmoothness and HeadingChangeSmoothness: NaN for N=1 (0/0) and 0.0 for N=0 (`size_t` wrap);
   * GoalReached: 1.0 for any N < 2 (flags never evaluated);
   * CumulativeHeadingChange and PathLinearLength: 0;
   * MotionEfficiency: 0 for N=1, and for N=0 a `runtime_error` ("Cannot obtain last timestamp as robot data is
     empty").
9. **CumulativeHeadingChange does not unwrap.** It sums |differences| of headings wrapped to (-pi, pi] by the
   quaternion round trip. A +-pi crossing adds about 2*pi: P05 gives 9.475 rad for 3.2 rad of turning.
10. **HeadingChangeSmoothness** differentiates the logged angular velocity, not the heading. Because that
    velocity is stored as a quaternion yaw, |w| > pi rad/s wraps (`yaw_rate_beyond_pi_wrap`).
11. **VelocitySmoothness** uses the body-frame odometry twist. Supplying world-frame velocity changes P05 from
    about 1e-16 to 0.32 m/s^2 (`p05_world_frame_velocity_10hz`).
12. **Return-less `people_msgs_utils::parseString`** (utils.h:70 template; utils.cpp:266 `std::string`
    specialisation). The logger writes every line with a non-whitespace last token, so the upstream log parsers
    take the no-return path on every line. A scratch driver traps with SIGILL under g++ 13 -O0 and works by
    accident under g++ 12 -O0. The real SRPB pipeline therefore cannot parse logs on GCC >= 13 at the upstream
    flags. The harness does not use the parsers.
13. **`main.cpp` does not compile** at the pinned commit: line 98 passes `osc_vel_lin_x_threshold`, but line 32
    declares `osc_vel_lin_xy_threshold` (the commit message says this variable was renamed). This is a static
    finding; `main.cpp` needs the logger headers.
14. **`Rewinder::createRuntimeError` has no return statement** (rewinder.cpp:330-336). The getters' out-of-range
    paths are UB, but no tested path reaches them.
15. **Reporting.** Results files use `std::fixed` with `setprecision(4)`. The logs are text with 4 decimals
    (people covariances 6). The logger round trip moves P01 100 Hz PSI from 14.116388 to 14.116407 %
    (`logger_text_p01_100hz`, a semantic diagnostic).
16. **Floating-point boundaries.** A goal offset of (0.12, 0.16) computes as `hypot` = 0.20000000000000007 > 0.2,
    so the goal is not reached. A P01 path translated by 1e6 m gives 9.599999999976717 m.

## 11. Mutations (all rejected; `tests/test_srpb_conformance.py`)

* VelocitySmoothness: dividing the mean by N; rotating to the world frame.
* HeadingChangeSmoothness: no quaternion round trip; dividing by dt^2.
* CumulativeHeadingChange: shortest-angle unwrapping repair; raw yaw.
* PathLinearLength: start-to-end displacement.
* MotionEfficiency: N*dt.
* GoalReached: raw yaw difference; the first sample's goal; the 0.1 class default; evaluating N=1.
* PSI:
  * the symmetric `isFront` repair;
  * no last-sample carry-over;
  * episode-duration normalisation;
  * velocity-independent variance;
  * ignoring the pose covariance;
  * no normalisation;
  * a zero-initialised maximum;
  * a component without scale unification.

A guard test checks that the unmutated re-assembly reproduces every PSI value case.

## 12. Open items for the lead

* Adapters and data-model channels: body-frame velocity, angular velocity, person pose covariance, per-sample
  person presence, and the frame of `velocity_xy_mps`.
* The PSI conformance decision. Its fixtures are exact for unmodified code under g++ 12 -O0, but the upstream
  behaviour is undefined and depends on the toolchain.
* The fixtures' build records give a placeholder in place of the local Docker image name.
* Forward versus backward dt weighting in PSI cannot be distinguished, because every PSI fixture uses a regular
  grid. An irregular-stamp PSI case would need regeneration and a new predeclaration.
* Not covered: formation-space intrusion, heading-direction disturbance, obstacle safety, and the
  computational, oscillation, backward-movement and in-place-rotation metrics.
* The ROS Melodic `angles` body is unverified. Both variants give identical fixtures.
