"""Stand-ins and AST extraction for the pinned iGibson CVPR 2021 social-navigation code.

Dev-only. Never imports ``socnav_metrology`` and never imports iGibson itself
(PyBullet, the renderer and RVO2 are not installed). Every upstream method used
here is AST-extracted from a SHA-256-checked file of StanfordVL/iGibson at
commit c1bc8e8a8d269ba90fa2ef029e05c656d164e25f (branch cvpr21_challenge) and
executed with its original statements. Two methods are executed with named,
whole-statement ranges replaced by one stand-in hook call each (``SPLICES``):

* ``SocialNavRandomTask.__init__``: the RVO2 simulator construction (105-112),
  pedestrian loading (117) and obstacle loading (121);
* ``SocialNavRandomTask.step``: the ORCA pedestrian motion (382-437), which is
  replaced by placing every pedestrian at its recorded position for the step.

Everything else those methods do (the parent-class ``super`` calls, the
configuration reads, the personal-space-violation block at 440-448) runs
exactly as written. The simulator, robot, pedestrians and scene are replaced
by the attribute-level stand-ins defined below.
"""

from __future__ import annotations

import ast
import hashlib
import os
import subprocess
import sys
import tempfile
import traceback
import types
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness_common import describe, encode, extract_functions, sha256_file  # noqa: E402


REPOSITORY = "https://github.com/StanfordVL/iGibson"
BRANCH = "cvpr21_challenge"
COMMIT = "c1bc8e8a8d269ba90fa2ef029e05c656d164e25f"

# path -> sha256 of the file content at COMMIT.
FILES: dict[str, str] = {
    "gibson2/tasks/social_nav_random_task.py": "20154c20445785fccf8bc9a603e5a4e5260ed3adb9f67064c350621895b21324",
    "gibson2/tasks/point_nav_fixed_task.py": "649e8267936477e3a2b30e9caf215efb202d7e7120f76fc6220c9f00768df2b7",
    "gibson2/tasks/point_nav_random_task.py": "cbcaa84fdf293d4be63a181cc9558823d86ca35ee45fcd5f85d9ac5fab1c2705",
    "gibson2/tasks/task_base.py": "f9630ebc98ffe2e0b8b5c8886b40778bceefc4c111faa96430ae063037e417ee",
    "gibson2/termination_conditions/termination_condition_base.py":
        "b5492afeed7c2a57be7b884fc099ed5d23c445df2fd63e47b2a10b577b709463",
    "gibson2/termination_conditions/max_collision.py": "bd92e91b054695abb91938940123c12141b60851e359a56470817d54634f332d",
    "gibson2/termination_conditions/timeout.py": "d3ab37cf8dc5fdd151490c1f3bc358355718fc6b95d238d7e20c07befbc87e8f",
    "gibson2/termination_conditions/out_of_bound.py": "0708ece86eeac8c0dde07aad6259c0778f46e4422f694ee9c928e9d99aeb7340",
    "gibson2/termination_conditions/point_goal.py": "53de7d1897fc8ee84cbc31f2d671bd762cc6289e50ecf33856022a3cb2dd5206",
    "gibson2/termination_conditions/pedestrian_collision.py":
        "d2352db522f923911b4624ffe5609e1c3badcc81761ff6070e64480c5b5dea58",
    "gibson2/envs/igibson_env.py": "d1f0fe91c401473423fa80a9f98a2c23350aff4c376b6ae061e58c8bcc6d3394",
    "gibson2/utils/utils.py": "b7f5716611aa436ed8b77250827e6cfe55da465109db3ddbc81d173019f623e6",
    "gibson2/examples/configs/locobot_social_nav.yaml": "a56fc1b8ca16c7046ad4e7bc1dd787f89e56063789f0be4b2b43fe03328266b8",
    # Inspected, not executed.
    "gibson2/challenge/challenge.py": "026bc074ddc32341a13bf97cab2a8b0a995f89cef47e000e8399cdacd1fb046a",
    "gibson2/objects/pedestrian.py": "3e759179aaf4395d97a097dd23b6bf45562b75921685ab332140d73fc4ea37b6",
    "LICENSE": "9b5f3a90e4f4ef2b270cd39f7786547d874085823132bf1fe12ee3cd236fa6ed",
}
# gibson2/utils/utils.py is outside the sparse checkout; its blob is read from the
# local object store (git blob id at COMMIT) with lazy fetching disabled.
UTILS_GIT_BLOB = "cef4bad3b9200a3d67c85a2ffcd51faa305a9ad1"

CONFIG_PATH = "gibson2/examples/configs/locobot_social_nav.yaml"

# (class, method) -> [(first_line, last_line, hook_name)]; each range must cover
# whole top-level statements of the method body exactly.
SPLICES: dict[tuple[str, str], list[tuple[int, int, str]]] = {
    ("SocialNavRandomTask", "__init__"): [
        (105, 112, "_standin_orca_simulator"),
        (117, 117, "_standin_load_pedestrians"),
        (121, 121, "_standin_load_obstacles"),
    ],
    ("SocialNavRandomTask", "step"): [
        (382, 437, "_standin_pedestrian_motion"),
    ],
}

# Text that must appear in each replaced range (guards against a mis-specified range).
SPLICE_MARKERS = {
    "_standin_orca_simulator": "rvo2.PyRVOSimulator",
    "_standin_load_pedestrians": "self.load_pedestrians(env)",
    "_standin_load_obstacles": "self.load_obstacles(env)",
    "_standin_pedestrian_motion": "self.orca_sim.doStep()",
}

CONDITION_NAMES = ("MaxCollision", "Timeout", "OutOfBound", "PointGoal", "PedestrianCollision")

STANDIN_NOTE = (
    "iGibsonEnv replaced by an attribute stand-in whose step/populate_info/reset_variables/"
    "load_miscellaneous_variables are the pinned methods; run_simulation is replaced by placing the robot at "
    "the recorded position for env.current_step and returning no contact links; get_state returns {}. "
    "Robot get_position returns float64 [x, y, 0.0]; pedestrians are visual-only in upstream "
    "(pedestrian.py line 13) and their get_position returns the (x, y, 0.0) tuple last set. The scene is an "
    "instance of an InteractiveIndoorScene stand-in (get_floor_height() == 0.0) with a floor map of "
    "P*800+400 free pixels so that upstream lines 27-31 yield P pedestrians. Reward functions return 0.0. "
    "Episode reset is replaced by placing robot/pedestrians at sample 0, target_pos=[gx, gy, 0.0], "
    "path_length=0.0, robot_pos=initial_pos[:2], geodesic_dist=float64 straight-line distance (enters SPL "
    "only; SPL is not recorded), personal_space_violation_steps=0, then the pinned reset_variables. "
    "The episode loop follows challenge.py lines 58-66 (step until done) and stops early when the recording "
    "has no further sample."
)


class NotRepresentable(RuntimeError):
    """The recorded input cannot be expressed through the executed upstream path."""


# ---------------------------------------------------------------------------
# Source access and extraction.
# ---------------------------------------------------------------------------


def _read_checked(root: Path, relative: str) -> tuple[bytes, str]:
    path = root / relative
    if path.exists():
        data = path.read_bytes()
        access = "working tree"
    elif relative == "gibson2/utils/utils.py":
        env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
        blob = subprocess.run(["git", "-C", str(root), "rev-parse", f"{COMMIT}:{relative}"], check=True,
                              capture_output=True, text=True, env=env).stdout.strip()
        if blob != UTILS_GIT_BLOB:
            raise RuntimeError(f"unexpected blob id for {relative}: {blob}")
        data = subprocess.run(["git", "-C", str(root), "cat-file", "blob", blob], check=True,
                              capture_output=True, env=env).stdout
        access = f"git object store (blob {blob}, lazy fetch disabled)"
    else:
        raise FileNotFoundError(path)
    actual = hashlib.sha256(data).hexdigest()
    if actual != FILES[relative]:
        raise RuntimeError(f"source hash mismatch for {relative}: expected {FILES[relative]}, got {actual}")
    return data, access


def _extract(root: Path, relative: str, names: list[str], namespace: dict[str, Any],
             class_methods: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """harness_common.extract_functions on a hash-checked copy of the pinned file."""

    data, access = _read_checked(root, relative)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / Path(relative).name
        copy.write_bytes(data)
        _, records = extract_functions(copy, FILES[relative], names, namespace, class_methods=class_methods)
    return {"path": relative, "sha256": FILES[relative], "access": access, "functions": records}


def _extract_spliced(root: Path, relative: str, class_name: str, method: str,
                     namespace: dict[str, Any]) -> dict[str, Any]:
    """Extract one method, replacing declared whole-statement ranges by hook calls."""

    data, access = _read_checked(root, relative)
    text = data.decode("utf-8")
    lines = text.splitlines()
    tree = ast.parse(text, filename=relative)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    if len(classes) != 1:
        raise RuntimeError(f"expected one class {class_name} in {relative}")
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == method]
    if len(methods) != 1:
        raise RuntimeError(f"expected one {class_name}.{method} in {relative}")
    node = methods[0]
    ranges = SPLICES[(class_name, method)]
    body: list[ast.stmt] = []
    replaced: list[dict[str, Any]] = []
    for first, last, hook in ranges:
        starts = [stmt for stmt in node.body if stmt.lineno == first]
        ends = [stmt for stmt in node.body if stmt.end_lineno == last]
        if len(starts) != 1 or len(ends) != 1:
            raise RuntimeError(f"splice {first}-{last} does not align with statements of {class_name}.{method}")
        snippet = "\n".join(lines[first - 1:last])
        if SPLICE_MARKERS[hook] not in snippet:
            raise RuntimeError(f"splice {first}-{last} does not contain {SPLICE_MARKERS[hook]!r}")
    kept: list[list[int]] = []
    for stmt in node.body:
        hit = [r for r in ranges if r[0] <= stmt.lineno and stmt.end_lineno <= r[1]]
        partial = [r for r in ranges if not hit and (r[0] <= stmt.lineno <= r[1] or r[0] <= stmt.end_lineno <= r[1])]
        if partial:
            raise RuntimeError(f"statement {stmt.lineno}-{stmt.end_lineno} straddles a splice boundary")
        if hit:
            first, last, hook = hit[0]
            if stmt.lineno == first:
                call = ast.Expr(ast.Call(ast.Name(hook, ast.Load()),
                                         [ast.Name("self", ast.Load()), ast.Name("env", ast.Load())], []))
                body.append(ast.copy_location(call, stmt))
                replaced.append({"lines": [first, last], "replaced_by": hook})
            continue
        body.append(stmt)
        kept.append([stmt.lineno, stmt.end_lineno])
    node.body = body
    node.decorator_list = []
    node.name = f"{class_name}__{method}"
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), relative, "exec"), namespace)
    return {
        "path": relative,
        "sha256": FILES[relative],
        "access": access,
        "functions": [{"name": f"{class_name}.{method}", "lines": [methods[0].lineno, methods[0].end_lineno],
                       "executed_statement_lines": kept, "replaced_statement_ranges": replaced}],
    }


def load_config(root: Path) -> dict[str, Any]:
    """Parse the pinned challenge config as gibson2.utils.utils.parse_config does (yaml FullLoader)."""

    data, _ = _read_checked(root, CONFIG_PATH)
    return yaml.load(data.decode("utf-8"), Loader=yaml.FullLoader)


# ---------------------------------------------------------------------------
# Object stand-ins.
# ---------------------------------------------------------------------------


class RobotStandIn:
    """Locobot base: get_position returns a float64 numpy array [x, y, z]."""

    def __init__(self, xy: np.ndarray):
        self.set_xy(xy)

    def set_xy(self, xy: np.ndarray) -> None:
        self._position = np.array([float(xy[0]), float(xy[1]), 0.0], dtype=np.float64)

    def get_position(self) -> np.ndarray:
        return self._position.copy()


class PedestrianStandIn:
    """Visual-only pedestrian body: get_position returns the (x, y, z) tuple last set."""

    def __init__(self, xy: np.ndarray):
        self.set_position((float(xy[0]), float(xy[1]), 0.0))

    def set_position(self, pos: Any) -> None:
        self._position = tuple(float(value) for value in pos)

    def get_position(self) -> tuple[float, float, float]:
        return self._position


class RewardStandIn:
    def __init__(self, config: dict[str, Any]):
        self.config = config

    def get_reward(self, task: Any, env: Any) -> float:
        return 0.0


class RecordingCondition:
    """Transparent proxy that logs each (done, success) returned by a termination condition."""

    def __init__(self, inner: Any, log: dict[str, list[tuple[Any, Any]]]):
        self._inner = inner
        self._log = log.setdefault(type(inner).__name__, [])

    def get_termination(self, task: Any, env: Any) -> tuple[Any, Any]:
        done, success = self._inner.get_termination(task, env)
        self._log.append((done, success))
        return done, success

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _unexpected(name: str) -> Callable[..., Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"stand-in {name} must not be reached on the executed path")

    return fail


# ---------------------------------------------------------------------------
# Loading the executable API.
# ---------------------------------------------------------------------------


def load(root: Path) -> dict[str, Any]:
    ns: dict[str, Any] = {"np": np}
    records: list[dict[str, Any]] = []
    records.append(_extract(root, "gibson2/utils/utils.py", ["l2_distance"], ns))

    # Termination conditions.
    records.append(_extract(root, "gibson2/termination_conditions/termination_condition_base.py", [], ns,
                            {"BaseTerminationCondition": ["__init__"]}))
    for relative, name in (
        ("gibson2/termination_conditions/max_collision.py", "MaxCollision"),
        ("gibson2/termination_conditions/timeout.py", "Timeout"),
        ("gibson2/termination_conditions/out_of_bound.py", "OutOfBound"),
        ("gibson2/termination_conditions/point_goal.py", "PointGoal"),
        ("gibson2/termination_conditions/pedestrian_collision.py", "PedestrianCollision"),
    ):
        records.append(_extract(root, relative, [], ns, {name: ["__init__", "get_termination"]}))

    class BaseTerminationCondition:
        __init__ = ns["BaseTerminationCondition____init__"]

    conditions: dict[str, type] = {"BaseTerminationCondition": BaseTerminationCondition}
    for name in CONDITION_NAMES:
        conditions[name] = type(name, (BaseTerminationCondition,), {
            "__init__": ns[f"{name}____init__"],
            "get_termination": ns[f"{name}__get_termination"],
        })
    ns.update(conditions)

    # Scene class referenced by OutOfBound (isinstance check) and PointNavFixedTask.reset_scene.
    class InteractiveIndoorScene:
        def __init__(self, pedestrian_count: int):
            # 0.01 m^2 per pixel; upstream: num_pedestrians = max(1, int(pixels / 100 / 8)).
            self.floor_map = [np.ones((1, pedestrian_count * 800 + 400), dtype=np.uint8)]

        def get_floor_height(self, floor: int = 0) -> float:
            return 0.0

    class StaticIndoorScene:
        pass

    ns.update(InteractiveIndoorScene=InteractiveIndoorScene, StaticIndoorScene=StaticIndoorScene,
              PotentialReward=RewardStandIn, CollisionReward=RewardStandIn, PointGoalReward=RewardStandIn,
              VisualMarker=_unexpected("VisualMarker"), p=types.SimpleNamespace(), rvo2=types.SimpleNamespace())

    # Tasks.
    records.append(_extract(root, "gibson2/tasks/task_base.py", [], ns,
                            {"BaseTask": ["__init__", "get_reward", "get_termination"]}))
    records.append(_extract(root, "gibson2/tasks/point_nav_fixed_task.py", [], ns,
                            {"PointNavFixedTask": ["__init__", "load_visualization", "get_termination",
                                                   "step_visualization", "step"]}))
    records.append(_extract(root, "gibson2/tasks/point_nav_random_task.py", [], ns,
                            {"PointNavRandomTask": ["__init__"]}))
    social_init = _extract_spliced(root, "gibson2/tasks/social_nav_random_task.py", "SocialNavRandomTask",
                                   "__init__", ns)
    social_step = _extract_spliced(root, "gibson2/tasks/social_nav_random_task.py", "SocialNavRandomTask",
                                   "step", ns)
    social_term = _extract(root, "gibson2/tasks/social_nav_random_task.py", [], ns,
                           {"SocialNavRandomTask": ["get_termination"]})
    records.append({**social_term, "functions": social_init["functions"] + social_step["functions"]
                    + social_term["functions"]})

    class BaseTask:
        __init__ = ns["BaseTask____init__"]
        get_reward = ns["BaseTask__get_reward"]
        get_termination = ns["BaseTask__get_termination"]

    class PointNavFixedTask(BaseTask):
        __init__ = ns["PointNavFixedTask____init__"]
        load_visualization = ns["PointNavFixedTask__load_visualization"]
        get_termination = ns["PointNavFixedTask__get_termination"]
        step_visualization = ns["PointNavFixedTask__step_visualization"]
        step = ns["PointNavFixedTask__step"]

    class PointNavRandomTask(PointNavFixedTask):
        __init__ = ns["PointNavRandomTask____init__"]

    class SocialNavRandomTask(PointNavRandomTask):
        __init__ = ns["SocialNavRandomTask____init__"]
        step = ns["SocialNavRandomTask__step"]
        get_termination = ns["SocialNavRandomTask__get_termination"]

    ns.update(BaseTask=BaseTask, PointNavFixedTask=PointNavFixedTask, PointNavRandomTask=PointNavRandomTask,
              SocialNavRandomTask=SocialNavRandomTask)

    # Hooks replacing the spliced statement ranges.
    def _standin_orca_simulator(self: Any, env: Any) -> None:
        self.orca_sim = None  # no ORCA: pedestrians follow the recording

    def _standin_load_pedestrians(self: Any, env: Any) -> None:
        tracks = env.recorded_pedestrians_xy
        if self.num_pedestrians != len(tracks):
            raise NotRepresentable(
                f"upstream lines 27-31 instantiate {self.num_pedestrians} pedestrian(s); recording has {len(tracks)}")
        self.pedestrians = [PedestrianStandIn(track[0]) for track in tracks]
        self.orca_pedestrians = list(range(1, len(tracks) + 1))

    def _standin_load_obstacles(self: Any, env: Any) -> None:
        return None

    def _standin_pedestrian_motion(self: Any, env: Any) -> None:
        for ped, track in zip(self.pedestrians, env.recorded_pedestrians_xy, strict=True):
            x, y = track[env.current_step]
            ped.set_position((float(x), float(y), ped.get_position()[2]))

    ns.update(_standin_orca_simulator=_standin_orca_simulator, _standin_load_pedestrians=_standin_load_pedestrians,
              _standin_load_obstacles=_standin_load_obstacles, _standin_pedestrian_motion=_standin_pedestrian_motion)

    # Environment.
    records.append(_extract(root, "gibson2/envs/igibson_env.py", [], ns,
                            {"iGibsonEnv": ["load_miscellaneous_variables", "populate_info", "step",
                                            "reset_variables"]}))

    class EnvStandIn:
        load_miscellaneous_variables = ns["iGibsonEnv__load_miscellaneous_variables"]
        populate_info = ns["iGibsonEnv__populate_info"]
        step = ns["iGibsonEnv__step"]
        reset_variables = ns["iGibsonEnv__reset_variables"]

        def __init__(self, config: dict[str, Any], robot_xy: np.ndarray, pedestrians_xy: list[np.ndarray]):
            self.config = config
            self.mode = "headless"
            self.automatic_reset = False
            self.action_timestep = 1.0 / 10.0
            self.recorded_robot_xy = robot_xy
            self.recorded_pedestrians_xy = pedestrians_xy
            self.scene = InteractiveIndoorScene(len(pedestrians_xy))
            self.robots = [RobotStandIn(robot_xy[0])]
            self.load_miscellaneous_variables()

        def run_simulation(self) -> list[Any]:
            self.robots[0].set_xy(self.recorded_robot_xy[self.current_step])
            return []

        def get_state(self, collision_links: Any = ()) -> dict[str, Any]:
            return {}

    for relative in ("gibson2/challenge/challenge.py", "gibson2/objects/pedestrian.py", CONFIG_PATH, "LICENSE"):
        _, access = _read_checked(root, relative)
        use = {
            "gibson2/challenge/challenge.py": "inspected: episode loop (58-66) steps until done and accumulates the "
                                              "final info['success'], info['psc'], info['stl']; not executed",
            "gibson2/objects/pedestrian.py": "inspected: Pedestrian(visual_only=True) by default (line 13): no "
                                             "collision shape, so no physics contacts with the robot",
            CONFIG_PATH: "parsed with yaml FullLoader as parse_config does; dist_tol 0.36, max_step 500, "
                         "orca_radius 0.5, pedestrian_collision_threshold 0.3, max_collisions_allowed 500",
            "LICENSE": "MIT, Copyright (c) 2017 Stanford Vision and Learning Group",
        }[relative]
        records.append({"path": relative, "sha256": FILES[relative], "access": access,
                        "functions": [{"name": Path(relative).name, "use": use}]})

    return {"ns": ns, "Env": EnvStandIn, "SocialNavRandomTask": SocialNavRandomTask, "records": records,
            "config": load_config(root)}


# ---------------------------------------------------------------------------
# One recorded episode through the pinned code.
# ---------------------------------------------------------------------------

DELETE = object()


def run_episode(api: dict[str, Any], robot_xy: np.ndarray, pedestrians_xy: list[np.ndarray], goal_xy: np.ndarray,
                config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config = dict(api["config"])
    for key, value in (config_overrides or {}).items():
        if value is DELETE:
            config.pop(key, None)
        else:
            config[key] = value
    robot_xy = np.asarray(robot_xy, dtype=np.float64)
    pedestrians_xy = [np.asarray(track, dtype=np.float64) for track in pedestrians_xy]
    env = api["Env"](config, robot_xy, pedestrians_xy)
    task = api["SocialNavRandomTask"](env)
    env.task = task
    log: dict[str, list[tuple[Any, Any]]] = {}
    by_name = {type(c).__name__: c for c in task.termination_conditions}
    resolved = {
        "termination_condition_order": [type(c).__name__ for c in task.termination_conditions],
        "num_pedestrians": task.num_pedestrians,
        "orca_radius": task.orca_radius,
        "dist_tol": by_name["PointGoal"].dist_tol,
        "task_dist_tol": task.dist_tol,
        "pedestrian_collision_threshold": by_name["PedestrianCollision"].pedestrian_collision_threshold,
        "max_step_timeout": by_name["Timeout"].max_step,
        "max_step_psc_denominator": env.config.get("max_step", 500),  # expression of social_nav_random_task.py 546
        "max_collisions_allowed": by_name["MaxCollision"].max_collisions_allowed,
        "fall_off_thresh": by_name["OutOfBound"].fall_off_thresh,
        "offline_eval": task.offline_eval,
    }
    task.termination_conditions = [RecordingCondition(c, log) for c in task.termination_conditions]

    # Reset stand-in (reset_agent effects on the quantities used), then the pinned reset_variables.
    start = robot_xy[0]
    task.initial_pos = np.array([start[0], start[1], 0.0], dtype=np.float64)
    task.target_pos = np.array([float(goal_xy[0]), float(goal_xy[1]), 0.0], dtype=np.float64)
    env.robots[0].set_xy(start)
    task.path_length = 0.0
    task.robot_pos = task.initial_pos[:2]
    task.geodesic_dist = np.float64(np.linalg.norm(task.target_pos[:2] - task.initial_pos[:2]))
    task.personal_space_violation_steps = 0
    env.reset_variables()

    available = len(robot_xy) - 1
    per_step: dict[str, list[Any]] = {"done": [], "success": [], "psc": [], "personal_space_violation_steps": []}
    native_types: dict[str, Any] = {}
    info = None
    done = False
    while env.current_step < available:
        _, _, done, info = env.step(None)
        per_step["done"].append(bool(done))
        per_step["success"].append(bool(info["success"]))
        per_step["psc"].append(float(info["psc"]))
        per_step["personal_space_violation_steps"].append(int(task.personal_space_violation_steps))
        native_types = {"done": describe(done), "success": describe(info["success"]), "psc": describe(info["psc"]),
                        "personal_space_violation_steps": describe(task.personal_space_violation_steps)}
        if done:
            break
    counts = [0] + per_step["personal_space_violation_steps"]
    per_step["personal_space_violation"] = [bool(b - a) for a, b in zip(counts[:-1], counts[1:])]
    conditions = {name: {"done": [bool(d) for d, _ in log.get(name, [])],
                         "success": [bool(s) for _, s in log.get(name, [])]} for name in CONDITION_NAMES}
    executed = len(per_step["done"])
    final = None
    if info is not None:
        final = {"done": bool(done), "success": bool(info["success"]), "psc": float(info["psc"]),
                 "episode_length": int(info["episode_length"]), "collision_step": int(info["collision_step"])}
    terminating = [name for name in CONDITION_NAMES if executed and conditions[name]["done"][-1]]
    return {
        "steps_available": available,
        "steps_executed": executed,
        "resolved_parameters": resolved,
        "per_step": per_step,
        "conditions": conditions,
        "final_info": final,
        "terminating_conditions": terminating,
        "native_types": native_types,
    }


def execute_episode(api: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """harness_common.execute semantics for the dict-valued episode record."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="warn"):
            try:
                record = run_episode(api, *args, **kwargs)
            except NotRepresentable as exc:
                return {"kind": "not_representable", "message": str(exc),
                        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught})}
            except Exception as exc:  # noqa: BLE001 - upstream behavior is the evidence
                frames = traceback.extract_tb(exc.__traceback__)
                return {"kind": "exception", "type": type(exc).__name__, "message": str(exc),
                        "raised_in": frames[-1].name if frames else None,
                        "raised_at_line": frames[-1].lineno if frames else None,
                        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught})}
    return {"kind": "value", "record": record,
            "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught})}


def encode_tree(value: Any) -> Any:
    """harness_common.encode extended to dicts and strings."""

    if isinstance(value, dict):
        return {str(key): encode_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_tree(item) for item in value]
    if isinstance(value, str):
        return value
    return encode(value)
