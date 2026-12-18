"""Hash-checked loader and stand-ins for executing pinned CrowdNav++ code (dev only).

This module never imports ``socnav_metrology``, torch, gym, baselines or rvo2.
It executes, at Shuijing725/CrowdNav_Prediction_AttnGraph commit
390773137be04ed14e27620dc5fd7c5e1a5b1f62, the unmodified source of:

* AST-extracted methods ``CrowdSimVarNum.calc_human_future_traj`` and
  ``CrowdSimVarNum.calc_reward`` (crowd_sim/envs/crowd_sim_var_num.py),
  ``CrowdSim.detect_visible`` and ``CrowdSim.get_num_human_in_fov``
  (crowd_sim/envs/crowd_sim.py);
* the ``self.<attr> = ...`` statements of ``CrowdSim.configure`` that set the
  metric parameters (time_limit, time_step, rewards, discomfort_dist,
  robot_fov, human_fov, predict_steps, pred_interval, buffer_len);
* the classes/namedtuples of crowd_sim/envs/utils/{info,state,action}.py and the
  accessors ``Agent.get_position/get_goal_position/get_observable_state_list/
  get_full_state_list/get_full_state_list_noV`` (agent.py);
* ``rl/evaluation.evaluate`` (the test-episode loop and metric aggregation);
* ``DummyVecEnv.step_async/step_wait/reset/_save_obs/_obs_from_buf``
  (rl/networks/dummy_vec_env.py, the vectorised env test.py uses), with
  ``copy_obs_dict``/``dict_to_obs`` from the repository's vendored
  rl/vec_env/util.py;
* ``VecPyTorch.reset/step_async/step_wait`` (rl/networks/envs.py).

Stand-ins (documented in NOTES.md): a replay environment that plays a recorded
episode in place of ``CrowdSimPred.step``/``CrowdSimVarNum.reset`` (keeping the
upstream call order: future trajectory -> calc_reward -> move -> global_time
+= time_step -> visibility), replay humans whose ground-truth lookahead returns
the recorded future sample, a minimal torch tensor, a baselines
``bench.Monitor`` pass-through, and a logging capture.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import io
import sys
import types
import warnings
from collections import namedtuple
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HARNESS_DIR = Path(__file__).resolve().parents[1]
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
from harness_common import extract_functions, sha256_file  # noqa: E402

REPOSITORY = "https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph"
COMMIT = "390773137be04ed14e27620dc5fd7c5e1a5b1f62"

FILES: dict[str, tuple[str, str]] = {
    "crowd_sim_var_num": ("crowd_sim/envs/crowd_sim_var_num.py",
                          "6ce1e2545f287e0a81b3fce91c05e1e16eeefe2441da9f3497ac5520611a737a"),
    "crowd_sim": ("crowd_sim/envs/crowd_sim.py", "096f694ca8f92b98eb715af9314fa86f96b1fbf825d5a01ed52b036e91d0973d"),
    "info": ("crowd_sim/envs/utils/info.py", "ed0363b00921aa9f9e3439da074e52ea5905d21c6b2976c2bb3e969bc25d6209"),
    "state": ("crowd_sim/envs/utils/state.py", "c16f977102b9fa6a0e5230a50f67da631295f18b5b5e7f46449aced958e25eca"),
    "action": ("crowd_sim/envs/utils/action.py", "643a2ebf410f503e8d667baa154d12254eaa9efcbbb45cd1ab265fb31887ed5b"),
    "agent": ("crowd_sim/envs/utils/agent.py", "a2afb7609a8560c6b88069bafa631c7779950d8a1dae272dd4de650fa92da822"),
    "evaluation": ("rl/evaluation.py", "1d939d54ee6348069a2b00ceb48e3e9e6cefece70f4787cc2063cacee5b9ce35"),
    "dummy_vec_env": ("rl/networks/dummy_vec_env.py",
                      "c93133484f022a1ce8cd496248e6c00abca7bafbc31fd48ca50705c212328f45"),
    "vec_util": ("rl/vec_env/util.py", "1e42beda55d836b79599e4d69373604e5d21ef95c7d57f1967b48912bb9c4994"),
    "envs": ("rl/networks/envs.py", "9c179722935c8943458fbde98e45a76b615a28da08175604c5ce120d2ed9f847"),
}

INSPECTED: dict[str, tuple[str, str, str]] = {
    "crowd_sim_pred": ("crowd_sim/envs/crowd_sim_pred.py",
                       "5a3d9dad2e2f0c1de7ea8cefdd4c8357c054191a4c4f14f06167500cdadf9854",
                       "CrowdSimPred.step (100-213) call order and CrowdSimPred.calc_reward (216-233: adds only a "
                       "reward term; episode_info comes from CrowdSimVarNum.calc_reward); replaced by the replay env"),
    "crowd_sim_pred_real_gst": ("crowd_sim/envs/crowd_sim_pred_real_gst.py",
                                "80a7c8f32d44ebb5d12ebeeb3608a2df9609c1bccc8d554242d1b734ed3d870c",
                                "CrowdSimPredRealGST.calc_reward (97-101) calls CrowdSimVarNum.calc_reward unchanged"),
    "config": ("crowd_nav/configs/config.py", "656edb96a3c45eda92c22f0a253bd4f2c1de328c2720d41ed01b8aa87d742389",
               "default parameters; byte-identical to trained_models/GST_predictor_rand/configs/config.py"),
    "test": ("test.py", "749b0187b8454fa428b62ba98fe06ba249cb5f6bf8febf88c30de2b8274d8889",
             "caller: make_vec_envs(..., 1 process) -> DummyVecEnv + VecPyTorch; config from the model directory; "
             "evaluate(..., test_size=config.env.test_size)"),
    "requirements": ("requirements.txt", "c3a52ade443e3cf3498575703d41af7bc77608a4b9e49d157c45b32a5dd9c151",
                     "pins numpy==1.20.3 (legacy scalar promotion; see NOTES.md path-length accumulator)"),
    "licence": ("LICENSE", "80bac5b771dfc0812273b8a482558b02116d1c78c8d6beb7a17dfd7ff584a139",
                "MIT, Copyright (c) 2023 Shuijing Liu"),
}

CONFIGURE_ATTRIBUTES = [
    "time_limit", "time_step", "success_reward", "collision_penalty", "discomfort_dist",
    "discomfort_penalty_factor", "robot_fov", "human_fov", "predict_steps", "pred_interval", "buffer_len",
]

SUBSTITUTE_NOTE = (
    "Replay environment in place of CrowdSimPred.step/CrowdSimVarNum.reset: per step it calls the executed "
    "calc_human_future_traj('truth') (test phase), then the executed CrowdSimVarNum.calc_reward(action, "
    "danger_zone='future'), then moves robot and humans to the next recorded sample (not on the terminal step: "
    "that state is discarded by the DummyVecEnv auto-reset), adds time_step to global_time, and recomputes "
    "visibility with the executed get_num_human_in_fov; reset sets global_time=0 (int) and the recorded initial "
    "state. Replay humans answer act_joint_state/one_step_lookahead with the recorded future sample (ORCA "
    "lookahead not executed); samples beyond the recording are returned as NaN and flagged. torch is a minimal "
    "numpy-backed tensor; baselines bench.Monitor is a pass-through adding info['episode'] on done; logging "
    "captures evaluate()'s formatted report; evaluate() locals are captured when it calls eval_envs.close(). "
    "config.robot.policy='orca' selects evaluate()'s no-network branch; the action it produces is ignored by the "
    "replay."
)


class RecordingExhausted(RuntimeError):
    """The recorded episode ends before upstream would stop stepping."""


# ---------------------------------------------------------------------------
# AST extraction beyond harness_common.extract_functions
# ---------------------------------------------------------------------------


def _parse_checked(source: Path, expected_sha256: str) -> ast.Module:
    actual = sha256_file(source)
    if actual != expected_sha256:
        raise RuntimeError(f"source hash mismatch for {source}: expected {expected_sha256}, got {actual}")
    return ast.parse(source.read_text(encoding="utf-8"), filename=str(source))


def extract_toplevel(source: Path, expected_sha256: str, names: list[str],
                     namespace: dict[str, Any]) -> list[dict[str, Any]]:
    """Execute named top-level classes, functions or single-name assignments."""

    tree = _parse_checked(source, expected_sha256)
    selected: list[ast.stmt] = []
    records: list[dict[str, Any]] = []
    for name in names:
        matches = [
            node for node in tree.body
            if (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name)
            or (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name)
        ]
        if len(matches) != 1:
            raise RuntimeError(f"expected one top-level {name} in {source}, found {len(matches)}")
        selected.append(matches[0])
        records.append({"name": name, "lines": [matches[0].lineno, matches[0].end_lineno]})
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return records


def extract_self_assignments(source: Path, expected_sha256: str, class_name: str, method_name: str,
                             attributes: list[str], namespace: dict[str, Any],
                             function_name: str) -> list[dict[str, Any]]:
    """Compile the ``self.<attr> = ...`` statements of one method into ``function_name(self, config)``.

    Statements keep their source order; every requested attribute must be
    assigned exactly once at the top level of the method body.
    """

    tree = _parse_checked(source, expected_sha256)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    if len(classes) != 1:
        raise RuntimeError(f"expected one class {class_name} in {source}")
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == method_name]
    if len(methods) != 1:
        raise RuntimeError(f"expected one {class_name}.{method_name} in {source}")
    statements = [
        node for node in methods[0].body
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Attribute) and isinstance(node.targets[0].value, ast.Name)
        and node.targets[0].value.id == "self" and node.targets[0].attr in attributes
    ]
    assigned = [node.targets[0].attr for node in statements]
    if sorted(assigned) != sorted(attributes):
        raise RuntimeError(f"{class_name}.{method_name}: expected single assignments of {attributes}, got {assigned}")
    template = ast.parse(f"def {function_name}(self, config):\n    pass\n")
    template.body[0].body = statements
    exec(compile(ast.fix_missing_locations(template), str(source), "exec"), namespace)
    return [{"name": f"{class_name}.{method_name}: self.{node.targets[0].attr} = ...",
             "lines": [node.lineno, node.end_lineno]} for node in statements]


# ---------------------------------------------------------------------------
# torch / baselines / logging stand-ins
# ---------------------------------------------------------------------------


def _raw(value: Any) -> Any:
    return value._array if isinstance(value, Tensor) else value


class Tensor:
    """numpy-backed stand-in for the torch.Tensor operations evaluate() and VecPyTorch use."""

    def __init__(self, array: Any):
        self._array = np.asarray(array)

    def __getitem__(self, index: Any) -> "Tensor":
        return Tensor(self._array[index])

    def cpu(self) -> "Tensor":
        return self

    def numpy(self) -> np.ndarray:  # torch.Tensor.numpy shares memory with the tensor
        return self._array

    def to(self, *args: Any, **kwargs: Any) -> "Tensor":
        return self

    def float(self) -> "Tensor":
        return Tensor(self._array.astype(np.float32))

    def unsqueeze(self, dim: int) -> "Tensor":
        return Tensor(np.expand_dims(self._array, dim))

    def squeeze(self, dim: int) -> "Tensor":
        return Tensor(np.squeeze(self._array, dim))

    def __add__(self, other: Any) -> "Tensor":
        return Tensor(self._array + _raw(other))

    def __radd__(self, other: Any) -> "Tensor":
        return Tensor(_raw(other) + self._array)

    def __len__(self) -> int:
        return len(self._array)

    def __format__(self, spec: str) -> str:
        return format(str(self._array), spec)

    def __repr__(self) -> str:
        return f"tensor({self._array!r})"


class LongTensor(Tensor):
    pass


def _zeros(*shape: Any, device: Any = None, dtype: Any = None) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        shape = tuple(shape[0])
    return Tensor(np.zeros(shape, dtype=np.float32))


def _tensor(data: Any, dtype: Any = None, device: Any = None) -> Tensor:
    return Tensor(np.asarray(data, dtype=np.float32 if dtype in (None, np.float32) else dtype))


TORCH = types.SimpleNamespace(
    zeros=_zeros,
    tensor=_tensor,
    from_numpy=Tensor,
    float32=np.float32,
    LongTensor=LongTensor,
    no_grad=contextlib.nullcontext,
)


class LogCapture:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str, *args: Any) -> None:
        self.messages.append(message % args if args else message)


class MonitorStandIn:
    """baselines bench.Monitor pass-through (allow_early_resets=True): adds info['episode'] on done."""

    def __init__(self, env: Any):
        self.env = env
        self.rewards: list[float] = []

    def reset(self, **kwargs: Any) -> Any:
        self.rewards = []
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> Any:
        ob, rew, done, info = self.env.step(action)
        self.rewards.append(rew)
        if done:
            info["episode"] = {"r": round(float(sum(self.rewards)), 6), "l": len(self.rewards), "t": 0.0}
        return ob, rew, done, info


# ---------------------------------------------------------------------------
# Loading pinned upstream code
# ---------------------------------------------------------------------------


@dataclass
class Upstream:
    root: Path
    namespaces: dict[str, dict[str, Any]]
    records: list[dict[str, Any]]


def load(root: Path) -> Upstream:
    root = Path(root)
    records: list[dict[str, Any]] = []
    spaces: dict[str, dict[str, Any]] = {}

    def record(key: str, functions: list[dict[str, Any]], use: str = "executed") -> None:
        path, sha = FILES[key]
        records.append({"path": path, "sha256": sha, "functions": functions, "use": use})

    info_ns: dict[str, Any] = {}
    record("info", extract_toplevel(root / FILES["info"][0], FILES["info"][1],
                                    ["Timeout", "ReachGoal", "Danger", "Collision", "OutRoad", "Nothing"], info_ns))
    info_classes = {name: info_ns[name] for name in ("Timeout", "ReachGoal", "Danger", "Collision", "OutRoad", "Nothing")}
    state_ns: dict[str, Any] = {"namedtuple": namedtuple, "np": np}
    record("state", extract_toplevel(root / FILES["state"][0], FILES["state"][1],
                                     ["FullState", "ObservableState", "JointState"], state_ns))
    action_ns: dict[str, Any] = {"namedtuple": namedtuple}
    record("action", extract_toplevel(root / FILES["action"][0], FILES["action"][1], ["ActionXY", "ActionRot"],
                                      action_ns))
    agent_ns: dict[str, Any] = {"np": np, "norm": np.linalg.norm}
    _, agent_records = extract_functions(
        root / FILES["agent"][0], FILES["agent"][1], [], agent_ns,
        class_methods={"Agent": ["get_position", "get_goal_position", "get_observable_state_list",
                                 "get_full_state_list", "get_full_state_list_noV"]})
    record("agent", agent_records)
    var_ns: dict[str, Any] = {
        "np": np, "norm": np.linalg.norm, "copy": copy, "JointState": state_ns["JointState"],
        "ActionXY": action_ns["ActionXY"], "ActionRot": action_ns["ActionRot"], **info_classes,
    }
    _, var_records = extract_functions(
        root / FILES["crowd_sim_var_num"][0], FILES["crowd_sim_var_num"][1], [], var_ns,
        class_methods={"CrowdSimVarNum": ["calc_human_future_traj", "calc_reward", "reset"]})
    record("crowd_sim_var_num", var_records)
    sim_ns: dict[str, Any] = {"np": np, "norm": np.linalg.norm, **info_classes}
    _, sim_records = extract_functions(
        root / FILES["crowd_sim"][0], FILES["crowd_sim"][1], [], sim_ns,
        class_methods={"CrowdSim": ["detect_visible", "get_num_human_in_fov"]})
    sim_records += extract_self_assignments(root / FILES["crowd_sim"][0], FILES["crowd_sim"][1], "CrowdSim",
                                            "configure", CONFIGURE_ATTRIBUTES, sim_ns, "CrowdSim__configure_selected")
    sim_records += extract_self_assignments(root / FILES["crowd_sim"][0], FILES["crowd_sim"][1], "CrowdSim",
                                            "configure", ["case_capacity", "case_size", "case_counter"], sim_ns,
                                            "CrowdSim__configure_cases")
    record("crowd_sim", sim_records)
    eval_ns: dict[str, Any] = {"np": np, "torch": TORCH, **info_classes}
    _, eval_records = extract_functions(root / FILES["evaluation"][0], FILES["evaluation"][1], ["evaluate"], eval_ns)
    record("evaluation", eval_records)
    util_ns: dict[str, Any] = {"np": np}
    _, util_records = extract_functions(root / FILES["vec_util"][0], FILES["vec_util"][1],
                                        ["copy_obs_dict", "dict_to_obs"], util_ns)
    record("vec_util", util_records, use="executed as the stand-in for baselines.common.vec_env.util "
                                         "(the repository's vendored copy)")
    dve_ns: dict[str, Any] = {"np": np, "copy": copy, "dict_to_obs": util_ns["dict_to_obs"],
                              "copy_obs_dict": util_ns["copy_obs_dict"]}
    _, dve_records = extract_functions(
        root / FILES["dummy_vec_env"][0], FILES["dummy_vec_env"][1], [], dve_ns,
        class_methods={"DummyVecEnv": ["step_async", "step_wait", "reset", "_save_obs", "_obs_from_buf"]})
    record("dummy_vec_env", dve_records)
    envs_ns: dict[str, Any] = {"np": np, "torch": TORCH}
    _, envs_records = extract_functions(root / FILES["envs"][0], FILES["envs"][1], [], envs_ns,
                                        class_methods={"VecPyTorch": ["reset", "step_async", "step_wait"]})
    record("envs", envs_records)
    for key, (path, sha, use) in INSPECTED.items():
        actual = sha256_file(root / path)
        if actual != sha:
            raise RuntimeError(f"source hash mismatch for {path}: expected {sha}, got {actual}")
        records.append({"path": path, "sha256": sha, "functions": [], "use": f"inspected, not executed: {use}"})
    spaces.update(info=info_ns, state=state_ns, action=action_ns, agent=agent_ns, var=var_ns, sim=sim_ns,
                  evaluation=eval_ns, dve=dve_ns, envs=envs_ns)
    return Upstream(root=root, namespaces=spaces, records=records)


# ---------------------------------------------------------------------------
# Replay environment
# ---------------------------------------------------------------------------


@dataclass
class EpisodeSpec:
    robot_xy: np.ndarray                 # (N, 2) recorded robot centres on the time_step grid
    goal_xy: tuple[float, float]
    humans_xy: np.ndarray                # (H, M, 2) recorded human centres on the same grid (M may exceed N)
    humans_radius: list[float]
    phantom_reset_robot_xy: tuple[float, float] | None = None  # start of the auto-reset episode


def make_config(*, time_step: float, time_limit: float = 50, robot_radius: float = 0.3,
                humans_radius: float = 0.3, predict_steps: int = 5, pred_timestep: float = 0.25,
                sensor_range: float = 5.0, robot_fov: float = 2.0, humans_fov: float = 2.0,
                discomfort_dist: float = 0.25, kinematics: str = "holonomic") -> types.SimpleNamespace:
    """Config stand-in with the attributes the executed code reads (defaults: crowd_nav/configs/config.py)."""

    ns = types.SimpleNamespace
    return ns(
        env=ns(time_limit=time_limit, time_step=time_step, use_wrapper=False),
        reward=ns(success_reward=10, collision_penalty=-20, discomfort_dist=discomfort_dist,
                  discomfort_penalty_factor=10),
        sim=ns(predict_steps=predict_steps),
        data=ns(pred_timestep=pred_timestep),
        humans=ns(radius=humans_radius, FOV=humans_fov),
        robot=ns(radius=robot_radius, FOV=robot_fov, sensor_range=sensor_range, policy="orca", v_pref=1),
        action_space=ns(kinematics=kinematics),
    )


def build_replay(api: Upstream, config: types.SimpleNamespace, episodes: list[EpisodeSpec]):
    ns = api.namespaces
    agent = ns["agent"]
    ActionXY = ns["action"]["ActionXY"]
    ActionRot = ns["action"]["ActionRot"]

    class ReplayRobot:
        get_position = agent["Agent__get_position"]
        get_goal_position = agent["Agent__get_goal_position"]
        get_observable_state_list = agent["Agent__get_observable_state_list"]
        get_full_state_list = agent["Agent__get_full_state_list"]
        get_full_state_list_noV = agent["Agent__get_full_state_list_noV"]

        def __init__(self) -> None:
            self.visible = False  # config.robot.visible = False
            self.radius = config.robot.radius
            self.v_pref = config.robot.v_pref
            self.sensor_range = config.robot.sensor_range
            self.kinematics = config.action_space.kinematics
            self.px = self.py = self.gx = self.gy = self.vx = self.vy = self.theta = None

    class ReplayHuman:
        get_position = agent["Agent__get_position"]
        get_observable_state_list = agent["Agent__get_observable_state_list"]
        get_full_state_list = agent["Agent__get_full_state_list"]

        def __init__(self, env: "ReplayCrowdSim", track: np.ndarray, radius: float):
            self.env = env
            self.track = track
            self.radius = float(radius)
            self.gx = self.gy = 0.0
            self.v_pref = 1.0
            self.theta = 0.0
            self.px = self.py = self.vx = self.vy = None
            self._lookahead = 0

        def place(self, index: int, time_step: float) -> None:
            x, y = (float(v) for v in self.track[index])
            if index == 0:
                self.vx = self.vy = 0.0
            else:
                self.vx = (x - self.px) / time_step
                self.vy = (y - self.py) / time_step
            self.px, self.py = x, y
            self._lookahead = 0

        def _sample(self, offset: int) -> list[float]:
            index = self.env.sample_index + offset
            if index >= len(self.track):
                self.env.window_exhausted = True
                return [float("nan"), float("nan"), 0.0, 0.0]
            x, y = (float(v) for v in self.track[index])
            px, py = (float(v) for v in self.track[index - 1])
            dt = self.env.time_step
            return [x, y, (x - px) / dt, (y - py) / dt]

        # Stand-in for the ORCA policy + Agent.one_step_lookahead: the ground-truth
        # lookahead returns the recorded sample `lookahead` steps after the current one.
        def act_joint_state(self, joint_state: Any) -> Any:
            self._lookahead += 1
            sample = self._sample(self._lookahead)
            return ActionXY(sample[2], sample[3])

        def one_step_lookahead(self, pos: Any, action: Any) -> list[float]:
            return self._sample(self._lookahead)

    class ReplayCrowdSim:
        calc_human_future_traj = ns["var"]["CrowdSimVarNum__calc_human_future_traj"]
        calc_reward = ns["var"]["CrowdSimVarNum__calc_reward"]
        detect_visible = ns["sim"]["CrowdSim__detect_visible"]
        get_num_human_in_fov = ns["sim"]["CrowdSim__get_num_human_in_fov"]
        configure_selected = ns["sim"]["CrowdSim__configure_selected"]

        def __init__(self) -> None:
            self.config = config
            self.configure_selected(config)  # executed CrowdSim.configure assignments
            self.phase = "test"
            self.robot = ReplayRobot()
            self.humans: list[Any] = []
            self.human_num = 0
            self.global_time = 0
            self.step_counter = 0
            self.human_visibility: list[bool] = []
            self.human_future_traj = None
            self.potential = None
            self.sample_index = 0
            self.window_exhausted = False
            self.episode_k = None
            queue: list[tuple[str, Any]] = []
            for index, episode in enumerate(episodes):
                queue.append(("episode", index))
                queue.append(("phantom", index))
            self.reset_queue = queue
            self.reset_log: list[dict[str, Any]] = []
            self.step_log: list[list[dict[str, Any]]] = [[] for _ in episodes]
            self.current_episode: int | None = None

        # -- stand-in for CrowdSimVarNum.reset / generate_robot_humans ------------
        def reset(self, phase: str = "test", test_case: Any = None) -> dict[str, Any]:
            if not self.reset_queue:
                raise RuntimeError("replay reset queue exhausted")
            kind, index = self.reset_queue.pop(0)
            episode = episodes[index]
            self.global_time = 0
            self.step_counter = 0
            robot = self.robot
            if kind == "episode":
                start = episode.robot_xy[0]
                self.humans = [ReplayHuman(self, episode.humans_xy[h], episode.humans_radius[h])
                               for h in range(len(episode.humans_radius))]
                self.current_episode = index
            else:
                if episode.phantom_reset_robot_xy is None:
                    start = (robot.px, robot.py)  # terminal state of the episode: zero reset increment
                else:
                    start = episode.phantom_reset_robot_xy
                self.humans = []
                self.current_episode = None
            self.human_num = len(self.humans)
            robot.px, robot.py = float(start[0]), float(start[1])
            robot.gx, robot.gy = (float(v) for v in episode.goal_xy)
            robot.vx = robot.vy = 0
            robot.theta = np.pi / 2
            self.sample_index = 0
            for human in self.humans:
                human.place(0, self.time_step)
            rob_goal_vec = np.array([robot.gx, robot.gy]) - np.array([robot.px, robot.py])
            self.potential = -abs(np.linalg.norm(rob_goal_vec))
            self.reset_log.append({"kind": kind, "episode": index, "robot_xy": [robot.px, robot.py]})
            return self._generate_ob()

        def _generate_ob(self) -> dict[str, Any]:
            _, _, self.human_visibility = self.get_num_human_in_fov()  # executed
            return {"robot_node": self.robot.get_full_state_list_noV()}  # executed accessor

        def _advance(self) -> None:
            episode = episodes[self.current_episode]
            index = self.sample_index + 1
            if index >= len(episode.robot_xy):
                raise RecordingExhausted(f"robot recording ends at sample {index - 1} before a terminal event")
            if episode.humans_xy.shape[1] <= index:
                raise RecordingExhausted(f"human recording ends before sample {index}")
            robot = self.robot
            x, y = (float(v) for v in episode.robot_xy[index])
            robot.vx = (x - robot.px) / self.time_step
            robot.vy = (y - robot.py) / self.time_step
            robot.px, robot.py = x, y
            self.sample_index = index
            for human in self.humans:
                human.place(index, self.time_step)

        # -- stand-in for CrowdSimPred.step (test phase, replayed motion) ----------
        def step(self, action: Any, update: bool = True) -> Any:
            if self.robot.kinematics == "unicycle":
                action = ActionRot(0.0, 0.0)
            else:
                action = ActionXY(*(float(v) for v in np.asarray(action).reshape(-1)[:2]))
            self.window_exhausted = False
            for human in self.humans:
                human._lookahead = 0
            visibility = list(self.human_visibility)
            if self.phase == "test":
                self.calc_human_future_traj(method="truth")  # executed
            reward, done, episode_info = self.calc_reward(action, danger_zone="future")  # executed
            self.step_log[self.current_episode].append({
                "sample_index": self.sample_index,
                "global_time": self.global_time,
                "info": type(episode_info).__name__,
                "min_dist": getattr(episode_info, "min_dist", None),
                "future_window_exhausted": self.window_exhausted,
                "visibility": [bool(v) for v in visibility],
            })
            if not done:
                self._advance()
            self.global_time += self.time_step
            self.step_counter = self.step_counter + 1
            info = {"info": episode_info}
            ob = self._generate_ob()
            return ob, reward, done, info

    return ReplayCrowdSim()


def build_vec_env(api: Upstream, env: Any):
    ns = api.namespaces

    class DummyVecEnvReplay:
        step_async = ns["dve"]["DummyVecEnv__step_async"]
        step_wait = ns["dve"]["DummyVecEnv__step_wait"]
        reset = ns["dve"]["DummyVecEnv__reset"]
        _save_obs = ns["dve"]["DummyVecEnv___save_obs"]
        _obs_from_buf = ns["dve"]["DummyVecEnv___obs_from_buf"]

        def __init__(self, wrapped: Any):
            # Stand-in for DummyVecEnv.__init__ (baselines VecEnv/obs_space_info unavailable): the buffer
            # dtype/shape follow the robot_node space Box(shape=(1, 7), dtype=np.float32), crowd_sim_pred.py:46.
            self.envs = [wrapped]
            self.num_envs = 1
            self.keys = ["robot_node"]
            self.buf_obs = {"robot_node": np.zeros((1, 1, 7), dtype=np.float32)}
            self.buf_dones = np.zeros((1,), dtype=np.bool_)
            self.buf_rews = np.zeros((1,), dtype=np.float32)
            self.buf_infos = [{}]
            self.actions = None

    class VecPyTorchReplay:
        reset = ns["envs"]["VecPyTorch__reset"]
        step_async = ns["envs"]["VecPyTorch__step_async"]
        step_wait = ns["envs"]["VecPyTorch__step_wait"]

        def __init__(self, venv: Any):
            self.venv = venv
            self.device = "cpu"
            self.captured_locals: dict[str, Any] | None = None

        def step(self, actions: Any) -> Any:  # baselines VecEnv.step
            self.step_async(actions)
            return self.step_wait()

        def close(self) -> None:
            # evaluate() ends with eval_envs.close(): snapshot its local variables.
            self.captured_locals = dict(sys._getframe(1).f_locals)

    return VecPyTorchReplay(DummyVecEnvReplay(MonitorStandIn(env)))


@dataclass
class RunResult:
    locals: dict[str, Any] | None
    step_log: list[list[dict[str, Any]]]
    reset_log: list[dict[str, Any]]
    log_messages: list[str]
    stdout: str
    warnings: list[str]
    exception: dict[str, Any] | None
    pred_interval: int
    buffer_len: int
    config_values: dict[str, Any] = field(default_factory=dict)


def run_evaluation(api: Upstream, config: types.SimpleNamespace, episodes: list[EpisodeSpec]) -> RunResult:
    """Execute the pinned evaluate() over recorded episodes (test_size = len(episodes))."""

    import traceback

    env = build_replay(api, config, episodes)
    eval_envs = build_vec_env(api, env)
    logger = LogCapture()
    args = types.SimpleNamespace(env_name="CrowdSimPred-v0")
    exception = None
    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="warn"), contextlib.redirect_stdout(out):
            try:
                api.namespaces["evaluation"]["evaluate"](None, eval_envs, 1, "cpu", len(episodes), logger, config,
                                                         args, False)
            except Exception as exc:  # noqa: BLE001 - upstream behaviour is the evidence
                frames = traceback.extract_tb(exc.__traceback__)
                exception = {"type": type(exc).__name__, "message": str(exc),
                             "raised_in": frames[-1].name if frames else None}
    return RunResult(
        locals=eval_envs.captured_locals,
        step_log=env.step_log,
        reset_log=env.reset_log,
        log_messages=logger.messages,
        stdout=out.getvalue(),
        warnings=sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
        exception=exception,
        pred_interval=env.pred_interval,
        buffer_len=env.buffer_len,
        config_values={name: getattr(env, name) for name in CONFIGURE_ATTRIBUTES},
    )


def seed_sequence_diagnostic(api: Upstream, test_size: int = 500, this_seed: int = 425) -> dict[str, Any]:
    """Execute CrowdSimVarNum.reset's case-counter/seed logic under the executed evaluate()/DummyVecEnv.

    The environment stand-in terminates every episode at its first step (ReachGoal); generate_robot_humans and
    generate_ob are stubs. Records the seed (rand_seed) of every reset and of every evaluated episode.
    """

    ns = api.namespaces
    ReachGoal = ns["info"]["ReachGoal"]
    config = types.SimpleNamespace(env=types.SimpleNamespace(val_size=100, test_size=test_size),
                                   args=types.SimpleNamespace(sort_humans=True))

    class SeedEnv:
        reset = ns["var"]["CrowdSimVarNum__reset"]
        configure_cases = ns["sim"]["CrowdSim__configure_cases"]

        def __init__(self) -> None:
            self.config = config
            self.configure_cases(config)  # executed: case_capacity, case_size, case_counter
            self.phase = "test"          # make_env: env.phase = 'test' for a single process
            self.test_case = None        # test.py default --test_case -1 leaves it unset
            self.thisSeed = this_seed    # make_env: seed + rank (arguments.py default seed 425)
            self.nenv = 1
            self.max_human_num = 20
            self.human_num = 0
            self.time_limit = 50
            self.global_time = 0
            self.episode_k = None
            self.robot = types.SimpleNamespace(px=0.0, py=0.0, gx=1.0, gy=0.0, theta=np.pi / 2)
            self.reset_seeds: list[int] = []
            self.evaluated_seeds: list[int] = []

        def generate_robot_humans(self, phase: str, human_num: Any = None) -> None:
            self.human_num = 0

        def generate_ob(self, reset: bool, sort: bool = False) -> dict[str, Any]:
            self.reset_seeds.append(int(self.rand_seed))
            return {"robot_node": [0.0] * 7}

        def step(self, action: Any, update: bool = True) -> Any:
            self.evaluated_seeds.append(int(self.rand_seed))
            return {"robot_node": [0.0] * 7}, 0.0, True, {"info": ReachGoal()}

    env = SeedEnv()
    eval_envs = build_vec_env(api, env)
    config_eval = types.SimpleNamespace(robot=types.SimpleNamespace(policy="orca"),
                                        env=types.SimpleNamespace(use_wrapper=False))
    state = np.random.get_state()
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ns["evaluation"]["evaluate"](None, eval_envs, 1, "cpu", test_size, LogCapture(), config_eval,
                                         types.SimpleNamespace(env_name="CrowdSimPred-v0"), False)
    finally:
        np.random.set_state(state)
    evaluated = env.evaluated_seeds
    first_repeat = next((k for k, seed in enumerate(evaluated) if seed in evaluated[:k]), None)
    return {
        "test_size": test_size,
        "this_seed": this_seed,
        "reset_calls": len(env.reset_seeds),
        "evaluated_episodes": len(evaluated),
        "evaluated_unique_seeds": len(set(evaluated)),
        "evaluated_seeds_head": evaluated[:6],
        "auto_reset_seeds_head": env.reset_seeds[1:12:2],
        "first_evaluated_episode_repeating_an_earlier_seed": first_repeat,
        "evaluated_seed_at_first_repeat": None if first_repeat is None else evaluated[first_repeat],
        "evaluated_seeds_tail": evaluated[-3:],
    }
