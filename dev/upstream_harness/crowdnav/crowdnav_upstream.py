"""Hash-checked loader and stand-ins for executing pinned CrowdNav code (dev only).

This module never imports ``socnav_metrology``. It executes, at CrowdNav commit
20d678085c06831e658a65b9e20c8bb6f6ecdc10, the unmodified source of:

* whole modules: crowd_sim/envs/utils/{utils,info,action,state}.py and
  crowd_sim/envs/policy/policy.py (their only imports are numpy/collections/abc);
* AST-extracted class definitions: Agent (agent.py), Human (human.py),
  Robot (robot.py);
* AST-extracted methods: CrowdSim.__init__/configure/set_robot/step
  (crowd_sim.py) and Explorer.__init__/run_k_episodes plus the module-level
  ``average`` (explorer.py);
* the pinned crowd_nav/configs/env.config, parsed with configparser.RawConfigParser
  exactly as crowd_nav/test.py does, then overridden per case.

Stand-ins (see NOTES.md): ``policy_factory`` for Agent.__init__, scripted
policies that return recorded actions, a replacement for CrowdSim.reset that
loads a recorded initial state, an optional state-injection wrapper around the
unmodified step() for recorded trajectories, and a logging stand-in that
captures the explorer's reported values.
"""

from __future__ import annotations

import abc
import ast
import configparser
import copy
import logging
import math
import sys
import traceback
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.linalg import norm

HARNESS_DIR = Path(__file__).resolve().parents[1]
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
from harness_common import sha256_file  # noqa: E402

REPOSITORY = "https://github.com/vita-epfl/CrowdNav"
COMMIT = "20d678085c06831e658a65b9e20c8bb6f6ecdc10"

FILES: dict[str, tuple[str, str]] = {
    "crowd_sim": ("crowd_sim/envs/crowd_sim.py", "35ff844ba2f225fa81c64e3ae0840fb3766e795c232e387a51237315bc6ca144"),
    "utils": ("crowd_sim/envs/utils/utils.py", "fbee6ffc321abbfed833d906b8c5e40a9f4d829f993edcb0ed1e6f9cb8ee7d77"),
    "info": ("crowd_sim/envs/utils/info.py", "af1928ae2c266689b655741630d9bcf65213a486e9557b7a1003ba1762c4c7ec"),
    "action": ("crowd_sim/envs/utils/action.py", "643a2ebf410f503e8d667baa154d12254eaa9efcbbb45cd1ab265fb31887ed5b"),
    "state": ("crowd_sim/envs/utils/state.py", "271274f00b1e0f91d884e5d57328625b2667a66688e9f635ad372e956717ecc7"),
    "agent": ("crowd_sim/envs/utils/agent.py", "37b90dc5d5c8ad526ddda847f5bcd07ede4cc67a29831cb31fe5db7a4c69f314"),
    "human": ("crowd_sim/envs/utils/human.py", "f32dcc2317f733546928efc8153ef20b82aef7debb438690c78c1d778550c754"),
    "robot": ("crowd_sim/envs/utils/robot.py", "98a588c58d24d9b48098d1bc2eb546748832fd3bcd6b41099350be7f58e7cd08"),
    "policy": ("crowd_sim/envs/policy/policy.py", "4cb90a9397a19ddf611724daf5cc66b6d170d441a4f6ba8e6a1313eee9ad4314"),
    "explorer": ("crowd_nav/utils/explorer.py", "0d16c42e164b72a266ddbc1cb8fcfe8e543ab8d909592728329c2696fc38d4a7"),
    "env_config": ("crowd_nav/configs/env.config", "05f69dccb55fec4b776c97c7cd367840e12ac3d6259313ce4f84c50950670f0c"),
    # Inspected only (not executed):
    "test_script": ("crowd_nav/test.py", "5dbce739cb8731ca1cc82d695df7fe54b09fcb0e3db84d136944efafea9b2b97"),
    "policy_factory": ("crowd_sim/envs/policy/policy_factory.py",
                       "99fd44993c5da55dbeb5fdd2c2790171875bbd9c646c416be312102dde386f11"),
    "orca": ("crowd_sim/envs/policy/orca.py", "f03ebf27a180605a9393b0fa1dcf6b639f76a2ec5bbe4a665f34d93b1a00b980"),
    "license": ("LICENSE", "7cdb8444870153776a3ca245a717e662353afca4e8f7e2166d551b90fe86170d"),
}

INSPECTED_USE = {
    "test_script": "inspected: Explorer(env, robot, device, gamma=0.9) (line 73); config read with RawConfigParser "
                   "(62-63); robot = Robot(env_config, 'robot'); robot.set_policy(policy) (70-71); "
                   "explorer.run_k_episodes(env.case_size[phase], phase, print_failure=True) (109)",
    "policy_factory": "inspected: policy_factory['none'] returns None (lines 5-12); stand-in reproduces 'none'",
    "orca": "inspected: ORCA.kinematics = 'holonomic' (line 59); humans' ORCA policy replaced by scripted actions",
    "license": "MIT License, Copyright (c) 2018 VITA lab at EPFL",
}


class RecordingExhausted(RuntimeError):
    """Raised by the scripted robot policy (a stand-in) when the recorded actions run out.

    Upstream would keep simulating; a recording without a terminal event within
    its steps is outside the supported domain.
    """


def _checked(root: Path, key: str) -> Path:
    path = root / FILES[key][0]
    actual = sha256_file(path)
    if actual != FILES[key][1]:
        raise RuntimeError(f"source hash mismatch for {path}: expected {FILES[key][1]}, got {actual}")
    return path


def _exec_module(root: Path, key: str, namespace: dict[str, Any]) -> dict[str, Any]:
    path = _checked(root, key)
    text = path.read_text(encoding="utf-8")
    exec(compile(text, str(path), "exec"), namespace)
    return {"path": FILES[key][0], "sha256": FILES[key][1], "use": "executed whole module",
            "definitions": [{"name": "<module>", "lines": [1, len(text.splitlines())]}]}


def _exec_definitions(root: Path, key: str, namespace: dict[str, Any], *, classes: tuple[str, ...] = (),
                      functions: tuple[str, ...] = (), methods: dict[str, tuple[str, ...]] | None = None
                      ) -> dict[str, Any]:
    """Execute selected top-level classes/functions and class methods (renamed Class__method)."""

    path = _checked(root, key)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected: list[ast.stmt] = []
    records: list[dict[str, Any]] = []
    for name in classes:
        nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
        if len(nodes) != 1:
            raise RuntimeError(f"expected one class {name} in {path}")
        selected.append(nodes[0])
        records.append({"name": f"class {name}", "lines": [nodes[0].lineno, nodes[0].end_lineno]})
    for name in functions:
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(nodes) != 1:
            raise RuntimeError(f"expected one function {name} in {path}")
        selected.append(nodes[0])
        records.append({"name": name, "lines": [nodes[0].lineno, nodes[0].end_lineno]})
    for class_name, method_names in (methods or {}).items():
        owners = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name]
        if len(owners) != 1:
            raise RuntimeError(f"expected one class {class_name} in {path}")
        for method in method_names:
            nodes = [n for n in owners[0].body if isinstance(n, ast.FunctionDef) and n.name == method]
            if len(nodes) != 1:
                raise RuntimeError(f"expected one {class_name}.{method} in {path}")
            node = nodes[0]
            records.append({"name": f"{class_name}.{method}", "lines": [node.lineno, node.end_lineno]})
            node.name = f"{class_name}__{method}"
            selected.append(node)
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return {"path": FILES[key][0], "sha256": FILES[key][1], "use": "executed AST-extracted definitions",
            "definitions": records}


class LogCapture:
    """Stand-in for the explorer module's ``logging``: records every call and its %-formatted text."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def _log(self, level: str, msg: str, *args: Any) -> None:
        self.records.append({"level": level, "msg": msg, "args": list(args), "text": msg % args if args else msg})

    def info(self, msg: str, *args: Any) -> None:
        self._log("info", msg, *args)

    def debug(self, msg: str, *args: Any) -> None:
        self._log("debug", msg, *args)

    def warning(self, msg: str, *args: Any) -> None:
        self._log("warning", msg, *args)


@dataclass
class HumanSpec:
    human_id: str
    radius: float
    xy: np.ndarray          # (M, 2) state positions; row k is the state at the start of step k
    vxy: np.ndarray         # (M, 2) state velocities (human.vx, human.vy) at the start of step k
    actions: np.ndarray     # (K, 2) ActionXY returned by the scripted human policy at step k


@dataclass
class EpisodeSpec:
    robot_xy: np.ndarray            # (M, 2)
    robot_actions: np.ndarray       # (K, 2): ActionXY(vx, vy) or ActionRot(v, r)
    robot_radius: float
    goal_xy: tuple[float, float]
    humans: list[HumanSpec]
    robot_theta: np.ndarray | None = None   # (M,) required for unicycle
    robot_v0: tuple[float, float] = (0.0, 0.0)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunParams:
    time_step: float
    discomfort_dist: float = 0.2
    time_limit: int = 25
    kinematics: str = "holonomic"
    inject_recorded_states: bool = True
    phase: str = "test"
    gamma: float = 0.9


class Upstream:
    """Namespaces of executed upstream definitions plus stand-in classes built on them."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.records: list[dict[str, Any]] = []
        for key in FILES:  # verify every pinned file, executed or inspected
            _checked(self.root, key)

        self.utils: dict[str, Any] = {"__name__": "crowd_sim.envs.utils.utils"}
        self.records.append(_exec_module(self.root, "utils", self.utils))
        self.info: dict[str, Any] = {"__name__": "crowd_sim.envs.utils.info"}
        self.records.append(_exec_module(self.root, "info", self.info))
        self.action: dict[str, Any] = {"__name__": "crowd_sim.envs.utils.action"}
        self.records.append(_exec_module(self.root, "action", self.action))
        self.state: dict[str, Any] = {"__name__": "crowd_sim.envs.utils.state"}
        self.records.append(_exec_module(self.root, "state", self.state))
        self.policy: dict[str, Any] = {"__name__": "crowd_sim.envs.policy.policy"}
        self.records.append(_exec_module(self.root, "policy", self.policy))
        Policy = self.policy["Policy"]

        class OrcaPlaceholder(Policy):
            """Stand-in for policy_factory['orca'] in Agent.__init__; replaced before any step."""

            def __init__(self) -> None:
                super().__init__()
                self.name = "ORCA"
                self.kinematics = "holonomic"  # orca.py line 59
                self.multiagent_training = None

            def predict(self, state):  # pragma: no cover - never called
                raise RuntimeError("placeholder ORCA policy must be replaced by a scripted policy")

        class ScriptedPolicy(Policy):
            """Returns the recorded action for the current step (stand-in for a planner / ORCA)."""

            def __init__(self, kinematics: str, actions: list[Any], owner: str) -> None:
                super().__init__()
                self.name = f"scripted-{owner}"
                self.kinematics = kinematics
                self.multiagent_training = True
                self.actions = list(actions)
                self.cursor = 0
                self.owner = owner

            def predict(self, state):
                self.last_state = state  # as ORCA.predict does
                if self.cursor >= len(self.actions):
                    raise RecordingExhausted(f"{self.owner}: recorded actions exhausted after {self.cursor} steps "
                                             "without a terminal event")
                action = self.actions[self.cursor]
                self.cursor += 1
                return action

        self.OrcaPlaceholder = OrcaPlaceholder
        self.ScriptedPolicy = ScriptedPolicy
        policy_factory_stand_in = {"none": lambda: None, "orca": OrcaPlaceholder}

        self.agent: dict[str, Any] = {
            "__name__": "crowd_sim.envs.utils.agent", "np": np, "norm": norm, "abc": abc, "logging": logging,
            "policy_factory": policy_factory_stand_in, "ActionXY": self.action["ActionXY"],
            "ActionRot": self.action["ActionRot"], "ObservableState": self.state["ObservableState"],
            "FullState": self.state["FullState"],
        }
        self.records.append(_exec_definitions(self.root, "agent", self.agent, classes=("Agent",)))
        self.human: dict[str, Any] = {"__name__": "crowd_sim.envs.utils.human", "Agent": self.agent["Agent"],
                                      "JointState": self.state["JointState"]}
        self.records.append(_exec_definitions(self.root, "human", self.human, classes=("Human",)))
        self.robot: dict[str, Any] = {"__name__": "crowd_sim.envs.utils.robot", "Agent": self.agent["Agent"],
                                      "JointState": self.state["JointState"]}
        self.records.append(_exec_definitions(self.root, "robot", self.robot, classes=("Robot",)))

        info_names = {name: self.info[name] for name in ("Timeout", "ReachGoal", "Danger", "Collision", "Nothing")}
        self.crowd: dict[str, Any] = {
            "__name__": "crowd_sim.envs.crowd_sim", "np": np, "norm": norm, "logging": logging,
            "Human": self.human["Human"], "point_to_segment_dist": self.utils["point_to_segment_dist"], **info_names,
        }
        self.records.append(_exec_definitions(self.root, "crowd_sim", self.crowd,
                                              methods={"CrowdSim": ("__init__", "configure", "set_robot", "step")}))
        self.explorer_log = LogCapture()
        self.explorer: dict[str, Any] = {
            "__name__": "crowd_nav.utils.explorer", "logging": self.explorer_log, "copy": copy,
            "torch": None, **info_names,
        }
        self.records.append(_exec_definitions(self.root, "explorer", self.explorer, functions=("average",),
                                              methods={"Explorer": ("__init__", "run_k_episodes")}))
        for key, use in INSPECTED_USE.items():
            self.records.append({"path": FILES[key][0], "sha256": FILES[key][1], "use": use})
        self.records.append({"path": FILES["env_config"][0], "sha256": FILES["env_config"][1],
                             "use": "parsed with configparser.RawConfigParser; env.time_step, env.time_limit and "
                                    "reward.discomfort_dist overridden per case"})
        self._build_env_class()

    # ------------------------------------------------------------------
    def config(self, params: RunParams) -> configparser.RawConfigParser:
        config = configparser.RawConfigParser()
        read = config.read(str(_checked(self.root, "env_config")))
        if not read:
            raise RuntimeError("env.config not read")
        config.set("env", "time_step", repr(float(params.time_step)))
        config.set("env", "time_limit", str(int(params.time_limit)))
        config.set("reward", "discomfort_dist", repr(float(params.discomfort_dist)))
        return config

    def _build_env_class(self) -> None:
        crowd = self.crowd
        ActionXY = self.action["ActionXY"]
        Human = self.human["Human"]
        ScriptedPolicy = self.ScriptedPolicy

        class CrowdSimRecorded:
            """CrowdSim with pinned __init__/configure/set_robot/step; reset is a recorded-state stand-in."""

            __init__ = crowd["CrowdSim____init__"]
            configure = crowd["CrowdSim__configure"]
            set_robot = crowd["CrowdSim__set_robot"]
            _upstream_step = crowd["CrowdSim__step"]

            def load(self, episodes: list[EpisodeSpec], params: RunParams) -> None:
                self._episodes = episodes
                self._params = params
                self._episode_index = -1
                self.traces: list[list[dict[str, Any]]] = []
                self.logged_states: list[list[Any]] = []

            def reset(self, phase: str = "test", test_case: Any = None):
                """Stand-in for CrowdSim.reset (lines 251-312) loading the next recorded episode."""

                assert phase in ["train", "val", "test"]
                self._episode_index += 1
                spec = self._episodes[self._episode_index]
                self._spec = spec
                self._step_index = 0
                self.global_time = 0  # line 261
                self.human_times = [0] * len(spec.humans)  # line 263 (human_num = recorded humans)
                theta0 = float(spec.robot_theta[0]) if spec.robot_theta is not None else np.pi / 2  # line 274
                self.robot.set(float(spec.robot_xy[0, 0]), float(spec.robot_xy[0, 1]), float(spec.goal_xy[0]),
                               float(spec.goal_xy[1]), float(spec.robot_v0[0]), float(spec.robot_v0[1]), theta0,
                               radius=float(spec.robot_radius))
                action_type = self._robot_action_type
                self.robot.policy.actions = [action_type(float(a), float(b)) for a, b in spec.robot_actions.tolist()]
                self.robot.policy.cursor = 0
                self.humans = []
                for human_spec in spec.humans:
                    human = Human(self.config, "humans")  # as generate_*_human (lines 156, 179)
                    final = human_spec.xy[-1]
                    human.set(float(human_spec.xy[0, 0]), float(human_spec.xy[0, 1]), float(final[0]),
                              float(final[1]), float(human_spec.vxy[0, 0]), float(human_spec.vxy[0, 1]), 0,
                              radius=float(human_spec.radius))
                    human.set_policy(ScriptedPolicy("holonomic", [ActionXY(float(a), float(b))
                                                                  for a, b in human_spec.actions.tolist()],
                                                    human_spec.human_id))
                    self.humans.append(human)
                for agent in [self.robot] + self.humans:  # lines 296-298
                    agent.time_step = self.time_step
                    agent.policy.time_step = self.time_step
                self.states = list()  # line 300
                self.traces.append([])
                self.logged_states.append(self.states)
                if self.robot.sensor == "coordinates":  # lines 307-308
                    ob = [human.get_observable_state() for human in self.humans]
                elif self.robot.sensor == "RGB":
                    raise NotImplementedError
                return ob

            def _inject(self, k: int) -> None:
                spec = self._spec
                self.robot.set_position((float(spec.robot_xy[k, 0]), float(spec.robot_xy[k, 1])))
                if spec.robot_theta is not None:
                    self.robot.theta = float(spec.robot_theta[k])
                for human, human_spec in zip(self.humans, spec.humans):
                    human.set_position((float(human_spec.xy[k, 0]), float(human_spec.xy[k, 1])))
                    human.set_velocity((float(human_spec.vxy[k, 0]), float(human_spec.vxy[k, 1])))

            def step(self, action, update=True):
                """Optional recorded-state injection, then the unmodified CrowdSim.step."""

                k = self._step_index
                if self._params.inject_recorded_states and k > 0:
                    self._inject(k)
                before = self.global_time
                ob, reward, done, info = self._upstream_step(action, update)
                self.traces[-1].append({
                    "step": k,
                    "info": type(info).__name__,
                    "min_dist": info.min_dist if type(info).__name__ == "Danger" else None,
                    "global_time_before": before,
                    "global_time_after": self.global_time,
                    "done": bool(done),
                })
                self._step_index += 1
                return ob, reward, done, info

        self.CrowdSimRecorded = CrowdSimRecorded

    # ------------------------------------------------------------------
    def run(self, episodes: list[EpisodeSpec], params: RunParams) -> dict[str, Any]:
        """Run Explorer.run_k_episodes over recorded episodes; capture its locals and log calls."""

        config = self.config(params)
        env = self.CrowdSimRecorded()
        env.configure(config)
        Robot = self.robot["Robot"]
        robot = Robot(config, "robot")  # test.py line 70
        robot.set_policy(self.ScriptedPolicy(params.kinematics, [], "robot"))  # test.py line 71
        env.set_robot(robot)  # test.py line 72
        env._robot_action_type = self.action["ActionXY"] if params.kinematics == "holonomic" else self.action["ActionRot"]
        env.load(episodes, params)
        Explorer = type("Explorer", (), {"__init__": self.explorer["Explorer____init__"],
                                         "run_k_episodes": self.explorer["Explorer__run_k_episodes"]})
        explorer = Explorer(env, robot, None, gamma=params.gamma)  # test.py line 73
        self.explorer_log.records.clear()
        code = self.explorer["Explorer__run_k_episodes"].__code__
        captured: dict[str, Any] = {}

        def profiler(frame, event, arg):
            if event == "return" and frame.f_code is code:
                captured.update({key: copy.copy(value) for key, value in frame.f_locals.items()
                                 if key not in {"self", "states", "actions", "rewards", "ob", "action", "info"}})

        outcome: dict[str, Any]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with np.errstate(all="warn"):
                sys.setprofile(profiler)
                try:
                    explorer.run_k_episodes(len(episodes), params.phase, print_failure=True)
                    outcome = {"kind": "value"}
                except Exception as exc:  # noqa: BLE001 - upstream (or stand-in) behaviour is the evidence
                    frames = traceback.extract_tb(exc.__traceback__)
                    outcome = {"kind": "exception", "type": type(exc).__name__, "message": str(exc),
                               "raised_in": frames[-1].name if frames else None,
                               "raised_by": "stand-in" if isinstance(exc, RecordingExhausted) else "upstream"}
                finally:
                    sys.setprofile(None)
        outcome["warnings"] = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
        outcome["locals"] = captured
        outcome["log"] = [dict(record) for record in self.explorer_log.records]
        outcome["traces"] = env.traces
        outcome["logged_states"] = env.logged_states
        return outcome


def finite_or_marker(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": "nan" if math.isnan(value) else ("+infinity" if value > 0 else "-infinity")}
    return value


def native_type(value: Any) -> str:
    if isinstance(value, np.generic):
        return f"numpy.{type(value).__name__}"
    return type(value).__name__


def namespace_note() -> str:
    return (
        "Upstream modules gym, rvo2, matplotlib and torch are not imported: gym.Env is only the CrowdSim base class "
        "(the executed methods do not use it); rvo2 is used only by ORCA and get_human_times (not executed); "
        "torch only by Explorer.update_memory (not executed, update_memory=False)."
    )


__all__ = [
    "COMMIT", "EpisodeSpec", "FILES", "HumanSpec", "RecordingExhausted", "REPOSITORY", "RunParams", "Upstream",
    "finite_or_marker", "native_type", "namespace_note", "types",
]
