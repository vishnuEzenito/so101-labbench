"""The policy interface: the one thing you implement.

    class MyPolicy:
        def reset(self, context: dict) -> None:
            # called at the start of every episode. context:
            #   instruction   the task in one sentence ("" when the task has none)
            #   hz            control ticks a second
            #   limits_deg    (5, 2) joint limits; a target outside them is clipped
            #   cameras       {name: {"width", "height", "fovy"}} of the pictures you will get
            #   state_names   the six entries of `state` / of an action
            ...

        def act(self, obs: dict) -> "array (6,)":
            # obs:
            #   state    float32 (6,): five joint angles in degrees + gripper in percent, as the arm reads them
            #   pixels   {camera name: uint8 RGB picture, height x width x 3}
            #   t        seconds since the start of the episode
            # return the next TARGET: five joint angles in degrees + gripper percent (0 closed .. 100 open)
            ...

That is the same information a real SO-101 gives through LeRobot (joint readings and camera pictures in, joint
targets out), so a policy written against this runs on the arm with a thin wrapper.

A policy that sets `privileged = True` also gets `context["bench"]`, the SimBench itself, and may read the true state.
That is for scripted experts and for collecting labels; say so when you report a result from one.

`load_policy("package.module:Class")` or `load_policy("path/to/file.py:Class", {"kwarg": 1})` builds one from text.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

from .arm import JOINTS


class Policy:
    """Optional base class (duck typing is enough: reset(context) and act(obs))."""
    privileged = False

    def reset(self, context: dict) -> None:
        pass

    def act(self, obs: dict):
        raise NotImplementedError


class HoldPolicy(Policy):
    """Stays where it is. The baseline that must fail every task."""

    def act(self, obs):
        if not hasattr(self, "_hold") or obs["t"] == 0.0:
            self._hold = np.asarray(obs["state"], float).copy()
        return self._hold


def fresh(make_policy):
    """A policy class, a function returning a policy, or a policy object -> a policy object."""
    if isinstance(make_policy, type) or not hasattr(make_policy, "act"):
        return make_policy()
    return make_policy


def context_for(bench, policy) -> dict:
    ctx = {"instruction": bench.task.instruction, "hz": bench.hz, "limits_deg": bench.limits_deg.copy(), "state_names": list(JOINTS),
           "cameras": {n: {k: bench._cams[n][k] for k in ("width", "height", "fovy")} for n in bench.config["observation"]["cameras"]}}
    if getattr(policy, "privileged", False):
        ctx["bench"] = bench
    return ctx


def policy_obs(bench, pixels=True) -> dict:
    """The observation a policy gets, from a bench."""
    o = bench.observe()
    return {"state": o["state"], "pixels": bench.pictures() if pixels else {}, "t": o["t"]}


def load_policy(spec, kwargs=None):
    """"package.module:Name" or "some/file.py:Name" (a class, or a function returning a policy) -> a policy object.
    Built in: "hold", "expert"."""
    kwargs = dict(kwargs or {})
    if spec == "hold":
        return HoldPolicy()
    if spec == "expert":
        from .expert import ScriptedExpert
        return ScriptedExpert(**kwargs)
    if ":" not in spec:
        raise ValueError(f"policy {spec!r}: write module:Name or path/to/file.py:Name (or 'hold', 'expert')")
    where, name = spec.rsplit(":", 1)
    if where.endswith(".py"):
        path = Path(where).expanduser().resolve()
        sp = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(sp)
        sys.modules[path.stem] = mod
        sp.loader.exec_module(mod)
    else:
        mod = importlib.import_module(where)
    return getattr(mod, name)(**kwargs)
