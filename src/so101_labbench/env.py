"""The bench as a Gymnasium environment (pip install so101-labbench[gym]).

    import gymnasium as gym, so101_labbench.env
    env = gym.make("So101LabBench-v0", config="configs/pick_tube.toml", physics="random")
    obs, info = env.reset(seed=3)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

observation   {"state": Box (6,) float32, "pixels": {camera: Box (H, W, 3) uint8 RGB}}
action        Box (6,) float32: five joint targets in degrees + gripper percent, bounded by the joint limits;
              with normalized_actions=True the same six numbers scaled to -1 .. 1
reward        1.0 on the step the task's success condition has held for task.hold_seconds, else 0.0 (sparse; the
              task's own `progress` 0..1 is in info for anyone who wants to shape it)
terminated    on success;  truncated  at task.max_seconds
info          the task's facts ("progress", ...), "is_success", and with truth_in_info=True the true state ("truth")

reset(seed=n) makes seed n's bench: with physics "random" a new draw of servo, grip, friction, masses, delay and prop
positions; with visual.randomize a new camera / light variation.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .bench import SimBench


class LabBenchEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, config=None, render_mode="rgb_array", normalized_actions=False, pixels=True, truth_in_info=False, **bench_kwargs):
        self.bench = SimBench(config, **bench_kwargs)
        self.render_mode, self.normalized, self.pixels, self.truth = render_mode, bool(normalized_actions), bool(pixels), bool(truth_in_info)
        self.metadata = {**self.metadata, "render_fps": int(round(self.bench.hz))}
        self._set_spaces()

    def _set_spaces(self):
        b = self.bench
        self._lo = np.append(b.limits_deg[:, 0], 0.0).astype(np.float32)
        self._hi = np.append(b.limits_deg[:, 1], 100.0).astype(np.float32)
        if self.normalized:
            self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        else:
            self.action_space = gym.spaces.Box(self._lo, self._hi, (6,), np.float32)
        spaces = {"state": gym.spaces.Box(-200.0, 200.0, (6,), np.float32)}
        if self.pixels:
            spaces["pixels"] = gym.spaces.Dict({n: gym.spaces.Box(0, 255, (b._cams[n]["height"], b._cams[n]["width"], 3), np.uint8)
                                                for n in b.config["observation"]["cameras"]})
        self.observation_space = gym.spaces.Dict(spaces)

    @property
    def instruction(self) -> str:
        return self.bench.task.instruction

    def _obs(self):
        o = {"state": self.bench.observe()["state"]}
        if self.pixels:
            o["pixels"] = self.bench.pictures()
        return o

    def _info(self, task_info):
        info = {k: v for k, v in task_info.items() if k not in ("done", "timeout")}
        info["is_success"] = bool(task_info.get("done", False))
        info["t"] = self.bench.t
        if self.truth:
            info["truth"] = self.bench.state()
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.bench.reset(seed=seed)
        return self._obs(), self._info(self.bench.task.update(self.bench))

    def step(self, action):
        a = np.asarray(action, float).ravel()
        if self.normalized:
            a = self._lo + (np.clip(a, -1.0, 1.0) + 1.0) / 2.0 * (self._hi - self._lo)
        self.bench.step(a)
        ti = self.bench.task.update(self.bench)
        return self._obs(), (1.0 if ti["done"] else 0.0), bool(ti["done"]), bool(ti["timeout"] and not ti["done"]), self._info(ti)

    def render(self):
        return self.bench.picture(self.bench.config["observation"]["cameras"][0])

    def close(self):
        self.bench.close()


gym.register(id="So101LabBench-v0", entry_point="so101_labbench.env:LabBenchEnv")
