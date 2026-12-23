"""Episodes as data, for training a policy by imitation.

One episode = one folder:
  episode.npz     t (N,) seconds; state (N, 6) float32 = what the arm read BEFORE the action; action (N, 6) float32 =
                  the target sent; both as [5 joint angles in degrees, gripper percent]
  <camera>.mp4    one frame per step for every observation camera: frame i was seen together with state[i]
                  (needs OpenCV; without it pictures are kept out and only the numbers are written)
  meta.json       success, seconds, the task and its instruction, the full config, the physics draw, joint names

    collect(lambda: ScriptedExpert(), "configs/load_rotor.toml", "demos/", episodes=50, mode="random")
    ep = load_episode("demos/episode_0003")      # dict of arrays + meta; frames(ep, "wrist") yields RGB pictures

The state / action layout is the one LeRobot uses for an SO-101 (observation.state and action of length 6), so
converting these folders into a LeRobot dataset is a matter of copying columns; no converter is included.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .arm import JOINTS


class Recorder:
    def __init__(self, bench, folder):
        self.bench, self.folder = bench, Path(folder).expanduser()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.t, self.state, self.action, self.writers = [], [], [], {}
        try:
            import cv2  # noqa: F401
            self.video = True
        except ModuleNotFoundError:
            self.video = False

    def add(self, obs, action):
        self.t.append(obs["t"])
        self.state.append(np.asarray(obs["state"], np.float32))
        self.action.append(np.asarray(action, np.float32))
        if self.video:
            from .video import Writer
            for name, pic in obs["pixels"].items():
                if name not in self.writers:
                    self.writers[name] = Writer(self.folder / f"{name}.mp4", self.bench.hz)
                self.writers[name].write(pic)

    def close(self, result: dict) -> str:
        for w in self.writers.values():
            w.close()
        np.savez_compressed(self.folder / "episode.npz", t=np.array(self.t), state=np.array(self.state), action=np.array(self.action))
        b = self.bench
        meta = {"success": result["success"], "seconds": result["seconds"], "steps": len(self.t), "hz": b.hz,
                "task": b.task.name, "instruction": b.task.instruction, "task_info": result["info"], "names": list(JOINTS),
                "units": "five joint angles in degrees (0 = middle of the calibrated range) + gripper percent (0 closed .. 100 open)",
                "cameras": sorted(self.writers), "physics": b.physics or {"mode": "stock"}, "seed": b.seed, "layout": b.layout, "config": b.config}
        (self.folder / "meta.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        return str(self.folder)


def collect(make_policy, config=None, out_dir="demos", episodes=10, mode=None, first_seed=0, overrides=None, keep_failures=False, log=print):
    """Record `episodes` SUCCESSFUL episodes (failures are run but not kept unless keep_failures) into
    out_dir/episode_NNNN. mode: put over the config's physics.mode. -> a list of the kept folders."""
    import shutil
    from .bench import SimBench
    from .config import load_config
    from .evaluate import run_episode
    from .policy import fresh
    cfg = load_config(config, overrides)
    if mode:
        cfg["physics"]["mode"] = mode
    out_dir, kept, seed, tried = Path(out_dir).expanduser(), [], int(first_seed), 0
    while len(kept) < episodes and tried < episodes * 5:
        c = json.loads(json.dumps(cfg))
        c["physics"]["seed"] = seed
        folder = out_dir / f"episode_{len(kept):04d}"
        policy = fresh(make_policy)
        with SimBench(c) as bench:
            r = run_episode(bench, policy, record_dir=folder)
        if log:
            log(f"seed {seed}: {'kept' if r['success'] or keep_failures else 'failed, not kept'} ({r['seconds']:.1f} s, {r['steps']} steps)")
        if r["success"] or keep_failures:
            kept.append(str(folder))
        else:
            shutil.rmtree(folder, ignore_errors=True)
        seed += 1
        tried += 1
    return kept


def load_episode(folder) -> dict:
    folder = Path(folder).expanduser()
    with np.load(folder / "episode.npz") as z:
        ep = {k: z[k] for k in z.files}
    ep["meta"] = json.loads((folder / "meta.json").read_text())
    ep["folder"] = str(folder)
    return ep


def frames(episode, camera):
    """Yield the RGB pictures of one camera of a loaded episode, in step order."""
    import cv2
    cap = cv2.VideoCapture(str(Path(episode["folder"]) / f"{camera}.mp4"))
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
