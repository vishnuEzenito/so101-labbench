"""Tasks: what counts as done, judged from the simulator's true state.

A task does not move anything and gives no hints. It has
  instruction     one sentence, for policies that take language
  reset(bench)    remembers what the bench looked like at the start
  check(bench)    -> {"success": bool, "progress": 0..1, ...facts}       the condition NOW
  update(bench)   -> the same, plus "done": the condition has held for task.hold_seconds (call it once per step)

Config:  [task] name = "load_rotor", max_seconds = 90, hold_seconds = 0.5, params = {count = 2, balanced = true}

Add your own:  @register("my_task") class MyTask(Task): ...
"""
from __future__ import annotations

import numpy as np

TASKS = {}


def register(name):
    def deco(cls):
        cls.name = name
        TASKS[name] = cls
        return cls
    return deco


def make_task(cfg: dict):
    name = cfg.get("name", "none")
    if name not in TASKS:
        raise KeyError(f"task {name!r}: one of {', '.join(sorted(TASKS))}")
    return TASKS[name](max_seconds=float(cfg.get("max_seconds", 60.0)), hold_seconds=float(cfg.get("hold_seconds", 0.5)), **dict(cfg.get("params") or {}))


class Task:
    name = "task"
    instruction = ""
    bench_hint = {}        # config overrides a bench needs for this task to make sense (used by `so101-labbench tasks`)

    def __init__(self, max_seconds=60.0, hold_seconds=0.5, **params):
        self.max_seconds, self.hold_seconds = max_seconds, hold_seconds
        unknown = set(params) - set(self.defaults())
        if unknown:
            raise KeyError(f"task {self.name}: unknown setting(s) {sorted(unknown)} (known: {sorted(self.defaults())})")
        self.params = {**self.defaults(), **params}
        self._held_since = None

    @classmethod
    def defaults(cls) -> dict:
        return {}

    def reset(self, bench):
        self._held_since = None
        st = bench.state()
        self.start_where = {n: v["where"] for n, v in st["tubes"].items()}

    def check(self, bench) -> dict:
        return {"success": False, "progress": 0.0}

    def update(self, bench) -> dict:
        info = self.check(bench)
        if info["success"]:
            if self._held_since is None:
                self._held_since = bench.t
        else:
            self._held_since = None
        info["done"] = self._held_since is not None and bench.t - self._held_since >= self.hold_seconds - 1e-9
        info["timeout"] = bench.t >= self.max_seconds - 1e-9
        return info


@register("none")
class NoTask(Task):
    instruction = ""


@register("reach")
class Reach(Task):
    """Bring the pinch point to a point in space. The plumbing check for a new policy."""
    instruction = "move the gripper to the target point"

    @classmethod
    def defaults(cls):
        return {"point": [0.25, 0.0, 0.15], "tolerance_mm": 10.0}

    def check(self, bench):
        d = float(np.linalg.norm(bench.hand_xyz() - np.asarray(self.params["point"], float))) * 1000
        return {"success": d < float(self.params["tolerance_mm"]), "progress": float(np.clip(1 - d / 300.0, 0, 1)), "distance_mm": round(d, 1)}


@register("pick_tube")
class PickTube(Task):
    """Take a tube and hold it clear of where it stood."""
    instruction = "pick up a tube by its blue cap and hold it up"

    @classmethod
    def defaults(cls):
        return {"tube": "any", "lift_mm": 60.0}

    def check(self, bench):
        st, want, best = bench.state(), self.params["tube"], 0.0
        for n, v in st["tubes"].items():
            if want not in ("any", n):
                continue
            up = (float(v["xyz"][2]) - float(bench._start[n][2])) * 1000
            if v["where"] == "held":
                best = max(best, 0.5 + 0.5 * float(np.clip(up / float(self.params["lift_mm"]), 0, 1)))
                if up >= float(self.params["lift_mm"]):
                    return {"success": True, "progress": 1.0, "tube": n, "up_mm": round(up, 1)}
        return {"success": False, "progress": best}


@register("pick_object")
class PickObject(Task):
    """Take a free object (cube, ball, cylinder) off the table and hold it up."""
    instruction = "pick up the object and hold it up"
    bench_hint = {"bench": {"rack": False, "rotor": False, "objects": [{"kind": "cube", "pos": [0.25, 0.0]}]}}

    @classmethod
    def defaults(cls):
        return {"object": "any", "lift_mm": 40.0}

    def check(self, bench):
        st, want, best = bench.state(), self.params["object"], 0.0
        for n, v in st["objects"].items():
            if want not in ("any", n):
                continue
            up = (float(v["xyz"][2]) - float(bench._start[n][2])) * 1000
            if v["where"] == "held":
                best = max(best, 0.5 + 0.5 * float(np.clip(up / float(self.params["lift_mm"]), 0, 1)))
                if up >= float(self.params["lift_mm"]):
                    return {"success": True, "progress": 1.0, "object": n, "up_mm": round(up, 1)}
        return {"success": False, "progress": best}


@register("load_rotor")
class LoadRotor(Task):
    """Seat tubes from the rack in the rotor.
    count = how many; slots = exactly these slots (optional); balanced = the load must balance the rotor (opposing
    slots). Nothing may be left in the gripper."""

    @classmethod
    def defaults(cls):
        return {"count": 2, "slots": [], "balanced": True}

    @property
    def instruction(self):
        p = self.params
        if p["slots"]:
            return f"put tubes from the rack into rotor slots {' and '.join(str(s) for s in p['slots'])}"
        return (f"load {p['count']} tube{'s' if p['count'] != 1 else ''} from the rack into the rotor"
                + (", in slots that balance it" if p["balanced"] and p["count"] > 1 else ""))

    def check(self, bench):
        p, st = self.params, bench.state()
        seated = sorted(v["slot"] for v in st["tubes"].values() if v["where"] == "seated")
        held = any(v["where"] == "held" for v in st["tubes"].values())
        want = sorted(int(s) for s in p["slots"])
        n = len(want) if want else int(p["count"])
        ok = (seated == want) if want else len(seated) == n
        if ok and p["balanced"] and n > 1:
            ok = bench.balanced(seated)
        good = len(set(seated) & set(want)) if want else min(len(seated), n)
        return {"success": bool(ok and not held), "progress": good / max(1, n), "seated_slots": seated,
                "balanced": bool(bench.balanced(seated)), "rack_moved_mm": st.get("rack", {}).get("moved_mm", 0.0)}


@register("tube_to_rack")
class TubeToRack(Task):
    """Put a tube that starts outside the rack into a rack pocket (a named one, or any free one)."""
    instruction = "put the tube standing on the table into a free pocket of the rack"
    bench_hint = {"bench": {"rack_tubes": ["far_right", "far_left"], "loose_tubes": [[0.32, -0.01]]}}

    @classmethod
    def defaults(cls):
        return {"pocket": "any"}

    def check(self, bench):
        st, held = bench.state(), False
        for n, v in st["tubes"].items():
            held = held or v["where"] == "held"
            if self.start_where.get(n) != "rack" and v["where"] == "rack" and self.params["pocket"] in ("any", v["pocket"]):
                return {"success": not held, "progress": 1.0, "tube": n, "pocket": v["pocket"]}
        return {"success": False, "progress": 0.5 if held else 0.0}


@register("tube_to_table")
class TubeToTable(Task):
    """Take a tube out of the rack and stand it on the table."""
    instruction = "take a tube out of the rack and stand it on the table"

    @classmethod
    def defaults(cls):
        return {}

    def check(self, bench):
        st, held = bench.state(), False
        for n, v in st["tubes"].items():
            held = held or v["where"] == "held"
            if self.start_where.get(n) == "rack" and v["where"] == "table_standing":
                return {"success": not held, "progress": 1.0, "tube": n}
        return {"success": False, "progress": 0.5 if held else 0.0}
