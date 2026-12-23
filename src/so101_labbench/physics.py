"""The bench's physics as ranges (assets/physics_ranges.json), drawn once per episode.

Why: a policy trained in a sim must not lean on numbers nobody measured. So what WAS measured on a real SO-101 (how the
servos follow a command, how hard the gripper holds) is set to the measurement, and everything else (friction,
masses, command delay, where things stand) is drawn from a range meant to contain the real value.

  mode "stock"   the model as MuJoCo Menagerie ships it: stiff, instant servos; a gripper that squeezes with its full
                 stall torque. Easiest. Nothing is changed.
  mode "fitted"  the servos and the gripper as measured, at their centre values. Nothing else changes.
  mode "random"  one draw of everything, per seed. The same seed gives the same bench.

    d = draw("random", seed=3)            # a plain dict: put it in your log
    layout = jitter_layout(layout, d)     # before the scene is built
    apply(model, d)                       # after the model is loaded, before the first step
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from .arm import ARM_JOINTS
from .paths import PHYSICS_RANGES

MODES = ("stock", "fitted", "random")


def load_ranges(path=None) -> dict:
    return json.loads(Path(path or PHYSICS_RANGES).expanduser().read_text())


def draw(mode="stock", seed=0, ranges=None, override=None):
    """-> None for "stock", else a dict with every value this episode uses.
    ranges: a ranges dict or file of your own (default: the packaged one).
    override: {"friction": {"jaw_on_cap": 1.0}, "delay_s": 0.03, ...} values put over the draw (any mode but stock)."""
    if mode not in MODES:
        raise ValueError(f"physics mode {mode!r}: one of {', '.join(MODES)}")
    if mode == "stock":
        if override:
            raise ValueError("physics.override needs mode 'fitted' or 'random' ('stock' changes nothing)")
        return None
    R = ranges if isinstance(ranges, dict) else load_ranges(ranges)
    sa, sg = R["servo_arm"], R["servo_gripper"]
    d = {"mode": mode, "seed": int(seed),
         "servo_arm": {j: {"kp": sa["kp"], "kv": sa["kv"]} for j in ARM_JOINTS},
         "servo_gripper": {"kp": sg["kp"], "kv": sg["kv"], "torque_nm": sg["torque_centre"]}}
    if mode == "random":
        rng = np.random.default_rng(seed)
        pm = lambda s: float(rng.uniform(1 - s, 1 + s))
        logu = lambda lo, hi: float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        for j in ARM_JOINTS:
            d["servo_arm"][j] = {"kp": round(sa["kp"] * pm(sa["spread"]), 2), "kv": round(sa["kv"] * pm(sa["spread"]), 3)}
        d["servo_gripper"] = {"kp": round(sg["kp"] * pm(sg["spread"]), 2), "kv": round(sg["kv"] * pm(sg["spread"]), 3),
                              "torque_nm": round(logu(*sg["torque_nm"]), 3)}
        d["friction"] = {k: round(logu(*v), 3) for k, v in R["friction"].items() if isinstance(v, list)}
        d["mass_scale"] = {k: round(float(rng.uniform(*v)), 3) for k, v in R["mass_scale"].items() if isinstance(v, list)}
        d["delay_s"] = round(float(rng.uniform(*R["delay_s"])), 4)
        p, y = float(R["position_m"]), float(R["yaw_deg"])
        xy = lambda: [round(float(rng.uniform(-p, p)), 4), round(float(rng.uniform(-p, p)), 4)]
        d["shift"] = {"rack_xy": xy(), "rack_yaw_deg": round(float(rng.uniform(-y, y)), 2), "rotor_xy": xy(),
                      "rotor_yaw_deg": round(float(rng.uniform(-y, y)), 2), "loose_xy": [xy() for _ in range(4)]}
        # free objects (cube, ball, cylinder): their own stream, so adding them did not change the draws above
        r2 = np.random.default_rng([int(seed), 1])
        ob = R.get("objects", {})
        if ob:
            d["objects"] = {"friction": round(float(math.exp(r2.uniform(math.log(ob["friction"][0]), math.log(ob["friction"][1])))), 3),
                            "mass_scale": round(float(r2.uniform(*ob["mass_scale"])), 3),
                            "xy": [[round(float(r2.uniform(-p, p)), 4), round(float(r2.uniform(-p, p)), 4)] for _ in range(4)],
                            "yaw_deg": [round(float(r2.uniform(-180, 180)), 1) for _ in range(4)]}
    for key, val in (override or {}).items():
        if isinstance(val, dict):
            d.setdefault(key, {}).update(val)
        else:
            d[key] = val
    return d


def jitter_layout(layout: dict, d) -> dict:
    """The layout with the rack, the rotor, loose tubes and objects moved by this draw (a copy). Slot numbers turn with
    the rotor, so they stay right."""
    if not d or "shift" not in d:
        return layout
    L, s = copy.deepcopy(layout), d["shift"]
    if L.get("rack"):
        L["rack"]["corner"] = [L["rack"]["corner"][0] + s["rack_xy"][0], L["rack"]["corner"][1] + s["rack_xy"][1]]
        L["rack"]["yaw_deg"] = float(L["rack"].get("yaw_deg", 0.0)) + s["rack_yaw_deg"]
    if L.get("rotor"):
        L["rotor"]["center"] = [L["rotor"]["center"][0] + s["rotor_xy"][0], L["rotor"]["center"][1] + s["rotor_xy"][1]]
        L["rotor"]["yaw_deg"] = float(L["rotor"].get("yaw_deg", 0.0)) + s["rotor_yaw_deg"]
    L["loose_tubes"] = [[xy[0] + s["loose_xy"][i % 4][0], xy[1] + s["loose_xy"][i % 4][1]] for i, xy in enumerate(L.get("loose_tubes") or [])]
    ob = d.get("objects")
    if ob:
        for i, o in enumerate(L.get("objects") or []):
            o["pos"] = [o["pos"][0] + ob["xy"][i % 4][0], o["pos"][1] + ob["xy"][i % 4][1]]
            if o["kind"] == "cube" and not o.get("keep_yaw"):
                o["yaw_deg"] = float(o.get("yaw_deg", 0.0)) + ob["yaw_deg"][i % 4]
    return L


def _set_servo(m, name, kp, kv, force=None):
    import mujoco
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if a < 0:
        return False
    m.actuator_gainprm[a, 0] = kp           # position actuator: force = kp * (target - q) - kv * qvel
    m.actuator_biasprm[a, 1] = -kp
    m.actuator_biasprm[a, 2] = -kv
    if force is not None:
        m.actuator_forcerange[a] = [-force, force]
    return True


def apply(model, d, object_names=()) -> str:
    """Put a draw into a loaded MuJoCo model, in place. Call it before the first step. -> one line saying what it is."""
    if not d:
        return describe(d)
    import mujoco
    m = model
    for j, v in d["servo_arm"].items():
        _set_servo(m, j, v["kp"], v["kv"])
    g = d["servo_gripper"]
    _set_servo(m, "gripper", g["kp"], g["kv"], g["torque_nm"])
    fr, ms, ob = d.get("friction"), d.get("mass_scale"), d.get("objects")
    objects = set(object_names)
    for b in range(m.nbody):
        name = m.body(b).name
        f = None
        if ms and name.startswith("tube_"):
            f = ms["tube"]
        elif ms and name == "rack":
            f = ms["rack"]
        elif ob and name in objects:
            f = ob["mass_scale"]
        if f is not None:
            m.body_mass[b] *= f
            m.body_inertia[b] *= f
    for gi in range(m.ngeom):
        if m.geom_contype[gi] == 0 and m.geom_conaffinity[gi] == 0:
            continue                                   # a visual
        body = m.body(m.geom_bodyid[gi]).name
        if fr and body.startswith("tube_"):            # the cap is what the jaws hold; body and bottom touch rack, table, rotor
            m.geom_friction[gi, 0] = fr["jaw_on_cap"] if m.geom(gi).name.endswith("_cap") else fr["tube_on_surfaces"]
        elif fr and (body == "rack" or m.geom(gi).name == "table"):
            m.geom_friction[gi, 0] = fr["rack_on_table"]
        elif fr and m.geom_priority[gi] == 3:          # the rotor's collision pieces (a tube takes their friction)
            m.geom_friction[gi, 0] = fr["tube_on_rotor"]
        elif ob and body in objects:
            m.geom_friction[gi, 0] = ob["friction"]
    return describe(d)


def describe(d) -> str:
    if not d:
        return "physics: stock (the model as shipped: stiff servos, full-torque grip)"
    kp = [v["kp"] for v in d["servo_arm"].values()]
    g = d["servo_gripper"]
    s = f"physics: {d['mode']}" + (f" seed {d['seed']}" if d["mode"] == "random" else "") + \
        f" | arm servo kp {min(kp):.1f}-{max(kp):.1f} | grip {g['torque_nm']:.2f} N.m (kp {g['kp']:.1f})"
    if "friction" in d:
        f = d["friction"]
        s += f" | friction jaw-cap {f['jaw_on_cap']:.2f}, tube-surfaces {f['tube_on_surfaces']:.2f}, tube-rotor {f['tube_on_rotor']:.2f}, rack-table {f['rack_on_table']:.2f}"
    if "mass_scale" in d:
        s += f" | mass tube x{d['mass_scale']['tube']:.2f}, rack x{d['mass_scale']['rack']:.2f}"
    if "delay_s" in d:
        s += f" | delay {1000 * d['delay_s']:.0f} ms"
    if "shift" in d:
        sh = d["shift"]
        s += f" | rack moved {1000 * math.hypot(*sh['rack_xy']):.0f} mm, rotor {1000 * math.hypot(*sh['rotor_xy']):.0f} mm"
    return s


class Delay:
    """Commands reach the servos `delay_s` late. feed(target, dt) -> [(target in force, seconds), ...] covering dt."""

    def __init__(self, delay_s=0.0):
        self.delay, self.clock, self.queue, self.current = float(delay_s or 0.0), 0.0, [], None

    def feed(self, target, dt):
        if self.current is None:
            self.current = target
        if self.delay <= 0:
            self.current = target
            self.clock += dt
            return [(target, dt)]
        self.queue.append((self.clock + self.delay, target))
        out, t, end = [], self.clock, self.clock + dt
        while self.queue and self.queue[0][0] < end - 1e-9:
            at, tg = self.queue.pop(0)
            if at > t + 1e-9:
                out.append((self.current, at - t))
                t = at
            self.current = tg
        if end > t + 1e-9:
            out.append((self.current, end - t))
        self.clock = end
        return out
