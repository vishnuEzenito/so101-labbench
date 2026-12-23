"""Bench layout: where the rack, the rotor, the tubes and other objects stand. A layout is a plain dict (or a JSON
file) in the robot's base frame (x forward, y to the robot's left, z up), metres and degrees:

  "rack":   {"corner": [x, y], "yaw_deg": 0, "tubes": ["near_right", "far_left"]}    or null: no rack
            pockets: near / far (along x) x right / left (along y), seen from the robot
  "rotor":  {"center": [x, y], "yaw_deg": 0, "tubes": [1, 5]}                        or null: no rotor
            slot numbers 1..8 as printed on the rotor; slot 1 points along the rotor's own +x
  "loose_tubes": [[x, y], ...]                                                       tubes standing on the bare table
  "objects": [{"kind": "cube" | "ball" | "cylinder", "pos": [x, y], "yaw_deg": 0,    small free objects on the table
               "size": 0.030, "mass": 0.015, "rgba": [r, g, b, 1], "name": "cube_1"}]
  "bench":  {"table_z": -0.0151,                                                     table top (the robot may stand on a
             "platform": {"x": [x0, x1], "y": [y0, y1], "top_z": -0.0024},           platform, so the table is below z = 0)
             "walls": [{"p": [x, y], "n": [nx, ny], "half_len": 0.4, "height": 0.6}]}   enclosure walls (seen, not touched)

Tubes are named tube_1, tube_2, ... in the order: rack pockets as listed, rotor slots as listed, loose tubes.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from . import rotor
from .paths import ASSETS

# rack: 120 x 120 x 79 mm, origin at one corner, four 36 mm pockets centred 30 / 90 mm from that corner
RACK_SIZE = 0.12
RACK_Z = 0.006          # body origin above the table (the base slab's bottom is at -0.006 in the mesh)
RACK_TOP = 0.079
RACK_POCKETS = {"near_right": (0.03, 0.03), "far_right": (0.09, 0.03), "near_left": (0.03, 0.09), "far_left": (0.09, 0.09)}
RACK_TUBE_Z = 0.04      # tube body origin when it stands in a pocket
LOOSE_TUBE_Z = 0.017    # tube body origin when it stands on the table

OBJECT_SIZE = {"cube": 0.030, "ball": 0.035, "cylinder": 0.030}     # cube edge, ball diameter, cylinder diameter (m)
CYLINDER_HEIGHT = 0.045
OBJECT_MASS = {"cube": 0.015, "ball": 0.012, "cylinder": 0.015}     # assumed, not weighed
OBJECT_RGBA = {"cube": (0.85, 0.20, 0.15, 1.0), "ball": (0.95, 0.60, 0.10, 1.0), "cylinder": (0.20, 0.60, 0.30, 1.0)}
SEAT_RING_R, SEAT_BEAD_R = 0.009, 0.002          # a ball rests on a ring of 8 small static beads, so it cannot roll away

LAYOUT_KEYS = {"rack", "rotor", "loose_tubes", "objects", "bench"}


def packaged_layouts():
    return sorted(p.stem for p in (ASSETS / "layouts").glob("*.json"))


def load_layout(which="default") -> dict:
    """A packaged layout by name ("default", "flat"), a path to a JSON file, or a dict (returned as a checked copy)."""
    if isinstance(which, dict):
        lay = copy.deepcopy(which)
    else:
        p = ASSETS / "layouts" / f"{which}.json"
        if not p.exists():
            p = Path(str(which)).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"layout {which!r}: not one of {packaged_layouts()} and not a file")
        lay = json.loads(p.read_text())
    lay = {k: v for k, v in lay.items() if not k.startswith("_")}
    unknown = set(lay) - LAYOUT_KEYS
    if unknown:
        raise ValueError(f"layout: unknown key(s) {sorted(unknown)}; known: {sorted(LAYOUT_KEYS)}")
    lay.setdefault("rack", None)
    lay.setdefault("rotor", None)
    lay.setdefault("loose_tubes", [])
    lay.setdefault("objects", [])
    lay.setdefault("bench", {})
    for pocket in (lay["rack"] or {}).get("tubes", []):
        if pocket not in RACK_POCKETS:
            raise ValueError(f"unknown rack pocket {pocket!r}; use one of {list(RACK_POCKETS)}")
    for slot in (lay["rotor"] or {}).get("tubes", []):
        rotor.slot_angle(slot)
    for o in lay["objects"]:
        if o.get("kind") not in OBJECT_SIZE:
            raise ValueError(f"unknown object kind {o.get('kind')!r}; use one of {list(OBJECT_SIZE)}")
    return lay


def table_z(layout: dict) -> float:
    """Height of the table top in the robot's base frame (0 when the layout does not say)."""
    return float((layout.get("bench") or {}).get("table_z", 0.0))


def rack_pocket_world(rack: dict, pocket) -> np.ndarray:
    """World xy of the centre of a rack pocket."""
    px, py = RACK_POCKETS[pocket]
    return np.asarray(rack["corner"], float) + rotor.rz(float(rack.get("yaw_deg", 0.0)))[:2, :2] @ [px, py]


def tube_names(layout: dict) -> list:
    n = len((layout.get("rack") or {}).get("tubes", [])) + len((layout.get("rotor") or {}).get("tubes", [])) + len(layout.get("loose_tubes", []))
    return [f"tube_{i}" for i in range(1, n + 1)]


def object_names(layout: dict) -> list:
    """Body names of the layout's objects, in order (an object's own "name", else <kind>_<n>)."""
    count, names = {}, []
    for o in layout.get("objects", []):
        count[o["kind"]] = count.get(o["kind"], 0) + 1
        names.append(o.get("name") or f"{o['kind']}_{count[o['kind']]}")
    return names


def clash(layout: dict, x, y, margin=0.03):
    """-> why something standing at (x, y) would be inside the rotor or the rack, or None."""
    rot = layout.get("rotor")
    if rot:
        d = math.hypot(x - rot["center"][0], y - rot["center"][1])
        if d < rotor.BASE_R + margin:
            return f"{d * 1000:.0f} mm from the rotor's centre (its base is {rotor.BASE_R * 1000:.0f} mm in radius)"
    rack = layout.get("rack")
    if rack:
        c, yaw = np.asarray(rack["corner"], float), math.radians(float(rack.get("yaw_deg", 0.0)))
        d = np.array([x, y]) - c
        u = np.array([math.cos(yaw), math.sin(yaw)]) @ d, np.array([-math.sin(yaw), math.cos(yaw)]) @ d
        if -margin < u[0] < RACK_SIZE + margin and -margin < u[1] < RACK_SIZE + margin:
            return "on the rack's footprint"
    return None


def _rack_xml(rack: dict, first_index: int, tz: float):
    corner, yaw = rack["corner"], float(rack.get("yaw_deg", 0.0))
    L = ["    <!-- Rack: 120 x 120 x 79 mm, origin at one corner, four pockets 30 / 90 mm from that corner. Collision = boxes",
         "         measured off the mesh: a base slab and 2 x 2 square pockets of 36 mm (the round holes' diameter). -->",
         f'    <body name="rack" pos="{corner[0]:.4f} {corner[1]:.4f} {RACK_Z + tz:.4f}" axisangle="0 0 1 {math.radians(yaw):.4f}">',
         '      <joint type="free" name="rack_free" damping="0.5"/>',
         '      <inertial pos="0.06 0.06 0.035" mass="0.2" diaginertia="3.5e-4 3.5e-4 4.8e-4"/>',
         '      <geom class="prop_visual" mesh="rack" material="rack_white"/>',
         '      <geom class="rack_collision" pos="0.06 0.06 0.004" size="0.06 0.06 0.010"/>',
         '      <geom class="rack_collision" pos="0.006 0.06 0.0435" size="0.006 0.06 0.0295"/>',
         '      <geom class="rack_collision" pos="0.114 0.06 0.0435" size="0.006 0.06 0.0295"/>',
         '      <geom class="rack_collision" pos="0.06 0.006 0.0435" size="0.06 0.006 0.0295"/>',
         '      <geom class="rack_collision" pos="0.06 0.114 0.0435" size="0.06 0.006 0.0295"/>',
         '      <geom class="rack_collision" pos="0.06 0.06 0.0435" size="0.012 0.06 0.0295"/>',
         '      <geom class="rack_collision" pos="0.06 0.06 0.0435" size="0.06 0.012 0.0295"/>',
         "    </body>"]
    idx = first_index
    for pocket in rack.get("tubes", []):
        xy = rack_pocket_world(rack, pocket)
        L += rotor.tube_xml(f"tube_{idx}", [xy[0], xy[1], RACK_TUBE_Z + tz], comment=f"standing in rack pocket {pocket}")
        idx += 1
    return L, idx


def _object_xml(obj: dict, name: str, tz: float):
    """One free cube, ball (in a shallow static seat) or upright cylinder on the table. Contact like a tube's
    (condim 6, priority 2), so the jaws' pads grip it the same way."""
    kind = obj["kind"]
    size = float(obj.get("size", OBJECT_SIZE[kind]))
    x, y = float(obj["pos"][0]), float(obj["pos"][1])
    yaw = math.radians(float(obj.get("yaw_deg", 0.0)))
    rgba = " ".join(f"{v:g}" for v in obj.get("rgba", OBJECT_RGBA[kind]))
    mass = float(obj.get("mass", OBJECT_MASS[kind]))
    L = []
    if kind == "cube":
        h = size / 2
        L += [f'    <body name="{name}" pos="{x:.4f} {y:.4f} {tz + h:.4f}" axisangle="0 0 1 {yaw:.4f}">   <!-- {size * 1000:.0f} mm cube -->',
              f'      <joint type="free" name="{name}_free" damping="0.002"/>',
              f'      <geom name="{name}_geom" class="tube_collision" type="box" size="{h:.4f} {h:.4f} {h:.4f}" mass="{mass:g}" group="2" rgba="{rgba}"/>',
              "    </body>"]
    elif kind == "cylinder":
        r, hh = size / 2, float(obj.get("height", CYLINDER_HEIGHT)) / 2
        L += [f'    <body name="{name}" pos="{x:.4f} {y:.4f} {tz + hh:.4f}">   <!-- upright cylinder, {size * 1000:.0f} mm across -->',
              f'      <joint type="free" name="{name}_free" damping="0.002"/>',
              f'      <geom name="{name}_geom" class="tube_collision" type="cylinder" size="{r:.4f} {hh:.4f}" mass="{mass:g}" group="2" rgba="{rgba}"/>',
              "    </body>"]
    else:
        r = size / 2
        rest = SEAT_BEAD_R + math.sqrt((r + SEAT_BEAD_R) ** 2 - SEAT_RING_R ** 2)     # ball centre above the table on the beads
        L.append(f'    <geom name="{name}_seat" type="cylinder" pos="{x:.4f} {y:.4f} {tz + 0.0005:.4f}" size="0.013 0.0005" rgba="0.35 0.35 0.38 1" contype="0" conaffinity="0"/>')
        for k in range(8):
            a = math.radians(45 * k)
            L.append(f'    <geom name="{name}_seat_{k}" type="sphere" pos="{x + SEAT_RING_R * math.cos(a):.4f} {y + SEAT_RING_R * math.sin(a):.4f} {tz + SEAT_BEAD_R:.4f}" '
                     f'size="{SEAT_BEAD_R}" rgba="0.35 0.35 0.38 1" condim="3" friction="1 0.02 0.001"/>')
        L += [f'    <body name="{name}" pos="{x:.4f} {y:.4f} {tz + rest:.4f}">   <!-- {size * 1000:.0f} mm ball in its seat -->',
              f'      <joint type="free" name="{name}_free" damping="0.002"/>',
              f'      <geom name="{name}_geom" class="tube_collision" type="sphere" size="{r:.4f}" mass="{mass:g}" group="2" rgba="{rgba}"/>',
              "    </body>"]
    return L


def _bench_xml(bench: dict, walls: bool = True):
    """The platform the robot stands on and the enclosure walls (static)."""
    L, tz = [], float(bench.get("table_z", 0.0))
    pf = bench.get("platform")
    if pf:
        (x0, x1), (y0, y1), top = pf["x"], pf["y"], float(pf["top_z"])
        L.append(f'    <!-- platform under the robot: {(top - tz) * 1000:.1f} mm thick -->')
        L.append(f'    <geom name="platform" type="box" pos="{(x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} {(top + tz) / 2:.4f}" '
                 f'size="{(x1 - x0) / 2:.4f} {(y1 - y0) / 2:.4f} {(top - tz) / 2:.4f}" material="table_white" condim="3"/>')
    for i, w in enumerate(bench.get("walls", []) if walls else []):
        n = np.array(w["n"], float)
        n /= np.linalg.norm(n)
        p, h, hl = np.array(w["p"], float), float(w.get("height", 0.6)), float(w.get("half_len", 0.5))
        L.append(f'    <geom name="wall_{i + 1}" type="box" pos="{p[0] - 0.005 * n[0]:.4f} {p[1] - 0.005 * n[1]:.4f} {tz + h / 2:.4f}" '
                 f'axisangle="0 0 1 {math.atan2(n[1], n[0]):.4f}" size="0.005 {hl:.4f} {h / 2:.4f}" material="wall_white" contype="0" conaffinity="0"/>')
    return L


def worldbody_xml(layout: dict, walls: bool = True, rotor_numbers: bool = True) -> str:
    """The MJCF text for everything a layout puts on the bench."""
    L, idx, tz = [], 1, table_z(layout)
    L += _bench_xml(layout.get("bench") or {}, walls)
    if layout.get("rack"):
        lines, idx = _rack_xml(layout["rack"], idx, tz)
        L += lines
    if layout.get("rotor"):
        lines, idx = rotor.rotor_xml(layout["rotor"], idx, tz, rotor_numbers)
        L += lines
    for xy in layout.get("loose_tubes", []):
        L += rotor.tube_xml(f"tube_{idx}", [xy[0], xy[1], LOOSE_TUBE_Z + tz], comment="standing on the table")
        idx += 1
    for obj, name in zip(layout.get("objects", []), object_names(layout)):
        L += _object_xml(obj, name, tz)
    return "\n".join(L)


def describe(layout: dict) -> str:
    out = []
    r = layout.get("rack")
    if r:
        out.append(f"rack corner ({r['corner'][0]:.3f}, {r['corner'][1]:.3f}) yaw {r.get('yaw_deg', 0):.1f} deg, tubes in {r.get('tubes', [])}")
    c = layout.get("rotor")
    if c:
        out.append(f"rotor centre ({c['center'][0]:.3f}, {c['center'][1]:.3f}) yaw {c.get('yaw_deg', 0):.1f} deg, tubes in slots {c.get('tubes', [])}")
    if layout.get("loose_tubes"):
        out.append(f"loose tubes at {[[round(v, 3) for v in xy] for xy in layout['loose_tubes']]}")
    if layout.get("objects"):
        out.append("objects: " + ", ".join(f"{n} at ({o['pos'][0]:.3f}, {o['pos'][1]:.3f})" for o, n in zip(layout["objects"], object_names(layout))))
    out.append(f"table at z {table_z(layout) * 1000:+.1f} mm")
    return "\n".join(out)
