"""The mock centrifuge rotor and the 50 ml tube: geometry constants and the MJCF text for them.

The rotor is a printed 8 x 50 ml fixed-angle rotor (assets/lab/centrifuge_rotor_8x50ml.stl, millimetres, centred on
the spin axis, base at z = 0). Measured off the STL:
  240 mm across at the base tapering to 214 mm at the top, 80 mm tall, 8 bores 45 deg apart,
  bore radius 17.4 mm, bore axis through (102.3 mm, 0, 0) at the base and tilted 20.6 deg TOWARDS the spin axis
  (a seated tube's cap leans inwards, as in a real fixed-angle rotor).

Slots are numbered 1..8 as on the print: slot k is the bore at (k - 1) x 45 deg, counter-clockwise seen from above.

Collision is built from primitives, because a convex hull of the mesh would fill the bores: per bore a tube of 12
planks and a floor disc; a hub cylinder and wedge boxes for the solid part. The rotor is static.
"""
from __future__ import annotations

import math

import numpy as np

BORE_R = 0.0174            # bore radius (m)
BORE_X0 = 0.1023           # bore axis' distance from the spin axis at the base (m)
TILT = math.radians(20.6)  # bore tilt towards the spin axis
TOP = 0.080                # rotor height
BASE_R = 0.120             # radius of the rotor's footprint
FLOOR_S = 0.004            # bore floor, measured along the bore axis from the base
PLANK_TOP_S = 0.070        # the planks stop below the flared mouth, which makes inserting a tube forgiving
N_PLANK = 12
N_SLOTS = 8

# the 50 ml tube (collision primitives): body origin = centre of its round bottom
TUBE_BOTTOM = 0.0157       # bottom sphere radius = origin to the tube's lowest point
TUBE_BODY_R = 0.0157
CAP_R = 0.017
CAP_HALF = 0.0085          # the cap's centre is this far below its top face
CAP_ABOVE_ORIGIN = 0.0915  # cap centre above the body origin
CAP_TO_BOTTOM = CAP_ABOVE_ORIGIN + TUBE_BOTTOM   # cap centre to the tube's lowest point


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def slot_angle(slot) -> int:
    """Angle of slot 1..8 in the rotor's own frame, degrees."""
    k = int(slot)
    if not 1 <= k <= N_SLOTS:
        raise ValueError(f"rotor slot {slot!r}: use 1..{N_SLOTS}")
    return (k - 1) * 45


def bore_frame(phi_deg):
    """A bore in the rotor's own frame: a point on its axis at the rotor's base, and the unit direction of the axis."""
    phi = math.radians(phi_deg)
    p0 = np.array([BORE_X0 * math.cos(phi), BORE_X0 * math.sin(phi), 0.0])
    d = np.array([-math.sin(TILT) * math.cos(phi), -math.sin(TILT) * math.sin(phi), math.cos(TILT)])
    return p0, d


def slot_world(rotor: dict, slot, table_z: float):
    """-> (centre of the slot's opening at the rim, unit direction of its bore axis), robot frame."""
    C = np.array([rotor["center"][0], rotor["center"][1], table_z])
    R = rz(float(rotor.get("yaw_deg", 0.0)))
    p0, d = bore_frame(slot_angle(slot))
    return C + R @ (p0 + d * (TOP / d[2])), R @ d


def nearest_bore(rotor: dict, p, R, table_z: float) -> dict:
    """Where a tube (body origin p, rotation matrix R) is relative to the nearest bore.
    seated = its bottom is within 6 mm of the bore's axis, no more than 15 mm above the bore's floor, and it leans
    less than 12 deg away from the bore."""
    P = np.array([rotor["center"][0], rotor["center"][1], table_z])
    Rz = rz(float(rotor.get("yaw_deg", 0.0)))
    best = None
    for k in range(1, N_SLOTS + 1):
        p0, d = bore_frame(slot_angle(k))
        o, d = P + Rz @ p0, Rz @ d
        s = float((p - o) @ d)
        off = float(np.linalg.norm((p - o) - s * d))
        lean = math.degrees(math.acos(float(np.clip(R[:, 2] @ d, -1, 1))))
        depth = s - (FLOOR_S + TUBE_BOTTOM)
        if best is None or off * 1000 < best["off_mm"]:
            best = {"slot": k, "off_mm": off * 1000, "depth_mm": depth * 1000, "lean_deg": lean,
                    "seated": off < 0.006 and depth < 0.015 and lean < 12.0}
    return best


def balanced(slots) -> bool:
    """True when the occupied slots balance the rotor: equal tubes whose unit vectors add up to zero (1 + 5, 2 + 6,
    1 + 4 + 7 is NOT possible with 8 slots, 1 + 3 + 5 + 7 is)."""
    slots = [int(k) for k in slots]
    if len(slots) < 2 or len(set(slots)) != len(slots):
        return False
    return abs(sum(complex(math.cos(math.radians(slot_angle(k))), math.sin(math.radians(slot_angle(k)))) for k in slots)) < 1e-6


def _f(v):
    return " ".join(f"{x:.4f}" for x in v)


def tube_xml(name, pos, zaxis=None, comment=""):
    """MJCF lines for one free 50 ml tube: the visual mesh and a blue cap; collision from primitives (the mesh's
    convex hull is a cone). 20 g in all."""
    axis = f' zaxis="{_f(zaxis)}"' if zaxis is not None else ""
    note = f"   <!-- {comment} -->" if comment else ""
    return [f'    <body name="{name}" pos="{_f(pos)}"{axis}>{note}',
            f'      <joint type="free" name="{name}_free" damping="0.02"/>',
            '      <geom class="prop_visual" mesh="tube" material="tube_clear"/>',
            f'      <geom class="prop_visual" type="cylinder" pos="0 0 {CAP_ABOVE_ORIGIN}" size="0.0172 0.0086" material="tube_cap"/>',
            f'      <geom name="{name}_cap" class="tube_collision" pos="0 0 {CAP_ABOVE_ORIGIN}" size="{CAP_R} {CAP_HALF}" mass="0.004"/>',
            f'      <geom name="{name}_body" class="tube_collision" pos="0 0 0.0415" size="{TUBE_BODY_R} 0.0415" mass="0.015"/>',
            f'      <geom name="{name}_bottom" class="tube_collision" type="sphere" size="{TUBE_BOTTOM}" mass="0.001"/>',
            "    </body>"]


def rotor_xml(rotor: dict, first_tube_index: int, table_z: float, numbers: bool = True):
    """MJCF lines for the rotor standing on the table and the tubes seated in it (rotor["tubes"] = slot numbers).
    -> (lines, next free tube index)."""
    pos, yaw = [float(rotor["center"][0]), float(rotor["center"][1])], float(rotor.get("yaw_deg", 0.0))
    L = ["    <!-- Mock centrifuge: a printed 8 x 50 ml fixed-angle rotor, static on the table -->",
         f'    <body name="rotor" pos="{pos[0]:.4f} {pos[1]:.4f} {table_z:.4f}" axisangle="0 0 1 {math.radians(yaw):.4f}">',
         '      <geom class="prop_visual" mesh="rotor" material="rotor_blue"/>']
    if numbers:
        L.append('      <geom class="prop_visual" mesh="rotor_numbers" material="rotor_number_white"/>   <!-- slot numbers 1-8 -->')
    L.append(f'      <geom class="rotor_collision" type="cylinder" pos="0 0 {TOP / 2:.4f}" size="0.050 {TOP / 2:.4f}"/>   <!-- hub -->')
    for k in range(8):
        a = 22.5 + 45 * k
        L.append(f'      <geom class="rotor_collision" type="box" pos="{_f(rz(a) @ [0.075, 0, TOP / 2])}" axisangle="0 0 1 {math.radians(a):.4f}" '
                 f'size="0.040 0.010 {TOP / 2:.4f}"/>   <!-- solid between bores -->')
    tube_c, tube_h = (FLOOR_S + PLANK_TOP_S) / 2, (PLANK_TOP_S - FLOOR_S) / 2
    r_plank = BORE_R + 0.002
    halfw = r_plank * math.tan(math.pi / N_PLANK) + 0.0005
    for k in range(8):
        phi = 45 * k
        p0, d = bore_frame(phi)
        L.append(f'      <body name="slot_{k + 1}" pos="{_f(p0)}" zaxis="{_f(d)}">')
        L.append(f'        <geom class="rotor_collision" type="cylinder" pos="0 0 {FLOOR_S - 0.002:.4f}" size="{BORE_R:.4f} 0.002"/>   <!-- floor -->')
        for i in range(N_PLANK):
            psi = i * 2 * math.pi / N_PLANK
            L.append(f'        <geom class="rotor_collision" type="box" pos="{r_plank * math.cos(psi):.4f} {r_plank * math.sin(psi):.4f} {tube_c:.4f}" '
                     f'axisangle="0 0 1 {psi:.4f}" size="0.002 {halfw:.4f} {tube_h:.4f}"/>')
        L.append("      </body>")
    L.append("    </body>")
    R, P, idx = rz(yaw), np.array([pos[0], pos[1], table_z]), first_tube_index
    for slot in rotor.get("tubes", []):
        p0, d = bore_frame(slot_angle(slot))
        L += tube_xml(f"tube_{idx}", P + R @ (p0 + (FLOOR_S + TUBE_BOTTOM) * d), R @ d, comment=f"seated in rotor slot {int(slot)}")
        idx += 1
    return L, idx
