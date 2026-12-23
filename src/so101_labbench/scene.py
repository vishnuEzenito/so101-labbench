"""Builds the MuJoCo scene (MJCF text) for one bench from a layout and a config. Nothing is written to disk: the text
names the packaged model files by absolute path, so it loads from a string wherever the package is installed.

World frame = the robot's base frame: base at the origin, the arm reaches along +x, +y is the robot's left, z is up.
"""
from __future__ import annotations

import math
from xml.sax.saxutils import quoteattr

import numpy as np

from . import layout as layout_mod
from .paths import LAB_MESHES, SO101_MESHES, SO101_XML


def lookat_xyaxes(pos, lookat):
    """MuJoCo camera axes (x = right, y = up in the picture) for a camera at pos looking at lookat, world z up."""
    f = np.asarray(lookat, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:              # looking straight down or up: picture's right = world -y
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(-f, x)
    return [float(v) for v in np.concatenate([x, y])]


def _rot(axis, deg):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * (K @ K)


def visual_draw(cfg: dict, seed: int):
    """What changes in the picture for this seed (None when visual.randomize is off)."""
    v = cfg["visual"]
    if not v["randomize"]:
        return None
    rng = np.random.default_rng([int(seed), 2])
    cams = {}
    for name in cfg["cameras"]:
        if name == "wrist":
            continue
        axis = rng.normal(size=3)
        cams[name] = {"dpos": [round(float(x), 4) for x in rng.uniform(-v["camera_pos_m"], v["camera_pos_m"], 3)],
                      "axis": [round(float(x), 4) for x in axis / np.linalg.norm(axis)],
                      "deg": round(float(rng.uniform(-v["camera_rot_deg"], v["camera_rot_deg"])), 3)}
    return {"cameras": cams,
            "light": [round(float(rng.uniform(1 - v["light"], 1 + v["light"])), 3) for _ in range(2)],
            "light_dxy": [round(float(x), 3) for x in rng.uniform(-0.25, 0.25, 2)],
            "brightness": {k: round(float(rng.uniform(1 - v["brightness"], 1 + v["brightness"])), 3) for k in ("table", "wall", "backdrop")}}


def camera_specs(cfg: dict, vis=None) -> dict:
    """{name: {"pos", "xyaxes", "fovy", "width", "height"}} for the fixed cameras, after any visual variation."""
    out = {}
    for name, cam in cfg["cameras"].items():
        if name == "wrist":
            continue
        pos = np.asarray(cam["pos"], float)
        xy = np.asarray(cam["xyaxes"] if "xyaxes" in cam else lookat_xyaxes(pos, cam["lookat"]), float)
        if vis and name in vis["cameras"]:
            j = vis["cameras"][name]
            R = _rot(j["axis"], j["deg"])
            pos = pos + np.asarray(j["dpos"])
            xy = np.concatenate([R @ xy[:3], R @ xy[3:]])
        out[name] = {"pos": pos, "xyaxes": xy, "fovy": float(cam.get("fovy", 55.0)),
                     "width": int(cam.get("width", 1280)), "height": int(cam.get("height", 720))}
    return out


def build_xml(layout: dict, cfg: dict, vis=None) -> str:
    tz = layout_mod.table_z(layout)
    cams = camera_specs(cfg, vis)
    sizes = [(c["width"], c["height"]) for c in cams.values()] + [(int(cfg["cameras"]["wrist"].get("width", 640)), int(cfg["cameras"]["wrist"].get("height", 360)))]
    offw, offh = max(1280, max(w for w, _ in sizes)), max(720, max(h for _, h in sizes))
    lab = lambda f: quoteattr(str(LAB_MESHES / f))
    br = (vis or {}).get("brightness", {"table": 1.0, "wall": 1.0, "backdrop": 1.0})
    li = (vis or {}).get("light", [1.0, 1.0])
    dxy = (vis or {}).get("light_dxy", [0.0, 0.0])
    grey = lambda rgb, k: " ".join(f"{min(1.0, c * k):.3f}" for c in rgb)
    cam_xml = "\n".join(f'    <camera name="{n}" pos="{c["pos"][0]:.4f} {c["pos"][1]:.4f} {c["pos"][2]:.4f}" '
                        f'xyaxes="{" ".join(f"{v:.4f}" for v in c["xyaxes"])}" fovy="{c["fovy"]:g}"/>' for n, c in cams.items())
    return f"""<mujoco model="so101_labbench">
  <include file={quoteattr(str(SO101_XML))}/>
  <compiler meshdir={quoteattr(str(SO101_MESHES))} angle="radian" autolimits="true"/>

  <visual>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <global azimuth="150" elevation="-25" offwidth="{offw}" offheight="{offh}"/>
    <!-- the near clip is a fraction of the scene's extent: with a large floor the default clips the jaws out of the wrist camera -->
    <map znear="0.002" zfar="50"/>
    <quality shadowsize="2048"/>
  </visual>

  <!-- 2 ms steps and stiff tube contacts (solref 0.004): a pinched tube creeps under 5 mm through lift, pan, roll and
       shake. noslip_iterations makes the grasp fail outright: do not turn it on. -->
  <option timestep="0.002"/>
  <statistic center="0.2 0 0.1" extent="1.0"/>

  <default>
    <default class="prop_visual">
      <geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/>
    </default>
    <default class="tube_collision">
      <!-- priority 2 beats the jaws' priority 1 (condim 6), so a pinched tube cannot swing about the jaw axis -->
      <geom type="cylinder" group="3" condim="6" priority="2" friction="1.2 0.05 0.005" solref="0.004 1" rgba="0.8 0.2 0.2 0.5"/>
    </default>
    <default class="rack_collision">
      <geom type="box" group="3" condim="4" friction="1 0.02 0.001" solref="0.01 1" rgba="0.8 0.2 0.2 0.5" density="0"/>
    </default>
    <default class="rotor_collision">
      <!-- priority 3: the ROTOR's friction rules a tube-rotor contact (a plastic tube slides on printed plastic) -->
      <geom group="3" condim="4" priority="3" friction="0.25 0.005 0.0005" solref="0.01 1" rgba="0.2 0.4 0.8 0.4" density="0"/>
    </default>
  </default>

  <asset>
    <mesh name="tube" file={lab("vial_opaque.obj")}/>
    <mesh name="rack" file={lab("vial_rack_simple.obj")}/>
    <mesh name="rotor" file={lab("centrifuge_rotor_8x50ml.stl")} scale="0.001 0.001 0.001"/>
    <mesh name="rotor_numbers" file={lab("rotor_numbers.obj")}/>
    <texture type="skybox" builtin="gradient" rgb1="0.62 0.68 0.76" rgb2="0.80 0.84 0.88" width="32" height="512"/>
    <material name="table_white" rgba="{grey((0.929, 0.929, 0.929), br["table"])} 1" reflectance="0.0"/>
    <material name="wall_white" rgba="{grey((0.90, 0.90, 0.92), br["wall"])} 1"/>
    <material name="backdrop" rgba="{grey((0.83, 0.80, 0.76), br["backdrop"])} 1"/>
    <material name="rack_white" rgba="1 1 1 1"/>
    <material name="tube_clear" rgba="0.85 0.9 0.95 0.55"/>
    <material name="tube_cap" rgba="0.1 0.35 0.85 1"/>
    <material name="rotor_blue" rgba="0.10 0.16 0.55 1"/>
    <material name="rotor_number_white" rgba="1 1 1 1" specular="0" shininess="0"/>
  </asset>

  <worldbody>
    <light pos="{0.3 + dxy[0]:.3f} {-0.4 + dxy[1]:.3f} 1.0" dir="-0.2 0.3 -1" directional="false" diffuse="{grey((0.75, 0.75, 0.75), li[0])}" specular="0.2 0.2 0.2" castshadow="true"/>
    <light pos="0.5 0.6 0.8" dir="-0.4 -0.5 -1" directional="true" diffuse="{grey((0.35, 0.35, 0.35), li[1])}" castshadow="false"/>
    <geom name="table" type="plane" pos="0 0 {tz:.4f}" size="1.2 1.2 0.05" material="table_white" condim="3" friction="1 0.02 0.001"/>
    <geom name="floor_far" type="box" pos="0 0 {tz - 0.02:.4f}" size="3 3 0.01" rgba="0.55 0.58 0.62 1" contype="0" conaffinity="0"/>
    <geom name="backdrop" type="box" pos="-0.25 0 0.35" size="0.01 1.2 0.35" material="backdrop" contype="0" conaffinity="0"/>
{cam_xml}
{layout_mod.worldbody_xml(layout, walls=bool(cfg["bench"]["walls"]), rotor_numbers=bool(cfg["bench"]["rotor_numbers"]))}
  </worldbody>
</mujoco>
"""
