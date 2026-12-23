"""SimBench: the SO-101 lab bench as a plain, synchronous simulator. Joint targets in; readings, pictures and (for
scoring and for labels) the true state out. Nothing runs on a thread and no model is called: every call returns when
the sim has been stepped.

    from so101_labbench import SimBench

    with SimBench(physics="random", seed=3) as bench:
        obs = bench.observe()                      # joints_deg (5), gripper_pct, state (6), hand_xyz, t
        pics = bench.pictures()                    # {"scene": 720x1280x3 RGB, "wrist": 360x640x3 RGB}
        for _ in range(900):                       # 30 s at 30 Hz
            target = my_policy(obs, pics)          # [pan, lift, elbow, wrist_flex, wrist_roll] deg + gripper %
            obs = bench.step(target)
        print(bench.state()["tubes"])              # where every tube really is

Units are the real follower's (LeRobot): five joints in degrees with 0 = the middle of each calibrated range, gripper
0 (closed) .. 100 % (open). Lengths are metres in the robot's base frame: x forward, y to the robot's left, z up. On
the default bench the table is BELOW z = 0 (`bench.table_z`): the robot stands on a platform.

Pictures are RGB, uint8, height x width x 3.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from . import layout as layout_mod
from . import physics as physics_mod
from . import rotor as rotor_mod
from . import scene as scene_mod
from .arm import ARM_JOINTS, PARKED, Mapping, as_reading6, load_arm
from .config import load_config
from .ik import PINCH_LOCAL, ArmIK

_FLAT = {"physics": ("physics", "mode"), "seed": ("physics", "seed"), "hz": ("control", "hz"), "start": ("arm", "start"),
         "arm": ("arm", "preset"), "max_step_deg": ("arm", "max_step_deg"), "layout": ("bench", "layout"),
         "tubes": ("bench", "tubes"), "rack_tubes": ("bench", "rack_tubes"), "rotor_tubes": ("bench", "rotor_tubes"),
         "loose_tubes": ("bench", "loose_tubes"), "objects": ("bench", "objects"), "video": ("video", "path")}


def _overrides(kw: dict) -> dict:
    """SimBench(physics="random", seed=3, task="pick_tube", cameras={...}) -> a nested override dict."""
    out = {}
    for k, v in kw.items():
        if k == "task" and not isinstance(v, dict):
            out.setdefault("task", {})["name"] = v
        elif k in _FLAT and not (k in ("physics", "arm") and isinstance(v, dict)):
            sec, key = _FLAT[k]
            out.setdefault(sec, {})[key] = v if k != "video" else str(v or "")
        else:
            out.setdefault(k, {}).update(v) if isinstance(v, dict) else out.__setitem__(k, v)
    return out


class SimBench:
    """One bench: the arm, and whatever the layout puts on the table (rack, rotor, tubes, objects).

    config   None (defaults), a path to a .toml / .json config, or a dict. See configs/default.toml for every key.
    keyword shortcuts (put over the config):
        physics="stock" | "fitted" | "random",  seed=int,  hz=30,  start="parked" | "ready" | {joint: deg, ...},
        arm="reference" | "nominal" | path,  layout="default" | "flat" | path | dict,
        tubes="layout" | "none",  rack_tubes=[pockets],  rotor_tubes=[slots],  loose_tubes=[[x, y]],  objects=[{...}],
        task="pick_tube" | {...},  video="episode.mp4",  max_step_deg=5,
        and any config section as a dict: cameras={...}, visual={"randomize": True}, ...
    """

    def __init__(self, config=None, **kw):
        self.config = load_config(config, _overrides(kw) if kw else None)
        self.seed = int(self.config["physics"]["seed"])
        self.hz = float(self.config["control"]["hz"])
        self.arm = load_arm(self.config["arm"]["preset"])
        self._renderers, self._video, self._ik = {}, None, None
        self.model = self.data = None
        self._build()

    # ---- building ------------------------------------------------------------------------------------------------
    def _layout(self) -> dict:
        b = self.config["bench"]
        lay = layout_mod.load_layout(b["layout"])
        if not b["rack"]:
            lay["rack"] = None
        if not b["rotor"]:
            lay["rotor"] = None
        if lay["rack"] and b["rack_tubes"] != "layout":
            lay["rack"]["tubes"] = list(b["rack_tubes"])
        if lay["rotor"] and b["rotor_tubes"] != "layout":
            lay["rotor"]["tubes"] = [int(s) for s in b["rotor_tubes"]]
        if b["tubes"] == "none":
            for k in ("rack", "rotor"):
                if lay[k]:
                    lay[k]["tubes"] = []
            lay["loose_tubes"] = []
        for kind, items in (("tube", b["loose_tubes"]), ("object", b["objects"])):
            for it in items:
                x, y = (it if kind == "tube" else it["pos"])[:2]
                why = layout_mod.clash(lay, float(x), float(y))
                if why:
                    raise ValueError(f"a loose {kind} at ({x:.2f}, {y:.2f}) would stand {why}")
                lay["loose_tubes" if kind == "tube" else "objects"].append([float(x), float(y)] if kind == "tube" else dict(it))
        return layout_mod.load_layout(lay)          # checked again with the additions

    def _build(self):
        cfg, ph = self.config, self.config["physics"]
        self.physics = physics_mod.draw(ph["mode"], self.seed, ph["ranges"] or None, ph["override"] or None)
        self.layout = physics_mod.jitter_layout(self._layout(), self.physics)
        self.table_z = layout_mod.table_z(self.layout)
        self.visual = scene_mod.visual_draw(cfg, self.seed)
        self.xml = scene_mod.build_xml(self.layout, cfg, self.visual)
        self._close_renderers()
        m = self.model = mujoco.MjModel.from_xml_string(self.xml)
        d = self.data = mujoco.MjData(m)
        names = list(ARM_JOINTS) + ["gripper"]
        jid = [m.joint(j).id for j in names]
        self._qadr = np.array([m.jnt_qposadr[i] for i in jid])
        self._vadr = np.array([m.jnt_dofadr[i] for i in jid])
        self._aid = np.array([m.actuator(j).id for j in names])
        self.map = Mapping(self.arm, [m.jnt_range[i][0] for i in jid], [m.jnt_range[i][1] for i in jid])
        ml = self.map.model_limits_deg()
        # inside both the arm file's limits and the model's own (which are a few degrees narrower in places)
        self.limits_deg = np.stack([np.maximum(self.map.limits_deg[:, 0], ml[:, 0] + 0.5), np.minimum(self.map.limits_deg[:, 1], ml[:, 1] - 0.5)], axis=1)
        self.tubes = layout_mod.tube_names(self.layout)
        self.objects = layout_mod.object_names(self.layout)
        self.physics_text = physics_mod.apply(m, self.physics, self.objects)
        self._lag = physics_mod.Delay((self.physics or {}).get("delay_s", 0.0))
        self._cams = scene_mod.camera_specs(cfg, self.visual)
        wc = cfg["cameras"]["wrist"]
        m.cam_fovy[m.camera("wrist_cam").id] = float(wc.get("fovy", 61.0))
        self._cams["wrist"] = {"fovy": float(wc.get("fovy", 61.0)), "width": int(wc.get("width", 640)), "height": int(wc.get("height", 360))}
        self._gripper = m.body("gripper").id
        self._rng = np.random.default_rng(self.seed)
        self._owed = 0.0
        self.t, self.ticks = 0.0, 0
        self._snap_q(self.map.to_q(self._start_reading()))
        for _ in range(250):                       # let the things on the bench settle before anything looks at them
            mujoco.mj_step(m, d)
        self._target = self._measured()
        movable = self.tubes + self.objects + (["rack"] if self.layout.get("rack") else [])
        self._start = {n: d.body(n).xpos.copy() for n in movable}
        self._peak = {n: float(self._start[n][2]) for n in self.tubes + self.objects}
        self._next_frame = 0.0
        from .tasks import make_task
        self.task = make_task(cfg["task"])
        self.task.reset(self)

    def _start_reading(self):
        start = self.config["arm"]["start"]
        if start == "parked":
            return as_reading6(PARKED)
        if start == "ready":       # the pinch point 20 cm in front of the base and 24 cm up, jaws 25 deg down, a third open
            q, _, _ = self.ik.solve([0.20, 0.0, 0.24], 25.0)
            r = self.map.to_reading(np.append(q, 0.0))
            r[5] = 35.0
            return r
        return as_reading6(start)

    def _snap_q(self, q):
        d = self.data
        d.qpos[self._qadr] = q
        d.qvel[self._vadr] = 0
        d.ctrl[self._aid] = q
        mujoco.mj_forward(self.model, d)

    @property
    def ik(self) -> ArmIK:
        """Kinematics of this arm on this bench's joint limits (model radians; see ik.py)."""
        if self._ik is None:
            lo = self.map.to_q(np.append(self.limits_deg[:, 0], 0.0), clip=False)[:5]
            hi = self.map.to_q(np.append(self.limits_deg[:, 1], 0.0), clip=False)[:5]
            self._ik = ArmIK(limits_rad=np.sort(np.stack([lo, hi], axis=1), axis=1))
        return self._ik

    def describe(self) -> str:
        """A few lines on what this bench is: physics, layout, rate. Put it in a test's log."""
        return (f"{self.physics_text}\n{layout_mod.describe(self.layout)}\n{len(self.tubes)} tube(s), {len(self.objects)} object(s); "
                f"{self.hz:g} Hz; arm '{self.config['arm']['preset'] if isinstance(self.config['arm']['preset'], str) else 'custom'}'"
                + ("; visual variation on" if self.visual else ""))

    def reset(self, seed=None):
        """A fresh bench with the same config. With `seed`: that seed's physics draw / visual variation. -> observation."""
        if seed is not None:
            self.seed = int(seed)
        self._finish_video()
        self._build()
        return self.observe()

    # ---- the arm -------------------------------------------------------------------------------------------------
    def _measured(self) -> np.ndarray:
        r = self.map.to_reading(self.data.qpos[self._qadr])
        r[5] = float(np.clip(r[5], 0.0, 100.0))
        return r

    def hand_xyz(self) -> np.ndarray:
        """The pinch point: where a cap sits between the jaws, 1 cm back from the fingertips (what the IK solves for)."""
        d = self.data
        return d.xpos[self._gripper] + d.xmat[self._gripper].reshape(3, 3) @ PINCH_LOCAL

    def hand_frame(self) -> np.ndarray:
        """4 x 4 pose of the gripper at the pinch point, robot frame. Columns: x = the jaw axis (towards the moving
        jaw's side), y, z = pointing from the fingertips back to the wrist (so -z is the approach direction)."""
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self._gripper].reshape(3, 3)
        T[:3, 3] = self.hand_xyz()
        return T

    def fingertips(self) -> dict:
        """Centres of the two fingertip pads (metres, robot frame) and the gap between them."""
        d = self.data
        a, b = d.geom("fixed_jaw_sph_tip1").xpos.copy(), d.geom("moving_jaw_sph_tip1").xpos.copy()
        return {"fixed": a, "moving": b, "gap_m": float(np.linalg.norm(a - b))}

    def observe(self) -> dict:
        """What the arm itself reads. `state` = [5 joints deg, gripper %] as float32 (the same layout as an action);
        `effort_nm` = the six servos' torque in the sim; `target` = the last command sent."""
        m6 = self._measured()
        return {"t": round(self.t, 6), "joints_deg": m6[:5].copy(), "gripper_pct": float(m6[5]), "state": m6.astype(np.float32),
                "hand_xyz": self.hand_xyz(), "effort_nm": self.data.actuator_force[self._aid].copy(), "target": self._target.copy()}

    def _advance(self, q, seconds):
        m, d = self.model, self.data
        self._owed += seconds
        n = int(self._owed / m.opt.timestep + 1e-9)
        self._owed -= n * m.opt.timestep
        d.ctrl[self._aid] = q
        for _ in range(n):
            mujoco.mj_step(m, d)

    def step(self, target, n=1) -> dict:
        """Send one target ([5 joints deg, gripper %] or {joint: deg, "gripper": pct}) and advance n control ticks.
        The target is clipped to `limits_deg` (and to arm.max_step_deg per tick when set). -> observation."""
        want = as_reading6(target).copy()
        want[:5] = np.clip(want[:5], self.limits_deg[:, 0], self.limits_deg[:, 1])
        want[5] = float(np.clip(want[5], 0.0, 100.0))
        cap, dt = float(self.config["arm"]["max_step_deg"]), 1.0 / self.hz
        for _ in range(int(n)):
            nxt = want if cap <= 0 else np.append(self._target[:5] + np.clip(want[:5] - self._target[:5], -cap, cap), want[5])
            for q, seconds in self._lag.feed(self.map.to_q(nxt), dt):
                self._advance(q, seconds)
            self._target = np.asarray(nxt, float).copy()
            self.t += dt
            self.ticks += 1
            for name in self._peak:
                self._peak[name] = max(self._peak[name], float(self.data.body(name).xpos[2]))
            if self.config["video"]["path"] and self.t >= self._next_frame:
                self._film()
        return self.observe()

    def goto(self, target, deg_s=45.0, grip_s=120.0, settle_s=0.3) -> dict:
        """Ramp to a target at a teleoperation-like speed, then wait settle_s. For scripts; a policy calls step().
        (An instant jump of tens of degrees throws anything the jaws hold.) -> observation."""
        want, dt = as_reading6(target), 1.0 / self.hz
        for _ in range(int(60 * self.hz)):
            d = want - self._target
            if np.all(np.abs(d) < 1e-6):
                break
            self.step(np.append(self._target[:5] + np.clip(d[:5], -deg_s * dt, deg_s * dt), self._target[5] + np.clip(d[5], -grip_s * dt, grip_s * dt)))
        return self.step(self._target, n=max(1, int(round(settle_s * self.hz))))

    def joints_for(self, xyz, pitch_deg=25.0, gripper_pct=None):
        """A joint target that puts the pinch point at xyz with the jaws pitch_deg below horizontal and opening sideways.
        -> (target [6], position error in metres). Check the error: a point out of reach gives the nearest pose."""
        q, err, _ = self.ik.solve(np.asarray(xyz, float), float(pitch_deg))
        r = self.map.to_reading(np.append(q, 0.0))
        r[5] = self._target[5] if gripper_pct is None else float(gripper_pct)
        return r, float(err)

    def snap(self, target):
        """Teleport the arm to a reading, without stepping (for collecting data from many poses quickly). Anything
        the jaws were holding is left behind. -> observation."""
        r = as_reading6(target)
        self._snap_q(self.map.to_q(r))
        self._target = r.copy()
        return self.observe()

    def place(self, name, xy=None, yaw_deg=None, xyz=None):
        """Teleport a free thing (a tube, an object, the rack) to stand at xy (same height as now) or at xyz, turned
        to yaw_deg about z. For building your own start states; not for use inside an episode you score."""
        m, d = self.model, self.data
        adr = m.jnt_qposadr[m.joint(f"{name}_free").id]
        vadr = m.jnt_dofadr[m.joint(f"{name}_free").id]
        if xyz is not None:
            d.qpos[adr:adr + 3] = xyz
        elif xy is not None:
            d.qpos[adr:adr + 2] = xy
        if yaw_deg is not None:
            h = math.radians(yaw_deg) / 2
            d.qpos[adr + 3:adr + 7] = [math.cos(h), 0, 0, math.sin(h)]
        d.qvel[vadr:vadr + 6] = 0
        mujoco.mj_forward(m, d)
        if name in self._start:
            self._start[name] = d.body(name).xpos.copy()
        if name in self._peak:
            self._peak[name] = float(d.body(name).xpos[2])

    # ---- the cameras ---------------------------------------------------------------------------------------------
    def _renderer(self, name):
        if name not in self._cams:
            raise KeyError(f"camera {name!r}: this bench has {', '.join(self._cams)}")
        c = self._cams[name]
        key = (c["height"], c["width"])
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, c["height"], c["width"])
        return self._renderers[key], ("wrist_cam" if name == "wrist" else name)

    def picture(self, camera="scene") -> np.ndarray:
        """One RGB picture (uint8, height x width x 3) from a camera of the config."""
        r, cam = self._renderer(camera)
        r.disable_depth_rendering()
        r.update_scene(self.data, camera=cam)
        return r.render().copy()

    def pictures(self, cameras=None) -> dict:
        """{name: RGB picture} for the observation cameras (config: observation.cameras), or the ones named."""
        return {name: self.picture(name) for name in (cameras or self.config["observation"]["cameras"])}

    def camera_info(self, camera="scene") -> dict:
        """Intrinsics K (3 x 3, pixels) and pose T_robot_from_camera (4 x 4; camera axes as in OpenCV: x right, y down,
        z forward) of a camera, now (the wrist camera moves with the arm)."""
        c = self._cams[camera]
        cid = self.model.camera("wrist_cam" if camera == "wrist" else camera).id
        f = c["height"] / 2 / math.tan(math.radians(c["fovy"]) / 2)
        T = np.eye(4)
        T[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.data.cam_xpos[cid]
        return {"K": np.array([[f, 0, c["width"] / 2], [0, f, c["height"] / 2], [0, 0, 1.0]]), "T_robot_from_camera": T,
                "width": c["width"], "height": c["height"]}

    def depth(self, camera="scene") -> dict:
        """A camera as a depth camera delivers it: rgb, depth_m aligned to it (metres along the optical axis, 0 = no
        reading, Gaussian noise of observation.depth_noise_m), K and T_robot_from_camera."""
        r, cam = self._renderer(camera)
        rgb = self.picture(camera)
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=cam)
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        depth[depth > 3.0] = 0
        noise = float(self.config["observation"]["depth_noise_m"])
        if noise > 0:
            depth = np.where(depth > 0, depth + self._rng.normal(0, noise, depth.shape).astype(np.float32), 0).astype(np.float32)
        return {"rgb": rgb, "depth_m": depth, **{k: v for k, v in self.camera_info(camera).items() if k in ("K", "T_robot_from_camera")}}

    def _film(self):
        import cv2
        fps = float(self.config["video"]["fps"])
        tiles = []
        for name, pic in self.pictures().items():
            h, w = pic.shape[:2]
            tiles.append(cv2.resize(pic, (int(round(w * 360 / h / 2)) * 2, 360)) if h != 360 else pic)
        tile = cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR)
        if self._video is None:
            path = Path(self.config["video"]["path"]).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._video = (cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (tile.shape[1], tile.shape[0])), path)
        cv2.putText(tile, f"t={self.t:5.1f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        self._video[0].write(tile)
        self._next_frame += 1.0 / fps

    def _finish_video(self):
        if self._video is None:
            return None
        from .video import make_playable
        writer, path = self._video
        writer.release()
        self._video = None
        make_playable(path)
        return str(path)

    # ---- the truth (the simulator's own state: no real bench has this) ---------------------------------------------
    def body_pose(self, name):
        """-> (xyz, 3 x 3 rotation) of any named body, robot frame."""
        b = self.data.body(name)
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def gripper_blocked(self) -> bool:
        """The jaws were told to close and something stops them (the reading stays > 4 % above a command under 20 %)."""
        return bool(self._measured()[5] - self._target[5] > 4.0 and self._target[5] < 20.0)

    def state(self) -> dict:
        """Where everything really is. Use it to score a policy and to label data, never as the policy's input when
        you mean to move to a real bench: a real bench has no such thing.

        tubes[name]: xyz (centre of its round bottom), cap_xyz, tilt_deg (0 = upright), rise_mm (highest it has been
          above its start), moved_mm, and `where`:
            "rack" (+ pocket) | "seated" (+ slot: bottom < 6 mm from the bore's axis, < 15 mm above its floor, leaning
            < 12 deg from it) | "mouth" (+ slot: in a bore's opening but not down) | "on_rotor" | "held" |
            "table_standing" | "table_lying"
        objects[name]: xyz, rise_mm, moved_mm, where = "held" | "table"
        gripper: pct, target_pct, blocked, pinch_xyz;  rack: xyz, moved_mm"""
        rot, rack = self.layout.get("rotor"), self.layout.get("rack")
        if rack:
            rp, rR = self.body_pose("rack")
        pinch, m6, blocked = self.hand_xyz(), self._measured(), self.gripper_blocked()
        tubes, objects = {}, {}
        for n in self.tubes:
            p, R = self.body_pose(n)
            ax = R[:, 2]
            tilt = math.degrees(math.acos(float(np.clip(ax[2], -1, 1))))
            cap = p + rotor_mod.CAP_ABOVE_ORIGIN * ax
            v = {"xyz": p, "cap_xyz": cap, "tilt_deg": round(tilt, 1), "slot": None, "pocket": None,
                 "rise_mm": round((self._peak[n] - float(self._start[n][2])) * 1000, 1),
                 "moved_mm": round(float(np.linalg.norm(p - self._start[n])) * 1000, 1)}
            h = rotor_mod.nearest_bore(rot, p, R, self.table_z) if rot else None
            pocket = None
            if rack:
                loc = rR.T @ (p - rp)
                pocket = next((k for k, (x, y) in layout_mod.RACK_POCKETS.items() if math.hypot(loc[0] - x, loc[1] - y) < 0.02), None)
            up = float(p[2]) - self.table_z
            if h and h["seated"]:
                v.update(where="seated", slot=h["slot"])
            elif pocket and tilt < 30 and up < 0.07:
                v.update(where="rack", pocket=pocket)
            elif blocked and float(np.linalg.norm(cap - pinch)) < 0.045:
                v.update(where="held")
            elif rot and float(np.linalg.norm(p[:2] - np.asarray(rot["center"], float))) < 0.125 and up > 0.04:
                if h["off_mm"] < 20 and h["lean_deg"] < 35:
                    v.update(where="mouth", slot=h["slot"])
                else:
                    v.update(where="on_rotor")
            else:
                v.update(where="table_lying" if tilt > 45 else "table_standing")
            tubes[n] = v
        for n in self.objects:
            p, _ = self.body_pose(n)
            objects[n] = {"xyz": p, "rise_mm": round((self._peak[n] - float(self._start[n][2])) * 1000, 1),
                          "moved_mm": round(float(np.linalg.norm(p - self._start[n])) * 1000, 1),
                          "where": "held" if blocked and float(np.linalg.norm(p - pinch)) < 0.035 else "table"}
        out = {"t": round(self.t, 6), "tubes": tubes, "objects": objects,
               "gripper": {"pct": float(m6[5]), "target_pct": float(self._target[5]), "blocked": blocked, "pinch_xyz": pinch}}
        if rack:
            out["rack"] = {"xyz": rp, "moved_mm": round(float(np.linalg.norm(rp - self._start["rack"])) * 1000, 1)}
        return out

    def seated(self) -> dict:
        """{slot number: tube} for every tube seated in a rotor bore."""
        return {v["slot"]: n for n, v in self.state()["tubes"].items() if v["where"] == "seated"}

    balanced = staticmethod(rotor_mod.balanced)

    def slot_xyz(self, slot) -> np.ndarray:
        """Centre of a rotor slot's opening, at the rim."""
        return rotor_mod.slot_world(self.layout["rotor"], slot, self.table_z)[0]

    def pocket_xy(self, pocket) -> np.ndarray:
        """Centre of a rack pocket, where the rack stands NOW (it may have been pushed)."""
        rp, rR = self.body_pose("rack")
        x, y = layout_mod.RACK_POCKETS[pocket]
        return (rp + rR @ [x, y, 0.0])[:2]

    def success(self) -> bool:
        """The configured task's success condition, now (see tasks.py; False when no task is set)."""
        return bool(self.task.check(self)["success"])

    # ---- end -----------------------------------------------------------------------------------------------------
    def _close_renderers(self):
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers = {}

    def close(self):
        """Free the renderers and finish the video. -> the video's path, or None."""
        self._close_renderers()
        return self._finish_video()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
