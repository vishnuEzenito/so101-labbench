"""The arm's units. Outside the package everything is in the real follower's units, as LeRobot reports them:

  five joints in DEGREES, 0 = the middle of that joint's calibrated range    (shoulder_pan, shoulder_lift, elbow_flex,
                                                                              wrist_flex, wrist_roll)
  gripper in PERCENT, 0 = closed .. 100 = open

Inside, MuJoCo wants radians in the model's own zero. The mapping is per joint
    q_sim = sign * radians(deg + offset_deg)
and for the gripper, percent -> jaw angle over `travel_deg` (the real jaw's calibrated travel) from the model's closed
end. It lives in a small "arm file" (assets/arms/*.json), so that another SO-101 with other joint zeros is a config
change and not a code change:

  reference   the follower this sim was measured against: shoulder_lift and elbow_flex zeros corrected by a marker
              sweep against a depth camera (-2.81 and -7.13 deg), wrist_roll zero half a turn from the model's.
  nominal     the same without the measured corrections (an SO-101 calibrated exactly at the model's zero).

`arm_from_lerobot_calibration()` makes an arm file's limits and gripper travel from your own LeRobot calibration JSON.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .paths import ASSETS

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER = "gripper"
JOINTS = ARM_JOINTS + (GRIPPER,)
STS3215_TICKS = 4096
PARKED = {"shoulder_pan": -5.0, "shoulder_lift": -100.0, "elbow_flex": 97.0, "wrist_flex": 77.0, "wrist_roll": 93.0, "gripper": 0.0}


def packaged_arms():
    return sorted(p.stem for p in (ASSETS / "arms").glob("*.json"))


def load_arm(which="reference") -> dict:
    """An arm file by name ("reference", "nominal"), by path, or a dict."""
    if isinstance(which, dict):
        arm = which
    else:
        p = ASSETS / "arms" / f"{which}.json"
        if not p.exists():
            p = Path(str(which)).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"arm {which!r}: not one of {packaged_arms()} and not a file")
        arm = json.loads(p.read_text())
    for j in ARM_JOINTS:
        if j not in arm.get("joints", {}):
            raise ValueError(f"arm file: joint {j!r} is missing")
        arm["joints"][j].setdefault("sign", 1)
        arm["joints"][j].setdefault("offset_deg", 0.0)
        if len(arm["joints"][j].get("limits_deg", [])) != 2:
            raise ValueError(f"arm file: joint {j!r} needs limits_deg [low, high]")
    arm.setdefault("gripper", {}).setdefault("travel_deg", 110.0)
    return arm


def arm_from_lerobot_calibration(calibration_json, base="reference") -> dict:
    """Limits and gripper travel from a LeRobot calibration file ({joint: {range_min, range_max, ...}}, servo ticks);
    signs and zero offsets are copied from `base`, because a calibration file cannot tell where the joint zeros are."""
    cal = json.loads(Path(calibration_json).expanduser().read_text())
    arm = json.loads(json.dumps(load_arm(base)))
    for j in ARM_JOINTS:
        half = (cal[j]["range_max"] - cal[j]["range_min"]) / 2 * 360.0 / (STS3215_TICKS - 1)
        arm["joints"][j]["limits_deg"] = [round(-half, 2), round(half, 2)]
    arm["gripper"]["travel_deg"] = round((cal[GRIPPER]["range_max"] - cal[GRIPPER]["range_min"]) * 360.0 / STS3215_TICKS, 2)
    arm["_about"] = f"limits and gripper travel from {Path(calibration_json).name}; signs and joint zeros copied from '{base}'"
    return arm


class Mapping:
    """Readings in the follower's units <-> the model's joint angles."""

    def __init__(self, arm: dict, model_lo, model_hi):
        self.arm, self.lo, self.hi = arm, np.asarray(model_lo, float), np.asarray(model_hi, float)
        self.sign = np.array([float(arm["joints"][j]["sign"]) for j in ARM_JOINTS])
        self.offset = np.array([float(arm["joints"][j]["offset_deg"]) for j in ARM_JOINTS])
        self.travel = math.radians(float(arm["gripper"]["travel_deg"]))
        self.limits_deg = np.array([arm["joints"][j]["limits_deg"] for j in ARM_JOINTS], float)

    def to_q(self, reading6, clip=True) -> np.ndarray:
        """[5 joints deg, gripper %] -> 6 model angles (rad). clip=False keeps angles beyond the model's joint ranges
        (the real arm's calibrated ranges are a few degrees wider in places): for kinematics only."""
        r = np.asarray(reading6, float)
        q = np.empty(6)
        q[:5] = self.sign * np.radians(r[:5] + self.offset)
        q[5] = self.lo[5] + float(np.clip(r[5], 0.0, 100.0)) / 100.0 * self.travel
        return np.clip(q, self.lo, self.hi) if clip else q

    def to_reading(self, q6) -> np.ndarray:
        """6 model angles (rad) -> [5 joints deg, gripper %]."""
        q = np.asarray(q6, float)
        r = np.empty(6)
        r[:5] = np.degrees(q[:5] / self.sign) - self.offset
        r[5] = (q[5] - self.lo[5]) / self.travel * 100.0
        return r

    def model_limits_deg(self) -> np.ndarray:
        """The model's own joint ranges, in the follower's degrees: (5, 2), low < high."""
        a, b = self.to_reading(self.lo)[:5], self.to_reading(self.hi)[:5]
        return np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)


def as_reading6(target) -> np.ndarray:
    """A target given as [5 joints deg, gripper %] or {joint: deg, ..., "gripper": pct} -> array (6,)."""
    if isinstance(target, dict):
        target = [target[j] for j in ARM_JOINTS] + [target[GRIPPER]]
    r = np.asarray(target, float).ravel()
    if r.shape != (6,) or not np.all(np.isfinite(r)):
        raise ValueError("expected 5 joint angles in degrees + the gripper in percent, all finite")
    return r
