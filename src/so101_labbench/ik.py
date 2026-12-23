"""Inverse kinematics of the SO-101, for scripted motion and for checking reach.

The arm has five joints, so a hand pose is not free. Two solvers:

  solve(p, pitch_deg)        the pinch point at p, the jaws `pitch_deg` below horizontal and opening sideways
                             (wrist roll fixed): four joints for position + pitch. What a pinch on the cap of a
                             standing tube needs; a constant pitch keeps a carried tube upright.
  solve_axis(p, u, v_g)      the pinch point at p and a HELD object's axis (v_g, fixed in the gripper frame when it
                             was grasped) along u, wrist roll free: five constraints, five joints. What leaning a
                             tube into a tilted rotor bore needs.

Angles here are the MODEL's radians (see arm.Mapping); positions are metres in the robot's base frame. The pinch point
is where a 34 mm cap sits between the jaws: 1 cm back from the fingertips, between the fixed jaw's inner face and the
moving jaw closed on the cap.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .arm import ARM_JOINTS
from .paths import SO101_SCENE

PINCH_LOCAL = np.array([0.009, 0.0, -0.088])     # in the gripper body's frame
ROLL_SIDEWAYS = -math.pi / 2                     # model wrist_roll at which the jaws open sideways


class ArmIK:
    def __init__(self, limits_rad=None):
        """limits_rad: (5, 2) joint limits in model radians (default: the model's own ranges, 3 deg inside)."""
        self.m = mujoco.MjModel.from_xml_path(str(SO101_SCENE))
        self.d = mujoco.MjData(self.m)
        self.adr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS])
        rng = np.array([self.m.joint(j).range for j in ARM_JOINTS])
        margin = math.radians(3)
        self.lo, self.hi = rng[:, 0] + margin, rng[:, 1] - margin
        if limits_rad is not None:
            lim = np.asarray(limits_rad, float)
            self.lo, self.hi = np.maximum(self.lo, lim[:, 0]), np.minimum(self.hi, lim[:, 1])
        self.gripper = self.m.body("gripper").id

    # ---- forward ---------------------------------------------------------------------------------------------------
    def gripper_R(self, q5):
        self.d.qpos[self.adr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xmat[self.gripper].reshape(3, 3).copy()

    def fk(self, q5):
        """-> pinch point (3,), approach direction (unit, wrist -> fingertips), jaw axis (unit, towards the moving jaw's side)."""
        R = self.gripper_R(q5)
        return self.d.xpos[self.gripper] + R @ PINCH_LOCAL, -R[:, 2], R[:, 0]

    def pitch_deg(self, q5):
        """How far the jaws point below horizontal."""
        return math.degrees(math.asin(float(np.clip(-self.fk(q5)[1][2], -1, 1))))

    def _hulls(self):
        """Convex-hull vertices of every visual mesh of the moving arm (upper arm to jaws, camera mount included)."""
        from scipy.spatial import ConvexHull
        m, out = self.m, []
        first, arm_bodies = m.body("upper_arm").id, set()
        for b in range(m.nbody):
            k = b
            while k > 0:
                if k == first:
                    arm_bodies.add(b)
                    break
                k = m.body_parentid[k]
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in arm_bodies or m.geom_group[g] != 2 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            try:
                V = V[ConvexHull(V).vertices]
            except Exception:
                pass
            out.append((g, np.asarray(V, float)))
        return out

    def lowest_z(self, q5, jaw=None):
        """z of the lowest point of the moving arm at joint angles q5 (robot frame: compare it with the table's z)."""
        if not hasattr(self, "_hull_pts"):
            self._hull_pts = self._hulls()
            self._jaw_adr = self.m.joint("gripper").qposadr[0]
        self.d.qpos[self.adr] = q5
        if jaw is not None:
            self.d.qpos[self._jaw_adr] = jaw
        mujoco.mj_kinematics(self.m, self.d)
        z = np.inf
        for g, V in self._hull_pts:
            z = min(z, float((V @ self.d.geom_xmat[g].reshape(3, 3)[2]).min() + self.d.geom_xpos[g][2]))
        return z

    # ---- inverse ---------------------------------------------------------------------------------------------------
    def solve(self, p, pitch_deg, seed=None, roll=ROLL_SIDEWAYS):
        """-> (q [5], position error m, pitch error deg); q is always inside the joint limits."""
        p = np.asarray(p, float)
        pan = math.atan2(p[1], p[0])
        if seed is None:
            seed = np.array([pan, -0.3, 0.6, 0.6, roll])
        clip = lambda x: np.clip(np.asarray(x, float), self.lo[:4] + 1e-6, self.hi[:4] - 1e-6)
        want = -math.sin(math.radians(pitch_deg))

        def resid(x):
            pos, a, _ = self.fk(np.append(x, roll))
            return np.append(pos - p, 0.05 * (a[2] - want))      # 0.05 m per unit: 1 deg of pitch ~ 0.9 mm

        best = None
        for s in (clip(np.asarray(seed, float)[:4]), clip([pan, -0.3, 0.6, 0.6]), clip([pan, 0.4, -0.2, 1.0])):
            res = least_squares(resid, s, bounds=(self.lo[:4], self.hi[:4]), xtol=1e-10, ftol=1e-12)
            q = np.append(res.x, roll)
            pos, a, _ = self.fk(q)
            err = float(np.linalg.norm(pos - p))
            perr = abs(math.degrees(math.asin(float(np.clip(-a[2], -1, 1)))) - pitch_deg)
            if best is None or err + 0.001 * perr < best[1] + 0.001 * best[2]:
                best = (q, err, perr)
            if err < 5e-4 and perr < 0.5:
                break
        return best

    def solve_axis(self, p, u, v_g, seed):
        """-> (q [5], position error m, axis error deg). v_g: the held object's axis in the gripper frame."""
        p, u = np.asarray(p, float), np.asarray(u, float)

        def resid(x):
            R = self.gripper_R(x)
            return np.concatenate([self.d.xpos[self.gripper] + R @ PINCH_LOCAL - p, 0.05 * (R @ v_g - u)])

        best = None
        x0 = np.clip(np.asarray(seed, float), self.lo + 1e-6, self.hi - 1e-6)
        for s0 in (x0, np.clip(x0 + [0, 0.15, -0.15, 0.1, 0], self.lo + 1e-6, self.hi - 1e-6)):
            res = least_squares(resid, s0, bounds=(self.lo, self.hi), xtol=1e-10, ftol=1e-12)
            R = self.gripper_R(res.x)
            err = float(np.linalg.norm(self.d.xpos[self.gripper] + R @ PINCH_LOCAL - p))
            aerr = math.degrees(math.acos(float(np.clip((R @ v_g) @ u, -1, 1))))
            if best is None or err + 0.001 * aerr < best[1] + 0.001 * best[2]:
                best = (res.x.copy(), err, aerr)
            if err < 5e-4 and aerr < 0.5:
                break
        return best
