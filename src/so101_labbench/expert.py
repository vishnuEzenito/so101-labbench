"""A scripted expert: it reads the simulator's TRUE positions and moves the arm with inverse kinematics.

It exists for two things: to produce demonstrations a policy can be trained on without a real robot, and as the upper
baseline of an evaluation ("with perfect perception and hand-written motion, the physics allows this much"). It is
`privileged`: no real bench can run it. Whatever it scores is not a policy result.

Steps (a plan is a list of them; without one, a plan is made for the bench's task):
  ("pick", tube)            pinch the cap from above with the jaws sideways, lift straight up
  ("insert", slot)          carry the held tube over a rotor slot, lean it 20 deg like the bore, lower, let go
  ("pocket", pocket)        carry the held tube over a rack pocket, lower, let go
  ("stand", [x, y])         stand the held tube on the table
  ("pick_object", name)     pinch a free object and lift it
  ("reach", [x, y, z])      move the pinch point there
  ("home",)                 back to the pose the episode started in

What makes the rotor step work (all found by trial in this sim):
  - the gripper has ONE moving jaw, so the hand comes down 6 mm to that jaw's side of the cap;
  - an upright tube jams in a bore's mouth, so it is leaned 20 deg towards the rotor's centre before it goes in, and
    let go with its bottom 12 mm inside the bore, from where it slides down;
  - with the measured ("fitted") servos the arm lags its command and stands about 1 cm low under gravity. So before the
    jaws close or open, the expert waits until the arm is still and then TRIMS: it compares where the joint readings
    put the hand with where it should be, and moves the command by the difference. That uses only the arm's own
    readings, as a controller on the real arm could; it corrects sag, not a wrong calibration.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from . import rotor
from .policy import Policy

UP = np.array([0.0, 0.0, 1.0])


def lean_axis(xy, tilt_deg, towards_xy):
    """Unit direction (bottom -> cap) of a tube leaning tilt_deg from vertical, its top towards towards_xy."""
    h = np.asarray(towards_xy, float)[:2] - np.asarray(xy, float)[:2]
    h = h / max(1e-9, np.linalg.norm(h))
    t = math.radians(tilt_deg)
    return np.array([math.sin(t) * h[0], math.sin(t) * h[1], math.cos(t)])


class PlanError(RuntimeError):
    pass


class ScriptedExpert(Policy):
    privileged = True

    def __init__(self, plan=None, speed_deg_s=40.0, open_pct=36.4, squeeze_pct=10.5, lift_z=0.27, side_clear=0.006,
                 retries=1, trim=True, aim_noise_mm=0.0, seed=0, log=None):
        """aim_noise_mm: Gaussian error added to every position read from the truth (to get imperfect demonstrations).
        retries: how often a pick that closed on nothing is tried again. trim=False: no correction from the joint
        readings (the motion is then open loop)."""
        self.user_plan, self.speed, self.open_pct, self.squeeze_pct = plan, float(speed_deg_s), float(open_pct), float(squeeze_pct)
        self.lift_z, self.side_clear, self.retries, self.trim = lift_z, side_clear, int(retries), bool(trim)
        self.noise, self.seed, self.log = aim_noise_mm / 1000.0, seed, log
        self.problems = []

    # ---- policy interface ------------------------------------------------------------------------------------------
    def reset(self, context):
        self.bench = b = context["bench"]
        self.ik, self.hz = b.ik, b.hz
        self.rng = np.random.default_rng([int(self.seed), int(b.seed)])
        self.plan = deque(tuple(s) for s in (self.user_plan if self.user_plan is not None else self.plan_for_task(b)))
        self.rows, self.problems, self.tries = deque(), [], {}
        self._prev, self._still, self._waited, self.still_deg = None, 0, 0, 0.6 / b.hz      # still = slower than 0.6 deg/s
        self.v_g, self.holding, self.goal, self.bias, self.trims = None, None, None, np.zeros(3), 0
        start = b.observe()["target"]
        self.home = start.copy()
        self.q = b.map.to_q(start, clip=False)[:5]
        self.grip = float(start[5])
        self.last = start.copy()
        self.pitch = 25.0
        self.obs = None

    def act(self, obs):
        self.obs = obs
        while True:
            if self.rows and self.rows[0] is None:      # a gate: wait until the arm has stopped (slow servos arrive late)
                state = np.asarray(obs["state"], float)[:5]
                still = self._prev is not None and float(np.abs(state - self._prev).max()) < self.still_deg
                self._still = self._still + 1 if still else 0
                self._waited += 1
                self._prev = state
                if not (self._still >= 3 or self._waited > 2.5 * self.hz):
                    return self.last
                self.rows.popleft()
                self._prev, self._still, self._waited = None, 0, 0
                continue
            if self.rows:
                self.last = self.rows.popleft()
                return self.last
            if not self.plan:
                return self.last
            step = self.plan.popleft()
            try:
                self._do(step)
            except PlanError as e:
                self.problems.append(f"{step}: {e}")
                if self.log:
                    self.log(f"expert: {step} not done: {e}")
                while self.plan and self.plan[0][0].startswith("_"):
                    self.plan.popleft()                 # drop the rest of that step

    @property
    def finished(self):
        return not self.rows and not self.plan

    # ---- what to do for a task ---------------------------------------------------------------------------------------
    def plan_for_task(self, b):
        t, p, st = b.task, b.task.params, b.state()
        in_rack = sorted((n for n, v in st["tubes"].items() if v["where"] == "rack"), key=lambda n: float(np.linalg.norm(st["tubes"][n]["xyz"][:2])))
        loose = [n for n, v in st["tubes"].items() if v["where"] == "table_standing"]
        if t.name == "reach":
            return [("reach", p["point"])]
        if t.name == "pick_tube":
            return [("pick", p["tube"] if p["tube"] != "any" else (in_rack + loose)[0])]
        if t.name == "pick_object":
            return [("pick_object", p["object"] if p["object"] != "any" else b.objects[0])]
        if t.name == "load_rotor":
            slots = [int(s) for s in p["slots"]] or {1: [1], 2: [1, 5], 3: [1, 5, 3], 4: [1, 5, 3, 7]}.get(int(p["count"]), list(range(1, int(p["count"]) + 1)))
            far_first = sorted(slots, key=lambda s: -float(np.linalg.norm(b.slot_xyz(s)[:2])))     # the far slot first: the arm then never reaches over a loaded tube
            plan = []
            for tube, slot in zip(in_rack + loose, far_first):
                plan += [("pick", tube), ("insert", slot)]
            return plan + [("home",)]
        if t.name == "tube_to_rack":
            taken = {v["pocket"] for v in st["tubes"].values() if v["where"] == "rack"}
            free = [k for k in ("near_right", "near_left", "far_right", "far_left") if k not in taken]
            pocket = p["pocket"] if p["pocket"] != "any" else free[0]
            return [("pick", loose[0]), ("pocket", pocket), ("home",)]
        if t.name == "tube_to_table":
            c = np.asarray(b.layout["rack"]["corner"], float)
            spot = [float(c[0]) + 0.06, float(c[1]) + (0.20 if c[1] < 0 else -0.08)]
            return [("pick", in_rack[0]), ("stand", spot), ("home",)]
        raise PlanError(f"no scripted plan for task {t.name!r}: pass plan=[...]")

    # ---- motion pieces: every piece appends rows [5 joints deg, gripper %] ----------------------------------------------
    def _emit(self, qrows, grip=None):
        if grip is not None:
            self.grip = float(grip)
        max_step = math.radians(self.speed / self.hz)
        prev = self.q
        for q in qrows:
            n = max(1, int(math.ceil(np.abs(q - prev).max() / max_step)))
            for k in range(1, n + 1):
                r = self.bench.map.to_reading(np.append(prev + (q - prev) * k / n, 0.0))
                r[5] = self.grip
                self.rows.append(r)
            prev = q
        self.q = np.asarray(prev, float)

    def _dwell(self, seconds, grip):
        self.grip = float(grip)
        r = self.bench.map.to_reading(np.append(self.q, 0.0))
        r[5] = self.grip
        self.rows.extend(r.copy() for _ in range(max(1, int(round(seconds * self.hz)))))

    def _check(self, q, err, aerr, what, tol=0.003, atol=3.0):
        if err > tol or aerr > atol:
            raise PlanError(f"{what} is out of the arm's reach (misses by {err * 1000:.0f} mm, {aerr:.0f} deg)")
        if self.ik.lowest_z(q) < self.bench.table_z + 0.004:
            raise PlanError(f"{what} would put the gripper into the table")

    def _line(self, p1, pitch=None, u1=None, roll=None, step=0.004, what="the move", settle=False):
        """A straight line of the pinch point to p1 (+ the current trim). Holding a tube (self.v_g set): its axis turns
        steadily to u1. Empty hand: the jaws' pitch turns steadily to `pitch`. Falls back to a joint-space swing when
        the line leaves the reach and the hand is empty or the tube is held high. settle: end with a gate, and remember
        the goal so that a following ("_trim",) step can correct the hand from the joint readings."""
        goal_p = np.asarray(p1, float)
        p0, p1 = self.ik.fk(self.q)[0], goal_p + self.bias
        held = self.v_g is not None
        if held:
            u0 = self.ik.gripper_R(self.q) @ self.v_g
            u1 = UP if u1 is None else np.asarray(u1, float)
            turn = math.degrees(math.acos(float(np.clip(u0 @ u1, -1, 1))))
            goal = self.ik.solve_axis(p1, u1, self.v_g, self.q)
        else:
            c0 = self.ik.pitch_deg(self.q)
            pitch = self.pitch if pitch is None else pitch
            turn = abs(pitch - c0)
            kw = {} if roll is None else {"roll": roll}
            goal = self.ik.solve(p1, pitch, self.q, **kw)
        self._check(*goal, what)
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / step)), int(math.ceil(turn)))
        out, q = [], self.q
        try:
            for i in range(1, n + 1):
                f = i / n
                pt = p0 + (p1 - p0) * f
                if held:
                    u = u0 + (u1 - u0) * f
                    qn, err, aerr = self.ik.solve_axis(pt, u / np.linalg.norm(u), self.v_g, q)
                else:
                    qn, err, aerr = self.ik.solve(pt, c0 + (pitch - c0) * f, q, **kw)
                if err > 0.004 or aerr > 4.0 or np.abs(qn - q).max() > math.radians(25):
                    raise PlanError(f"{what}: the straight path leaves the arm's reach")
                out.append(qn)
                q = qn
        except PlanError:
            if held and not (p0[2] > self.bench.table_z + 0.20 and p1[2] > self.bench.table_z + 0.18):
                raise
            out = [goal[0]]                       # swing in joint space: allowed with an empty hand, or a tube held high
        self._emit(out)
        if settle:
            self.rows.append(None)
            self.goal = {"p": goal_p, "u": u1 if held else None, "pitch": None if held else pitch, "roll": roll, "what": what}
            self.trims = 0

    def _trim(self, tol=0.001, most=3):
        """The arm is still. Where do its joint readings put the hand? Move the command by the difference to the goal."""
        g = self.goal
        if not self.trim or g is None or self.trims >= most:
            return
        measured = self.bench.map.to_q(np.append(np.asarray(self.obs["state"], float)[:5], 0.0), clip=False)[:5]
        e = g["p"] - self.ik.fk(measured)[0]
        if float(np.linalg.norm(e)) < tol:
            return
        self.bias = self.bias + e
        if self.v_g is not None:
            q, err, aerr = self.ik.solve_axis(g["p"] + self.bias, g["u"], self.v_g, self.q)
        else:
            q, err, aerr = self.ik.solve(g["p"] + self.bias, g["pitch"], self.q, **({} if g["roll"] is None else {"roll": g["roll"]}))
        if err > 0.004 or aerr > 4.0 or self.ik.lowest_z(q) < self.bench.table_z + 0.002:
            self.bias = self.bias - e           # the corrected point is out of reach: leave it
            return
        self.trims += 1
        self._emit([q])
        self.rows.append(None)
        self.plan.appendleft(("_trim",))

    def _truth(self, xyz):
        return np.asarray(xyz, float) + (self.rng.normal(0, self.noise, 3) if self.noise > 0 else 0.0)

    def _start_pick(self, grasp, top, what, squeeze, above=0.070):
        """Queue the sub-steps of a pick: open, go above `grasp` (where the pinch point should close; `top` = the top
        face of the thing), come down beside the fixed jaw, close, lift straight up."""
        b = self.bench
        if self.v_g is not None:
            raise PlanError("the gripper is already holding something")
        hi = np.array([grasp[0], grasp[1], top[2] + above])
        chosen = None
        for c in sorted(range(0, 81, 5), key=lambda c: abs(c - 25.0)):        # one jaw pitch for the whole pick
            qa = self.ik.solve(hi, c, self.q)
            qg = self.ik.solve(grasp, c, qa[0])
            if qa[1] < 0.003 and qa[2] < 3 and qg[1] < 0.003 and qg[2] < 3 and self.ik.lowest_z(qg[0]) > b.table_z + 0.004:
                chosen = (c, qg[0])
                break
        if chosen is None:
            raise PlanError(f"{what} is out of the arm's reach")
        self.pitch = float(chosen[0])
        side = -self.side_clear * self.ik.fk(chosen[1])[2]                    # away from the fixed jaw
        self.bias = np.zeros(3)
        self._dwell(0.2, self.open_pct)
        self._line(hi + side, what=f"above {what}", settle=True)
        lift = [grasp[0], grasp[1], b.table_z + self.lift_z]
        for sub in reversed([("_trim",), ("_down", (grasp + side).tolist(), what), ("_trim",), ("_close", squeeze), ("_lift", lift, what)]):
            self.plan.appendleft(sub)

    def _do(self, step):
        b, kind = self.bench, step[0]
        if kind == "_trim":
            return self._trim()
        if kind == "_down":
            return self._line(np.asarray(step[1]), what=f"down to {step[2]}", settle=True)
        if kind == "_close":
            self._dwell(1.2, step[1])
            self.v_g = self.ik.gripper_R(self.q).T @ UP                        # what is grasped hangs as it stood: upright
            return
        if kind == "_lift":                         # straight up, as high as the arm reaches there (far out it is less)
            top, last = np.asarray(step[1], float), None
            for z in (top[2], top[2] - 0.03, top[2] - 0.06, top[2] - 0.09):
                try:
                    return self._line([top[0], top[1], z], u1=UP, what=f"lifting {step[2]}")
                except PlanError as e:
                    last = e
            raise last
        if kind == "_into":
            return self._line(np.asarray(step[1]), u1=np.asarray(step[2]), what=step[3], settle=True)
        if kind == "_release":
            self._dwell(1.0, self.open_pct)
            self.v_g, self.holding, self.goal = None, None, None
            return
        if kind == "_rise":                         # straight up with the wrist as it is, so the open jaws do not sweep the cap
            p, roll, pitch = self.ik.fk(self.q)[0], float(self.q[4]), self.ik.pitch_deg(self.q)
            try:
                self._line(p - self.bias + [0, 0, 0.06], pitch=pitch, roll=roll, what="moving up")
            except PlanError:
                pass
            p = self.ik.fk(self.q)[0]
            self.bias = np.zeros(3)
            self._emit([self.ik.solve([p[0], p[1], b.table_z + 0.26], self.pitch, self.q)[0]])
            return
        st = b.state()
        if kind == "pick":
            tube = step[1]
            if st["tubes"][tube]["tilt_deg"] > 25:
                raise PlanError(f"{tube} is not standing (tilted {st['tubes'][tube]['tilt_deg']:.0f} deg)")
            cap = self._truth(st["tubes"][tube]["cap_xyz"])
            self.plan.appendleft(("_verify", tube))
            self._start_pick(cap + [0, 0, rotor.CAP_HALF - 0.009], cap + [0, 0, rotor.CAP_HALF], tube, self.squeeze_pct)
            self.holding = tube
        elif kind == "_verify":                     # after the pick has run: did the jaws close on the tube?
            tube = step[1]
            if st["tubes"][tube]["where"] != "held":
                self.v_g, self.holding = None, None
                self.tries[tube] = self.tries.get(tube, 0) + 1
                if self.tries[tube] <= self.retries:
                    self.plan.appendleft(("pick", tube))
                    return
                while self.plan and self.plan[0][0] in ("insert", "pocket", "stand"):
                    self.plan.popleft()             # nothing in the hand: skip the placing step
                raise PlanError(f"the jaws closed on nothing at {tube}")
        elif kind == "pick_object":
            name = step[1]
            c = self._truth(st["objects"][name]["xyz"])
            half = float(c[2] - b.table_z)
            self._start_pick(c, c + [0, 0, half], name, 0.0, above=0.060)
            self.holding = name
        elif kind == "insert":
            if self.v_g is None:
                raise PlanError("nothing in the gripper to insert")
            h, _ = rotor.slot_world(b.layout["rotor"], step[1], b.table_z)
            h = self._truth(h)
            u = lean_axis(h[:2], 20.0, b.layout["rotor"]["center"])
            self.bias = np.zeros(3)
            self._line(h + [0, 0, 0.045] + rotor.CAP_TO_BOTTOM * UP, u1=UP, what=f"above slot {step[1]}")
            self._line(h + [0, 0, 0.030] + rotor.CAP_TO_BOTTOM * u, u1=u, what=f"leaning over slot {step[1]}", settle=True)
            inside = h + (-0.012 / u[2]) * u + rotor.CAP_TO_BOTTOM * u
            for sub in reversed([("_trim",), ("_into", inside.tolist(), u.tolist(), f"into slot {step[1]}"), ("_trim",), ("_release",), ("_rise",)]):
                self.plan.appendleft(sub)
        elif kind in ("pocket", "stand"):
            if self.v_g is None:
                raise PlanError("nothing in the gripper to put down")
            if kind == "pocket":
                xy, floor, clear = self._truth(np.append(b.pocket_xy(step[1]), 0.0))[:2], 0.0243, 0.079 + 0.03
            else:
                xy, floor, clear = np.asarray(step[1], float), 0.001, 0.05
            lo = np.array([xy[0], xy[1], b.table_z + floor + 0.004]) + rotor.CAP_TO_BOTTOM * UP
            self.bias = np.zeros(3)
            self._line(lo + [0, 0, clear], u1=UP, what=f"above the {kind}", settle=True)
            for sub in reversed([("_trim",), ("_into", lo.tolist(), UP.tolist(), f"down into the {kind}"), ("_trim",), ("_release",), ("_rise",)]):
                self.plan.appendleft(sub)
        elif kind == "reach":
            self.bias = np.zeros(3)
            self._line(np.asarray(step[1], float), what="the reach", settle=True)
            self.plan.appendleft(("_trim",))
        elif kind == "home":
            self._emit([b.map.to_q(self.home, clip=False)[:5]], grip=self.home[5])
        else:
            raise PlanError(f"unknown step {kind!r}")
