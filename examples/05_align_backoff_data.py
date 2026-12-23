"""Self-labelled data for an alignment policy: wrist pictures with the gripper's true offset from a good pose.
                                                                 python examples/05_align_backoff_data.py
For each sample: an object somewhere on the table, the gripper at a pose that is aligned with it, then moved away by a
random known offset. The wrist picture is the input; the label is the offset back to the aligned pose, in the
gripper's own frame, taken from the arm's kinematics. Nobody labels anything.

This shows where the pieces are in the simulator. It is not a policy. Things to add before training on it: states
that a policy's own mistakes lead to, variation (visual.randomize, physics "random"), a check that the object was not
nudged, and real moves (bench.goto + the joint read-back) instead of the teleport used here, so that the labels
include the arm's sag.
"""
import json
import math
from pathlib import Path

import numpy as np

from so101_labbench import SimBench

OUT, SAMPLES = Path("demos/align_backoff"), 24
STAND_OFF_PITCH, STAND_OFF_UP = 60.0, 0.045            # "aligned" here: pinch point 45 mm above the object, jaws 60 deg down
rng = np.random.default_rng(0)

OUT.mkdir(parents=True, exist_ok=True)
labels = []
with SimBench("pick_cube", arm={"start": "ready"}, task="none") as bench:
    name = bench.objects[0]
    for i in range(SAMPLES):
        if i % 8 == 0:                                   # a new object pose every 8 samples
            xy = [rng.uniform(0.20, 0.30), rng.uniform(-0.08, 0.08)]
            bench.place(name, xy=xy, yaw_deg=rng.uniform(-45, 45))
            bench.step(bench.observe()["target"], n=10)  # let it settle
            centre = bench.state()["objects"][name]["xyz"]
            aligned, err = bench.joints_for(centre + [0, 0, STAND_OFF_UP], STAND_OFF_PITCH, gripper_pct=45.0)
            assert err < 0.003, "aligned pose out of reach"
            bench.snap(aligned)
            T_aligned = bench.hand_frame()
        # back off: up to 30 mm sideways, 0-40 mm back along the approach, and a turn of the base
        offset = [rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(0.0, 0.04)]
        there = T_aligned[:3, 3] + T_aligned[:3, :3] @ offset
        target, err = bench.joints_for(there, STAND_OFF_PITCH + rng.uniform(-10, 10), gripper_pct=45.0)
        if err > 0.003:
            continue
        bench.snap(target)                               # teleport: no physics step, the object does not move
        T = bench.hand_frame()
        d = T[:3, :3].T @ (T_aligned[:3, 3] - T[:3, 3])                          # offset back, in the gripper's frame
        yaw = lambda M: math.atan2(M[1, 0], M[0, 0])                             # heading of the jaw axis on the table
        dyaw = math.degrees((yaw(T_aligned) - yaw(T) + math.pi) % (2 * math.pi) - math.pi)
        picture = bench.picture("wrist")
        np.save(OUT / f"{i:05d}_wrist.npy", picture)
        labels.append({"i": i, "dx_mm": round(float(d[0]) * 1000, 2), "dy_mm": round(float(d[1]) * 1000, 2), "dz_mm": round(float(d[2]) * 1000, 2),
                       "dyaw_deg": round(dyaw, 2), "gripper_pct": 45.0, "t": bench.observe()["t"]})
(OUT / "labels.json").write_text(json.dumps(labels, indent=1))
print(f"{len(labels)} samples in {OUT}/ ; first label: {labels[0]}")
