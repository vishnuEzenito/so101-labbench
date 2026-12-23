"""The shape of a policy, and how to score one.      python examples/02_my_policy.py

A policy gets what a real SO-101 gives (joint readings and camera pictures) and returns the next joint targets.
This one is deliberately simple: it looks at nothing and plays back a fixed list of poses. It is here to show the
interface and the evaluation table, and to show what "works in one physics mode only" looks like.

Run your own from the command line the same way:
    so101-labbench eval -p examples/02_my_policy.py:Waypoints -c pick_tube --seeds 0-9
"""
import numpy as np

from so101_labbench import evaluate

# [pan, lift, elbow, wrist_flex, wrist_roll] in degrees + gripper percent, and how many seconds to take getting there.
# Worked out once for the default bench with bench.joints_for(): above tube_3's cap, down, close, up.
POSES = [
    ([28.2, -20.9, -5.4, 92.0, 90.0, 40.0], 3.0),     # 8 cm above the cap, jaws open
    ([28.2, -18.4, 21.9, 76.4, 90.0, 40.0], 1.5),     # down around the cap
    ([28.2, -18.4, 21.9, 76.4, 90.0, 8.0], 1.2),      # close
    ([28.2, -22.7, -12.4, 92.0, 90.0, 8.0], 2.5),     # straight up
]


class Waypoints:
    def reset(self, context):
        self.hz = context["hz"]                  # also in context: instruction, limits_deg, cameras, state_names
        self.rows = None

    def act(self, obs):
        if self.rows is None:                    # first call: plan from where the arm is
            self.rows, at = [], np.asarray(obs["state"], float)
            for pose, seconds in POSES:
                n = max(1, int(seconds * self.hz))
                self.rows += [at + (np.asarray(pose) - at) * (k + 1) / n for k in range(n)]
                at = np.asarray(pose, float)
        # obs["pixels"]["wrist"] and obs["pixels"]["scene"] are the pictures; a learned policy would use them here
        return self.rows.pop(0) if len(self.rows) > 1 else self.rows[0]


if __name__ == "__main__":
    evaluate(Waypoints, "pick_tube", seeds=range(10), pixels=False, out="results/waypoints_pick_tube.json")
