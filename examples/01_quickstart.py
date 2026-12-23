"""Open the bench, look, move the arm, read the truth.      python examples/01_quickstart.py"""
import numpy as np

from so101_labbench import SimBench

with SimBench(physics="fitted") as bench:
    print(bench.describe(), "\n")

    obs = bench.observe()
    print("joints (deg):", obs["joints_deg"].round(1), "| gripper %:", round(obs["gripper_pct"], 1), "| hand (m):", obs["hand_xyz"].round(3))

    pictures = bench.pictures()                                   # what a policy sees: RGB, uint8
    print("pictures:", {name: pic.shape for name, pic in pictures.items()})

    # The truth is for scoring and for labels. A real bench has no such thing.
    tube = bench.state()["tubes"]["tube_1"]
    print("tube_1 stands in the rack's", tube["pocket"], "pocket; its cap is at", tube["cap_xyz"].round(3))

    # Move the hand 8 cm above that cap. joints_for() is inverse kinematics; goto() ramps there at a gentle speed.
    target, error = bench.joints_for(tube["cap_xyz"] + [0, 0, 0.08], pitch_deg=70.0, gripper_pct=60.0)
    obs = bench.goto(target, settle_s=1.0)
    off = np.linalg.norm(obs["hand_xyz"] - (tube["cap_xyz"] + [0, 0, 0.08])) * 1000
    print(f"asked for a point {error * 1000:.1f} mm inside the reach; the hand stopped {off:.1f} mm from it")
    print("(with physics='fitted' the arm sags under gravity like the real one; with 'stock' it arrives within 1 mm)")

    # A policy does this 30 times a second instead:
    for _ in range(30):
        obs = bench.step(target)                                  # [5 joint angles in degrees, gripper percent]
    print(f"t = {obs['t']:.2f} s")
