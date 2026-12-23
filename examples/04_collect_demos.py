"""Record demonstrations with the scripted expert and read them back.      python examples/04_collect_demos.py

The expert reads the simulator's true positions, so what it records is a demonstration, not a policy result. A policy
trained on these episodes gets only obs -> action pairs: joint readings and pictures in, joint targets out.
"""
from so101_labbench.expert import ScriptedExpert
from so101_labbench.record import collect, frames, load_episode

folders = collect(ScriptedExpert, "load_rotor", "demos/load_rotor", episodes=3, mode="random")

ep = load_episode(folders[0])
print("\nepisode:", ep["folder"])
print("  instruction:", ep["meta"]["instruction"])
print("  state", ep["state"].shape, "action", ep["action"].shape, "at", ep["meta"]["hz"], "Hz;", ep["meta"]["names"])
print("  cameras:", ep["meta"]["cameras"])
for name in ep["meta"]["cameras"]:
    n = sum(1 for _ in frames(ep, name))
    print(f"  {name}.mp4: {n} frames (one per step)")
ph = ep["meta"]["physics"]
print(f"  physics of this episode: {ph['mode']}, seed {ph['seed']}, command delay {1000 * ph['delay_s']:.0f} ms, friction {ph['friction']}")
