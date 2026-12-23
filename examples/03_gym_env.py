"""The same bench as a Gymnasium environment (pip install "so101-labbench[gym]").      python examples/03_gym_env.py"""
import gymnasium as gym

import so101_labbench.env  # noqa: F401  (registers So101LabBench-v0)

env = gym.make("So101LabBench-v0", config="pick_tube", physics="random")
print("instruction:", env.unwrapped.instruction)
print("observation:", {k: (v if k == "state" else list(v.keys())) for k, v in env.observation_space.items()})
print("action:", env.action_space)

obs, info = env.reset(seed=3)                    # seed 3's physics draw
for _ in range(60):                              # two seconds of random targets
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        break
print(f"after {info['t']:.1f} s: reward {reward}, success {info['is_success']}, progress {info['progress']:.2f}")
env.close()
