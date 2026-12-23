"""pytest -q      (about a minute; pictures are rendered in two tests only)"""
import json

import numpy as np
import pytest

from so101_labbench import DEFAULTS, SimBench, evaluate, load_config, run_episode
from so101_labbench.config import packaged_configs
from so101_labbench.expert import ScriptedExpert
from so101_labbench.policy import HoldPolicy, load_policy


def test_default_config_file_is_the_defaults():
    assert load_config("default") == DEFAULTS


def test_every_packaged_config_builds_a_bench():
    for name in packaged_configs():
        with SimBench(name) as b:
            assert b.observe()["state"].shape == (6,)


def test_a_typo_in_a_config_is_an_error():
    with pytest.raises(KeyError):
        load_config(None, {"physics": {"mod": "random"}})
    with pytest.raises(KeyError):
        SimBench(task={"name": "pick_tube", "params": {"lift": 1}})
    with pytest.raises(ValueError):
        load_config(None, ["physics.mode=real"])


def test_default_bench():
    with SimBench() as b:
        st = b.state()
        assert len(st["tubes"]) == 4 and all(v["where"] == "rack" for v in st["tubes"].values())
        assert b.seated() == {} and st["rack"]["moved_mm"] < 1
        o = b.observe()
        assert o["state"].dtype == np.float32 and o["t"] == 0.0
        assert abs(b.table_z + 0.0151) < 1e-6
        # an action outside the limits is clipped, not an error
        o = b.step([999, 999, 999, 999, 999, 999])
        assert np.all(o["target"][:5] <= b.limits_deg[:, 1] + 1e-9) and o["target"][5] == 100.0


def test_pictures_are_rgb_and_depth_is_metres():
    with SimBench(cameras={"scene": {"width": 320, "height": 180}, "wrist": {"width": 160, "height": 90}}) as b:
        p = b.pictures()
        assert p["scene"].shape == (180, 320, 3) and p["wrist"].shape == (90, 160, 3) and p["scene"].dtype == np.uint8
        cap = p["scene"][(p["scene"][..., 2] > 150) & (p["scene"][..., 0] < 90)]       # the caps are blue: RGB, so channel 2
        assert len(cap) > 20
        d = b.depth("scene")
        assert d["depth_m"].shape == (180, 320) and 0.3 < np.median(d["depth_m"][d["depth_m"] > 0]) < 1.5
        # a tube's cap, projected with K and the camera pose, lands inside the picture
        info, cap_xyz = b.camera_info("scene"), b.state()["tubes"]["tube_1"]["cap_xyz"]
        pc = np.linalg.inv(info["T_robot_from_camera"]) @ np.append(cap_xyz, 1.0)
        u, v = (info["K"] @ pc[:3])[:2] / pc[2]
        assert 0 <= u < 320 and 0 <= v < 180 and abs(d["depth_m"][int(v), int(u)] - pc[2]) < 0.03


def test_the_same_seed_is_the_same_bench():
    def run(seed):
        with SimBench(physics="random", seed=seed) as b:
            b.goto(b.joints_for(b.state()["tubes"]["tube_1"]["cap_xyz"] + [0, 0, 0.08], 60.0, 50.0)[0])
            return b.observe()["joints_deg"], b.state()["rack"]["xyz"], b.physics
    a, b_, c = run(5), run(5), run(6)
    assert np.array_equal(a[0], b_[0]) and np.array_equal(a[1], b_[1])
    assert not np.array_equal(a[1], c[1]) and a[2]["friction"] != c[2]["friction"]


def test_reset_gives_a_new_draw():
    with SimBench(physics="random", seed=1) as b:
        first = dict(b.physics["friction"])
        b.reset(seed=2)
        assert b.physics["friction"] != first and b.t == 0.0
        b.reset(seed=1)
        assert b.physics["friction"] == first


def test_fitted_servo_sags_and_stock_does_not():
    off = {}
    for mode in ("stock", "fitted"):
        with SimBench(physics=mode) as b:
            want = np.array([0.28, 0.0, 0.15])
            o = b.goto(b.joints_for(want, 45.0)[0], settle_s=1.5)
            off[mode] = np.linalg.norm(o["hand_xyz"] - want) * 1000
    assert off["stock"] < 3.0 and 3.0 < off["fitted"] < 30.0


def test_doing_nothing_fails_and_the_expert_loads_the_rotor():
    with SimBench("load_rotor") as b:
        assert not run_episode(b, HoldPolicy(), max_seconds=3.0, pixels=False)["success"]
    for mode in ("stock", "fitted"):
        with SimBench("load_rotor", physics=mode) as b:
            r = run_episode(b, ScriptedExpert(), pixels=False)
            assert r["success"], (mode, r)
            assert r["info"]["seated_slots"] == [1, 5] and b.balanced(b.seated())


def test_exact_slots_and_unbalanced_loads():
    with SimBench(task={"name": "load_rotor", "max_seconds": 90, "params": {"slots": [2, 3], "balanced": False}}) as b:
        r = run_episode(b, ScriptedExpert(), pixels=False)
        assert r["success"] and r["info"]["seated_slots"] == [2, 3] and not r["info"]["balanced"]
    with SimBench(rotor_tubes=[1, 2], task={"name": "load_rotor", "params": {"count": 2}}) as b:      # two tubes preloaded side by side
        assert sorted(b.seated()) == [1, 2] and not b.success()


def test_objects_on_a_flat_table():
    cfg = {"bench": {"layout": "flat", "rack": False, "rotor": False,
                     "objects": [{"kind": "cube", "pos": [0.25, 0.0]}, {"kind": "ball", "pos": [0.25, 0.08]}]},
           "task": {"name": "pick_object", "max_seconds": 30, "params": {"object": "ball_1"}}}
    with SimBench(cfg, physics="fitted") as b:
        assert b.table_z == 0.0 and b.objects == ["cube_1", "ball_1"] and b.tubes == []
        r = run_episode(b, ScriptedExpert(), pixels=False)
        assert r["success"] and r["info"]["object"] == "ball_1"
        assert b.state()["objects"]["cube_1"]["moved_mm"] < 5


def test_a_loose_tube_on_the_rotor_is_refused():
    with pytest.raises(ValueError):
        SimBench(loose_tubes=[[0.27, 0.18]])


def test_evaluate_table_and_json(tmp_path):
    r = evaluate(ScriptedExpert, "pick_tube", modes=("stock", "random"), seeds=range(2), out=tmp_path / "r.json", pixels=False, log=None)
    assert r["summary"]["stock"]["episodes"] == 1 and r["summary"]["random"]["episodes"] == 2 and r["privileged"]
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["summary"] == r["summary"] and "PRIVILEGED" in saved["table"]


def test_policy_from_a_file(tmp_path):
    f = tmp_path / "mine.py"
    f.write_text("class P:\n    def __init__(self, grip=50.0):\n        self.grip = grip\n    def reset(self, context):\n        assert 'bench' not in context\n"
                 "    def act(self, obs):\n        a = obs['state'].copy()\n        a[5] = self.grip\n        return a\n")
    policy = load_policy(f"{f}:P", {"grip": 80.0})
    with SimBench(task="reach") as b:
        run_episode(b, policy, max_seconds=1.0, pixels=False)
        assert b.observe()["gripper_pct"] > 60


def test_recording_round_trip(tmp_path):
    pytest.importorskip("cv2")
    from so101_labbench.record import collect, frames, load_episode
    small = {"cameras": {"scene": {"width": 320, "height": 180}, "wrist": {"width": 160, "height": 90}}}
    kept = collect(ScriptedExpert, "pick_tube", tmp_path, episodes=1, overrides=small, log=None)
    ep = load_episode(kept[0])
    n = len(ep["t"])
    assert ep["state"].shape == (n, 6) and ep["action"].shape == (n, 6) and ep["meta"]["success"]
    assert sum(1 for _ in frames(ep, "wrist")) == n
    # replaying the recorded actions in the same physics repeats the episode
    class Replay:
        def reset(self, context):
            self.i = 0
        def act(self, obs):
            self.i += 1
            return ep["action"][min(self.i - 1, n - 1)]
    with SimBench("pick_tube") as b:
        assert run_episode(b, Replay(), pixels=False)["success"]


def test_gymnasium_env():
    gym = pytest.importorskip("gymnasium")
    import so101_labbench.env  # noqa: F401
    env = gym.make("So101LabBench-v0", task={"name": "reach", "max_seconds": 0.5}, pixels=False, normalized_actions=True)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs) and not info["is_success"]
    for _ in range(15):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert truncated and not terminated and reward == 0.0
    env.close()


def test_arm_file_from_a_lerobot_calibration(tmp_path):
    from so101_labbench.arm import JOINTS, arm_from_lerobot_calibration
    cal = {j: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": 1024, "range_max": 3071} for i, j in enumerate(JOINTS)}
    f = tmp_path / "cal.json"
    f.write_text(json.dumps(cal))
    arm = arm_from_lerobot_calibration(f)
    assert arm["joints"]["shoulder_pan"]["limits_deg"] == [-89.98, 89.98]
    out = tmp_path / "arm.json"
    out.write_text(json.dumps(arm))
    with SimBench(arm=str(out)) as b:
        assert b.limits_deg[0, 1] <= 90.0
