"""One configuration for a bench: a nested dict with the sections below. It can come from a TOML or JSON file, from
a dict, and from overrides, merged in that order over DEFAULTS. Unknown keys are an error (a typo must not silently do
nothing).

    from so101_labbench import load_config, SimBench
    cfg = load_config("load_rotor", {"physics": {"mode": "random", "seed": 3}})       # a packaged config, by name
    cfg = load_config("my_bench.toml", ["physics.mode=random", "bench.loose_tubes=[[0.32,-0.01]]"])   # the CLI's --set
    bench = SimBench(cfg)

Every key is explained in configs/default.toml (in this package), which a test keeps identical to DEFAULTS.
`so101-labbench configs` lists the packaged ones; `so101-labbench config -c NAME` prints one in full.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULTS = {
    "bench": {
        "layout": "default",          # a packaged layout ("default", "flat"), a path to a layout JSON, or an inline table
        "tubes": "layout",            # "layout" = the tubes the layout lists; "none" = no tube anywhere
        "rack": True,                 # False takes the rack off the bench
        "rotor": True,                # False takes the rotor off the bench
        "rack_tubes": "layout",       # or a list of pockets that hold a tube: near_right, far_right, near_left, far_left
        "rotor_tubes": "layout",      # or a list of slot numbers 1..8 that hold a tube at the start
        "loose_tubes": [],            # extra tubes standing on the table: [[x, y], ...]
        "objects": [],                # extra objects: [{kind = "cube", pos = [x, y]}, ...]
        "walls": True,                # show the layout's enclosure walls
        "rotor_numbers": True,        # white slot numbers on the rotor
    },
    "arm": {
        "preset": "reference",        # "reference", "nominal", or a path to an arm JSON
        "start": "parked",            # "parked" (folded), "ready" (hand raised over the bench), or a table {joint = deg, gripper = pct}
        "max_step_deg": 0.0,          # cap on how far a target may move per control tick; 0 = no cap
    },
    "control": {
        "hz": 30.0,                   # control ticks a second: one step() advances the sim by 1 / hz
    },
    "physics": {
        "mode": "stock",              # "stock", "fitted" or "random"
        "seed": 0,                    # the episode's seed: physics draw, depth noise, visual variation
        "ranges": "",                 # a physics-ranges JSON of your own; "" = the packaged one
        "override": {},               # values put over the draw, e.g. {friction = {jaw_on_cap = 1.0}}
    },
    "cameras": {
        "scene": {"pos": [-0.1921, 0.0444, 0.5756], "xyaxes": [0.0418, -0.9991, -0.0012, 0.7109, 0.0289, 0.7027],
                  "fovy": 55.0, "width": 1280, "height": 720},
        "front": {"pos": [0.5738, 0.1468, 0.5507], "xyaxes": [-0.1772, 0.9830, -0.0476, -0.6906, -0.0898, 0.7176],
                  "fovy": 55.0, "width": 1280, "height": 720},
        "wrist": {"fovy": 61.0, "width": 640, "height": 360},     # mounted on the gripper: only lens and size can be set
    },
    "observation": {
        "cameras": ["scene", "wrist"],    # the pictures a policy gets
        "depth_noise_m": 0.0015,          # Gaussian noise on depth() pictures
    },
    "visual": {
        "randomize": False,           # per seed: move the cameras a little, change the light and the surfaces' brightness
        "camera_pos_m": 0.01,
        "camera_rot_deg": 1.5,
        "light": 0.3,                 # light strength x (1 +- this)
        "brightness": 0.08,           # table, walls and backdrop brightness x (1 +- this)
    },
    "task": {
        "name": "none",               # see so101_labbench.tasks.TASKS
        "max_seconds": 60.0,          # an episode is cut off here
        "hold_seconds": 0.5,          # the success condition must stay true this long
        "params": {},                 # the task's own settings, e.g. {slots = [1, 5]}
    },
    "video": {
        "path": "",                   # an MP4 of the episode (observation cameras side by side); "" = none
        "fps": 15.0,
    },
}

# tables whose keys are free (camera names, inline layouts, task and override settings)
_OPEN = {("cameras",), ("task", "params"), ("physics", "override"), ("bench", "layout"), ("arm", "start"), ("arm", "preset")}
_CAMERA_KEYS = {"pos", "xyaxes", "lookat", "fovy", "width", "height"}


def _read(path: Path) -> dict:
    text = path.read_text()
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if path.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:            # Python 3.10
            try:
                import tomli as tomllib
            except ModuleNotFoundError:
                raise RuntimeError("reading a .toml config on Python 3.10 needs `pip install tomli` (or use a .json config)") from None
        return tomllib.loads(text)
    raise ValueError(f"config {path}: use a .toml or .json file")


def _merge(base: dict, over: dict, where=()):
    for k, v in over.items():
        here = where + (k,)
        if where not in _OPEN and k not in base:
            raise KeyError(f"config: unknown key '{'.'.join(here)}'" + (f" (known: {', '.join(sorted(base))})" if base else ""))
        if here == ("task",) and isinstance(v, dict) and v.get("name", base[k]["name"]) != base[k]["name"] and "params" not in v:
            base[k]["params"] = {}                    # another task: the previous task's settings do not apply
        if isinstance(v, dict) and isinstance(base.get(k), dict) and here not in {("bench", "layout"), ("arm", "start"), ("arm", "preset")}:
            if where == ("cameras",):                 # a camera re-aimed one way drops the other way's default
                if "lookat" in v:
                    base[k].pop("xyaxes", None)
                if "xyaxes" in v:
                    base[k].pop("lookat", None)
            if here == ("task", "params"):
                base[k] = copy.deepcopy(v)            # a task's settings are replaced whole, not mixed with the defaults'
            else:
                _merge(base[k], v, here)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _dotted(items) -> dict:
    """["a.b=1", "c.d=[1,2]"] -> {"a": {"b": 1}, "c": {"d": [1, 2]}}; values are JSON, or plain text when that fails."""
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override {item!r}: write section.key=value")
        key, raw = item.split("=", 1)
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return out


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def packaged_configs() -> list:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.toml"))


def load_config(source=None, overrides=None) -> dict:
    """source: None (defaults), the name of a packaged config, a path to .toml / .json, or a dict.
    overrides: a dict, or a list of "section.key=value"."""
    cfg = copy.deepcopy(DEFAULTS)
    if isinstance(source, dict):
        _merge(cfg, source)
    elif source is not None:
        p = Path(str(source)).expanduser()
        if not p.exists() and (CONFIG_DIR / f"{source}.toml").exists():
            p = CONFIG_DIR / f"{source}.toml"
        if not p.exists():
            raise FileNotFoundError(f"config {source!r}: no such file, and not one of the packaged configs ({', '.join(packaged_configs())})")
        _merge(cfg, _read(p))
        for sec, key in (("bench", "layout"), ("arm", "preset"), ("physics", "ranges")):      # a path in a config file is relative to that file
            v = cfg[sec][key]
            if isinstance(v, str) and ("/" in v or v.endswith(".json")) and not Path(v).expanduser().is_absolute():
                cfg[sec][key] = str((p.parent / v).resolve())
    if overrides:
        _merge(cfg, _dotted(overrides) if isinstance(overrides, (list, tuple)) else overrides)
    validate(cfg)
    return cfg


def validate(cfg: dict):
    b, a, p = cfg["bench"], cfg["arm"], cfg["physics"]
    if b["tubes"] not in ("layout", "none"):
        raise ValueError("bench.tubes: 'layout' or 'none'")
    if p["mode"] not in ("stock", "fitted", "random"):
        raise ValueError("physics.mode: 'stock', 'fitted' or 'random'")
    if not float(cfg["control"]["hz"]) > 0:
        raise ValueError("control.hz must be positive")
    if float(a["max_step_deg"]) < 0:
        raise ValueError("arm.max_step_deg: 0 (no cap) or a positive number of degrees")
    for name, cam in cfg["cameras"].items():
        unknown = set(cam) - _CAMERA_KEYS
        if unknown:
            raise KeyError(f"config: cameras.{name} has unknown key(s) {sorted(unknown)} (known: {sorted(_CAMERA_KEYS)})")
        if name == "wrist":
            if set(cam) & {"pos", "xyaxes", "lookat"}:
                raise ValueError("cameras.wrist is mounted on the gripper: only fovy, width and height can be set")
        elif "pos" not in cam or ("xyaxes" in cam) == ("lookat" in cam):
            raise ValueError(f"cameras.{name}: give pos and exactly one of xyaxes / lookat")
        if int(cam.get("width", 640)) % 2 or int(cam.get("height", 360)) % 2:
            raise ValueError(f"cameras.{name}: width and height must be even (video)")
    for name in cfg["observation"]["cameras"]:
        if name not in cfg["cameras"]:
            raise ValueError(f"observation.cameras names {name!r}, which is not in [cameras] ({', '.join(cfg['cameras'])})")
    return cfg


def dump_toml(cfg: dict) -> str:
    """The config as TOML text (enough of TOML for this structure)."""
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(val(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k} = {val(x)}" for k, x in v.items()) + "}"
        raise TypeError(f"cannot write {type(v).__name__} to TOML")

    out = []

    def section(name, table):
        plain = {k: v for k, v in table.items() if not (isinstance(v, dict) and name in ("cameras",))}
        out.append(f"[{name}]")
        out.extend(f"{k} = {val(v)}" for k, v in plain.items())
        out.append("")
        for k, v in table.items():
            if isinstance(v, dict) and name in ("cameras",):
                section(f"{name}.{k}", v)

    for name, table in cfg.items():
        section(name, table)
    return "\n".join(out)
