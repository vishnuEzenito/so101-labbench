"""so101-labbench: a configurable MuJoCo bench for the SO-101 arm (tube rack, 8-slot rotor, tubes, small objects),
made for building and testing manipulation policies without the real rig.

    from so101_labbench import SimBench, evaluate
"""
from .bench import SimBench
from .config import DEFAULTS, load_config
from .evaluate import evaluate, run_episode
from .policy import Policy, load_policy

__version__ = "0.1.0"
__all__ = ["SimBench", "load_config", "DEFAULTS", "evaluate", "run_episode", "Policy", "load_policy", "__version__"]
