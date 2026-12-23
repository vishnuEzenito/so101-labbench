"""Where the packaged model files are."""
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
SO101_XML = ASSETS / "so101" / "so101.xml"
SO101_SCENE = ASSETS / "so101" / "scene.xml"       # the arm alone on a floor: used for kinematics
SO101_MESHES = ASSETS / "so101" / "assets"
LAB_MESHES = ASSETS / "lab"
PHYSICS_RANGES = ASSETS / "physics_ranges.json"
