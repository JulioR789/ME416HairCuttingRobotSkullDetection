import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _base_cfg():
    with open(os.path.join(ROOT, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = os.path.join(ROOT, v)
    cfg["rigid_bodies"] = {"glasses": 22, "flowbee": 7, "pointer": 5}
    cfg["registration"]["probe_radius"] = 0.0   # sharp tip; ball-probe tests set their own
    cfg["registration"]["pointer_tip_mm"] = None   # these tests write their own pointer_tip.json
    return cfg


@pytest.fixture(scope="session")
def mesh_dir(tmp_path_factory):
    """Run landmarks.py once (from the real STL) into a temp folder shared by all tests."""
    import landmarks
    d = tmp_path_factory.mktemp("mesh")
    cfg = _base_cfg()
    cfg["paths"]["calib_dir"] = str(d)
    path = d / "config.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    landmarks.main(["--config", str(path)])
    return d


@pytest.fixture
def cfg_file(tmp_path, mesh_dir):
    """A config.yaml whose outputs go to tmp_path; inputs are the project files + mesh_dir."""
    cfg = _base_cfg()
    for k in ("calib_dir", "sessions_dir", "logs_dir"):
        cfg["paths"][k] = str(tmp_path / k)
    cfg["paths"]["landmarks"] = str(mesh_dir / "mesh_landmarks.json")
    cfg["paths"]["skin_mesh"] = str(mesh_dir / "skin_mesh_from_stl.stl")
    path = tmp_path / "config.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return str(path)
