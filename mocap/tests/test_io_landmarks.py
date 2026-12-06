import csv
import json
import sys

import numpy as np
import pytest
import trimesh

import landmarks
import mocap_io as io
import natnet_live
from synth import FakeNatNetClient, pose_row


# ----------------------------------------------------------------- CSV I/O ---
def test_load_csv_sorts_and_drops_duplicates(tmp_path):
    rows = [pose_row(f, 22, np.eye(3), [f, 0, 0]) for f in (3, 1, 2)]
    dup = pose_row(2, 22, np.eye(3), [999, 0, 0])          # later duplicate of frame 2
    path = str(tmp_path / "x.csv")
    io.write_rows_csv(path, rows + [dup])
    tr = io.load_csv(path)[22]
    assert tr.frame.tolist() == [1, 2, 3]
    assert np.allclose(tr.pos_mm[:, 0], [1, 2, 3])           # first arrival kept, metres -> mm


def test_tip_in_body_frame_roundtrip():
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(0)
    from synth import touch_rows
    pts = rng.normal(scale=80, size=(20, 3))
    tip = np.array([3.0, -120.0, 8.0])
    tr = io.rows_to_tracks(touch_rows(pts, tip, 22, 5, rng))
    _, got = io.tip_in_body_frame(tr[22], tr[5], tip)
    assert np.allclose(got, pts, atol=1e-3)                  # CSV keeps 1 micron


def test_logger_with_fake_client(tmp_path, monkeypatch):
    import mocap_logger
    fake = lambda: FakeNatNetClient(lambda f: [(22, np.eye(3), [f, 0, 0], 1), (9, np.eye(3), [0, 0, 0], 1)],
                                    rate=200)
    monkeypatch.setattr(natnet_live, "make_natnet_client", fake)
    out = str(tmp_path / "log.csv")
    monkeypatch.setattr(sys, "argv", ["mocap_logger.py", "--id", "22", "--seconds", "0.5", "--out", out])
    mocap_logger.main()
    rows = list(csv.reader(open(out)))
    assert rows[0] == natnet_live.COLUMNS
    assert len(rows) > 20 and all(r[3] == "22" for r in rows[1:])


# --------------------------------------------------------------- landmarks ---
def test_mesh_landmarks_from_stl(mesh_dir):
    d = json.load(open(mesh_dir / "mesh_landmarks.json"))
    lm = {k: np.array(v) for k, v in d["landmarks"].items()}
    assert set(lm) == set(landmarks.NAMES)
    assert d["skin_mesh_method"] == "exact FLAME refit"
    assert d["unoffset_max_error_mm"] < 0.01                  # re-offset reproduces the STL
    # anatomy sanity (FLAME axes: +x subject's left, +y up, +z forward)
    assert lm["left_tragus"][0] > 30 and lm["right_tragus"][0] < -30
    assert abs(lm["left_tragus"][0] + lm["right_tragus"][0]) < 1.0      # symmetric fit
    assert lm["nose_tip"][2] > lm["chin"][2] > lm["left_tragus"][2] > lm["nape"][2]
    assert lm["nose_tip"][1] > lm["chin"][1]
    # all landmarks lie on the skin mesh
    skin = trimesh.load(str(mesh_dir / "skin_mesh_from_stl.stl"), process=False)
    _, dist, _ = trimesh.proximity.ProximityQuery(skin).on_surface(np.array(list(lm.values())))
    assert dist.max() < 0.01
    # the skin mesh is centred like fit_skull.py's un-offset mesh (mean of the 5023 FLAME vertices)
    merged = trimesh.load(str(mesh_dir / "skin_mesh_from_stl.stl"), process=True)
    assert len(merged.vertices) == 5023
    assert np.abs(merged.vertices.mean(axis=0)).max() < 0.01


@pytest.mark.parametrize("layout", ["ours", "flat", "nested", "list", "metres"])
def test_load_landmarks_layouts(tmp_path, layout):
    pts = {"nose_tip": [1, 2, 3], "chin": [4, 5, 6], "left_tragus": [7, 8, 9]}
    if layout == "ours":
        data = {"units": "mm", "landmarks": pts}
    elif layout == "flat":
        data = {"Nose Tip": pts["nose_tip"], "chin": pts["chin"], "tragus_left": pts["left_tragus"]}
    elif layout == "nested":
        data = {"landmarks": {k: {"position_mm": v} for k, v in pts.items()}, "source": "fit_skull.py"}
    elif layout == "list":
        data = {"landmarks": [{"name": k, "position": v} for k, v in pts.items()]}
    else:
        data = {"units": "m", "landmarks": {k: [c / 1000 for c in v] for k, v in pts.items()}}
    p = tmp_path / "registration_landmarks.json"
    p.write_text(json.dumps(data))
    got, _ = landmarks.load_landmarks(str(p))
    for k, v in pts.items():
        assert np.allclose(got[k], v)
