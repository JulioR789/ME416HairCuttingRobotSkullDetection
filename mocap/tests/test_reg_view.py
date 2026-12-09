"""reg_view.py on a synthetic session: page is written and the error numbers are right."""
import os

import numpy as np

import reg_view
from test_registration import make_session


def test_error_view_on_synthetic_session(tmp_path, mesh_dir, cfg_file):
    session = str(tmp_path / "sessions_dir" / "reg_view")
    make_session(mesh_dir, session, np.random.default_rng(3))
    out = str(tmp_path / "view.html")
    assert reg_view.main([session, "--config", cfg_file, "--probe-radius", "0", "--out", out, "--no-open"]) == 0
    html = open(out, encoding="utf-8").read()
    assert os.path.getsize(out) > 100_000 and "Landmark-only" in html and "Final (landmarks + ICP)" in html
    assert "marker error" in html                      # time plot with Motive marker error


def test_error_view_numbers(tmp_path, mesh_dir, cfg_file):
    """Final fit of a clean synthetic session: points sit on the mesh (tiny signed distances)."""
    import mocap_io as io
    session = str(tmp_path / "sessions_dir" / "reg_view2")
    make_session(mesh_dir, session, np.random.default_rng(4))
    _, stats = reg_view.build(session, io.load_config(cfg_file), 0.0)
    final = stats[-1]
    assert abs(final["median"]) < 0.5 and final["rms10"] < 1.5 and final["beyond"] < 1
    assert len(final["d_full"]) > len(final["d"])       # every sample, not just the thinned ones


def test_error_view_uses_session_probe_radius(tmp_path, mesh_dir, cfg_file):
    """No --probe-radius: the radius stored in the session is used."""
    import json
    import mocap_io as io
    session = str(tmp_path / "sessions_dir" / "reg_view3")
    make_session(mesh_dir, session, np.random.default_rng(5))
    sp = os.path.join(session, "session.json")
    sess = json.load(open(sp))
    sess["probe_radius_mm"] = 0.0
    json.dump(sess, open(sp, "w"))
    cfg = io.load_config(cfg_file)
    cfg["registration"]["probe_radius"] = 9.0          # would be wrong; the session's value wins
    html, stats = reg_view.build(session, cfg)
    assert "probe radius 0 mm" in html and abs(stats[-1]["median"]) < 0.5
