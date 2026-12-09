"""Pointer tool selection: rigid_bodies aliases, pointer_tools, and which probe radius is used."""
import os

import pytest

import mocap_io as io
import register_mocap as rm


def _cfg(tmp_path, pointer="stick", stick=None, override=None):
    return {"_dir": str(tmp_path),
            "paths": {"calib_dir": "calib"},
            "rigid_bodies": {"glasses": 23, "flowbee": 24, "stick": stick, "pointer": pointer},
            "pointer_tools": {"stick": {"probe_radius_mm": 4.65, "tip_file": "calib/stick_tip.json",
                                        "tip_at_origin": True, "motive_name": None},
                              "flowbee": {"probe_radius_mm": 7.8, "tip_file": "calib/pointer_tip.json"}},
            "registration": {"probe_radius": override}}


def test_pointer_alias_follows_to_the_stick_id(tmp_path):
    assert io.rb_id(_cfg(tmp_path, stick=31), "pointer") == 31
    assert io.rb_id(_cfg(tmp_path, pointer="flowbee"), "pointer") == 24
    assert io.rb_id(_cfg(tmp_path, pointer=24), "pointer") == 24


def test_unset_stick_id_stops_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit) as e:
        io.rb_id(_cfg(tmp_path), "pointer")
    assert "rigid_bodies: stick:" in str(e.value.code) and "'pointer' is set to 'stick'" in str(e.value.code)
    with pytest.raises(SystemExit):
        io.rb_id(_cfg(tmp_path, pointer="nonsense"), "pointer")


def test_pointer_tool_by_name_and_by_id(tmp_path):
    cfg = _cfg(tmp_path, stick=31)
    t = io.pointer_tool(cfg)
    assert t["name"] == "stick" and t["probe_radius_mm"] == 4.65
    assert t["tip_file"] == os.path.join(str(tmp_path), "calib/stick_tip.json")
    assert io.pointer_tool(cfg, 24)["name"] == "flowbee"           # an old Flowbee session
    assert io.pointer_tool(_cfg(tmp_path, pointer=24))["name"] == "flowbee"
    assert io.pointer_tool(cfg, 99) == {}


def test_probe_radius_order(tmp_path):
    cfg = _cfg(tmp_path, stick=31)
    assert rm.probe_radius(cfg) == 4.65                                   # configured pointer
    assert rm.probe_radius(cfg, {"pointer_id": 24}) == 7.8                # old session, matched by ID
    assert rm.probe_radius(cfg, {"pointer_id": 24, "probe_radius_mm": 5.0}) == 5.0   # stored in session
    assert rm.probe_radius(_cfg(tmp_path, stick=31, override=0.0), {"pointer_id": 24}) == 0.0  # override
    assert rm.probe_radius(cfg, {"pointer_id": 99}) == 4.65               # unknown: configured pointer


def test_stale_tip_file_stops_collect(monkeypatch):
    """A tip file made from a different marker layout (pivot moved / body re-made) must stop collect."""
    import numpy as np
    import natnet_live
    layout = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.12, 0.0]]           # metres, as Motive sends
    monkeypatch.setattr(natnet_live, "request_rigid_body_descriptions",
                        lambda live: {23: {"name": "CalibrationStick", "markers_m": layout}})
    tool = {"name": "stick", "motive_name": "CalibrationStick"}
    same = {"markers_body_mm": (np.array(layout) * 1000).tolist()}
    rm.check_pointer_body(None, 23, tool, same)                                 # matches: no error
    moved = {"markers_body_mm": (np.array(layout) * 1000 + [5.0, 0, 0]).tolist()}
    with pytest.raises(SystemExit) as e:
        rm.check_pointer_body(None, 23, tool, moved)
    assert "pivot_calibrate.py --name stick --from-motive" in str(e.value.code)
