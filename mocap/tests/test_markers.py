"""Per-marker logging (natnet_live.marker_rows / on_markers) and marker_check.py."""
import time
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import marker_check
import natnet_live
from synth import FakeNatNetClient


def test_marker_rows_decode_id_and_occlusion():
    mocap = NS(labeled_marker_data=NS(labeled_marker_list=[
        NS(id_num=(23 << 16) | 2, pos=(0.1, 0.2, 0.3), param=0x01 | 0x04, residual=0.0),
        NS(id_num=(23 << 16) | 3, pos=(0.4, 0.5, 0.6), param=0x02, residual=0.35),
        NS(id_num=77, pos=(0, 0, 0), param=0x10, residual=0.0),          # unlabeled: model 0
    ]))
    rows = natnet_live.marker_rows(mocap, 1.0, 10)
    assert [(r[2], r[3], r[4]) for r in rows] == [(23, 2, 0), (23, 3, 1)]
    assert rows[1][8] == 0.35
    assert len(natnet_live.format_marker_row(rows[0])) == len(natnet_live.MARKER_COLUMNS)
    assert natnet_live.marker_rows(NS(), 1.0, 10) == []                   # field absent: no crash


def test_live_mocap_passes_marker_rows():
    got = []
    poses = lambda f: [(23, np.eye(3), [0, 0, 0], True)]
    marks = lambda f: [(23, k, (0.0, 0.0, 0.0), 0x01 if k == 2 else 0, 0.1) for k in (1, 2, 3, 4)]
    live = natnet_live.LiveMocap("x", "y", on_markers=got.append,
                                 client_factory=lambda: FakeNatNetClient(poses, 200, marks)).start(0.0)
    time.sleep(0.1)
    live.stop()
    assert got and {(r[3], r[4]) for r in got[0]} == {(1, 1), (2, 0), (3, 1), (4, 1)}


def _synthetic(kind, n=600):
    """Pose + marker tables for body 23. 'flip': marker 2 hidden in frames 200-219 with a 180 deg
    flip and short jumps around it. 'offset': all visible, marker 4 carries a steady 3 mm error."""
    base = Rotation.from_euler("y", np.linspace(0, 20, n), degrees=True)
    poses, marks = [], []
    for i in range(n):
        r, err, hidden = base[i], 0.4, set()
        if kind == "flip" and 200 <= i < 220:
            r, err, hidden = base[i] * Rotation.from_rotvec([0, 0, np.pi]), 0.05, {2}
        if kind == "flip" and i in (199, 220):
            r, err, hidden = base[i] * Rotation.from_rotvec([0.2, 0, 0]), 2.5, {2}
        if kind == "offset" and 300 <= i < 500:
            err = 1.6
        qx, qy, qz, qw = r.as_quat()
        poses.append(dict(frame=i, rb_id=23, qx=qx, qy=qy, qz=qz, qw=qw, tracking_valid=1,
                          mean_marker_error_m=err / 1000))
        for k in (1, 2, 3, 4):
            res = 3.0 if (kind == "offset" and k == 4 and 300 <= i < 500) else 0.3
            marks.append(dict(frame=i, rb_id=23, marker=k, visible=0 if k in hidden else 1,
                              residual_mm=res))
    return pd.DataFrame(poses), pd.DataFrame(marks)


def test_check_finds_marker2_flip(capsys):
    d, m = _synthetic("flip")
    t, resid, n = marker_check.analyse(d, m)
    s = marker_check.report(t, resid, n)
    out = capsys.readouterr().out
    assert t.flip.sum() == 20 and s["suspect_hidden_bad"] > 0.9
    assert "line up with marker 2 hidden" in out


def test_check_finds_steady_offset(capsys):
    d, m = _synthetic("offset")
    t, resid, n = marker_check.analyse(d, m)
    s = marker_check.report(t, resid, n)
    out = capsys.readouterr().out
    assert s["all_visible"] == s["bad"] == 200 and "steady offset" in out
    assert "4: 3.00" in out
