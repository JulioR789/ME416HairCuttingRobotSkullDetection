"""The calibration stick is the registration pointer; the Flowbee is only tracked for the clipper.

Runs 'collect' and 'verify' with the real config.yaml settings (only the file paths and network
addresses are replaced) against a fake Motive stream holding the glasses, the stick and the Flowbee.

    python -m pytest tests/test_stick_pointer.py -q
"""
import contextlib
import io as stdio
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import mocap_io as io
import mocap_to_sim
import natnet_live
import register_mocap
from synth import FakeNatNetClient
from test_registration import SESSION_S, ball_rest, errors, head_points, load_mesh, to_glasses

GLASSES, STICK, FLOWBEE = 30, 23, 24
BALL_R = 4.65                                 # mm, the stick's tip ball
R_G = Rotation.from_euler("xyz", [0, 30, 0], degrees=True).as_matrix()
T_G = np.array([100.0, 1500.0, 0.0])
R_F = Rotation.from_euler("xyz", [25, -40, 70], degrees=True).as_matrix()
P_F = np.array([260.0, 40.0, -30.0])          # Flowbee origin in the glasses frame, well off the head


def to_world(p_glasses):
    return R_G @ p_glasses + T_G


class FakeMotive:
    """Glasses + stick + Flowbee. The stick's origin is its tip ball, and the stick turns randomly
    about it, so any tip other than [0, 0, 0] would smear the recorded points."""

    def __init__(self, bodies=(GLASSES, STICK, FLOWBEE)):
        self.bodies, self.rng = bodies, np.random.default_rng(1)
        self.target, self.trace, self.k = np.zeros(3), None, 0

    def poses(self, frame):
        p = self.target
        if self.trace is not None:
            p = self.trace[self.k % len(self.trace)]
            self.k += 1
        R_s = Rotation.from_euler("xyz", self.rng.uniform(-40, 40, size=3), degrees=True).as_matrix()
        all_poses = {GLASSES: (R_G, T_G), STICK: (R_s, to_world(p)), FLOWBEE: (R_F, to_world(P_F))}
        return [(b, *all_poses[b], 1) for b in self.bodies]


@pytest.fixture(scope="module", autouse=True)
def short_waits():
    """The fake stream answers at once, so don't wait for it like for the real Motive."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(natnet_live.LiveMocap.start, "__defaults__", (0.1,))
        mp.setattr(natnet_live.LiveMocap.wait_for_bodies, "__defaults__", (0.5,))
        yield


@pytest.fixture(scope="module")
def setup(tmp_path_factory, mesh_dir):
    tmp = tmp_path_factory.mktemp("stick")
    cfg = io.load_config()
    for k in cfg["paths"]:
        cfg["paths"][k] = io.cfg_path(cfg, k)
    for k in ("calib_dir", "sessions_dir", "logs_dir"):
        cfg["paths"][k] = str(tmp / k)
    cfg["paths"]["landmarks"] = str(mesh_dir / "mesh_landmarks.json")
    cfg["paths"]["skin_mesh"] = str(mesh_dir / "skin_mesh_from_stl.stl")
    cfg["natnet"].update(server="127.0.0.1", client="127.0.0.1")      # works with no network
    cfg_file = str(tmp / "config.yaml")
    with open(cfg_file, "w") as f:
        yaml.safe_dump(cfg, f)
    lms, skin = load_mesh(mesh_dir)
    # where the ball's center is when the ball rests on each landmark (glasses frame)
    centers = ball_rest(skin, list(lms.values()), SESSION_S * BALL_R)
    touches = {n: to_glasses(c, SESSION_S) for n, c in zip(lms, centers)}
    return SimpleNamespace(tmp=tmp, cfg=cfg, cfg_file=cfg_file, skin=skin, touches=touches)


@pytest.fixture(scope="module")
def collected(setup):
    """One 'collect' run: touch the five landmarks, trace the skin, solve."""
    motive = FakeMotive()
    pts = head_points(setup.skin, 1500, np.random.default_rng(2))
    trace = to_glasses(ball_rest(setup.skin, pts, SESSION_S * BALL_R), SESSION_S)
    order = iter(setup.cfg["registration"]["landmark_order"])
    prompts, out = [], stdio.StringIO()

    def fake_enter(prompt):
        prompts.append(prompt)
        motive.target = setup.touches[next(order)]
        return ""

    keys = iter([" "] + [""] * 60 + [" "])    # SPACE, record about 1.2 s, SPACE, then Q until finished

    def fake_keys():
        motive.trace = trace
        return next(keys, "q")

    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(out):
        mp.setattr(natnet_live, "make_natnet_client", lambda: FakeNatNetClient(motive.poses, rate=500))
        mp.setattr(register_mocap, "wait_enter", fake_enter)
        mp.setattr(register_mocap, "read_keys", fake_keys)
        mp.setattr(register_mocap.sys, "platform", "win32")
        res = register_mocap.main(["--config", setup.cfg_file, "collect"])
    sessions = setup.cfg["paths"]["sessions_dir"]
    session = os.path.join(sessions, os.listdir(sessions)[0])
    return SimpleNamespace(res=res, session=session, sess=io.load_json(os.path.join(session, "session.json")),
                           trace=trace, prompts=prompts, text=out.getvalue())


def recordings(c):
    """Every CSV of the session as {rb_id: Track}."""
    names = list(c.sess["landmarks"].values()) + c.sess["trace"]
    return [io.load_csv(os.path.join(c.session, f)) for f in names]


def test_config_makes_the_stick_the_pointer():
    cfg = io.load_config()
    ids = {k: io.rb_id(cfg, k) for k in ("glasses", "flowbee", "stick", "pointer")}
    assert ids == {"glasses": GLASSES, "flowbee": FLOWBEE, "stick": STICK, "pointer": STICK}
    tip, tip_file = register_mocap.pointer_tip(cfg, STICK)
    assert tip.tolist() == [0, 0, 0] and tip_file is None              # from pointer_tip_mm
    assert register_mocap.probe_radius(cfg) == BALL_R


def test_touches_and_trace_come_from_the_stick_tip(setup, collected):
    assert collected.sess["pointer_id"] == STICK and collected.sess["tip_body_mm"] == [0, 0, 0]
    touched, trace, _ = register_mocap.load_session(collected.session, setup.cfg)
    assert list(touched) == setup.cfg["registration"]["landmark_order"]
    for name, p in touched.items():
        assert np.linalg.norm(p - setup.touches[name]) < 0.05
    dist, _ = cKDTree(collected.trace).query(trace)
    assert len(trace) > 100 and dist.max() < 0.05


def test_probe_radius_is_applied(setup, collected):
    res = collected.res
    assert res["saved"] and res["probe_radius_mm"] == BALL_R
    saved = io.load_json(os.path.join(setup.cfg["paths"]["calib_dir"], "T_mesh_glasses.json"))
    assert saved["probe_radius_mm"] == BALL_R and saved["pointer_id"] == STICK
    # the ball-center touches land on the true head pose only if the radius is taken off
    ang, pos = errors(res["s"], res["R"], res["t"], setup.skin, SESSION_S)
    assert abs(res["s"] - SESSION_S) < 0.01 and ang < 1.0 and pos < 2.0
    no_radius = shutil.copytree(collected.session, str(setup.tmp / "no_radius"))     # the session stores the radius
    io.save_json(os.path.join(no_radius, "session.json"), dict(collected.sess, probe_radius_mm=0))
    bad = register_mocap.solve_session(no_radius, setup.cfg, out_path=str(setup.tmp / "no_radius.json"))
    assert abs(bad["s"] - SESSION_S) > 0.03


def test_flowbee_is_never_the_pointer(setup, collected):
    assert all(FLOWBEE in rec for rec in recordings(collected))        # it was in the stream all along
    touched, trace, _ = register_mocap.load_session(collected.session, setup.cfg)
    pts = np.vstack([list(touched.values()), trace])
    assert np.linalg.norm(pts - P_F, axis=1).min() > 50.0
    said = collected.text + "".join(collected.prompts)
    assert "stick tip" in collected.prompts[0] and "flowbee" not in said.lower()
    assert "not the stick" not in said                                 # no false wrong-pointer warning


def test_collect_stops_if_only_the_flowbee_is_tracked(setup, monkeypatch):
    """No stick in the stream: collect stops instead of falling back to the Flowbee."""
    motive = FakeMotive(bodies=(GLASSES, FLOWBEE))
    monkeypatch.setattr(natnet_live, "make_natnet_client", lambda: FakeNatNetClient(motive.poses))
    monkeypatch.setattr(register_mocap, "wait_enter", lambda prompt: pytest.fail("asked for a touch"))
    cfg = dict(setup.cfg, paths=dict(setup.cfg["paths"], sessions_dir=str(setup.tmp / "no_stick")))
    cfg_file = str(setup.tmp / "no_stick.yaml")
    with open(cfg_file, "w") as f:
        yaml.safe_dump(cfg, f)
    with pytest.raises(SystemExit, match=rf"\[{STICK}\] not tracked"):
        register_mocap.main(["--config", cfg_file, "collect"])


def test_tip_file_of_the_flowbee_is_refused(setup):
    tip_file = str(setup.tmp / "flowbee_tip.json")
    io.save_json(tip_file, {"rb_id": FLOWBEE, "tip_body_mm": [0, 0, 0]})
    with pytest.raises(SystemExit, match="rigid body 24"):
        register_mocap.pointer_tip(setup.cfg, STICK, tip_file)


def test_verify_uses_the_stick_even_for_a_flowbee_registration(setup, collected, monkeypatch):
    """verify takes the pointer from config.yaml, not from the registration it checks."""
    T = io.load_json(os.path.join(setup.cfg["paths"]["calib_dir"], "T_mesh_glasses.json"))
    old = str(setup.tmp / "T_old.json")
    io.save_json(old, dict(T, pointer_id=FLOWBEE))
    motive = FakeMotive()
    motive.target = setup.touches["nose_tip"]
    prompts = []
    monkeypatch.setattr(natnet_live, "make_natnet_client", lambda: FakeNatNetClient(motive.poses))
    monkeypatch.setattr(register_mocap, "wait_enter", prompts.append)
    err, gap = register_mocap.main(["--config", setup.cfg_file, "verify", "--landmark", "nose_tip",
                                    "--transform", old])
    assert err < 2.0 and abs(gap) < 2.0 and "stick tip" in prompts[0]


@pytest.mark.parametrize("stored", [23, None])
def test_verify_refuses_a_registration_made_with_other_glasses(setup, collected, monkeypatch, stored):
    """The old glasses ID (23) is now the stick, so verify must stop, not fall back to the stored ID."""
    T = io.load_json(os.path.join(setup.cfg["paths"]["calib_dir"], "T_mesh_glasses.json"))
    assert T["glasses_id"] == GLASSES
    old = str(setup.tmp / "T_old_glasses.json")
    io.save_json(old, dict(T, glasses_id=stored))
    monkeypatch.setattr(natnet_live, "make_natnet_client", lambda: pytest.fail("connected to Motive"))
    with pytest.raises(SystemExit, match=f"old rigid body IDs .glasses {stored}, now 30.*Redo the registration"):
        register_mocap.main(["--config", setup.cfg_file, "verify", "--landmark", "nose_tip", "--transform", old])


def test_flowbee_is_still_tracked_for_the_clipper(setup, collected, monkeypatch):
    # its pose is in every recording of the session
    for rec in recordings(collected):
        assert np.allclose(rec[FLOWBEE].pos_mm, to_world(P_F), atol=0.01)
        assert np.allclose(rec[FLOWBEE].R(), R_F, atol=1e-4)

    # and mocap_to_sim.py still gets the cutting point from it, not from the stick
    motive = FakeMotive()
    sent = []
    monkeypatch.setattr(natnet_live, "make_natnet_client", lambda: FakeNatNetClient(motive.poses))
    monkeypatch.setattr(mocap_to_sim, "post_pose", lambda url, p, n, t=None: sent.append(p))
    connector = os.path.join(os.path.dirname(io.DEFAULT_CONFIG), "calib", "flowbee_connector.json")
    mocap_to_sim.main(["--config", setup.cfg_file, "--connector", connector, "--no-snap", "--seconds", "0.5"])
    res = collected.res
    cut_glasses = R_G.T @ (R_F @ np.array(io.load_json(connector)["connector_body_mm"]) + to_world(P_F) - T_G)
    _, offset = mocap_to_sim.load_sim_mesh(setup.cfg["paths"]["boundary_stl"])
    expected = res["s"] * res["R"] @ cut_glasses + res["t"] - offset
    assert sent and np.allclose(sent, expected, atol=0.05)
