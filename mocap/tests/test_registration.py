import json
import os

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

import mocap_io as io
import natnet_live
import register_mocap
import registration as reg
from landmarks import load_landmarks
from synth import FakeNatNetClient, touch_rows

TIP = np.array([2.0, -135.0, 6.0])            # pointer tip in the pointer body frame (mm)
TRUE_S = 1.03                                 # library tests: mesh 3 % larger than the "real" head
SESSION_S = 1.02                              # command tests: inside the 0.97-1.03 save guard
TRUE_R = Rotation.from_euler("zyx", [25, -60, 15], degrees=True).as_matrix()
TRUE_T = np.array([12.0, -95.0, 40.0])        # mm
NOISE = 1.0 / np.sqrt(3)                      # per-axis sigma -> 1 mm RMS 3D noise per point
HEAD_Y = -60.0                                # mesh y below this is neck/shoulders (not cut, not traced)


def load_mesh(mesh_dir):
    lms, _ = load_landmarks(str(mesh_dir / "mesh_landmarks.json"))
    skin = trimesh.load(str(mesh_dir / "skin_mesh_from_stl.stl"), process=False)
    return lms, skin


def to_glasses(p_mesh, scale=TRUE_S):
    """Inverse of the true transform: p_glasses = R^T (p_mesh - t) / s."""
    return (np.asarray(p_mesh) - TRUE_T) @ TRUE_R / scale


def head_points(skin, n, rng):
    """n surface points on the head and face (not the neck/shoulders), where you would trace."""
    pts, _ = trimesh.sample.sample_surface(skin, 20 * n, seed=int(rng.integers(1 << 31)))
    pts = pts[pts[:, 1] > HEAD_Y]
    return pts[rng.choice(len(pts), n, replace=False)]


def errors(s, R, t, skin, scale=TRUE_S):
    """Rotation error (deg) and worst position error (mm) over the head (not neck/shoulders)."""
    ang = np.degrees(np.linalg.norm(Rotation.from_matrix(R @ TRUE_R.T).as_rotvec()))
    head = skin.vertices[skin.vertices[:, 1] > HEAD_Y]
    pos = np.linalg.norm(reg.apply(s, R, t, to_glasses(head, scale)) - head, axis=1).max()
    return ang, pos


def test_umeyama_exact():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(10, 3)) * 50
    dst = TRUE_S * src @ TRUE_R.T + TRUE_T
    s, R, t = reg.umeyama(src, dst)
    assert np.isclose(s, TRUE_S) and np.allclose(R, TRUE_R) and np.allclose(t, TRUE_T)


def run_synthetic(mesh_dir, seed, noise=NOISE, n_trace=300):
    rng = np.random.default_rng(seed)
    lms, skin = load_mesh(mesh_dir)
    touched = {k: to_glasses(v) + rng.normal(scale=noise, size=3) for k, v in lms.items()}
    trace = to_glasses(head_points(skin, n_trace, rng)) + rng.normal(scale=noise, size=(n_trace, 3))
    res = reg.register(touched, trace, lms, skin, icp_iterations=30)
    assert res["landmark_fit"]["flagged"] == []
    ang, pos = errors(res["s"], res["R"], res["t"], skin)
    return ang, pos, res


def test_synthetic_registration(mesh_dir):
    """Landmarks + 300 surface points, known pose + scale 1.03 + 1 mm noise -> within 1 mm, 0.5 deg.

    Noise is random, so this is checked over 20 seeds: at least 18 must meet the spec and
    none may be worse than 1.5x the spec. (Measured: 20/20, worst 0.39 deg / 0.58 mm.)
    """
    results = [run_synthetic(mesh_dir, seed) for seed in range(20)]
    angs = np.array([r[0] for r in results])
    poss = np.array([r[1] for r in results])
    ok = (angs < 0.5) & (poss < 1.0)
    print(f"angle deg median {np.median(angs):.2f} max {angs.max():.2f}; "
          f"position mm median {np.median(poss):.2f} max {poss.max():.2f}; {ok.sum()}/20 in spec")
    assert ok.sum() >= 18
    assert angs.max() < 0.75 and poss.max() < 1.5
    for _, _, res in results:
        assert abs(res["s"] - TRUE_S) < 0.006
        assert res["icp"]["rms_mm"] < 1.2


@pytest.mark.parametrize("pair", [("left_tragus", "right_tragus"), ("nose_tip", "chin"), ("chin", "nape")])
def test_swapped_landmarks_are_flagged(mesh_dir, pair):
    rng = np.random.default_rng(10)
    lms, _ = load_mesh(mesh_dir)
    touched = {k: to_glasses(v) + rng.normal(scale=NOISE, size=3) for k, v in lms.items()}
    a, b = pair
    touched[a], touched[b] = touched[b], touched[a]
    fit = reg.landmark_fit(touched, lms)
    assert a in fit["flagged"] and b in fit["flagged"]
    assert any({x, y} == {a, b} for x, y, _ in fit["swaps"])


def test_one_bad_landmark_is_flagged(mesh_dir):
    rng = np.random.default_rng(11)
    lms, _ = load_mesh(mesh_dir)
    touched = {k: to_glasses(v) + rng.normal(scale=NOISE, size=3) for k, v in lms.items()}
    touched["nape"] = touched["nape"] + np.array([0.0, 35.0, 0.0])    # touched 35 mm too high
    fit = reg.landmark_fit(touched, lms)
    assert "nape" in fit["flagged"]


def test_weighted_umeyama_downweights_chin(mesh_dir):
    """An 8 mm-off chin pulls the fit less when it has weight 0.25 (config default)."""
    lms, _ = load_mesh(mesh_dir)
    touched = {k: to_glasses(v) for k, v in lms.items()}
    touched["chin"] = touched["chin"] + np.array([0.0, 0.0, 8.0])
    full = reg.landmark_fit(touched, lms)
    low = reg.landmark_fit(touched, lms, weights={"chin": 0.25})
    zero = reg.landmark_fit(touched, lms, weights={"chin": 0.0})
    others = [n for n in lms if n != "chin"]
    worst = lambda fit: max(fit["residuals_mm"][n] for n in others)
    assert worst(zero) < 1e-6 < worst(low) < worst(full)
    assert low["weights"]["chin"] == 0.25


def make_session(mesh_dir, session_dir, rng, swap=False, scale=SESSION_S):
    """Write a session folder exactly like 'collect' does, from synthetic poses."""
    lms, skin = load_mesh(mesh_dir)
    os.makedirs(session_dir, exist_ok=True)
    sess = {"glasses_id": 22, "pointer_id": 5, "tip_body_mm": TIP.tolist(), "landmarks": {}, "trace": []}
    frame = 0
    for name, p in lms.items():
        if swap and name in ("left_tragus", "right_tragus"):
            p = lms["right_tragus" if name == "left_tragus" else "left_tragus"]
        target = to_glasses(p, scale) + rng.normal(scale=NOISE, size=3)
        # 60 frames (0.5 s at 120 Hz) with 0.1 mm jitter, plus out-of-order delivery
        rows = touch_rows(np.repeat(target[None], 60, axis=0), TIP, 22, 5, rng, frame0=frame, jitter_mm=0.1)
        rows = rows[10:] + rows[:10]
        frame += 60
        fname = f"landmark_{name}.csv"
        io.write_rows_csv(os.path.join(session_dir, fname), rows)
        sess["landmarks"][name] = fname
    for k in range(2):  # two recording segments
        pts = to_glasses(head_points(skin, 600, rng), scale) + rng.normal(scale=NOISE, size=(600, 3))
        rows = touch_rows(pts, TIP, 22, 5, rng, frame0=frame)
        frame += 600
        io.write_rows_csv(os.path.join(session_dir, f"trace_{k + 1:02d}.csv"), rows)
        sess["trace"].append(f"trace_{k + 1:02d}.csv")
    io.save_json(os.path.join(session_dir, "session.json"), sess)
    return lms, skin


def T_from_json(path):
    out = json.load(open(path))
    T = np.array(out["T_mesh_glasses"])
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    return out, s, T[:3, :3] / s, T[:3, 3]


def test_replay_solve_and_verify(tmp_path, mesh_dir, cfg_file):
    rng = np.random.default_rng(20)
    session = str(tmp_path / "sessions_dir" / "reg_test")
    lms, skin = make_session(mesh_dir, session, rng)
    res = register_mocap.main(["--config", cfg_file, "solve", session])
    assert res["saved"]
    out, s, R, t = T_from_json(tmp_path / "calib_dir" / "T_mesh_glasses.json")
    ang, pos = errors(s, R, t, skin, SESSION_S)
    assert ang < 0.5 and pos < 1.0
    assert abs(out["scale"] - SESSION_S) < 0.005 and out["scale_ok"] and not out["forced"]
    assert out["landmark_weights"]["chin"] == 0.25
    assert os.path.exists(os.path.join(session, "T_mesh_glasses.json"))

    # verify: touch the nose tip again (recorded CSV), error should be about the noise level
    v_csv = str(tmp_path / "verify.csv")
    target = to_glasses(lms["nose_tip"], SESSION_S)
    io.write_rows_csv(v_csv, touch_rows(np.repeat(target[None], 60, axis=0), TIP, 22, 5, rng, jitter_mm=0.1))
    tipf = str(tmp_path / "tip.json")
    io.save_json(tipf, {"tip_body_mm": TIP.tolist()})
    err, dist = register_mocap.main(["--config", cfg_file, "verify", "--landmark", "nose_tip",
                                     "--csv", v_csv, "--tip", tipf])
    assert err < 1.5 and dist < 1.5


def test_skip_chin(tmp_path, mesh_dir, cfg_file):
    rng = np.random.default_rng(22)
    session = str(tmp_path / "sessions_dir" / "reg_skip")
    make_session(mesh_dir, session, rng)
    res = register_mocap.main(["--config", cfg_file, "solve", session, "--skip", "chin"])
    assert "chin" not in res["landmark_fit"]["names"] and len(res["landmark_fit"]["names"]) == 4
    assert res["saved"]


@pytest.mark.parametrize("scale", [1.10, 0.90])
def test_scale_guard(tmp_path, mesh_dir, cfg_file, capsys, scale):
    """Scale outside 0.97-1.03: not saved, and the message points at fit_skull.py. --force saves."""
    rng = np.random.default_rng(23)
    session = str(tmp_path / "sessions_dir" / "reg_scale")
    make_session(mesh_dir, session, rng, scale=scale)
    res = register_mocap.main(["--config", cfg_file, "solve", session])
    text = capsys.readouterr().out
    assert not res["saved"] and abs(res["landmark_fit"]["s"] - scale) < 0.01
    assert "fit_skull.py" in text and "NOT SAVED" in text
    assert not os.path.exists(tmp_path / "calib_dir" / "T_mesh_glasses.json")
    res = register_mocap.main(["--config", cfg_file, "solve", session, "--force"])
    out = json.load(open(tmp_path / "calib_dir" / "T_mesh_glasses.json"))
    assert res["saved"] and out["forced"] and not out["scale_ok"]


def test_replay_with_swapped_landmarks_not_saved(tmp_path, mesh_dir, cfg_file):
    rng = np.random.default_rng(21)
    session = str(tmp_path / "sessions_dir" / "reg_swap")
    make_session(mesh_dir, session, rng, swap=True)
    res = register_mocap.main(["--config", cfg_file, "solve", session])
    assert {"left_tragus", "right_tragus"} <= set(res["landmark_fit"]["flagged"])
    assert not res["saved"]
    assert not os.path.exists(tmp_path / "calib_dir" / "T_mesh_glasses.json")


def test_prompts_say_wearers_side():
    p = register_mocap.landmark_prompt("left_tragus")
    assert "wearer's LEFT tragus" in p and "THEIR left ear" in p
    assert "wearer's RIGHT tragus" in register_mocap.landmark_prompt("right_tragus")
    assert "WEARER" in register_mocap.SIDE_NOTE


def test_live_collect_with_fake_client(tmp_path, mesh_dir, cfg_file, monkeypatch, capsys):
    """Drive 'collect' end to end: fake Motive stream, scripted Enter and console keys.

    Trace control: SPACE (typed in the console) toggles recording, Q finishes; the first Q
    with fewer than 1000 points only warns, the second finishes.
    """
    rng = np.random.default_rng(30)
    lms, skin = load_mesh(mesh_dir)
    trace_pts = to_glasses(head_points(skin, 3000, rng), SESSION_S)
    R_g = Rotation.from_euler("xyz", [0, 30, 0], degrees=True).as_matrix()
    t_g = np.array([100.0, 1500.0, 0.0])
    state = {"target": to_glasses(lms["nose_tip"], SESSION_S), "tracing": False, "k": 0}

    def poses(frame):
        if state["tracing"]:
            p = trace_pts[state["k"] % len(trace_pts)] + rng.normal(scale=0.3, size=3)
            state["k"] += 1
        else:
            p = state["target"] + rng.normal(scale=0.05, size=3)
        R_p = Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix()
        return [(22, R_g, t_g, 1), (5, R_p, R_g @ p + t_g - R_p @ TIP, 1)]

    monkeypatch.setattr(natnet_live, "make_natnet_client", lambda: FakeNatNetClient(poses, rate=500))
    order = ["nose_tip", "chin", "left_tragus", "right_tragus", "nape"]
    prompts = iter(order)
    seen = []

    def fake_enter(prompt):
        seen.append(prompt)
        name = next(prompts)
        state["target"] = to_glasses(lms[name], SESSION_S) + rng.normal(scale=NOISE, size=3)
        return ""

    # console keys, one entry per poll (~20 ms): SPACE, ~1.4 s recording, SPACE (pause), Q (warns),
    # SPACE, ~1.4 s more, SPACE, Q (finishes)
    script = [" "] + [""] * 70 + [" ", "q", " "] + [""] * 70 + [" ", "q"]
    keys = iter(script)

    def fake_keys():
        k = next(keys, "q")
        if k == " ":
            state["tracing"] = not state["tracing"]
        return k

    monkeypatch.setattr(register_mocap, "wait_enter", fake_enter)
    monkeypatch.setattr(register_mocap, "read_keys", fake_keys)
    monkeypatch.setattr(register_mocap.sys, "platform", "win32")
    io.save_json(str(tmp_path / "calib_dir" / "pointer_tip.json"), {"tip_body_mm": TIP.tolist()})

    res = register_mocap.main(["--config", cfg_file, "collect"])
    text = capsys.readouterr().out
    assert "wearer's LEFT tragus" in seen[2] and "WEARER" in text
    assert "recording..." in text and "points" in text                 # running count shown
    assert "at least 1000 are recommended" in text                   # first Q warned
    sessions = os.listdir(tmp_path / "sessions_dir")
    sess = json.load(open(tmp_path / "sessions_dir" / sessions[0] / "session.json"))
    assert list(sess["landmarks"]) == order and len(sess["trace"]) == 2
    assert res["saved"] and res["icp"]["n_inliers"] > 300
    ang, pos = errors(res["s"], res["R"], res["t"], skin, SESSION_S)
    assert ang < 0.5 and pos < 1.0


# ------------------------------------------------------------ ball probe ---
BALL_R = 6.35                                 # 12.7 mm marker ball as the pointer tip


def ball_rest(skin, pts, r, faces=None, iters=20):
    """Simulate a ball of radius r (mesh frame) touching the skin at pts: start r out along
    the triangle normal, then push the ball out until it doesn't cut into the skin anywhere
    (in folds tighter than the ball it rests on the surrounding skin instead). Independent of
    registration.offset_mesh, which the solver uses."""
    query = trimesh.proximity.ProximityQuery(skin)
    pts = np.atleast_2d(np.asarray(pts, float))
    if faces is None:
        _, _, faces = query.on_surface(pts)
    fn = skin.face_normals.copy()
    if np.mean(np.einsum("ij,ij->i", skin.triangles_center - skin.vertices.mean(axis=0), fn)) < 0:
        fn = -fn                              # outward
    c = pts + r * fn[faces]
    for _ in range(iters):
        closest, d, _ = query.on_surface(c)
        inside = d < r - 1e-3
        if not inside.any():
            break
        u = (c[inside] - closest[inside]) / d[inside, None]
        c[inside] += (r - d[inside, None]) * u
    return c


def ball_inputs(skin, lms, rng, n_trace, scale):
    """Touched ball centers (glasses frame) for the landmarks, and a ball-center trace."""
    r_mesh = scale * BALL_R                   # the mesh is `scale` times the real head
    names = list(lms)
    lm_c = ball_rest(skin, [lms[k] for k in names], r_mesh)
    touched = {k: to_glasses(lm_c[i], scale) + rng.normal(scale=NOISE, size=3) for i, k in enumerate(names)}
    pts, faces = trimesh.sample.sample_surface(skin, 20 * n_trace, seed=int(rng.integers(1 << 31)))
    keep = pts[:, 1] > HEAD_Y
    pick = rng.choice(np.flatnonzero(keep), n_trace, replace=False)
    trace = to_glasses(ball_rest(skin, pts[pick], r_mesh, faces[pick]), scale)
    return touched, trace + rng.normal(scale=NOISE, size=trace.shape)


def test_ball_probe_registration(mesh_dir):
    """Ball-center data, 1 mm noise, scale 1.03: compensated fit within 1 mm / 0.5 deg;
    ignoring the ball (probe_radius 0) gets the scale and position clearly wrong."""
    lms, skin = load_mesh(mesh_dir)
    angs, poss = [], []
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        touched, trace = ball_inputs(skin, lms, rng, 1000, TRUE_S)
        res = reg.register(touched, trace, lms, skin, icp_iterations=30,
                           weights={"chin": 0.25}, probe_radius=BALL_R)
        assert res["landmark_fit"]["flagged"] == []
        ang, pos = errors(res["s"], res["R"], res["t"], skin)
        angs.append(ang); poss.append(pos)
        assert abs(res["s"] - TRUE_S) < 0.01
        assert abs(res["icp"]["mean_signed_mm"]) < 0.5      # sits on the offset surface, not 6 mm out
    print(f"ball probe: angle max {max(angs):.2f} deg, position max {max(poss):.2f} mm")
    assert max(angs) < 0.5 and max(poss) < 1.0

    rng = np.random.default_rng(100)
    touched, trace = ball_inputs(skin, lms, rng, 1000, TRUE_S)
    bad = reg.register(touched, trace, lms, skin, icp_iterations=30, weights={"chin": 0.25})
    _, pos_bad = errors(bad["s"], bad["R"], bad["t"], skin)
    assert abs(bad["landmark_fit"]["s"] - TRUE_S) > 0.03 and pos_bad > 2.0


def test_ball_probe_solve_and_verify(tmp_path, mesh_dir, cfg_file):
    """Command level: probe_radius from config.yaml, replay solve + verify with a ball tip."""
    import yaml
    cfg = yaml.safe_load(open(cfg_file))
    cfg["registration"]["probe_radius"] = BALL_R
    yaml.safe_dump(cfg, open(cfg_file, "w"))

    rng = np.random.default_rng(30)
    lms, skin = load_mesh(mesh_dir)
    session = str(tmp_path / "sessions_dir" / "reg_ball")
    os.makedirs(session)
    touched, trace = ball_inputs(skin, lms, rng, 1200, SESSION_S)
    sess = {"glasses_id": 22, "pointer_id": 5, "tip_body_mm": TIP.tolist(), "landmarks": {}, "trace": []}
    frame = 0
    for name, p in touched.items():
        rows = touch_rows(np.repeat(p[None], 60, axis=0), TIP, 22, 5, rng, frame0=frame, jitter_mm=0.1)
        frame += 60
        io.write_rows_csv(os.path.join(session, f"landmark_{name}.csv"), rows)
        sess["landmarks"][name] = f"landmark_{name}.csv"
    io.write_rows_csv(os.path.join(session, "trace_01.csv"), touch_rows(trace, TIP, 22, 5, rng, frame0=frame))
    sess["trace"].append("trace_01.csv")
    io.save_json(os.path.join(session, "session.json"), sess)

    res = register_mocap.main(["--config", cfg_file, "solve", session])
    assert res["saved"]
    out, s, R, t = T_from_json(tmp_path / "calib_dir" / "T_mesh_glasses.json")
    ang, pos = errors(s, R, t, skin, SESSION_S)
    assert ang < 0.5 and pos < 1.0 and out["probe_radius_mm"] == BALL_R

    # verify: rest the ball on the nose tip again
    c = to_glasses(ball_rest(skin, lms["nose_tip"], SESSION_S * BALL_R)[0], SESSION_S)
    v_csv = str(tmp_path / "verify.csv")
    io.write_rows_csv(v_csv, touch_rows(np.repeat(c[None], 60, axis=0), TIP, 22, 5, rng, jitter_mm=0.1))
    tipf = str(tmp_path / "tip.json")
    io.save_json(tipf, {"tip_body_mm": TIP.tolist()})
    err, gap = register_mocap.main(["--config", cfg_file, "verify", "--landmark", "nose_tip",
                                    "--csv", v_csv, "--tip", tipf])
    assert err < 1.5 and abs(gap) < 1.0


# ------------------------------------------------- final-result save checks ---
ICP_OFF_WARNING = "ICP off: trace not checked against landmarks"


def make_disagreeing_session(mesh_dir, session, rng):
    """Like session reg_20261205_152629: landmarks fine, but the trace says the head is turned
    ~15 deg differently."""
    make_session(mesh_dir, session, rng)
    sess = io.load_json(os.path.join(session, "session.json"))
    # re-write the trace with every glasses-frame point turned 15 deg about the tragus axis
    lms, skin = load_mesh(mesh_dir)
    c = to_glasses(0.5 * (lms["left_tragus"] + lms["right_tragus"]), SESSION_S)
    axis = to_glasses(lms["left_tragus"], SESSION_S) - to_glasses(lms["right_tragus"], SESSION_S)
    Rbad = Rotation.from_rotvec(np.radians(15) * axis / np.linalg.norm(axis)).as_matrix()
    for f in sess["trace"]:
        pts = (to_glasses(head_points(skin, 600, rng), SESSION_S) - c) @ Rbad.T + c
        io.write_rows_csv(os.path.join(session, f), touch_rows(pts, TIP, 22, 5, rng))


def test_trace_disagreeing_with_landmarks_is_not_saved(tmp_path, mesh_dir, cfg_file, capsys):
    """The landmark fit alone passes; with ICP on, the final result must be refused."""
    rng = np.random.default_rng(40)
    session = str(tmp_path / "sessions_dir" / "reg_disagree")
    make_disagreeing_session(mesh_dir, session, rng)
    res = register_mocap.main(["--config", cfg_file, "solve", session])
    text = capsys.readouterr().out
    assert ICP_OFF_WARNING not in text
    assert not res["landmark_fit"]["flagged"]                           # the landmark fit alone looks fine
    lo, hi = 0.97, 1.03
    assert lo <= res["landmark_fit"]["s"] <= hi
    assert not res["saved"] and "NOT SAVED" in text
    failed = {name for name, _, _, ok, _ in res["checks"] if not ok}
    assert failed & {"icp_rotation_deg", "icp_rms_mm"} or any(f.startswith("final_residual_") for f in failed)
    assert not os.path.exists(tmp_path / "calib_dir" / "T_mesh_glasses.json")


@pytest.mark.known_limitation
def test_known_limitation_icp_off_saves_a_disagreeing_trace(tmp_path, mesh_dir, cfg_file, capsys):
    """KNOWN LIMITATION, not desired behaviour: with icp_iterations: 0 the trace is never compared
    with the landmarks, so the same bad session that the test above refuses IS saved. The solve only
    warns. If this test starts failing because the session is refused, the limitation is fixed:
    change it to expect that."""
    import yaml
    with open(cfg_file) as f:
        cfg = yaml.safe_load(f)
    cfg["registration"]["icp_iterations"] = 0
    with open(cfg_file, "w") as f:
        yaml.safe_dump(cfg, f)
    rng = np.random.default_rng(40)
    session = str(tmp_path / "sessions_dir" / "reg_disagree_icp_off")
    make_disagreeing_session(mesh_dir, session, rng)
    res = register_mocap.main(["--config", cfg_file, "solve", session])
    text = capsys.readouterr().out
    assert res["icp"] is None
    assert res["saved"] and os.path.exists(tmp_path / "calib_dir" / "T_mesh_glasses.json")
    assert ICP_OFF_WARNING in text


def test_good_session_passes_all_final_checks(tmp_path, mesh_dir, cfg_file):
    rng = np.random.default_rng(41)
    session = str(tmp_path / "sessions_dir" / "reg_good")
    make_session(mesh_dir, session, rng)
    res = register_mocap.main(["--config", cfg_file, "solve", session])
    assert res["saved"] and all(ok for _, _, _, ok, _ in res["checks"])
    out = json.load(open(tmp_path / "calib_dir" / "T_mesh_glasses.json"))
    assert out["failed_checks"] == [] and out["final_scale_ok"] and out["checks"]["icp_rotation_deg"]["ok"]


def test_check_command_writes_pngs(tmp_path, mesh_dir, cfg_file):
    rng = np.random.default_rng(42)
    session = str(tmp_path / "sessions_dir" / "reg_check")
    make_session(mesh_dir, session, rng)
    res, summ = register_mocap.main(["--config", cfg_file, "check", session])
    pngs = sorted(os.listdir(os.path.join(session, "check")))
    assert pngs == sorted(f"{k}_{v}.png" for k in ("landmark_only", "final") for v in ("front", "left", "top"))
    assert summ["final"]["pct_beyond_10mm"] < 5 and abs(summ["final"]["median_signed_mm"]) < 1
    assert not os.path.exists(tmp_path / "calib_dir" / "T_mesh_glasses.json")      # check never saves
