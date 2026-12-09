"""mocap_to_sim.py: frame chain, agreement with simulate_haircut.py's mesh frame, and the POST format."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import mocap_io as io
import mocap_to_sim as m2s

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def sim_mesh():
    cfg = io.load_config()
    return m2s.load_sim_mesh(io.cfg_path(cfg, "boundary_stl"))


def _pose(rng):
    return rng.uniform(-500, 500, 3), Rotation.random(random_state=rng).as_quat()


def test_chain_recovers_a_known_mesh_point(sim_mesh):
    """Place the connector exactly on a mesh vertex through random poses; the chain must find it."""
    mesh, offset = sim_mesh
    rng = np.random.default_rng(1)
    s = 1.04
    T = np.eye(4)
    T[:3, :3] = s * Rotation.random(random_state=rng).as_matrix()
    T[:3, 3] = rng.uniform(-100, 100, 3)
    target_mesh = np.asarray(mesh.vertices[1234], float)
    p_g = np.linalg.solve(T[:3, :3], target_mesh - T[:3, 3])          # glasses frame
    glasses, flowbee = _pose(rng), _pose(rng)
    p_w = Rotation.from_quat(glasses[1]).apply(p_g) + glasses[0]     # world
    conn = Rotation.from_quat(flowbee[1]).inv().apply(p_w - flowbee[0])  # Flowbee body
    # Shroud axis and blade axis: pick them in the mesh frame, carry them back to the Flowbee body
    axes_mesh = Rotation.random(random_state=rng).as_matrix()[:2]
    to_world = Rotation.from_quat(glasses[1]).as_matrix() @ (T[:3, :3] / s).T
    axis_b, tang_b = (Rotation.from_quat(flowbee[1]).inv().apply(to_world @ a) for a in axes_mesh)
    p_sim, n_sim, t_sim = m2s.clipper_pose_in_sim(flowbee, glasses, conn, axis_b, tang_b, T, offset)
    assert np.allclose(p_sim, target_mesh - offset, atol=1e-6)
    assert np.allclose(n_sim, axes_mesh[0], atol=1e-6) and np.allclose(t_sim, axes_mesh[1], atol=1e-6)
    snapped, n, gap = m2s.snap_to_surface(mesh, offset, p_sim)
    assert abs(gap) < 1e-6 and np.allclose(snapped, p_sim, atol=1e-6)
    assert abs(np.linalg.norm(n) - 1) < 1e-6


def test_offset_matches_simulator_frame(sim_mesh):
    """Our STL -> sim offset must be exactly what simulate_haircut.py sends to the browser."""
    mesh, offset = sim_mesh
    sys.path.insert(0, REPO)
    import simulate_haircut
    payload = json.loads(simulate_haircut.build_head_and_zones_json())
    sim_v = np.asarray(payload["vertices"], float).reshape(-1, 3)
    ours = np.asarray(mesh.vertices, float) - offset
    assert sim_v.shape == ours.shape
    assert np.abs(sim_v - ours).max() < 0.01        # sim rounds to 0.01 mm


def test_snap_reports_signed_gap(sim_mesh):
    mesh, offset = sim_mesh
    i = 500
    v = np.asarray(mesh.vertices[i], float) - offset
    n = np.asarray(mesh.vertex_normals[i], float)
    _, _, gap_out = m2s.snap_to_surface(mesh, offset, v + 10 * n)
    _, _, gap_in = m2s.snap_to_surface(mesh, offset, v - 3 * n)
    assert gap_out > 5 and gap_in < 0


def test_invalid_registration_refused(tmp_path):
    p = tmp_path / "T_mesh_glasses_INVALID_reg_x.json"
    p.write_text(json.dumps({"T_mesh_glasses": np.eye(4).tolist()}))
    with pytest.raises(SystemExit):
        m2s.load_transform(str(p))
    assert np.allclose(m2s.load_transform(str(p), allow_invalid=True), np.eye(4))


def test_post_reaches_simulator_bridge():
    """The JSON we POST is accepted by the simulator's update_mocap_pose."""
    sys.path.insert(0, REPO)
    import simulate_haircut
    got = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            got["path"], got["data"] = self.path, data
            simulate_haircut.BRIDGE.update_mocap_pose(data)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.handle_request, daemon=True)
    th.start()
    m2s.post_pose(f"http://127.0.0.1:{srv.server_port}", [1.5, -2.25, 80.0], [0, 0.6, 0.8])
    th.join(5)
    srv.server_close()
    assert got["path"] == "/api/mocap"
    st = simulate_haircut.BRIDGE.get_state()["mocap_pose"]
    assert (st["x"], st["y"], st["z"]) == (1.5, -2.25, 80.0) and st["valid"]
    assert (st["nx"], st["ny"], st["nz"]) == (0.0, 0.6, 0.8)


def test_demo_runs_without_motive(sim_mesh):
    mesh, offset = sim_mesh
    for t in (0.0, 3.0, 7.5):
        p, n, tang = m2s.demo_points(mesh, offset, t)
        assert p.shape == (3,) and abs(np.linalg.norm(n) - 1) < 1e-3
        assert abs(np.linalg.norm(tang) - 1) < 1e-3 and abs(np.dot(n, tang)) < 1e-3
