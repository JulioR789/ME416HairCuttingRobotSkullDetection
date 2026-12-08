"""Stream the Flowbee's cutting point and full 3D orientation (tilt + roll) into the simulator.

    python simulate_haircut.py                     # repo root, terminal 1 (serves http://127.0.0.1:8050)
    cd mocap
    python mocap_to_sim.py                         # terminal 2: live from Motive
    python mocap_to_sim.py --demo                  # no Motive: sweep a fake clipper over the head
    python mocap_to_sim.py --print-only            # live, but only print (no simulator needed)

Then tick "Mirror Clipper Mocap" in the simulator.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from scipy.spatial.transform import Rotation

import mocap_io as io

STALE_S = 0.25        # a body pose older than this (wall clock) counts as lost


# ------------------------------------------------------------ geometry ---
def load_sim_mesh(stl_path):
    """The STL exactly as simulate_haircut.py loads it, and the offset it subtracts."""
    import trimesh
    mesh = trimesh.load(stl_path, process=False)
    offset = np.asarray(mesh.vertices, dtype=np.float32).mean(axis=0).astype(float)
    return mesh, offset


def load_transform(path, allow_invalid=False):
    if not os.path.exists(path):
        raise SystemExit(f"No registration at {path}. Run register_mocap.py collect first, "
                         "or pass --transform <file>.")
    if "INVALID" in os.path.basename(path).upper() and not allow_invalid:
        raise SystemExit(f"{path} is a registration that failed its quality checks. "
                         "Pass --allow-invalid to use it anyway (positions will be off).")
    T = np.asarray(io.load_json(path)["T_mesh_glasses"], float)
    if T.shape != (4, 4):
        raise SystemExit(f"{path}: T_mesh_glasses is not 4x4")
    return T


def load_connector(path):
    """Load cutting-face center, outward shroud axis (+Y in sim), and blade width roll axis (+X in sim)."""
    d = io.load_json(path)
    pt = np.asarray(d["connector_body_mm"], float)

    # axis_body points into the cutting surface; negate so it points outward along the shroud (+Y)
    raw_axis = np.asarray(d.get("axis_body", [0.0, -1.0, 0.0]), float)
    norm = np.linalg.norm(raw_axis)
    outward_axis = (-raw_axis / norm) if norm > 1e-6 else np.array([0.0, 1.0, 0.0])

    # Extract blade width tangent vector (+X of connector part) from R_body_from_connector_part
    if "R_body_from_connector_part" in d:
        R_part = np.asarray(d["R_body_from_connector_part"], float)
        raw_tangent = R_part[:, 0]
    else:
        raw_tangent = np.array([1.0, 0.0, 0.0])

    # Orthonormalize tangent against outward_axis
    raw_tangent = raw_tangent - np.dot(raw_tangent, outward_axis) * outward_axis
    t_norm = np.linalg.norm(raw_tangent)
    if t_norm < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(outward_axis[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        raw_tangent = np.cross(fallback, outward_axis)
        t_norm = np.linalg.norm(raw_tangent)
    tangent_axis = raw_tangent / t_norm

    return pt, outward_axis, tangent_axis, int(d.get("rigid_body_id", 0)) or None


def clipper_pose_in_sim(flowbee_pose, glasses_pose, connector_body, outward_axis_body, tangent_axis_body,
                        T_mesh_glasses, sim_offset):
    """Connector point, outward shroud normal, and blade roll tangent vector in simulator coordinates."""
    R_fb = Rotation.from_quat(flowbee_pose[1])
    R_gl_inv = Rotation.from_quat(glasses_pose[1]).inv()
    R_mesh_gl = T_mesh_glasses[:3, :3]

    # Position chain
    p_w = R_fb.apply(connector_body) + flowbee_pose[0]
    p_g = R_gl_inv.apply(p_w - glasses_pose[0])
    p_m = (T_mesh_glasses @ np.append(p_g, 1.0))[:3]
    p_s = p_m - sim_offset

    # Outward shroud normal (+Y)
    v_m = R_mesh_gl @ R_gl_inv.apply(R_fb.apply(outward_axis_body))
    v_norm = np.linalg.norm(v_m)
    n_s = (v_m / v_norm) if v_norm > 1e-6 else np.array([0.0, 1.0, 0.0])

    # Blade width tangent (+X) for roll/twist orientation
    t_m = R_mesh_gl @ R_gl_inv.apply(R_fb.apply(tangent_axis_body))
    t_m = t_m - np.dot(t_m, n_s) * n_s
    t_norm = np.linalg.norm(t_m)
    t_s = (t_m / t_norm) if t_norm > 1e-6 else np.array([1.0, 0.0, 0.0])

    return p_s, n_s, t_s


def snap_to_surface(mesh, sim_offset, p_sim):
    """Nearest surface point (sim frame), outward face normal, signed gap (+ outside)."""
    import trimesh
    p_m = np.asarray(p_sim, float) + sim_offset
    closest, dist, tri = trimesh.proximity.closest_point(mesh, p_m[None])
    n = np.asarray(mesh.face_normals[tri[0]], float)
    gap = float(dist[0]) * (1.0 if np.dot(p_m - closest[0], n) >= 0 else -1.0)
    return closest[0] - sim_offset, n, gap


# ------------------------------------------------------------- sending ---
def post_pose(url, p, n, t_vec=None, timeout=0.5):
    payload = {
        "x": round(float(p[0]), 2), "y": round(float(p[1]), 2), "z": round(float(p[2]), 2),
        "nx": round(float(n[0]), 4), "ny": round(float(n[1]), 4), "nz": round(float(n[2]), 4),
    }
    if t_vec is not None:
        payload["tx"] = round(float(t_vec[0]), 4)
        payload["ty"] = round(float(t_vec[1]), 4)
        payload["tz"] = round(float(t_vec[2]), 4)
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/mocap", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read()


def row_pose(row):
    """LiveMocap row -> ((pos_mm, quat), recv_time, tracking_valid)."""
    recv, _frame, _stamp, _rid, x, y, z, qx, qy, qz, qw, valid, _err = row
    return (np.array([x, y, z]) * 1000.0, np.array([qx, qy, qz, qw])), recv, bool(valid)


def demo_points(mesh, sim_offset, t):
    """Fake clipper: the outermost STL vertex in a slowly sweeping direction (upper head)."""
    v = np.asarray(mesh.vertices, float) - sim_offset
    az, el = 0.6 * t, 0.35 + 0.25 * np.sin(0.23 * t)
    d = np.array([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])
    i = int(np.argmax(v @ d))
    n = np.asarray(mesh.vertex_normals[i], float)
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    tang = np.cross(ref, n)
    tang /= np.linalg.norm(tang)
    return v[i], n, tang


# ----------------------------------------------------------------- main ---
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=io.DEFAULT_CONFIG)
    ap.add_argument("--transform", help="T_mesh_glasses JSON (default calib/T_mesh_glasses.json)")
    ap.add_argument("--allow-invalid", action="store_true", help="accept a *_INVALID_* registration file")
    ap.add_argument("--connector", help="Flowbee cutting point JSON (default calib/flowbee_connector.json)")
    ap.add_argument("--sim", default="http://127.0.0.1:8050", help="simulator URL")
    ap.add_argument("--rate", type=float, default=20.0, help="poses per second sent (sim polls at 10 Hz)")
    ap.add_argument("--no-snap", action="store_true", help="send the raw point instead of the nearest surface point")
    ap.add_argument("--surface-normal", action="store_true",
                    help="align cutter perpendicular to skull surface instead of Flowbee physical tilt")
    ap.add_argument("--demo", action="store_true", help="no Motive: sweep a fake clipper over the head")
    ap.add_argument("--print-only", action="store_true", help="do not POST, just print")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until Ctrl+C)")
    args = ap.parse_args(argv)

    cfg = io.load_config(args.config)
    mesh, offset = load_sim_mesh(io.cfg_path(cfg, "boundary_stl"))
    calib = io.cfg_path(cfg, "calib_dir")
    print(f"STL {io.cfg_path(cfg, 'boundary_stl')}: {len(mesh.vertices)} vertices; simulator offset "
          f"{np.round(offset, 2)} mm")

    live = None
    if not args.demo:
        T = load_transform(args.transform or os.path.join(calib, "T_mesh_glasses.json"), args.allow_invalid)
        conn, conn_axis, conn_tang, conn_rb = load_connector(
            args.connector or os.path.join(calib, "flowbee_connector.json")
        )
        gid, fid = io.rb_id(cfg, "glasses"), io.rb_id(cfg, "flowbee")
        if conn_rb and conn_rb != fid:
            print(f"WARNING: connector file was made for rigid body {conn_rb}, config flowbee is {fid}")
        from natnet_live import LiveMocap
        n = cfg["natnet"]
        live = LiveMocap(n["server"], n["client"], n.get("multicast", False)).start()
        missing = live.wait_for_bodies([gid, fid])
        if missing:
            print(f"WARNING: not tracked yet: {missing} (glasses {gid}, flowbee {fid}); waiting...")

    period = 1.0 / max(args.rate, 0.5)
    t0 = time.time()
    last_print = sent = 0
    lost_reason = None
    try:
        while not args.seconds or time.time() - t0 < args.seconds:
            tick = time.time()
            if args.demo:
                p, nrm, tang = demo_points(mesh, offset, tick - t0)
                gap = 0.0
            else:
                with live.lock:
                    g_row, f_row = live.latest.get(gid), live.latest.get(fid)
                reason = None
                if g_row is None or f_row is None:
                    reason = "body not seen yet"
                else:
                    g_pose, g_t, g_ok = row_pose(g_row)
                    f_pose, f_t, f_ok = row_pose(f_row)
                    now = live.now()
                    if not (g_ok and f_ok):
                        reason = "tracking lost (" + ", ".join(
                            nm for nm, ok in (("glasses", g_ok), ("flowbee", f_ok)) if not ok) + ")"
                    elif now - g_t > STALE_S or now - f_t > STALE_S:
                        reason = "stale frames (is Motive still streaming?)"
                if reason:
                    if reason != lost_reason:
                        print(f"[hold] {reason}: not sending")
                    lost_reason = reason
                    time.sleep(period)
                    continue
                lost_reason = None
                raw_p, tool_nrm, tang = clipper_pose_in_sim(f_pose, g_pose, conn, conn_axis, conn_tang, T, offset)
                p_s, surf_nrm, gap = snap_to_surface(mesh, offset, raw_p)
                p = raw_p if args.no_snap else p_s
                nrm = surf_nrm if args.surface_normal else tool_nrm

            if not args.print_only:
                try:
                    post_pose(args.sim, p, nrm, tang)
                    sent += 1
                except (urllib.error.URLError, OSError) as e:
                    print(f"[sim] cannot reach {args.sim}: {e}. Is simulate_haircut.py running?")
                    time.sleep(1.0)
            if tick - last_print > 1.0:
                last_print = tick
                print(f"clipper {np.round(p, 1)} mm  tilt_axis {np.round(nrm, 2)}  gap to boundary "
                      f"{gap:+.1f} mm  sent {sent}")
            time.sleep(max(0.0, period - (time.time() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        if live is not None:
            live.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())