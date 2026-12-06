"""Stream the Flowbee's cutting point from Motive into the simulator (POST /api/mocap).

    python simulate_haircut.py                     # repo root, terminal 1 (serves http://127.0.0.1:8050)
    cd mocap
    python mocap_to_sim.py                         # terminal 2: live from Motive
    python mocap_to_sim.py --demo                  # no Motive: sweep a fake clipper over the head
    python mocap_to_sim.py --print-only            # live, but only print (no simulator needed)

Then tick "Mirror Clipper Mocap" in the simulator.

Chain, per frame (all mm):
    connector point (Flowbee body frame, calib/flowbee_connector.json)
      -> world (Motive):             p_w = R_flowbee @ p + t_flowbee
      -> glasses frame:              p_g = R_glasses^T @ (p_w - t_glasses)
      -> skull mesh (STL) frame:     p_m = T_mesh_glasses @ [p_g, 1]   (calib/T_mesh_glasses.json)
      -> simulator frame:            p_s = p_m - mean(STL vertices)    (simulate_haircut.py centers the STL)
The point sent is the nearest point on the STL surface (the simulator places the clipper on the
surface), with that face's outward normal; the true gap to the surface is printed. --no-snap sends
the raw point instead.

No pose is sent while either body is untracked or stale: the simulator treats every POST as
valid, so the clipper simply stays where it was last seen.

CAUTION: the simulator turns every received pose into an actuator command for that zone. If an
ESP32 is connected with actuator mirroring on, these poses move real hardware.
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
    d = io.load_json(path)
    return np.asarray(d["connector_body_mm"], float), int(d.get("rigid_body_id", 0)) or None


def body_to_world(pos_mm, quat, p_body):
    return Rotation.from_quat(quat).apply(p_body) + pos_mm


def world_to_body(pos_mm, quat, p_world):
    return Rotation.from_quat(quat).inv().apply(np.asarray(p_world) - pos_mm)


def clipper_in_sim(flowbee_pose, glasses_pose, connector_body, T_mesh_glasses, sim_offset):
    """Connector point in simulator coordinates. Poses are (pos_mm (3,), quat xyzw (4,))."""
    p_w = body_to_world(*flowbee_pose, connector_body)
    p_g = world_to_body(*glasses_pose, p_w)
    p_m = (T_mesh_glasses @ np.append(p_g, 1.0))[:3]
    return p_m - sim_offset


def snap_to_surface(mesh, sim_offset, p_sim):
    """Nearest surface point (sim frame), outward face normal, signed gap (+ outside)."""
    import trimesh
    p_m = np.asarray(p_sim, float) + sim_offset
    closest, dist, tri = trimesh.proximity.closest_point(mesh, p_m[None])
    n = np.asarray(mesh.face_normals[tri[0]], float)
    gap = float(dist[0]) * (1.0 if np.dot(p_m - closest[0], n) >= 0 else -1.0)
    return closest[0] - sim_offset, n, gap


# ------------------------------------------------------------- sending ---
def post_pose(url, p, n, timeout=0.5):
    body = json.dumps({"x": round(float(p[0]), 2), "y": round(float(p[1]), 2), "z": round(float(p[2]), 2),
                       "nx": round(float(n[0]), 4), "ny": round(float(n[1]), 4),
                       "nz": round(float(n[2]), 4)}).encode()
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
    return v[i], n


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
        conn, conn_rb = load_connector(args.connector or os.path.join(calib, "flowbee_connector.json"))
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
                p, nrm = demo_points(mesh, offset, tick - t0)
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
                raw = clipper_in_sim(f_pose, g_pose, conn, T, offset)
                p_s, nrm, gap = snap_to_surface(mesh, offset, raw)
                p = raw if args.no_snap else p_s

            if not args.print_only:
                try:
                    post_pose(args.sim, p, nrm)
                    sent += 1
                except (urllib.error.URLError, OSError) as e:
                    print(f"[sim] cannot reach {args.sim}: {e}. Is simulate_haircut.py running?")
                    time.sleep(1.0)
            if tick - last_print > 1.0:
                last_print = tick
                print(f"clipper {np.round(p, 1)} mm  normal {np.round(nrm, 2)}  gap to boundary "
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
