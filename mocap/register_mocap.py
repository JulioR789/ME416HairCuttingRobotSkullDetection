"""Register the head mesh (safe_skull_boundary.stl frame) to the glasses rigid body.

Needs: the pointer tool's tip file (pointer_tools: in config.yaml, made by pivot_calibrate.py),
rigid body IDs in config.yaml, and mesh landmarks (python landmarks.py).
The probe (tip ball) radius comes from the pointer tool and is stored in each session.

Commands (from this folder, Anaconda python):
  python register_mocap.py collect            # live: touch landmarks, trace skin, then solve
  python register_mocap.py collect --skip chin   # leave the (approximate) chin out entirely
Left/right always mean the WEARER's own left/right (the person in the chair).
  python register_mocap.py solve SESSION_DIR  # replay: solve again from a recorded session
  python register_mocap.py verify --landmark nose_tip          # live: touch one landmark again
  python register_mocap.py verify --landmark nose_tip --csv FILE.csv   # same, from a recording

Every live recording is saved as logger-format CSVs in sessions\\reg_<time>\\, so the whole
registration can be re-run without the mocap room ("solve" = replay mode).
Output: calib\\T_mesh_glasses.json (and a copy in the session folder).
"""
import argparse
import os
import sys
import time

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

import mocap_io as io
import registration as reg
from landmarks import load_landmarks

# Left/right always mean the WEARER's own left/right (the person in the chair), which is also
# FLAME's convention (+x = subject's left). Every prompt says so explicitly.
LANDMARK_PROMPTS = {
    "nose_tip": "the tip of the wearer's NOSE",
    "chin": "the front of the wearer's CHIN (its most forward point, below the lower lip)",
    "left_tragus": "the wearer's LEFT tragus (THEIR left ear: the small flap in front of the ear canal)",
    "right_tragus": "the wearer's RIGHT tragus (THEIR right ear: the small flap in front of the ear canal)",
    "nape": "the wearer's NAPE (back of the neck, on the midline, at the lower hairline)",
}
SIDE_NOTE = ("LEFT and RIGHT always mean the WEARER's own left/right (the person in the chair), "
             "not the operator's.")


def landmark_prompt(name):
    return LANDMARK_PROMPTS.get(name, name.replace("_", " "))


# ------------------------------------------------------------- keyboard ----
# Kept as small module-level functions so the tests can replace them.
def wait_enter(prompt):
    return input(prompt)


def read_keys():
    """Keys typed IN THIS CONSOLE since the last call (Windows), lower-case.

    msvcrt reads this console's own input buffer, so keys pressed while another window
    has focus never arrive here (unlike a global key-state check)."""
    if sys.platform != "win32":
        return ""
    import msvcrt
    keys = ""
    while msvcrt.kbhit():
        keys += msvcrt.getwch()
    return keys.lower()


# ------------------------------------------------------------- helpers ----
def load_tip(path):
    d = io.load_json(path)
    return np.asarray(d["tip_body_mm"], float), d


def pointer_tip(cfg, pointer_id, tip_file=None):
    """Pointer tip in its body frame (mm), and the file it came from (None = config.yaml).

    Order: tip_file (--tip), registration.pointer_tip_mm, the pointer tool's tip_file."""
    tip = cfg["registration"].get("pointer_tip_mm")
    if tip_file is None and tip is not None:
        return np.asarray(tip, float), None
    tool = io.pointer_tool(cfg, pointer_id) or io.pointer_tool(cfg)
    path = tip_file or tool.get("tip_file") or default_tip_file(cfg)
    if not os.path.exists(path):
        raise SystemExit(f"No tip calibration at {path}. Set registration.pointer_tip_mm in config.yaml, or run: "
                         f"python pivot_calibrate.py --name {tool.get('name', 'pointer')} "
                         f"--from-motive  (tip = a marker / the body origin) or --live 20 (pivoting)")
    tip, d = load_tip(path)
    if d.get("rb_id") not in (None, pointer_id):
        raise SystemExit(f"{path} is the tip of rigid body {d['rb_id']}, but the pointer is {pointer_id}.")
    return tip, os.path.abspath(path)


def points_in_glasses(rows_or_tracks, glasses_id, pointer_id, tip_body):
    tracks = rows_or_tracks if isinstance(rows_or_tracks, dict) else io.rows_to_tracks(rows_or_tracks)
    if glasses_id not in tracks or pointer_id not in tracks:
        return np.zeros((0, 3))
    _, pts = io.tip_in_body_frame(tracks[glasses_id], tracks[pointer_id], tip_body)
    return pts


def probe_radius(cfg, sess=None):
    """Pointer ball radius in mm (0 = sharp tip), in this order:
      1. the radius recorded in the session (sessions from now on store it),
      2. registration.probe_radius in config.yaml, if set (an explicit override),
      3. pointer_tools: the tool whose Streaming ID matches the session's pointer (old sessions),
         or else the tool rigid_bodies: pointer: names."""
    if sess and sess.get("probe_radius_mm") is not None:
        return float(sess["probe_radius_mm"])
    r = cfg["registration"].get("probe_radius")
    if r is not None:
        return float(r)
    tool = io.pointer_tool(cfg, sess.get("pointer_id")) if sess else {}
    if sess and not tool:
        print(f"WARNING: no pointer_tools entry has Streaming ID {sess.get('pointer_id')} (this session's "
              "pointer); using the configured pointer's probe radius.")
    tool = tool or io.pointer_tool(cfg)
    return float(tool.get("probe_radius_mm") or 0.0)


def default_tip_file(cfg):
    """The configured pointer tool's tip file, else calib/pointer_tip.json."""
    t = io.pointer_tool(cfg).get("tip_file")
    return t or os.path.join(io.cfg_path(cfg, "calib_dir"), "pointer_tip.json")


def check_pointer_body(live, pid, tool, tip_info=None):
    """Check Motive's body pid against the configured pointer tool. Warns on a wrong name, or (for a
    tool whose tip is the body origin) no marker at the origin. Stops if the tip file was made from a
    different marker layout (body re-created or pivot moved since), because the tip would be wrong."""
    from natnet_live import request_rigid_body_descriptions
    try:
        bodies = request_rigid_body_descriptions(live)
    except (SystemExit, Exception) as e:          # a check only: never stop collect
        print(f"  (could not read Motive's rigid body definitions, skipping the pointer check: {e})")
        return
    b = bodies.get(pid)
    if b is None:
        print(f"WARNING: Motive has no rigid body with Streaming ID {pid}.")
        return
    want = tool.get("motive_name")
    if want and b["name"] != want:
        print(f"WARNING: Streaming ID {pid} is '{b['name']}' in Motive, but config.yaml expects "
              f"'{want}' for the {tool.get('name', 'pointer')}.")
    now = np.array(b["markers_m"]) * 1000.0
    saved = (tip_info or {}).get("markers_body_mm")
    if saved is not None:
        saved = np.asarray(saved, float)
        if saved.shape != now.shape or np.abs(saved - now).max() > 1.0:
            nm = tool.get("name", "pointer")
            raise SystemExit(f"'{b['name']}' in Motive no longer matches the marker layout its tip file was "
                             f"made from (body re-created, or its pivot moved). Re-run: "
                             f"python pivot_calibrate.py --name {nm} --from-motive")
    if tool.get("tip_at_origin"):
        d = np.linalg.norm(now, axis=1)
        if d.size and d.min() > 1.0:
            print(f"WARNING: no marker of '{b['name']}' is at its origin (nearest {d.min():.1f} mm). The "
                  "tip is taken as the origin: set the pivot on the tip marker in Motive.")
        elif d.size:
            print(f"  {tool.get('name', 'pointer')} '{b['name']}': tip marker is at the origin "
                  f"({d.min():.2f} mm), {len(d)} markers.")


def load_mesh_inputs(cfg):
    lm_path, mesh_path = io.cfg_path(cfg, "landmarks"), io.cfg_path(cfg, "skin_mesh")
    if not os.path.exists(lm_path) or not os.path.exists(mesh_path):
        raise SystemExit(f"Missing {lm_path} or {mesh_path}. Run: python landmarks.py")
    mesh_lms, _ = load_landmarks(lm_path)
    skin = trimesh.load(mesh_path, process=False)
    return mesh_lms, skin, lm_path, mesh_path


# ---------------------------------------------------------------- solve ----
def solve_session(session_dir, cfg, out_path=None, force=False, tip_file=None, skip=()):
    """Replay: rebuild touched points + trace from the session's CSVs, then register."""
    touched, trace_ds, sess = load_session(session_dir, cfg, tip_file, skip)
    mesh_lms, skin, lm_path, mesh_path = load_mesh_inputs(cfg)
    return finish_registration(touched, trace_ds, mesh_lms, skin, cfg, sess, session_dir,
                               out_path, force, lm_path, mesh_path, skip)


def load_session(session_dir, cfg, tip_file=None, skip=()):
    """Touched landmarks and thinned trace (glasses frame, mm) from a session's CSVs."""
    sess = io.load_json(os.path.join(session_dir, "session.json"))
    rc = cfg["registration"]
    gid, pid = sess["glasses_id"], sess["pointer_id"]
    cfg_pid = io.rb_id(cfg, "pointer")
    if pid != cfg_pid:
        print(f"WARNING: this session was recorded with rigid body {pid} as the pointer, not the stick "
              f"({cfg_pid}). probe_radius {probe_radius(cfg):g} mm in config.yaml may be wrong for it.")
    if tip_file:
        tip, _ = load_tip(tip_file)
    else:
        tip = np.asarray(sess["tip_body_mm"], float)

    touched = {}
    print(f"Session {session_dir}")
    print("Landmark captures (glasses frame):")
    for name, fname in sess["landmarks"].items():
        if name in skip:
            print(f"  {name:13s} skipped (--skip)")
            continue
        pts = points_in_glasses(io.load_csv(os.path.join(session_dir, fname)), gid, pid, tip)
        p, motion, ok, why = reg.capture_point(pts, rc["max_capture_motion_mm"])
        print(f"  {name:13s} {len(pts):4d} frames, motion {motion:.2f} mm  {'ok' if ok else 'REJECTED: ' + why}")
        if ok:
            touched[name] = p

    trace = []
    for fname in sess.get("trace", []):
        trace.append(points_in_glasses(io.load_csv(os.path.join(session_dir, fname)), gid, pid, tip))
    trace = np.vstack(trace) if trace else np.zeros((0, 3))
    trace_ds = reg.downsample(trace, rc["trace_spacing_mm"])
    print(f"Trace: {len(trace)} samples -> {len(trace_ds)} points after {rc['trace_spacing_mm']:g} mm thinning")
    return touched, trace_ds, sess


def quality_checks(res, rc):
    """Checks on the FINAL result (after ICP), not just the landmark fit.

    Returns a list of (name, value, limit, ok, message). A result is saved only if all pass
    (or with --force). Limits come from config.yaml `registration` (defaults below).
    """
    lm = res["landmark_fit"]
    lo, hi = rc.get("scale_limits", [0.97, 1.03])
    lm_max = rc.get("final_landmark_max_mm", 10.0)
    rot_max = rc.get("max_icp_rotation_deg", 5.0)
    rms_max = rc.get("max_icp_rms_mm", 2.0)
    out = [("landmark_scale", lm["s"], [lo, hi], lo <= lm["s"] <= hi,
            f"landmark-fit scale {lm['s']:.4f} outside {lo:g} to {hi:g}"),
           ("final_scale", res["s"], [lo, hi], lo <= res["s"] <= hi,
            f"final scale {res['s']:.4f} outside {lo:g} to {hi:g}"),
           ("landmarks_flagged", lm["flagged"], [], not lm["flagged"],
            f"flagged landmarks {lm['flagged']}: re-collect them")]
    for n, r in res["final_landmark_residuals_mm"].items():
        w = lm["weights"].get(n, 1.0)
        if w <= 0:
            continue
        limit = lm_max if w >= 1 else 2 * lm_max      # down-weighted (approximate) landmarks get 2x
        out.append((f"final_residual_{n}", r, limit, r <= limit,
                    f"{n} is {r:.1f} mm from its mesh landmark after the surface fit (limit {limit:g})"))
    icp = res["icp"]
    if icp:
        ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(res["R"] @ lm["R"].T).as_rotvec())))
        out.append(("icp_rotation_deg", ang, rot_max, ang <= rot_max,
                    f"the surface fit rotated {ang:.1f} deg away from the landmark fit (limit {rot_max:g}): "
                    "traced surface and landmarks disagree"))
        out.append(("icp_rms_mm", icp["rms_mm"], rms_max, icp["rms_mm"] <= rms_max,
                    f"surface RMS {icp['rms_mm']:.2f} mm (limit {rms_max:g}): the trace doesn't match the mesh shape"))
    return out


def finish_registration(touched, trace, mesh_lms, skin, cfg, sess, session_dir, out_path, force,
                        lm_path, mesh_path, skip=()):
    rc = cfg["registration"]
    names = [n for n in rc["landmark_order"] if n not in skip]
    weights = rc.get("landmark_weights") or {}
    res = reg.register(touched, trace, mesh_lms, skin, names=names,
                       with_scale=rc.get("fit_scale", True), flag_mm=rc["landmark_flag_mm"],
                       icp_iterations=rc["icp_iterations"], max_dist_mm=rc["icp_max_dist_mm"],
                       anchor_weight=rc.get("landmark_anchor_weight", 0.5), weights=weights,
                       probe_radius=probe_radius(cfg, sess))
    lm = res["landmark_fit"]
    if res["probe_radius_mm"] > 0:
        print(f"\nBall probe: radius {res['probe_radius_mm']:g} mm. Recorded points are ball centers, fitted "
              f"to the skin offset outward by {res['probe_radius_mm']:g} mm x scale.")
    lo, hi = rc.get("scale_limits", [0.97, 1.03])
    scale_ok = lo <= lm["s"] <= hi

    print(f"\n1) Landmark fit (Umeyama {'similarity' if rc.get('fit_scale', True) else 'rigid'}), "
          f"{len(lm['names'])} landmarks:")
    print(f"   scale {lm['s']:.4f}  (mesh size / real head size; allowed {lo:g} to {hi:g}), "
          f"weighted RMS {lm['rms_mm']:.2f} mm")
    for n in lm["names"]:
        loo = lm["loo_residuals_mm"].get(n)
        wt = lm["weights"][n]
        print(f"   {n:13s} residual {lm['residuals_mm'][n]:6.2f} mm"
              + (f"   [weight {wt:g}]" if wt != 1 else "")
              + (f"   (fit without it: {loo:6.2f} mm)" if loo is not None else "")
              + ("   <-- FLAGGED" if n in lm["flagged"] else ""))
    for a, b, rms2 in lm["swaps"]:
        print(f"   !! {a} and {b} look SWAPPED (fit RMS would drop to {rms2:.2f} mm if exchanged)")
    missing = [n for n in names if n not in touched] + list(skip)
    if missing:
        print(f"   (not used: {missing})")

    icp = res["icp"]
    if icp:
        print(f"\n2) Point-to-plane ICP: {icp['n_inliers']} of {icp['n_points']} traced points used, "
              f"{icp['iterations']} iterations")
        print(f"   surface RMS {icp['rms_mm']:.2f} mm (all points {icp['rms_all_mm']:.2f} mm), "
              f"mean signed distance {icp['mean_signed_mm']:+.2f} mm (+ = outside the "
              f"{'ball-center surface' if res['probe_radius_mm'] > 0 else 'skin mesh'})")
    elif rc["icp_iterations"] <= 0:
        print("\n2) ICP skipped (icp_iterations is 0 in config.yaml); using the landmark fit only.")
        print("   !! WARNING: ICP off: trace not checked against landmarks, "
              "a 12-05 style bad session would be saved.")
    else:
        print("\n2) ICP skipped (fewer than 10 traced points); using the landmark fit only.")

    T = io.similarity_matrix(res["s"], res["R"], res["t"])
    ang = np.degrees(np.linalg.norm(Rotation.from_matrix(res["R"] @ lm["R"].T).as_rotvec()))
    print(f"\nFinal: scale {res['s']:.4f}; ICP moved the landmark solution by {ang:.2f} deg")
    for n, r in res["final_landmark_residuals_mm"].items():
        print(f"   {n:13s} final residual {r:6.2f} mm")
    with np.printoptions(precision=4, suppress=True):
        print(f"T_mesh_glasses (p_mesh = T @ [p_glasses, 1], mm):\n{T}")

    if not scale_ok:
        print(f"\n!! SCALE {lm['s']:.4f} is outside {lo:g} to {hi:g}: the head mesh is "
              f"{abs(lm['s'] - 1) * 100:.0f} % {'larger' if lm['s'] > 1 else 'smaller'} than the measured head.")
        print("   The skull fit's scale is probably wrong. Fix it in fit_skull.py (the ID-card scale "
              "step) and re-export the mesh, rather than letting registration correct it.")
    checks = quality_checks(res, rc)
    reasons = [msg for _, _, _, ok, msg in checks if not ok]
    final_scale_ok = lo <= res["s"] <= hi
    print("\nChecks on the final result:")
    for name, value, limit, ok, _ in checks:
        v = f"{value:.4g}" if isinstance(value, float) else str(value)
        print(f"   {'ok  ' if ok else 'FAIL'} {name:28s} {v:>10s}   limit {limit}")
    res["checks"] = checks
    res["saved"] = False
    if reasons and not force:
        print("\nNOT SAVED:\n   - " + "\n   - ".join(reasons))
        print("   Run 'register_mocap.py check <session>' to see the traced points on the mesh. "
              "--force saves anyway (not recommended).")
        return res
    data = {
        "T_mesh_glasses": T.round(6).tolist(),
        "scale": round(res["s"], 6),
        "R": res["R"].round(8).tolist(),
        "t_mm": res["t"].round(4).tolist(),
        "usage": "p_mesh_mm = T_mesh_glasses @ [p_glasses_mm, 1]; p_glasses = glasses rigid-body frame "
                 "(Motive, mm); p_mesh = safe_skull_boundary.stl frame. scale > 1: mesh larger than the head.",
        "landmark_rms_mm": round(lm["rms_mm"], 4),
        "landmark_residuals_mm": {k: round(v, 3) for k, v in lm["residuals_mm"].items()},
        "final_landmark_residuals_mm": {k: round(v, 3) for k, v in res["final_landmark_residuals_mm"].items()},
        "flagged_landmarks": lm["flagged"],
        "landmark_weights": lm["weights"],
        "probe_radius_mm": res["probe_radius_mm"],
        "landmark_scale": round(lm["s"], 6),
        "scale_ok": bool(scale_ok and final_scale_ok),
        "landmark_scale_ok": bool(scale_ok), "final_scale_ok": bool(final_scale_ok), "scale_limits": [lo, hi],
        "checks": {name: {"value": round(float(value), 4) if np.isscalar(value) and not isinstance(value, str)
                          else value, "limit": limit, "ok": bool(ok)} for name, value, limit, ok, _ in checks},
        "failed_checks": reasons,
        "forced": bool(reasons),
        "icp_rms_mm": round(icp["rms_mm"], 4) if icp else None,
        "icp_points_used": icp["n_inliers"] if icp else 0,
        "icp_points_total": icp["n_points"] if icp else 0,
        "glasses_id": sess.get("glasses_id"), "pointer_id": sess.get("pointer_id"),
        "session": os.path.abspath(session_dir) if session_dir else None,
        "mesh_landmarks": lm_path, "skin_mesh": mesh_path,
        "timestamp": io.timestamp(),
    }
    out_path = out_path or os.path.join(io.cfg_path(cfg, "calib_dir"), "T_mesh_glasses.json")
    io.save_json(out_path, data)
    if session_dir:
        io.save_json(os.path.join(session_dir, "T_mesh_glasses.json"), data)
    res["saved"] = True
    print(f"\nSaved {out_path}" + ("  (FORCED despite the warnings above)" if reasons else ""))
    return res


# -------------------------------------------------------------- collect ----
def capture_landmark(live, name, gid, pid, tip, rc):
    """Prompt, record capture_seconds, check stillness. Repeats until OK or skipped."""
    while True:
        ans = wait_enter(f"\nTouch {landmark_prompt(name)} with the stick tip, hold still, "
                         f"press Enter  (s + Enter = skip): ").strip().lower()
        if ans == "s":
            return None, None
        rows = live.record(rc["capture_seconds"])
        pts = points_in_glasses(rows, gid, pid, tip)
        p, motion, ok, why = reg.capture_point(pts, rc["max_capture_motion_mm"])
        if ok:
            print(f"  recorded {name}: {np.round(p, 1)} mm (glasses frame), {len(pts)} frames, "
                  f"motion {motion:.2f} mm")
            return p, rows
        print(f"  REJECTED ({why}). Try again.")


class TraceCounter:
    """Running count of traced points after the same thinning that 'solve' uses."""

    def __init__(self, gid, pid, tip, spacing):
        self.gid, self.pid, self.tip, self.spacing = gid, pid, tip, spacing
        self.points = np.zeros((0, 3))

    def add(self, rows):
        pts = points_in_glasses(rows, self.gid, self.pid, self.tip)
        if len(pts):
            self.points = reg.downsample(np.vstack([self.points, pts]), self.spacing)
        return len(self.points)


def record_trace(live, gid, pid, tip, rc):
    """SPACE toggles recording, Q finishes. Keys are read from THIS console only, so a key
    pressed in another window can't record points. Returns a list of row-lists (segments)."""
    target = rc.get("min_trace_points", 1000)
    counter = TraceCounter(gid, pid, tip, rc["trace_spacing_mm"])
    print("\nTRACE: slide the stick's tip ball over VISIBLE SKIN ONLY: the forehead below the hairline, both temples, "
          "around and behind both ears, both cheekbones, and the back of the neck below the hairline.")
    print("Do NOT trace over hair: the ball rests on the hair a few mm above the skin and skews the fit.")
    print(f"Aim for at least {target} points (counted after {rc['trace_spacing_mm']:g} mm thinning).")
    segments = []
    if sys.platform != "win32":   # no console key reading: Enter toggles instead
        while True:
            ans = wait_enter(f"[{len(counter.points)} points] Enter = start recording, q + Enter = finish: ")
            if ans.strip().lower() == "q":
                if len(counter.points) >= target or wait_enter(
                        f"Only {len(counter.points)} points (recommend {target}+). Finish anyway? y/N ").lower().startswith("y"):
                    return segments
                continue
            live.start_recording()
            wait_enter("recording... Enter = pause ")
            rows = live.stop_recording()
            segments.append(rows)
            counter.add(rows)

    print("Keep THIS window focused: press SPACE to start / pause recording, Q to finish.")
    seg, warned, last = None, False, 0.0
    while True:
        for k in read_keys():
            if k == " ":
                if seg is None:
                    live.start_recording()
                    seg = []
                    print("  RECORDING (SPACE = pause)")
                else:
                    seg += live.stop_recording()
                    segments.append(seg)
                    n = counter.add(seg)
                    seg = None
                    print(f"\n  paused: {n} points so far" + ("" if n >= target else f" (recommend {target}+)"))
            elif k == "q":
                if seg is not None:
                    seg += live.stop_recording()
                    segments.append(seg)
                    counter.add(seg)
                    seg = None
                n = len(counter.points)
                if n < target and not warned:
                    print(f"\n  Only {n} points; at least {target} are recommended for a reliable fit. "
                          f"Press SPACE to keep tracing, or Q again to finish anyway.")
                    warned = True
                    continue
                print(f"\n  Trace finished: {n} points.")
                return segments
        if seg is not None and time.perf_counter() - last > 0.5:
            chunk = live.take_recording()      # keeps recording; count as we go
            seg += chunk
            n = counter.add(chunk)
            print(f"\r  recording... {n} points" + ("" if n >= target else f" / {target} recommended"),
                  end="", flush=True)
            last = time.perf_counter()
        time.sleep(0.02)


def collect(cfg, args):
    from natnet_live import LiveMocap
    rc, n = cfg["registration"], cfg["natnet"]
    gid, pid = io.rb_id(cfg, "glasses", args.glasses_id), io.rb_id(cfg, "pointer", args.pointer_id)
    tool = io.pointer_tool(cfg, pid) or io.pointer_tool(cfg)
    tip, tip_file = pointer_tip(cfg, pid, args.tip)
    layout_file = tip_file or tool.get("tip_file")      # marker layout for check_pointer_body
    tip_info = load_tip(layout_file)[1] if layout_file and os.path.exists(layout_file) else None
    r = cfg["registration"].get("probe_radius")
    r = float(r) if r is not None else float(tool.get("probe_radius_mm") or 0.0)
    print(f"Pointer: {tool.get('name', 'pointer')} (Streaming ID {pid}), tip {np.round(tip, 2)} mm in its "
          f"body frame ({os.path.basename(tip_file or 'config.yaml')}), probe radius {r:g} mm")
    mesh_lms, skin, lm_path, mesh_path = load_mesh_inputs(cfg)

    session_dir = os.path.join(io.cfg_path(cfg, "sessions_dir"), time.strftime("reg_%Y%m%d_%H%M%S"))
    os.makedirs(session_dir, exist_ok=True)
    sess = {"glasses_id": gid, "pointer_id": pid, "pointer_name": tool.get("name"),
            "probe_radius_mm": r, "tip_body_mm": tip.tolist(),
            "pointer_tip_file": tip_file, "created": io.timestamp(),
            "landmarks": {}, "trace": []}

    live = LiveMocap(n["server"], n["client"], n.get("multicast", False)).start()
    try:
        missing = live.wait_for_bodies([gid, pid])
        if missing:
            raise SystemExit(f"Rigid body ID(s) {missing} not tracked. Check Motive and config.yaml.")
        check_pointer_body(live, pid, tool, tip_info)
        print(f"Tracking glasses {gid} and pointer {pid}. Session folder: {session_dir}")
        print(SIDE_NOTE)
        touched = {}
        for name in [n for n in rc["landmark_order"] if n not in args.skip]:
            p, rows = capture_landmark(live, name, gid, pid, tip, rc)
            if p is None:
                print(f"  skipped {name}")
                continue
            fname = f"landmark_{name}.csv"
            io.write_rows_csv(os.path.join(session_dir, fname), rows)
            sess["landmarks"][name] = fname
            touched[name] = p
            io.save_json(os.path.join(session_dir, "session.json"), sess)

        if not args.no_trace:
            for k, rows in enumerate(record_trace(live, gid, pid, tip, rc)):
                fname = f"trace_{k + 1:02d}.csv"
                io.write_rows_csv(os.path.join(session_dir, fname), rows)
                sess["trace"].append(fname)
        io.save_json(os.path.join(session_dir, "session.json"), sess)
    finally:
        live.stop()

    print(f"\nSaved session {session_dir}. Solving (same as: python register_mocap.py solve {session_dir})")
    return solve_session(session_dir, cfg, args.out, args.force, None, args.skip)


# --------------------------------------------------------------- verify ----
def verify(cfg, args):
    rc = cfg["registration"]
    T_path = args.transform or os.path.join(io.cfg_path(cfg, "calib_dir"), "T_mesh_glasses.json")
    Td = io.load_json(T_path)
    T = np.asarray(Td["T_mesh_glasses"], float)
    gid = io.rb_id(cfg, "glasses", args.glasses_id)
    if Td.get("glasses_id") != gid:
        raise SystemExit(f"{T_path} was made with the old rigid body IDs (glasses {Td.get('glasses_id')}, "
                         f"now {gid}). Redo the registration: python register_mocap.py collect")
    pid = io.rb_id(cfg, "pointer", args.pointer_id)
    tool = io.pointer_tool(cfg, pid) or io.pointer_tool(cfg)
    tip, _ = pointer_tip(cfg, pid, args.tip)
    mesh_lms, skin, _, _ = load_mesh_inputs(cfg)
    if args.landmark not in mesh_lms:
        raise SystemExit(f"Unknown landmark {args.landmark}; have {sorted(mesh_lms)}")

    if args.csv:
        pts = points_in_glasses(io.load_csv(args.csv), gid, pid, tip)
    else:
        from natnet_live import LiveMocap
        n = cfg["natnet"]
        live = LiveMocap(n["server"], n["client"], n.get("multicast", False)).start()
        try:
            missing = live.wait_for_bodies([gid, pid])
            if missing:
                raise SystemExit(f"Rigid body ID(s) {missing} not tracked.")
            while True:
                print(SIDE_NOTE)
                wait_enter(f"Touch {landmark_prompt(args.landmark)} with the stick tip, hold still, press Enter: ")
                rows = live.record(rc["capture_seconds"])
                pts = points_in_glasses(rows, gid, pid, tip)
                p, motion, ok, why = reg.capture_point(pts, rc["max_capture_motion_mm"])
                if ok:
                    break
                print(f"  REJECTED ({why}). Try again.")
        finally:
            live.stop()
        path = os.path.join(io.cfg_path(cfg, "sessions_dir"),
                            time.strftime(f"verify_{args.landmark}_%Y%m%d_%H%M%S.csv"))
        io.write_rows_csv(path, rows)
        print(f"Raw recording saved: {path}")

    p, motion, ok, why = reg.capture_point(pts, rc["max_capture_motion_mm"])
    if p is None:
        raise SystemExit(f"Capture unusable: {why}")
    if not ok:
        print(f"WARNING: {why}")
    q = io.apply_T(T, p)
    # The pointer used now may differ from the one used to register (T doesn't depend on it).
    r = cfg["registration"].get("probe_radius")
    r = float(r) if r is not None else float(tool.get("probe_radius_mm") or 0.0)
    print(f"Pointer: {tool.get('name', 'pointer')} (Streaming ID {pid}), probe radius {r:g} mm")
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    off = s * r                                   # ball radius in the mesh frame
    target = reg.offset_landmarks({args.landmark: mesh_lms[args.landmark]}, skin, off)[args.landmark]
    err = float(np.linalg.norm(q - target))
    _, dist, _ = trimesh.proximity.ProximityQuery(skin).on_surface(q[None])
    gap = float(dist[0]) - off                    # 0 = ball surface resting on the skin
    what = "ball center" if r > 0 else "tip"
    print(f"\nVerify {args.landmark}: {what} mapped to the mesh at {np.round(q, 2)} mm")
    print(f"  error to the expected {what} position at the landmark: {err:.2f} mm")
    if r > 0:
        print(f"  ball center to skin: {dist[0]:.2f} mm; minus the {off:.2f} mm radius -> gap {gap:+.2f} mm "
              f"(0 = ball resting on the skin, + = off the skin, - = pressed in)")
    else:
        print(f"  distance to the skin surface: {dist[0]:.2f} mm")
    return err, gap


# ---------------------------------------------------------------- check ----
def check_session(session_dir, cfg, tip_file=None, skip=()):
    """PNG views of the traced points on the mesh, for the landmark-only solution and for the
    full (landmarks + ICP) solution. Writes <session>/check/*.png; never saves a transform."""
    import reg_plot
    rc = cfg["registration"]
    touched, trace, sess = load_session(session_dir, cfg, tip_file, skip)
    mesh_lms, skin, _, _ = load_mesh_inputs(cfg)
    names = [n for n in rc["landmark_order"] if n not in skip and n in touched]
    r = probe_radius(cfg, sess)
    print(f"Probe radius {r:g} mm")
    res = reg.register(touched, trace, mesh_lms, skin, names=names,
                       with_scale=rc.get("fit_scale", True), flag_mm=rc["landmark_flag_mm"],
                       icp_iterations=rc["icp_iterations"], max_dist_mm=rc["icp_max_dist_mm"],
                       anchor_weight=rc.get("landmark_anchor_weight", 0.5),
                       weights=rc.get("landmark_weights") or {}, probe_radius=r)
    lm = res["landmark_fit"]
    out_dir = os.path.join(session_dir, "check")
    os.makedirs(out_dir, exist_ok=True)
    summaries = {}
    for key, label, (s, R, t) in (("landmark_only", "Landmark-only solution", (lm["s"], lm["R"], lm["t"])),
                                  ("final", "Final solution (landmarks + ICP)", (res["s"], res["R"], res["t"]))):
        paths, summ = reg_plot.check_images(os.path.join(out_dir, key), label, s, R, t, touched, trace,
                                            skin, mesh_lms, r, names)
        summaries[key] = summ
        print(f"\n{label}: scale {s:.4f}; traced points: median signed distance {summ['median_signed_mm']:+.2f} mm, "
              f"RMS(|d|<10 mm) {summ['rms_within_10mm']:.2f} mm, {summ['pct_beyond_10mm']:.0f}% beyond 10 mm")
        print("   landmark errors: " + ", ".join(f"{n} {e:.1f}" for n, e in summ["landmark_errors_mm"].items()))
        for p in paths:
            print(f"   {p}")
    checks = quality_checks(res, rc)
    failed = [msg for _, _, _, ok, msg in checks if not ok]
    print("\nWould 'solve' save this? " + ("yes" if not failed else "NO:\n   - " + "\n   - ".join(failed)))
    return res, summaries


# ------------------------------------------------------------------ main ---
def main(argv=None):
    ap = argparse.ArgumentParser(description="Register head mesh to the glasses rigid body")
    ap.add_argument("--config", default=io.DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="live: touch landmarks, trace skin, solve")
    c.add_argument("--no-trace", action="store_true", help="landmarks only")
    s = sub.add_parser("solve", help="replay: solve from a recorded session folder")
    s.add_argument("session_dir")
    k = sub.add_parser("check", help="replay: draw the traced points on the mesh (PNGs); never saves a transform")
    k.add_argument("session_dir")
    k.add_argument("--tip", help="stick tip JSON (default: the tip stored in the session)")
    k.add_argument("--skip", action="append", default=[], metavar="LANDMARK")
    v = sub.add_parser("verify", help="touch one landmark again and report the error")
    v.add_argument("--landmark", required=True)
    v.add_argument("--csv", help="use a recorded CSV instead of live data")
    v.add_argument("--transform", help="T_mesh_glasses.json (default calib/)")
    for p in (c, s, v):
        p.add_argument("--tip", help="pointer tip JSON (default: pointer_tip_mm in config.yaml; "
                                     "solve defaults to the tip stored in the session)")
    for p in (c, v):
        p.add_argument("--glasses-id", type=int)
        p.add_argument("--pointer-id", type=int)
    for p in (c, s):
        p.add_argument("--out", help="output JSON (default calib/T_mesh_glasses.json)")
        p.add_argument("--force", action="store_true",
                       help="save even if landmarks are flagged or the scale is outside scale_limits")
        p.add_argument("--skip", action="append", default=[], metavar="LANDMARK",
                       help="leave a landmark out entirely (repeatable), e.g. --skip chin")
    args = ap.parse_args(argv)
    cfg = io.load_config(args.config)

    if args.cmd == "collect":
        return collect(cfg, args)
    if args.cmd == "solve":
        return solve_session(args.session_dir, cfg, args.out, args.force, args.tip, args.skip)
    if args.cmd == "check":
        return check_session(args.session_dir, cfg, args.tip, args.skip)
    return verify(cfg, args)


if __name__ == "__main__":
    main()
