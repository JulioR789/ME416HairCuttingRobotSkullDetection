"""Pivot-calibrate a tool tip (pointer tip, Flowbee spacer rim point, ...).

Put the tip in a small fixed dimple, then rotate the rigid body around it in a
cone (tilt about 30-45 deg in every direction) while it is recorded.

Usage (from this folder, Anaconda python):
  python pivot_calibrate.py --name pointer --csv logs\\mocap_20261201_120000.csv
  python pivot_calibrate.py --name pointer --live 20          # record 20 s from Motive, then solve
  python pivot_calibrate.py --name flowbee --id 7 --live 20   # ID not in config.yaml yet

Writes calib\\<name>_tip.json. In --live mode the raw recording is also saved to
logs\\pivot_<name>_<time>.csv so it can be re-solved later with --csv.
"""
import argparse
import os
import time

import numpy as np

import mocap_io as io
from pivot import calibrate


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pivot calibration of a rigid-body tool tip")
    ap.add_argument("--name", required=True, help="tool name, e.g. pointer or flowbee (also the config.yaml key)")
    ap.add_argument("--id", type=int, help="rigid body ID (default: rigid_bodies.<name> in config.yaml)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="CSV recorded by mocap_logger.py")
    src.add_argument("--live", type=float, metavar="SECONDS", help="record this many seconds from Motive")
    src.add_argument("--from-motive", action="store_true",
                     help="no pivoting: the tip is the center of one of this body's markers, read from "
                          "Motive's rigid body definition (default: the marker farthest from its origin)")
    ap.add_argument("--marker", type=int, metavar="N",
                    help="with --from-motive: use marker N (1-based, as printed) instead of the farthest")
    ap.add_argument("--config", default=io.DEFAULT_CONFIG)
    ap.add_argument("--out", help="output JSON (default calib/<name>_tip.json)")
    args = ap.parse_args(argv)

    cfg = io.load_config(args.config)
    rid = io.rb_id(cfg, args.name, args.id)

    if args.from_motive:
        return tip_from_motive(cfg, args, rid)

    if args.live:
        from natnet_live import LiveMocap
        n = cfg["natnet"]
        live = LiveMocap(n["server"], n["client"], n.get("multicast", False)).start()
        try:
            if live.wait_for_bodies([rid]):
                raise SystemExit(f"Rigid body {rid} is not tracked. Check it is enabled in Motive.")
            input(f"Put the {args.name} tip in the pivot dimple, then press Enter and start rotating...")
            print(f"Recording {args.live:g} s: rotate in a cone, keep the tip still...")
            rows = live.record(args.live)
        finally:
            live.stop()
        source = os.path.join(io.cfg_path(cfg, "logs_dir"),
                              time.strftime(f"pivot_{args.name}_%Y%m%d_%H%M%S.csv"))
        io.write_rows_csv(source, rows)
        print(f"Raw recording saved: {source}")
        tracks = io.rows_to_tracks(rows)
    else:
        source = args.csv
        tracks = io.load_csv(source)

    track = io.get_track(tracks, rid, args.name)
    p = cfg.get("pivot", {})
    result, resid, frames = calibrate(track, p.get("min_spread_deg", 30), p.get("min_second_axis_deg", 15),
                                      p.get("outlier_mm", 2.0))
    result.update({"name": args.name, "source_csv": os.path.abspath(source), "timestamp": io.timestamp(),
                   "frame": "Motive rigid-body frame of this body (recalibrate if the body is re-created "
                            "or its pivot is moved in Motive)"})

    print(f"\nPivot calibration of '{args.name}' (rigid body {rid})")
    print(f"  frames: {result['frames_total']} total, {result['frames_valid']} tracking-valid, "
          f"{result['frames_used']} used after outlier rejection")
    print(f"  tip in body frame [mm]:    {np.round(result['tip_body_mm'], 3)}  (length {result['tip_length_mm']:.3f})")
    print(f"  pivot in world frame [mm]: {np.round(result['pivot_world_mm'], 3)}")
    print(f"  residual RMS {result['rms_mm']:.3f} mm, max {result['max_residual_mm']:.3f} mm")
    print(f"  per-frame residual percentiles [mm] 50/90/99: "
          f"{np.percentile(resid, 50):.3f} / {np.percentile(resid, 90):.3f} / {np.percentile(resid, 99):.3f}")
    print(f"  rotation spread {result['rotation_spread_deg']:.1f} deg; "
          f"axis std devs {result['rotation_axis_sd_deg']} deg")
    for w in result["warnings"]:
        print(f"  WARNING: {w}")

    out = args.out or os.path.join(io.cfg_path(cfg, "calib_dir"), f"{args.name}_tip.json")
    io.save_json(out, result)
    resid_csv = os.path.splitext(out)[0] + "_residuals.csv"
    np.savetxt(resid_csv, np.column_stack([frames, resid]), delimiter=",", fmt=["%d", "%.4f"],
               header="frame,residual_mm", comments="")
    print(f"Saved {out}\n  and per-frame residuals {resid_csv}")
    return result


ORIGIN_TOL_MM = 2.0   # a marker this close to the origin means Motive's pivot was put on it


def tip_from_marker_layout(markers_mm):
    """Index and offset of the marker farthest from the rigid body origin."""
    m = np.asarray(markers_mm, float)
    d = np.linalg.norm(m, axis=1)
    i = int(np.argmax(d))
    return i, m[i], d


def tip_from_motive(cfg, args, rid):
    from natnet_live import LiveMocap, request_rigid_body_descriptions
    n = cfg["natnet"]
    live = LiveMocap(n["server"], n["client"], n.get("multicast", False)).start()
    try:
        bodies = request_rigid_body_descriptions(live)
    finally:
        live.stop()
    if rid not in bodies:
        raise SystemExit(f"Rigid body {rid} is not in Motive's definitions; Motive has "
                         + ", ".join(f"{k} ({v['name']})" for k, v in sorted(bodies.items())))
    body = bodies[rid]
    markers = np.array(body["markers_m"]) * 1000.0
    if len(markers) == 0:
        raise SystemExit(f"Rigid body {rid} ({body['name']}) has no markers in its definition.")
    far, _, dist = tip_from_marker_layout(markers)
    at_origin = int(np.argmin(dist)) if dist.min() < ORIGIN_TOL_MM else None
    if args.marker is not None:
        if not 1 <= args.marker <= len(markers):
            raise SystemExit(f"--marker must be 1 to {len(markers)}")
        i, how = args.marker - 1, f"chosen with --marker {args.marker}"
        tip = markers[i]
    elif at_origin is not None:
        # Motive's pivot was moved onto this marker, so the tip is the body origin.
        i, how = at_origin, (f"at the rigid body origin ({dist[at_origin]:.2f} mm away): "
                             "Motive's pivot is on the tip ball")
        tip = np.zeros(3)
    else:
        i, how = far, "farthest from the origin"
        tip = markers[i]
    print(f"Tip rule: {how}")

    print(f"\nRigid body {rid} '{body['name']}': {len(markers)} markers in Motive's definition "
          f"(rigid-body frame, offsets from its origin/pivot, mm):")
    for k, (m, d) in enumerate(zip(markers, dist)):
        print(f"  marker {k + 1}: [{m[0]:8.2f} {m[1]:8.2f} {m[2]:8.2f}]  distance {d:6.2f}"
              + ("  (farthest)" if k == far else "") + ("   <-- TIP" if k == i else ""))
    ranked = np.sort(dist)[::-1]
    if args.marker is None and len(ranked) > 1 and ranked[0] - ranked[1] < 5.0:
        print(f"  WARNING: the two farthest markers are only {ranked[0] - ranked[1]:.1f} mm apart in distance; "
              "check the tip is the marker you expect.")

    # Cross-check against any earlier pivot calibration of this tool.
    calib = io.cfg_path(cfg, "calib_dir")
    for fname in sorted(os.listdir(calib)) if os.path.isdir(calib) else []:
        if not (fname.startswith(f"{args.name}_tip") and fname.endswith(".json")):
            continue
        try:
            old = io.load_json(os.path.join(calib, fname))
            if old.get("rms_mm") is None:            # not a pivot calibration
                continue
            p = np.asarray(old["tip_body_mm"], float)
        except (KeyError, ValueError, TypeError):
            continue
        dm = np.linalg.norm(markers - p, axis=1)
        j = int(np.argmin(dm))
        print(f"  pivot result {fname} (RMS {old['rms_mm']:.2f} mm, {old.get('timestamp', '?')}): "
              f"{np.round(p, 2)} is {dm[i]:.2f} mm from the chosen marker {i + 1}; nearest marker is "
              f"{j + 1} ({dm[j]:.2f} mm)")
        if dm[j] > 10.0:
            print("    (no marker near it: Motive's pivot has probably moved since that run, "
                  "so this comparison doesn't apply)")
        elif j != i:
            print(f"  WARNING: that pivot run pivoted about marker {j + 1}, not marker {i + 1}. "
                  f"If marker {j + 1} is the tip, re-run with --marker {j + 1}.")

    out = args.out or os.path.join(calib, f"{args.name}_tip.json")

    result = {
        "rb_id": rid,
        "tip_body_mm": [round(float(v), 4) for v in tip],
        "pivot_world_mm": None,
        "tip_length_mm": round(float(np.linalg.norm(tip)), 4),
        "rms_mm": None,
        "warnings": [],
        "name": args.name,
        "source": f"Motive rigid body definition: center of marker {i + 1} of {len(markers)} "
                  f"({how}) of rigid body {rid} '{body['name']}'; no pivot calibration",
        "markers_body_mm": [[round(float(v), 4) for v in m] for m in markers],
        "timestamp": io.timestamp(),
        "frame": "Motive rigid-body frame of this body (re-read if the body is re-created or its "
                 "pivot is moved in Motive)",
    }
    io.save_json(out, result)
    print(f"Saved {out}")
    return result


if __name__ == "__main__":
    main()
