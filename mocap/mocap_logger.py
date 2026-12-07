"""Minimal OptiTrack NatNet receiver: prints rigid-body poses and logs them to CSV.

Uses OptiTrack's NatNetClient.py (NatNet SDK 4.5.1) from vendor/, via natnet_live.py.
Coordinates are logged exactly as Motive streams them (Y-up, right-handed):
  position x_m, y_m, z_m ......... metres (Motive streaming default)
  quaternion qx, qy, qz, qw ...... unitless, Motive's rigid-body orientation
  mean_marker_error_m ............ metres (mean marker residual for that body)
  motive_timestamp_s ............. seconds since Motive started
  recv_time_unix_s ............... laptop clock (Unix epoch seconds) when the frame was decoded

Usage (PowerShell, from this folder):
  python mocap_logger.py                       # all rigid bodies, 172.16.0.27 -> 172.16.2.55, unicast
  python mocap_logger.py --id 22 --seconds 30  # one body, stop after 30 s
Stop any time with Ctrl+C. The CSV goes to logs\\mocap_YYYYmmdd_HHMMSS.csv.

Per-marker data goes next to it in logs\\mocap_YYYYmmdd_HHMMSS_markers.csv: one row per
rigid-body marker per frame (marker number 1..N in Motive's definition order, visible 0/1,
position, residual mm). Needs Motive > Streaming > "Labeled Markers" on. --no-markers skips it.
Check it afterwards with:  python marker_check.py logs\\mocap_YYYYmmdd_HHMMSS.csv   (glasses by default; --id N for another body)
"""
import argparse
import csv
import os
import time

from natnet_live import COLUMNS, MARKER_COLUMNS, LiveMocap, format_marker_row, format_row

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="Log OptiTrack rigid bodies to CSV")
    ap.add_argument("--server", default="172.16.0.27", help="Motive PC IP")
    ap.add_argument("--client", default="auto",
                    help="this laptop's IP on the lab network (auto = the one that routes to --server)")
    ap.add_argument("--multicast", action="store_true", help="use multicast instead of unicast")
    ap.add_argument("--id", type=int, action="append", help="only log this rigid body ID (repeatable)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--print-every", type=int, default=12, help="print one line every N frames")
    ap.add_argument("--out", default="", help="CSV path (default logs/mocap_<time>.csv)")
    ap.add_argument("--no-markers", action="store_true",
                    help="do not write the per-marker CSV (<out>_markers.csv)")
    args = ap.parse_args()

    out = args.out or os.path.join(HERE, "logs", time.strftime("mocap_%Y%m%d_%H%M%S.csv"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    f = open(out, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(COLUMNS)

    mf = mwriter = None
    marker_out = os.path.splitext(out)[0] + "_markers.csv"
    if not args.no_markers:
        mf = open(marker_out, "w", newline="")
        mwriter = csv.writer(mf)
        mwriter.writerow(MARKER_COLUMNS)

    state = {"rows": 0, "marker_rows": 0, "last_flush": time.perf_counter()}

    def on_markers(rows):
        # Called once per frame (NatNet thread, under live.lock) with that frame's marker rows.
        for r in rows:
            if args.id and r[2] not in args.id:
                continue
            mwriter.writerow(format_marker_row(r))
            state["marker_rows"] += 1

    def on_row(row, frame_count):
        # Called by LiveMocap on the NatNet thread for every rigid body in every frame.
        recv, frame, stamp, rb_id, x, y, z, qx, qy, qz, qw, valid, err = row
        if args.id and rb_id not in args.id:
            return
        writer.writerow(format_row(row))
        state["rows"] += 1
        if args.print_every == 1 or frame_count % args.print_every == 1:
            print(f"frame {frame:>9}  t={stamp:10.3f}s  id {rb_id:>3}  "
                  f"pos[m] ({x:+.4f}, {y:+.4f}, {z:+.4f})  "
                  f"q ({qx:+.3f}, {qy:+.3f}, {qz:+.3f}, {qw:+.3f})  "
                  f"valid={valid}  err={err * 1000:.2f} mm")
        if time.perf_counter() - state["last_flush"] > 1.0:
            f.flush()
            if mf:
                mf.flush()
            state["last_flush"] = time.perf_counter()

    live = LiveMocap(args.server, args.client, args.multicast, on_row=on_row,
                     on_markers=None if args.no_markers else on_markers).start()
    v = live.server_version()
    print(f"Connected to {args.server} ({'multicast' if args.multicast else 'unicast'}); "
          f"Motive {v[0]}.{v[1]}.{v[2]}.{v[3]}; logging to {out}")
    if args.id:
        print(f"Only logging rigid body ID(s): {args.id}")

    t_start = time.perf_counter()
    warned = marker_warned = False
    try:
        while args.seconds <= 0 or time.perf_counter() - t_start < args.seconds:
            time.sleep(0.2)
            if not warned and live.frames == 0 and time.perf_counter() - t_start > 3:
                print("Connected but no frames yet. Is Motive live and streaming rigid bodies? Firewall?")
                warned = True
            if (mf and not marker_warned and state["rows"] > 0 and state["marker_rows"] == 0
                    and time.perf_counter() - t_start > 3):
                print("No rigid-body markers in the stream. Turn on Motive > Streaming > "
                      "Labeled Markers to log marker visibility.")
                marker_warned = True
    except KeyboardInterrupt:
        pass
    finally:
        live.stop()  # after this, no more rows are passed to on_row
        with live.lock:
            f.flush()
            f.close()
        print(f"\nStopped. {live.frames} frames, {state['rows']} rows written to {out}")


if __name__ == "__main__":
    main()
