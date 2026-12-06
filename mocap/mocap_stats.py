"""Quick stats for a CSV written by mocap_logger.py (standard library only).

For each rigid body (or --id):
  - Motive frame rate (from frame numbers and Motive timestamps)
  - received rate on the laptop, dropped / duplicate / out-of-order frames
  - gaps over --gap-ms (default 50 ms) in laptop receive time and in Motive time
  - jitter for a STILL object: std dev of position (mm, per axis + 3D) and of
    orientation (deg), using only tracking-valid rows

Usage:  python mocap_stats.py logs\\mocap_20261130_171500.csv [--id 22] [--gap-ms 50]
        (no file given = newest CSV in logs\\)
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict


def std(values):
    n = len(values)
    if n < 2:
        return float("nan")
    m = sum(values) / n
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def quat_mul(a, b):  # (x, y, z, w)
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def rotvec_deg(q):
    """Rotation vector (deg) of a unit quaternion, shortest way round."""
    x, y, z, w = q
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return (0.0, 0.0, 0.0)
    angle = 2 * math.atan2(s, w)
    k = math.degrees(angle) / s
    return (x * k, y * k, z * k)


def report(rb_id, rows, gap_ms):
    print(f"\n=== rigid body {rb_id}: {len(rows)} rows ===")
    arrival = rows  # file order = arrival order
    frames = [r["frame"] for r in arrival]
    uniq = sorted(set(frames))
    by_frame = {}
    for r in arrival:
        by_frame.setdefault(r["frame"], r)

    span_frames = uniq[-1] - uniq[0]
    t0, t1 = by_frame[uniq[0]]["motive_t"], by_frame[uniq[-1]]["motive_t"]
    motive_rate = span_frames / (t1 - t0) if t1 > t0 else float("nan")
    recv_span = arrival[-1]["recv"] - arrival[0]["recv"]
    recv_rate = (len(uniq) - 1) / recv_span if recv_span > 0 else float("nan")
    expected = span_frames + 1
    dropped = expected - len(uniq)
    dupes = len(frames) - len(uniq)
    out_of_order = sum(1 for a, b in zip(frames, frames[1:]) if b < a)

    print(f"Duration (Motive clock): {t1 - t0:.2f} s, frames {uniq[0]}..{uniq[-1]}")
    print(f"Motive frame rate:       {motive_rate:.2f} Hz")
    print(f"Received on laptop:      {recv_rate:.2f} Hz  ({len(uniq)} of {expected} frames, "
          f"{dropped} dropped = {100.0 * dropped / expected:.2f} %, {dupes} duplicates, "
          f"{out_of_order} out of order)")

    recv_sorted = sorted(r["recv"] for r in arrival)
    recv_gaps = [(b - a) * 1000 for a, b in zip(recv_sorted, recv_sorted[1:])]
    big_recv = [g for g in recv_gaps if g > gap_ms]
    print(f"Laptop receive gaps > {gap_ms:g} ms: {len(big_recv)}"
          + (f"  (max {max(recv_gaps):.1f} ms)" if recv_gaps else ""))
    for a, b in zip(recv_sorted, recv_sorted[1:]):
        if (b - a) * 1000 > gap_ms and len(big_recv) <= 10:
            print(f"    at +{a - recv_sorted[0]:.2f} s: {(b - a) * 1000:.1f} ms")
    mt = [by_frame[f]["motive_t"] for f in uniq]
    motive_gaps = [(b - a) * 1000 for a, b in zip(mt, mt[1:])]
    print(f"Motive-time gaps > {gap_ms:g} ms (missing frames in a row): "
          f"{sum(1 for g in motive_gaps if g > gap_ms)}")
    lat = [r["recv"] - r["motive_t"] for r in arrival]
    print(f"Receive-time jitter (std of laptop clock minus Motive clock): {std(lat) * 1000:.2f} ms")

    valid = [r for r in arrival if r["valid"]]
    print(f"Tracking valid:          {len(valid)} of {len(arrival)} rows "
          f"({100.0 * len(valid) / len(arrival):.1f} %)")
    if len(valid) < 2:
        print("Not enough valid rows for jitter.")
        return
    xs = [r["pos"][0] * 1000 for r in valid]
    ys = [r["pos"][1] * 1000 for r in valid]
    zs = [r["pos"][2] * 1000 for r in valid]
    sx, sy, sz = std(xs), std(ys), std(zs)
    print(f"Mean position [mm] (Y-up): ({sum(xs)/len(xs):.2f}, {sum(ys)/len(ys):.2f}, {sum(zs)/len(zs):.2f})")
    print(f"Position jitter std [mm]:  x {sx:.3f}  y {sy:.3f}  z {sz:.3f}  3D {math.sqrt(sx*sx + sy*sy + sz*sz):.3f}")
    peak = max(math.dist((x, y, z), (sum(xs)/len(xs), sum(ys)/len(ys), sum(zs)/len(zs)))
               for x, y, z in zip(xs, ys, zs))
    print(f"Position max deviation from mean: {peak:.3f} mm")

    # Orientation: average quaternion (sign-aligned), then deviation of each sample from it.
    q_ref = valid[0]["q"]
    acc = [0.0, 0.0, 0.0, 0.0]
    for r in valid:
        q = r["q"]
        if sum(a * b for a, b in zip(q, q_ref)) < 0:
            q = tuple(-c for c in q)
        acc = [a + c for a, c in zip(acc, q)]
    n = math.sqrt(sum(c * c for c in acc))
    q_mean = tuple(c / n for c in acc)
    q_mean_inv = (-q_mean[0], -q_mean[1], -q_mean[2], q_mean[3])
    dev = [rotvec_deg(quat_mul(q_mean_inv, r["q"])) for r in valid]
    ang = [math.sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in dev]
    rms = math.sqrt(sum(a * a for a in ang) / len(ang))
    print(f"Angle jitter std [deg] about body axes: x {std([d[0] for d in dev]):.4f}  "
          f"y {std([d[1] for d in dev]):.4f}  z {std([d[2] for d in dev]):.4f}  "
          f"RMS total {rms:.4f}  max {max(ang):.4f}")
    errs = [r["err"] * 1000 for r in valid]
    print(f"Mean marker error: {sum(errs)/len(errs):.3f} mm (max {max(errs):.3f} mm)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", help="CSV from mocap_logger.py (default: newest in logs/)")
    ap.add_argument("--id", type=int, action="append", help="only this rigid body ID (repeatable)")
    ap.add_argument("--gap-ms", type=float, default=50.0)
    args = ap.parse_args()

    path = args.csv
    if not path:
        files = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "*.csv")),
                       key=os.path.getmtime)
        if not files:
            raise SystemExit("No CSV given and none in logs/")
        path = files[-1]
    print(f"File: {path}")

    bodies = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rb = int(row["rb_id"])
            if args.id and rb not in args.id:
                continue
            bodies[rb].append({
                "recv": float(row["recv_time_unix_s"]), "frame": int(row["frame"]),
                "motive_t": float(row["motive_timestamp_s"]),
                "pos": (float(row["x_m"]), float(row["y_m"]), float(row["z_m"])),
                "q": (float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])),
                "valid": row["tracking_valid"] == "1", "err": float(row["mean_marker_error_m"])})
    if not bodies:
        raise SystemExit("No rows for the requested rigid body.")
    for rb_id in sorted(bodies):
        rows = bodies[rb_id]
        if not any(r["valid"] for r in rows) and not args.id:
            print(f"\n(rigid body {rb_id}: never tracking-valid, skipped; use --id {rb_id} to force)")
            continue
        report(rb_id, rows, args.gap_ms)


if __name__ == "__main__":
    main()
