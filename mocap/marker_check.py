"""Explain a rigid body's bad frames from a mocap_logger.py recording.

    python marker_check.py logs\\mocap_20261206_101500.csv            # the glasses (config.yaml)
    python marker_check.py logs\\mocap_20261206_101500.csv --id 23 --list 40   # another body

Reads the pose CSV and its *_markers.csv companion. Bad frames are:
  jump   orientation changes more than --jump-deg between consecutive tracked frames
  error  mean marker error above --err-mm
  flip   orientation more than 90 deg from the median of the surrounding second
For every bad frame it finds which of the body's markers were visible (a marker flagged
occluded, or missing from the frame, counts as hidden), then summarises:
  * the visible-marker sets in bad frames vs good frames,
  * how often each marker is hidden in bad vs good frames,
  * per-marker residual in bad frames with all markers visible (a steady offset shows up
    there: all markers seen, error still high, usually one marker carrying most of it).
For the glasses (SafetyGlasses; Streaming ID 23 until 2026-12-07, now 30), as defined then: with marker 2 hidden, markers 1, 3, 4 form an isosceles
triangle (1-3 = 37.19, 1-4 = 37.22 mm), so Motive can fit it with 3 and 4 swapped: a ~180 deg
flip with near-zero error. Frames whose orientation is >90 deg from the recent median are
listed as flips.
"""
import argparse
import collections
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def load(pose_csv, rb_id):
    d = pd.read_csv(pose_csv)
    d = d[d.rb_id == rb_id].drop_duplicates("frame").sort_values("frame").reset_index(drop=True)
    mpath = os.path.splitext(pose_csv)[0] + "_markers.csv"
    if not os.path.exists(mpath):
        raise SystemExit(f"No marker file {mpath}. Record with the updated mocap_logger.py "
                         "(and Motive > Streaming > Labeled Markers on).")
    m = pd.read_csv(mpath)
    m = m[m.rb_id == rb_id]
    if m.empty:
        raise SystemExit(f"{mpath} has no markers for rigid body {rb_id}. Is Labeled Markers streaming on?")
    return d, m


def analyse(d, m, jump_deg=5.0, err_mm=1.0, flip_window=60):
    n_markers = int(m.marker.max())
    allm = frozenset(range(1, n_markers + 1))
    vis = m[m.visible == 1].groupby("frame").marker.apply(frozenset).to_dict()
    resid = m.pivot_table(index="frame", columns="marker", values="residual_mm", aggfunc="first")

    valid = d.tracking_valid.to_numpy().astype(bool)
    fr = d.frame.to_numpy()
    err = d.mean_marker_error_m.to_numpy() * 1000
    q = Rotation.from_quat(d[["qx", "qy", "qz", "qw"]].to_numpy())

    jump = np.zeros(len(d))
    idx = np.where(valid)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if fr[b] - fr[a] <= 2:
            jump[b] = np.degrees((q[a].inv() * q[b]).magnitude())
    # Flip: far from the median orientation of the surrounding tracked frames.
    flip = np.zeros(len(d), bool)
    for i in idx:
        w = idx[(idx >= i - flip_window) & (idx <= i + flip_window)]
        ref = q[w].mean()
        flip[i] = np.degrees((ref.inv() * q[i]).magnitude()) > 90

    bad_jump = valid & (jump > jump_deg)
    bad_err = valid & (err > err_mm)
    rows = []
    for i in range(len(d)):
        v = vis.get(fr[i], frozenset())
        rows.append(dict(frame=fr[i], valid=valid[i], err_mm=err[i], jump_deg=jump[i], flip=flip[i],
                         bad_jump=bad_jump[i], bad_err=bad_err[i], visible=v, hidden=allm - v))
    t = pd.DataFrame(rows)
    return t, resid, n_markers


def fmt(s):
    return "{" + ",".join(str(x) for x in sorted(s)) + "}" if s else "{}"


def report(t, resid, n_markers, list_n=20, suspect=2, out=None):
    p = lambda *a: print(*a, file=out or sys.stdout)
    v = t[t.valid]
    is_bad = v.bad_jump | v.bad_err | v.flip
    bad, good = v[is_bad], v[~is_bad]
    p(f"{len(t)} frames, {len(v)} tracked; bad: {int(v.bad_jump.sum())} jump, {int(v.bad_err.sum())} error, "
      f"{len(bad)} total; flips (>90 deg from local median): {int(v.flip.sum())}")
    if bad.empty:
        p("No bad frames.")
        return {}

    p("\nVisible-marker sets      bad frames        good frames")
    sets = collections.Counter(bad.visible) + collections.Counter(good.visible)
    for s, _ in sets.most_common(8):
        nb, ng = int((bad.visible == s).sum()), int((good.visible == s).sum())
        p(f"  visible {fmt(s):<12}  {nb:6d} ({100 * nb / len(bad):5.1f}%)   {ng:6d} ({100 * ng / max(len(good), 1):5.1f}%)")

    p("\nMarker hidden            bad frames        good frames")
    for k in range(1, n_markers + 1):
        hb = bad.hidden.apply(lambda h: k in h).mean() * 100
        hg = good.hidden.apply(lambda h: k in h).mean() * 100 if len(good) else 0
        p(f"  marker {k}               {hb:5.1f}%            {hg:5.1f}%")

    allvis = bad[bad.hidden.apply(len) == 0]
    p(f"\nBad frames with all {n_markers} markers visible: {len(allvis)} of {len(bad)} "
      f"({100 * len(allvis) / len(bad):.1f}%)")
    if len(allvis):
        r = resid.reindex(allvis.frame)
        p("  median residual per marker in those frames (mm): " +
          ", ".join(f"{k}: {r[k].median():.2f}" for k in r.columns))
        rg = resid.reindex(good.frame)
        p("  same, good frames (mm):                          " +
          ", ".join(f"{k}: {rg[k].median():.2f}" for k in rg.columns))

    flips = v[v.flip]
    if len(flips):
        hid = collections.Counter(flips.hidden)
        p(f"\nFlip frames: {len(flips)}; hidden sets: " +
          ", ".join(f"{fmt(s)} x{c}" for s, c in hid.most_common()))

    sus_b = bad.hidden.apply(lambda h: suspect in h).mean()
    sus_g = good.hidden.apply(lambda h: suspect in h).mean() if len(good) else 0
    p("\nVerdict:")
    if sus_b > 0.5 and sus_b > 3 * max(sus_g, 0.01):
        p(f"  Bad frames line up with marker {suspect} hidden ({100 * sus_b:.0f}% of bad vs "
          f"{100 * sus_g:.0f}% of good frames): a 3-marker mislabel/flip.")
    elif len(allvis) / len(bad) > 0.7:
        p(f"  Most bad frames have all markers visible: a steady offset (definition no longer matches "
          f"the markers, a bent/loose post, or a merged reflection), not occlusion.")
    else:
        p("  Mixed: occlusion explains some bad frames but not most; see the tables above.")

    p(f"\nFirst {list_n} bad frames:")
    p("   frame     err mm  jump deg  flip  visible")
    for _, r in bad.head(list_n).iterrows():
        p(f"  {r.frame:>9}  {r.err_mm:6.2f}  {r.jump_deg:7.1f}   {'Y' if r.flip else ' '}    {fmt(r.visible)}")
    return dict(bad=len(bad), all_visible=len(allvis), suspect_hidden_bad=sus_b, suspect_hidden_good=sus_g)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pose_csv")
    ap.add_argument("--id", type=int, help="rigid body (default: the glasses in config.yaml)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--jump-deg", type=float, default=5.0)
    ap.add_argument("--err-mm", type=float, default=1.0)
    ap.add_argument("--suspect", type=int, default=2, help="marker whose occlusion is tested (default 2)")
    ap.add_argument("--list", type=int, default=20, help="bad frames to list")
    a = ap.parse_args(argv)
    if a.id is None:
        import mocap_io as io
        a.id = io.rb_id(io.load_config(a.config or io.DEFAULT_CONFIG), "glasses")
    d, m = load(a.pose_csv, a.id)
    t, resid, n = analyse(d, m, a.jump_deg, a.err_mm)
    report(t, resid, n, a.list, a.suspect)


if __name__ == "__main__":
    main()
