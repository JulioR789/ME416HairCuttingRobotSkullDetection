"""Interactive 3D view of a registration session's error: collected points vs the head mesh.

    python reg_view.py                                   # newest session with a trace
    python reg_view.py sessions\\reg_20261206_133022 --probe-radius 7.8
    python reg_view.py --transform calib\\T_mesh_glasses.json   # judge a saved transform instead

Writes <session>/check/error_view.html (self-contained, opens in any browser) and opens it.

What it shows (mesh frame, mm; +x = wearer's left, +y = up, +z = face):
  * the skin mesh, and every traced point (pointer ball center) mapped into the mesh frame,
    colored by its signed distance to where the ball center should be (skin offset outward by
    scale x probe radius): 0 = exactly on, red = outside (gap), blue = inside (pushed into the head);
  * error vectors: a line from each point to its closest point on that surface (|d| > --vec-mm);
  * landmarks: touched (dot) joined to the mesh target (cross), labelled with the distance;
  * buttons to switch between the landmark-only solution and the final (landmarks + ICP) one;
  * a histogram of signed distance, and signed distance over time for every trace sample
    with the glasses' and pointer's Motive marker error on the same time axis, so error caused
    by bad tracking frames stands out from a steady registration offset.
Nothing is saved except the HTML; no transform is written.
"""
import argparse
import glob
import os
import sys
import webbrowser

import numpy as np
import trimesh

import mocap_io as io
import register_mocap as rm
import registration as reg

CLIP = 10.0           # colour scale limit, mm


def latest_session(cfg):
    sd = io.cfg_path(cfg, "sessions_dir")
    c = [d for d in glob.glob(os.path.join(sd, "reg_*")) if glob.glob(os.path.join(d, "trace_*.csv"))]
    if not c:
        raise SystemExit(f"No session with a trace in {sd}")
    return max(c)


def full_trace(session_dir, sess, tip):
    """Every trace sample (glasses frame) with time and both bodies' marker error."""
    gid, pid = sess["glasses_id"], sess["pointer_id"]
    out = []
    t0 = None
    for k, fname in enumerate(sess.get("trace", [])):
        tr = io.load_csv(os.path.join(session_dir, fname))
        if gid not in tr or pid not in tr:
            continue
        frames, pts = io.tip_in_body_frame(tr[gid], tr[pid], tip)
        g, p = tr[gid], tr[pid]
        gi, pi = np.searchsorted(g.frame, frames), np.searchsorted(p.frame, frames)
        t = g.t[gi]
        t0 = t[0] if t0 is None else t0
        out.append(dict(pts=pts, t=t - t0, frame=frames, g_err=g.err_mm[gi], p_err=p.err_mm[pi],
                        trace=np.full(len(frames), k + 1)))
    if not out:
        return None
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def signed(points_mesh, surf):
    closest, n = reg.surface_normals(surf, points_mesh)
    return np.einsum("ij,ij->i", points_mesh - closest, n), closest


def build(session_dir, cfg, probe_r, transform=None, vec_mm=2.0, skip=()):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rc = cfg["registration"]
    touched, trace_ds, sess = rm.load_session(session_dir, cfg, None, skip)
    mesh_lms, skin, _, _ = rm.load_mesh_inputs(cfg)
    names = [n for n in rc["landmark_order"] if n not in skip and n in touched]
    tip = np.asarray(sess["tip_body_mm"], float)

    sols = []
    if transform:
        T = np.asarray(io.load_json(transform)["T_mesh_glasses"], float)
        s = float(np.cbrt(np.linalg.det(T[:3, :3])))
        sols.append(("Saved transform", s, T[:3, :3] / s, T[:3, 3]))
    else:
        res = reg.register(touched, trace_ds, mesh_lms, skin, names=names,
                           with_scale=rc.get("fit_scale", True), flag_mm=rc["landmark_flag_mm"],
                           icp_iterations=rc["icp_iterations"], max_dist_mm=rc["icp_max_dist_mm"],
                           anchor_weight=rc.get("landmark_anchor_weight", 0.5),
                           weights=rc.get("landmark_weights") or {}, probe_radius=probe_r)
        lm = res["landmark_fit"]
        sols.append(("Landmark-only", lm["s"], lm["R"], lm["t"]))
        sols.append(("Final (landmarks + ICP)", res["s"], res["R"], res["t"]))

    full = full_trace(session_dir, sess, tip)
    sk = trimesh.Trimesh(skin.vertices, skin.faces, process=True)       # merged, for shading
    v, f = np.asarray(sk.vertices), np.asarray(sk.faces)

    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                            color="#c9c4bd", opacity=0.55, name="skin mesh", hoverinfo="skip",
                            lighting=dict(ambient=0.55, diffuse=0.7, specular=0.1), flatshading=False))
    groups, stats = [], []
    for si, (label, s, R, t) in enumerate(sols):
        off = s * probe_r
        surf = reg.offset_mesh(skin, off)
        tl = reg.offset_landmarks(mesh_lms, skin, off) if off else mesh_lms
        P = reg.apply(s, R, t, trace_ds)
        d, cl = signed(P, surf)
        first = len(fig.data)
        hov = [f"{x:+.2f} mm" for x in d]
        fig.add_trace(go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", name=f"traced points ({len(P)})",
            text=hov, hovertemplate="signed distance %{text}<extra></extra>",
            marker=dict(size=2.6, color=np.clip(d, -CLIP, CLIP), colorscale="RdBu_r", cmin=-CLIP, cmax=CLIP,
                        colorbar=dict(title="signed<br>distance<br>mm", x=1.0, len=0.7))))
        big = np.abs(d) > vec_mm
        xs, ys, zs = [], [], []
        for a, b in zip(P[big], cl[big]):
            xs += [a[0], b[0], None]; ys += [a[1], b[1], None]; zs += [a[2], b[2], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=f"error vectors |d|>{vec_mm:g} mm",
                                   line=dict(color="#333333", width=2), hoverinfo="skip"))
        lx, ly, lz, tx, ty, tz, lab, lerr = [], [], [], [], [], [], [], {}
        for n in names:
            a, b = reg.apply(s, R, t, touched[n][None])[0], tl[n]
            e = float(np.linalg.norm(a - b))
            lerr[n] = e
            lx += [a[0], b[0], None]; ly += [a[1], b[1], None]; lz += [a[2], b[2], None]
            tx.append(a[0]); ty.append(a[1]); tz.append(a[2]); lab.append(f"{n} {e:.1f} mm")
        fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", name="landmark error",
                                   line=dict(color="#e8a400", width=6), hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=tx, y=ty, z=tz, mode="markers+text", name="touched landmarks",
                                   text=lab, textposition="top center", textfont=dict(size=11),
                                   marker=dict(size=6, color="#e8a400", line=dict(color="black", width=1))))
        tgt = np.array([tl[n] for n in names])
        fig.add_trace(go.Scatter3d(x=tgt[:, 0], y=tgt[:, 1], z=tgt[:, 2], mode="markers",
                                   name="mesh landmark targets", text=names,
                                   hovertemplate="%{text} (target)<extra></extra>",
                                   marker=dict(size=5, symbol="x", color="black")))
        groups.append(list(range(first, len(fig.data))))
        within = np.abs(d) < CLIP
        st = dict(label=label, s=s, n=len(d), median=float(np.median(d)),
                  mean_abs=float(np.mean(np.abs(d))), rms10=float(np.sqrt(np.mean(d[within] ** 2))),
                  p95=float(np.percentile(np.abs(d), 95)), beyond=float(100 * np.mean(~within)),
                  lm=lerr, d=d)
        if full is not None:
            Pf = reg.apply(s, R, t, full["pts"])
            st["d_full"], _ = signed(Pf, surf)
        stats.append(st)

    n_tr = len(fig.data)
    buttons = []
    for si, st in enumerate(stats):
        vis = [True] + [False] * (n_tr - 1)
        for k in groups[si]:
            vis[k] = True
        buttons.append(dict(label=st["label"], method="update", args=[{"visible": vis}]))
    for si, g in enumerate(groups):
        for k in g:
            fig.data[k].visible = si == len(groups) - 1
    fig.update_layout(
        title=f"{os.path.basename(session_dir)}: traced points vs head mesh (probe radius {probe_r:g} mm)",
        scene=dict(aspectmode="data", xaxis_title="x (wearer's left) mm", yaxis_title="y (up) mm",
                   zaxis_title="z (face) mm", camera=dict(up=dict(x=0, y=1, z=0), eye=dict(x=0.3, y=0.4, z=2.0))),
        updatemenus=[dict(type="buttons", buttons=buttons, direction="right", x=0.0, y=1.0, xanchor="left", yanchor="bottom",
                          active=len(buttons) - 1, showactive=True)],
        height=820, margin=dict(l=0, r=0, t=110, b=0), legend=dict(x=0.0, y=0.93),
        title_y=0.98)

    # histogram + time series
    rows = 2 if full is not None else 1
    fig2 = make_subplots(rows=rows, cols=1, vertical_spacing=0.14,
                         specs=[[{}]] + ([[{"secondary_y": True}]] if full is not None else []),
                         subplot_titles=["Signed distance of thinned traced points (clipped to +/-30 mm)"] +
                         (["Every trace sample over time: signed distance (final solution) vs Motive marker error"]
                          if full is not None else []))
    colors = ["#8c8c8c", "#d62728"]
    for st, c in zip(stats, colors[-len(stats):]):
        fig2.add_trace(go.Histogram(x=np.clip(st["d"], -30, 30), name=st["label"], opacity=0.6,
                                    xbins=dict(start=-30, end=30, size=0.5), marker_color=c), row=1, col=1)
    fig2.update_layout(barmode="overlay")
    fig2.update_xaxes(title_text="signed distance, mm (+ outside / - inside)", row=1, col=1)
    fig2.update_yaxes(title_text="points", row=1, col=1)
    if full is not None:
        st = stats[-1]
        fig2.add_trace(go.Scattergl(x=full["t"], y=st["d_full"], mode="markers", name="signed distance",
                                    marker=dict(size=3, color=np.clip(st["d_full"], -CLIP, CLIP),
                                                colorscale="RdBu_r", cmin=-CLIP, cmax=CLIP)),
                       row=2, col=1, secondary_y=False)
        fig2.add_trace(go.Scattergl(x=full["t"], y=full["g_err"], mode="lines", name="glasses (23) marker error",
                                    line=dict(color="#2ca02c", width=1)), row=2, col=1, secondary_y=True)
        fig2.add_trace(go.Scattergl(x=full["t"], y=full["p_err"], mode="lines", name="pointer marker error",
                                    line=dict(color="#9467bd", width=1)), row=2, col=1, secondary_y=True)
        fig2.update_xaxes(title_text="time since trace start, s", row=2, col=1)
        fig2.update_yaxes(title_text="signed distance, mm", range=[-25, 25], row=2, col=1, secondary_y=False)
        fig2.update_yaxes(title_text="marker error, mm", range=[0, 12], row=2, col=1, secondary_y=True)
    fig2.update_layout(height=430 * rows, margin=dict(l=60, r=60, t=60, b=40))

    # summary table
    def row(st):
        lm = ", ".join(f"{n} {e:.1f}" for n, e in st["lm"].items())
        return (f"<tr><td>{st['label']}</td><td>{st['s']:.4f}</td><td>{st['median']:+.2f}</td>"
                f"<td>{st['mean_abs']:.2f}</td><td>{st['rms10']:.2f}</td><td>{st['p95']:.1f}</td>"
                f"<td>{st['beyond']:.0f}%</td><td>{lm}</td></tr>")
    corr = ""
    if full is not None:
        d = np.abs(stats[-1]["d_full"])
        bad = full["g_err"] > 1.0
        if bad.any() and (~bad).any():
            corr = (f"<p>Trace samples while the glasses' marker error was &gt; 1 mm: {100 * bad.mean():.0f}% of "
                    f"samples; median |distance| {np.median(d[bad]):.2f} mm then vs {np.median(d[~bad]):.2f} mm "
                    f"when it was &le; 1 mm.</p>")
    table = ("<table><tr><th>solution</th><th>scale</th><th>median signed mm</th><th>mean |d| mm</th>"
             "<th>RMS (|d|&lt;10) mm</th><th>95th pct |d| mm</th><th>beyond 10 mm</th>"
             "<th>landmark errors mm</th></tr>" + "".join(row(st) for st in stats) + "</table>")
    note = ("<p class=n>Signed distance = from each pointer-ball center to the skin moved outward by scale &times; "
            f"probe radius ({probe_r:g} mm). Red = outside the expected surface (gap), blue = inside. "
            "A uniform colour over the whole head means a steady offset (wrong probe radius or scale); "
            "red on one side and blue on the other means a shift or rotation; isolated speckles that match "
            "spikes in the marker-error lines are tracking glitches. Drag to rotate, scroll to zoom, "
            "click legend items to hide them.</p>")
    import plotly.io as pio
    html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Registration error "
            f"{os.path.basename(session_dir)}</title><style>body{{font-family:Segoe UI,Arial,sans-serif;"
            "margin:16px;max-width:1300px}} table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px "
            "solid #ccc;padding:4px 8px;text-align:left}} .n{{color:#555;font-size:13px}}</style></head><body>"
            f"<h2>Registration error: {os.path.basename(session_dir)}</h2>{table}{corr}{note}"
            + pio.to_html(fig, full_html=False, include_plotlyjs=True)
            + pio.to_html(fig2, full_html=False, include_plotlyjs=False) + "</body></html>")
    return html, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", nargs="?", help="session folder (default: newest with a trace)")
    ap.add_argument("--config", default=io.DEFAULT_CONFIG)
    ap.add_argument("--probe-radius", type=float, help="mm (default: config registration.probe_radius)")
    ap.add_argument("--transform", help="show a saved T_mesh_glasses JSON instead of solving")
    ap.add_argument("--skip", action="append", default=[], help="landmark to leave out (repeatable)")
    ap.add_argument("--vec-mm", type=float, default=2.0, help="draw error vectors for |d| above this")
    ap.add_argument("--out", help="HTML path (default <session>/check/error_view.html)")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)
    cfg = io.load_config(a.config)
    sdir = a.session or latest_session(cfg)
    r = rm.probe_radius(cfg) if a.probe_radius is None else a.probe_radius
    html, stats = build(sdir, cfg, r, a.transform, a.vec_mm, tuple(a.skip))
    out = a.out or os.path.join(sdir, "check", "error_view.html")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    for st in stats:
        print(f"{st['label']}: scale {st['s']:.4f}, median signed {st['median']:+.2f} mm, "
              f"RMS(|d|<10) {st['rms10']:.2f} mm, {st['beyond']:.0f}% beyond 10 mm; landmarks "
              + ", ".join(f"{n} {e:.1f}" for n, e in st["lm"].items()))
    print(f"Wrote {out}")
    if not a.no_open:
        webbrowser.open("file:///" + os.path.abspath(out).replace("\\", "/"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
