"""Interactive 3D view of a registration session's error: collected points vs the head mesh.

    python reg_view.py                                   # newest session with a trace
    python reg_view.py sessions\\reg_20261206_133022   # probe radius: from the session / its pointer tool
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



# ------------------------------------------------------------------ look ---
# Roles (validated reference palette): categorical slots 1-2, diverging blue <-> gray <-> red.
C = dict(surface="#ffffff", page="#f6f6f4", text="#191919", text2="#666666", grid="#e6e6e6",
         s1="#257de0", s2="#f47230", mesh="#5b6270", good="#0aac23", critical="#dc3c3d")
DIVERGING = [[0.0, "#0e3d7e"], [0.25, "#519ced"], [0.5, "#efefef"], [0.75, "#f2847f"], [1.0, "#a3191b"]]
FONT = dict(family="Segoe UI, system-ui, -apple-system, Arial, sans-serif", size=13, color=C["text"])
CAMERAS = {   # mesh frame: +x wearer's left, +y up, +z face
    "Front": dict(eye=dict(x=0, y=0.1, z=1.45), up=dict(x=0, y=1, z=0)),
    "Left": dict(eye=dict(x=1.45, y=0.1, z=0), up=dict(x=0, y=1, z=0)),
    "Right": dict(eye=dict(x=-1.45, y=0.1, z=0), up=dict(x=0, y=1, z=0)),
    "Back": dict(eye=dict(x=0, y=0.1, z=-1.45), up=dict(x=0, y=1, z=0)),
    "Top": dict(eye=dict(x=0, y=1.6, z=0.01), up=dict(x=0, y=0, z=1)),
}
PLOT_CONFIG = {"displaylogo": False, "responsive": True,
               "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"]}


def _axes(fig, **kw):
    t = dict(title_font=dict(size=12, color=C["text2"]), tickfont=dict(size=11, color=C["text2"]))
    fig.update_xaxes(gridcolor=C["grid"], zeroline=False, linecolor="#cccccc", ticks="outside",
                     tickcolor="#cccccc", **t, **kw)
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False, linecolor="#cccccc", **t, **kw)


def _base_layout(fig, height, **kw):
    kw.setdefault("margin", dict(l=60, r=24, t=24, b=48))
    fig.update_layout(height=height, font=FONT, paper_bgcolor=C["surface"], plot_bgcolor=C["surface"],
                      hoverlabel=dict(bgcolor="white", bordercolor="#cccccc", font=FONT), **kw)


def _gaps(t, *ys, max_dt=0.2):
    """Insert None where time jumps (between traces / dropouts) so lines don't bridge them."""
    br = np.where(np.diff(t) > max_dt)[0] + 1
    out = [np.insert(np.asarray(a, object), br, None) for a in (t,) + ys]
    return out


# --------------------------------------------------------------- compute ---
def compute(session_dir, cfg, probe_r, transform=None, skip=()):
    rc = cfg["registration"]
    touched, trace_ds, sess = rm.load_session(session_dir, cfg, None, skip)
    mesh_lms, skin, _, _ = rm.load_mesh_inputs(cfg)
    names = [n for n in rc["landmark_order"] if n not in skip and n in touched]
    tip = np.asarray(sess["tip_body_mm"], float)
    weights = rc.get("landmark_weights") or {}
    if probe_r is None:
        probe_r = rm.probe_radius(cfg, sess)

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
                           weights=weights, probe_radius=probe_r)
        lm = res["landmark_fit"]
        sols.append(("Landmark-only", lm["s"], lm["R"], lm["t"]))
        sols.append(("Final (landmarks + ICP)", res["s"], res["R"], res["t"]))

    full = full_trace(session_dir, sess, tip)
    stats = []
    for label, s, R, t in sols:
        off = s * probe_r
        surf = reg.offset_mesh(skin, off)
        tl = reg.offset_landmarks(mesh_lms, skin, off) if off else mesh_lms
        P = reg.apply(s, R, t, trace_ds)
        d, cl = signed(P, surf)
        lm_pts = {n: reg.apply(s, R, t, touched[n][None])[0] for n in names}
        within = np.abs(d) < CLIP
        st = dict(label=label, s=s, n=len(d), P=P, closest=cl, d=d, median=float(np.median(d)),
                  mean_abs=float(np.mean(np.abs(d))), rms10=float(np.sqrt(np.mean(d[within] ** 2))),
                  p95=float(np.percentile(np.abs(d), 95)), beyond=float(100 * np.mean(~within)),
                  lm={n: float(np.linalg.norm(lm_pts[n] - tl[n])) for n in names},
                  lm_pts=lm_pts, lm_tgt={n: tl[n] for n in names})
        if full is not None:
            st["d_full"], _ = signed(reg.apply(s, R, t, full["pts"]), surf)
        stats.append(st)
    return dict(skin=skin, stats=stats, full=full, names=names, weights=weights, sess=sess, probe_r=probe_r,
                n_trace_samples=0 if full is None else len(full["t"]))


# ---------------------------------------------------------------- charts ---
def fig_3d(data, probe_r, vec_mm):
    import plotly.graph_objects as go
    skin, stats = data["skin"], data["stats"]
    sk = trimesh.Trimesh(skin.vertices, skin.faces, process=True)
    v, f = np.asarray(sk.vertices), np.asarray(sk.faces)
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                            color=C["mesh"], opacity=0.5, name="head mesh", hoverinfo="skip", showlegend=True,
                            lighting=dict(ambient=0.45, diffuse=0.8, specular=0.05, roughness=0.9),
                            lightposition=dict(x=100, y=200, z=300)))
    groups = []
    for si, st in enumerate(stats):
        first = len(fig.data)
        P, d, cl = st["P"], st["d"], st["closest"]
        fig.add_trace(go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", name="traced points",
            customdata=d, hovertemplate="%{customdata:+.2f} mm from surface<extra></extra>",
            marker=dict(size=3, color=np.clip(d, -CLIP, CLIP), colorscale=DIVERGING, cmin=-CLIP, cmax=CLIP,
                        colorbar=dict(title=dict(text="mm", side="top"), thickness=12, len=0.55, x=0.98, y=0.5,
                                      tickvals=[-10, -5, 0, 5, 10],
                                      ticktext=["−10 inside", "−5", "0", "+5", "+10 gap"],
                                      outlinewidth=0, tickfont=dict(size=11, color=C["text2"])))))
        big = np.abs(d) > vec_mm
        xs, ys, zs = [], [], []
        for a, b in zip(P[big], cl[big]):
            xs += [a[0], b[0], None]; ys += [a[1], b[1], None]; zs += [a[2], b[2], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=f"offset > {vec_mm:g} mm",
                                   line=dict(color="rgba(25,25,25,0.45)", width=2), hoverinfo="skip"))
        names = list(st["lm"])
        a = np.array([st["lm_pts"][n] for n in names]); b = np.array([st["lm_tgt"][n] for n in names])
        lx, ly, lz = [], [], []
        for p, q in zip(a, b):
            lx += [p[0], q[0], None]; ly += [p[1], q[1], None]; lz += [p[2], q[2], None]
        fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", name="landmark error",
                                   line=dict(color=C["s2"], width=5), hoverinfo="skip"))
        pretty = [n.replace("_", " ") for n in names]
        fig.add_trace(go.Scatter3d(
            x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="markers+text", name="touched landmark",
            text=[f"{p} · {st['lm'][n]:.0f} mm" for p, n in zip(pretty, names)], textposition="top center",
            textfont=dict(size=11, color=C["text"]), customdata=[st["lm"][n] for n in names],
            hovertemplate="%{text}<extra>touched</extra>",
            marker=dict(size=6, color=C["s2"], line=dict(color="white", width=2))))
        fig.add_trace(go.Scatter3d(x=b[:, 0], y=b[:, 1], z=b[:, 2], mode="markers", name="mesh target",
                                   text=pretty, hovertemplate="%{text}<extra>mesh target</extra>",
                                   marker=dict(size=5, symbol="x", color=C["text"])))
        groups.append(list(range(first, len(fig.data))))
    n_tr = len(fig.data)
    sol_buttons = []
    for si, st in enumerate(stats):
        vis = [True] + [False] * (n_tr - 1)
        for k in groups[si]:
            vis[k] = True
        sol_buttons.append(dict(label=st["label"], method="restyle", args=[{"visible": vis}]))
    for si, g in enumerate(groups):
        for k in g:
            fig.data[k].visible = si == len(groups) - 1
    cam_buttons = [dict(label=k, method="relayout", args=[{"scene.camera": c}]) for k, c in CAMERAS.items()]
    btn = dict(type="buttons", direction="right", showactive=True, bgcolor="#f2f2f2", bordercolor="#d0d0d0",
               font=dict(size=12, color=C["text"]), pad=dict(l=4, r=4, t=4, b=4), yanchor="top")
    axis = dict(visible=False, showspikes=False, title=dict(text=""))
    _base_layout(fig, 700, margin=dict(l=0, r=0, t=48, b=0),
                 legend=dict(x=0.01, y=0.9, bgcolor="rgba(255,255,255,0.8)", font=dict(size=12),
                             itemsizing="constant"),
                 updatemenus=[dict(btn, buttons=sol_buttons, x=0.01, y=1.0, xanchor="left",
                                   active=len(sol_buttons) - 1),
                              dict(btn, buttons=cam_buttons, x=0.99, y=1.0, xanchor="right", active=0)],
                 scene=dict(aspectmode="data", camera=CAMERAS["Front"], bgcolor=C["surface"],
                            xaxis=axis, yaxis=axis, zaxis=axis))
    return fig


def fig_landmarks(data, limit_mm):
    import plotly.graph_objects as go
    stats, names = data["stats"], data["names"]
    pretty = [n.replace("_", " ") for n in names][::-1]
    fig = go.Figure()
    cols = [C["s1"], C["s2"]] if len(stats) > 1 else [C["s2"]]
    for st, col in zip(stats, cols):
        vals = [st["lm"][n] for n in names][::-1]
        fig.add_trace(go.Bar(y=pretty, x=vals, orientation="h", name=st["label"], marker=dict(color=col),
                             text=[f"{x:.1f}" for x in vals], textposition="outside",
                             textfont=dict(size=11, color=C["text2"]), cliponaxis=False,
                             hovertemplate="%{y}: %{x:.1f} mm<extra>" + st["label"] + "</extra>"))
    fig.add_vline(x=limit_mm, line=dict(color=C["text2"], width=1, dash="dot"))
    _base_layout(fig, 320, barmode="group", bargap=0.3, bargroupgap=0.1, margin=dict(l=90, r=40, t=28, b=40),
                 legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(size=12),
                             traceorder="reversed"))
    _axes(fig)
    fig.update_xaxes(title_text=f"touched point to mesh landmark (mm) · dotted line = {limit_mm:g} mm limit",
                     rangemode="tozero")
    fig.update_yaxes(showgrid=False, ticks="")
    return fig


def fig_hist(data):
    import plotly.graph_objects as go
    fig = go.Figure()
    cols = [C["s1"], C["s2"]] if len(data["stats"]) > 1 else [C["s2"]]
    for st, col in zip(data["stats"], cols):
        fig.add_trace(go.Histogram(x=np.clip(st["d"], -30, 30), name=st["label"], opacity=0.6,
                                   xbins=dict(start=-30, end=30, size=1), marker=dict(color=col, line=dict(
                                       color="white", width=1)),
                                   hovertemplate="%{x} mm: %{y} points<extra>" + st["label"] + "</extra>"))
    fig.add_vrect(x0=-2, x1=2, fillcolor="#e9e9e9", opacity=0.7, line_width=0, layer="below")
    _base_layout(fig, 320, barmode="overlay", margin=dict(l=60, r=24, t=28, b=40),
                 legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(size=12)))
    _axes(fig)
    fig.update_xaxes(title_text="signed distance (mm): − inside, + gap · grey band ±2 mm", range=[-30, 30])
    fig.update_yaxes(title_text="points")
    return fig


def fig_time(data):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    full, st = data["full"], data["stats"][-1]
    t, dd = full["t"], st["d_full"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4],
                        subplot_titles=["Signed distance of every sample (" + st["label"] + ")",
                                        "Motive marker error"])
    fig.add_hrect(y0=-2, y1=2, fillcolor="#efefef", opacity=0.6, line_width=0, layer="below", row=1, col=1)
    fig.add_trace(go.Scattergl(x=t, y=np.clip(dd, -25, 25), mode="markers", name="signed distance",
                               showlegend=False, customdata=dd,
                               hovertemplate="t %{x:.2f} s<br>%{customdata:+.2f} mm<extra></extra>",
                               marker=dict(size=4, color=np.clip(dd, -CLIP, CLIP), colorscale=DIVERGING,
                                           cmin=-CLIP, cmax=CLIP)), row=1, col=1)
    tg, g, p = _gaps(t, full["g_err"], full["p_err"])
    for y, name, col in ((g, f"glasses ({data['sess']['glasses_id']})", C["s1"]), (p, f"pointer ({data['sess']['pointer_id']})", C["s2"])):
        fig.add_trace(go.Scatter(x=tg, y=y, mode="lines", name=name, line=dict(color=col, width=2),
                                 hovertemplate="t %{x:.2f} s<br>%{y:.2f} mm<extra>" + name + "</extra>"),
                      row=2, col=1)
    # direct labels at the right end of each marker-error line
    gy, py = float(full["g_err"][-1]), float(full["p_err"][-1])
    for y, name, up in ((gy, "glasses", gy >= py), (py, "pointer", py > gy)):
        fig.add_annotation(x=t[-1], y=y, text=name, xanchor="left", showarrow=False, xshift=6,
                           yshift=8 if up else -8, font=dict(size=11, color=C["text"]), row=2, col=1)
    fig.add_hline(y=1.0, line=dict(color=C["text2"], width=1, dash="dot"), row=2, col=1,
                  annotation=dict(text="1 mm", font=dict(size=11, color=C["text2"])),
                  annotation_position="top left")
    starts = [t[i] for i in range(1, len(t)) if full["trace"][i] != full["trace"][i - 1]]
    for k, x0 in enumerate(starts, start=2):
        for r in (1, 2):
            fig.add_vline(x=x0, line=dict(color="#bbbbbb", width=1, dash="dash"), row=r, col=1)
        fig.add_annotation(x=x0, y=-24, text=f"trace {k}", showarrow=False, xanchor="left", yanchor="bottom", xshift=4,
                           font=dict(size=11, color=C["text2"]), row=1, col=1)
    _base_layout(fig, 520, legend=dict(orientation="h", x=0, y=-0.14, font=dict(size=12)),
                 margin=dict(l=60, r=70, t=36, b=48), hovermode="closest")
    fig.update_annotations(font=dict(size=12, color=C["text"]), selector=dict(xref="paper"))
    _axes(fig)
    fig.update_yaxes(title_text="mm", range=[-25, 25], row=1, col=1)
    fig.update_yaxes(title_text="mm", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title_text="time since trace start (s)", row=2, col=1)
    return fig


# ------------------------------------------------------------------ page ---
CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:%(page)s;color:%(text)s;font:14px/1.45 "Segoe UI",system-ui,-apple-system,Arial,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:28px 24px 48px}
h1{font-size:22px;font-weight:600;margin:0 0 4px}
.sub{color:%(text2)s;margin:0 0 20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:16px}
.tile{background:%(surface)s;border:1px solid #e4e4e0;border-radius:10px;padding:14px 16px}
.tile .k{color:%(text2)s;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.tile .v{font-size:28px;font-weight:600;margin:4px 0 2px;font-variant-numeric:tabular-nums}
.tile .v small{font-size:14px;font-weight:500;color:%(text2)s;margin-left:2px}
.tile .s{font-size:12px;color:%(text2)s}
.ok,.bad{font-weight:600}.ok{color:#006c10}.bad{color:%(critical)s}
.card{background:%(surface)s;border:1px solid #e4e4e0;border-radius:10px;padding:16px 16px 8px;margin-bottom:16px}
.card h2{font-size:15px;font-weight:600;margin:0 0 2px}
.card p.note{color:%(text2)s;font-size:13px;margin:0 0 8px}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:900px){.row2{grid-template-columns:1fr}}
.row2 .card{margin-bottom:0}
details{margin-top:16px}
summary{cursor:pointer;color:%(text2)s}
table{border-collapse:collapse;font-size:13px;margin-top:8px;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #ececec;padding:6px 10px;text-align:right}
td:first-child,th:first-child{text-align:left}
th{color:%(text2)s;font-weight:600}
.legend-scale{display:flex;align-items:center;gap:8px;font-size:12px;color:%(text2)s;margin:2px 0 6px}
.legend-scale .bar{width:160px;height:10px;border-radius:5px;
  background:linear-gradient(90deg,#0e3d7e,#519ced,#efefef,#f2847f,#a3191b)}
""" % C


def _tile(k, v, unit, sub, ok=None):
    badge = "" if ok is None else (' <span class="ok">✓ ok</span>' if ok else ' <span class="bad">✕ out of spec</span>')
    return (f'<div class="tile"><div class="k">{k}</div><div class="v">{v}<small>{unit}</small></div>'
            f'<div class="s">{sub}{badge}</div></div>')


def page(data, session_dir, probe_r, cfg, vec_mm):
    import plotly.io as pio
    rc = cfg["registration"]
    st = data["stats"][-1]
    lim = float(rc.get("final_landmark_max_mm", 10.0))
    worst_n = max(st["lm"], key=lambda n: st["lm"][n] / (2 if data["weights"].get(n, 1) < 1 else 1))
    lo, hi = rc.get("scale_limits", [0.97, 1.03])
    rms_lim = float(rc.get("max_icp_rms_mm", 2.0))
    lm_lim = lim * (2 if data["weights"].get(worst_n, 1) < 1 else 1)
    tiles = "".join([
        _tile("Surface RMS", f"{st['rms10']:.1f}", " mm", f"points within 10 mm · limit {rms_lim:g}",
              st["rms10"] <= rms_lim),
        _tile("Median offset", f"{st['median']:+.1f}", " mm",
              "steady gap (+) or push-in (−) over all points"),
        _tile("Points beyond 10 mm", f"{st['beyond']:.0f}", "%", f"of {st['n']} thinned points"),
        _tile("Worst landmark", f"{st['lm'][worst_n]:.0f}", " mm", f"{worst_n.replace('_', ' ')} · limit {lm_lim:g}",
              st["lm"][worst_n] <= lm_lim),
        _tile("Scale", f"{st['s']:.3f}", "", f"limits {lo:g}–{hi:g}", lo <= st["s"] <= hi),
    ])
    corr = ""
    full = data["full"]
    if full is not None:
        d = np.abs(st["d_full"])
        bad = full["g_err"] > 1.0
        if bad.any() and (~bad).any():
            corr = (f"While the glasses' marker error was above 1 mm ({100 * bad.mean():.0f}% of samples) the "
                    f"median |distance| was {np.median(d[bad]):.1f} mm, vs {np.median(d[~bad]):.1f} mm otherwise.")
    rows = "".join(
        f"<tr><td>{s['label']}</td><td>{s['s']:.4f}</td><td>{s['median']:+.2f}</td><td>{s['mean_abs']:.2f}</td>"
        f"<td>{s['rms10']:.2f}</td><td>{s['p95']:.1f}</td><td>{s['beyond']:.0f}%</td>"
        + "".join(f"<td>{s['lm'][n]:.1f}</td>" for n in data["names"]) + "</tr>" for s in data["stats"])
    table = ("<table><tr><th>solution</th><th>scale</th><th>median signed</th><th>mean |d|</th>"
             "<th>RMS |d|&lt;10</th><th>95th pct |d|</th><th>&gt; 10 mm</th>"
             + "".join(f"<th>{n.replace('_', ' ')}</th>" for n in data["names"]) + f"</tr>{rows}</table>"
             "<p class='note'>All distances in mm. Landmark columns: touched point to mesh landmark.</p>")

    def emb(fig, first=False):
        return pio.to_html(fig, full_html=False, include_plotlyjs=first, config=PLOT_CONFIG)

    name = os.path.basename(os.path.normpath(session_dir))
    sess = data["sess"]
    sub = (f"Session {name} · {st['n']} thinned traced points, {data['n_trace_samples']} samples · pointer body "
           f"{sess['pointer_id']}, probe radius {probe_r:g} mm · glasses body {sess['glasses_id']}")
    time_card = ""
    if full is not None:
        time_card = (f'<div class="card"><h2>Error over time</h2><p class="note">Spikes in the top chart that line '
                     f'up with spikes below are tracking glitches; long stretches of one colour with flat marker '
                     f'error are registration error. {corr}</p>{emb(fig_time(data))}</div>')
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Registration error · {name}</title><style>{CSS}</style></head><body><div class="wrap">
<h1>Registration error</h1><p class="sub">{sub}</p>
<div class="tiles">{tiles}</div>
<div class="card"><h2>Traced points on the head mesh</h2>
<p class="note">Each dot is a pointer-ball centre, coloured by its distance to where it should sit (the skin moved
out by scale × probe radius). Thin lines show where each point should be (offsets over {vec_mm:g} mm); orange lines
join touched landmarks to their mesh targets. Drag to rotate, scroll to zoom, click legend items to hide them.</p>
<div class="legend-scale"><span>inside (pushed in)</span><span class="bar"></span><span>gap (outside)</span></div>
{emb(fig_3d(data, probe_r, vec_mm), first=True)}</div>
<div class="row2">
<div class="card"><h2>Landmark error</h2><p class="note">Touched point to mesh landmark, per solution.</p>
{emb(fig_landmarks(data, lim))}</div>
<div class="card"><h2>Distance distribution</h2><p class="note">Most points inside the grey ±2 mm band means
a good fit. A peak off-centre is a steady offset; two humps usually mean a shift or rotation.</p>
{emb(fig_hist(data))}</div></div>
{time_card}
<details><summary>Numbers table</summary>{table}</details>
</div></body></html>"""


def build(session_dir, cfg, probe_r=None, transform=None, vec_mm=2.0, skip=()):
    """probe_r None = the session's own probe radius (see register_mocap.probe_radius)."""
    data = compute(session_dir, cfg, probe_r, transform, skip)
    return page(data, session_dir, data["probe_r"], cfg, vec_mm), data["stats"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", nargs="?", help="session folder (default: newest with a trace)")
    ap.add_argument("--config", default=io.DEFAULT_CONFIG)
    ap.add_argument("--probe-radius", type=float,
                    help="mm (default: the radius stored in the session, else the pointer tool's in config.yaml)")
    ap.add_argument("--transform", help="show a saved T_mesh_glasses JSON instead of solving")
    ap.add_argument("--skip", action="append", default=[], help="landmark to leave out (repeatable)")
    ap.add_argument("--vec-mm", type=float, default=2.0, help="draw error vectors for |d| above this")
    ap.add_argument("--out", help="HTML path (default <session>/check/error_view.html)")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)
    cfg = io.load_config(a.config)
    sdir = a.session or latest_session(cfg)
    html, stats = build(sdir, cfg, a.probe_radius, a.transform, a.vec_mm, tuple(a.skip))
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
