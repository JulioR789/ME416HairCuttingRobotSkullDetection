"""Visual check of a registration: traced points drawn on the head mesh.

Each traced point (a ball center) is mapped into the mesh frame and colored by its signed
distance to the ball-center surface (the skin offset outward by scale x probe radius):
0 = the ball rests on the skin exactly where the mesh says, + = outside, - = inside.
Mesh landmarks (targets) are black crosses; touched landmarks are colored dots joined to
their target by a line, so a long line is a big landmark error.

Mesh frame (FLAME / STL): +x = wearer's LEFT, +y = up, +z = forward (face).
"""
import numpy as np

import registration as reg

# view name -> (horizontal axis, vertical axis, depth axis toward the viewer, sign of depth, title)
VIEWS = {
    "front": (0, 1, 2, +1, "FRONT (looking at the face; wearer's LEFT is on the RIGHT of the image)"),
    "left": (2, 1, 0, +1, "SIDE (from the wearer's LEFT; face to the LEFT)"),
    "top": (0, 2, 1, +1, "TOP (from above; face at the TOP; wearer's LEFT on the LEFT)"),
}
LM_COLORS = {"nose_tip": "tab:red", "chin": "tab:orange", "left_tragus": "tab:green",
             "right_tragus": "tab:purple", "nape": "tab:brown"}


def signed_distances(points_mesh, skin, offset_mm):
    """Signed distance (mm) of mesh-frame points to the skin offset outward by offset_mm."""
    surf = reg.offset_mesh(skin, offset_mm)
    closest, n = reg.surface_normals(surf, points_mesh)
    return np.einsum("ij,ij->i", points_mesh - closest, n)


def render(path, title, skin, trace_mesh, dist, touched_mesh, target_lms, view, clip_mm=10.0):
    """One orthographic view as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, v, dax, sgn, vtitle = VIEWS[view]
    fig, ax = plt.subplots(figsize=(8, 8.5), dpi=110)
    # mesh: vertices shaded by depth (near = darker), far ones drawn first
    verts = np.asarray(skin.vertices)
    depth = sgn * verts[:, dax]
    order = np.argsort(depth)
    shade = (depth[order] - depth.min()) / max(np.ptp(depth), 1e-9)
    ax.scatter(verts[order, h], verts[order, v], c=0.9 - 0.45 * shade, cmap="gray", vmin=0, vmax=1,
               s=2, linewidths=0, zorder=1)
    # traced points, nearest drawn last; only those on the viewer's half are fully opaque
    if len(trace_mesh):
        d_tr = sgn * trace_mesh[:, dax]
        o = np.argsort(d_tr)
        front = d_tr[o] > np.median(depth)
        sc = None
        for mask, alpha in ((~front, 0.25), (front, 1.0)):
            idx = o[mask]
            sc = ax.scatter(trace_mesh[idx, h], trace_mesh[idx, v], c=np.clip(dist[idx], -clip_mm, clip_mm),
                            cmap="coolwarm", vmin=-clip_mm, vmax=clip_mm, s=7, alpha=alpha,
                            linewidths=0, zorder=2)
        cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
        cb.set_label(f"signed distance to ball-center surface, mm (clipped at ±{clip_mm:g})")
    for name, tgt in target_lms.items():
        ax.plot(tgt[h], tgt[v], "k+", ms=14, mew=2, zorder=4)
        if name in touched_mesh:
            p = touched_mesh[name]
            col = LM_COLORS.get(name, "k")
            ax.plot([tgt[h], p[h]], [tgt[v], p[v]], "-", color=col, lw=1.5, zorder=3)
            ax.plot(p[h], p[v], "o", color=col, ms=8, mec="k", zorder=5,
                    label=f"{name}: {np.linalg.norm(p - tgt):.1f} mm")
    ax.set_aspect("equal")
    if view in ("left", "top"):      # true (not mirrored) views: see VIEWS titles
        ax.invert_xaxis()
    ax.set_xlabel(["x (wearer's left +)", "y (up +)", "z (face +)"][h] + ", mm")
    ax.set_ylabel(["x (wearer's left +)", "y (up +)", "z (face +)"][v] + ", mm")
    ax.set_title(f"{title}\n{vtitle}", fontsize=9)
    ax.legend(loc="lower left", fontsize=8, title="touched landmark -> error", title_fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def check_images(out_prefix, label, s, R, t, touched, trace, skin, mesh_lms, probe_radius, names):
    """Write front/left/top PNGs for the transform (s, R, t). Returns (paths, summary dict)."""
    off = s * probe_radius
    targets = reg.offset_landmarks({n: mesh_lms[n] for n in names}, skin, off)
    tr_m = reg.apply(s, R, t, trace) if len(trace) else np.zeros((0, 3))
    dist = signed_distances(tr_m, skin, off) if len(tr_m) else np.zeros(0)
    touched_m = {n: reg.apply(s, R, t, touched[n]) for n in names if n in touched}
    within = np.abs(dist) < 10
    summary = {
        "points": int(len(dist)),
        "median_signed_mm": float(np.median(dist)) if len(dist) else float("nan"),
        "rms_within_10mm": float(np.sqrt(np.mean(dist[within] ** 2))) if within.any() else float("nan"),
        "pct_beyond_10mm": float(100 * np.mean(~within)) if len(dist) else float("nan"),
        "landmark_errors_mm": {n: float(np.linalg.norm(touched_m[n] - targets[n])) for n in touched_m},
    }
    title = (f"{label}: scale {s:.4f}, {summary['points']} traced points, median {summary['median_signed_mm']:+.1f} mm, "
             f"RMS(|d|<10) {summary['rms_within_10mm']:.1f} mm, {summary['pct_beyond_10mm']:.0f}% beyond 10 mm")
    paths = [render(f"{out_prefix}_{view}.png", title, skin, tr_m, dist, touched_m, targets, view)
             for view in VIEWS]
    return paths, summary
