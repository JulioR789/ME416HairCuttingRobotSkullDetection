"""Register the head mesh to the glasses rigid body.

Result: T_mesh_glasses (4x4), mapping a point in the GLASSES rigid-body frame (mm)
to the head-mesh / safe_skull_boundary.stl frame (mm):
        p_mesh = s * R @ p_glasses + t
s is a uniform scale: s > 1 means the mesh is bigger than the real head.

Steps
  1. Landmarks: Umeyama similarity (closed form) between the touched landmarks
     (glasses frame) and the mesh landmarks. Every landmark's residual is checked,
     and swapped pairs are detected by trying each swap.
  2. Surface: point-to-plane ICP of the traced skin points onto the skin mesh,
     starting from step 1, with outlier rejection. The landmarks stay in the fit
     as weak point-to-point anchors so the head cannot "slide" on its own surface.
"""
from itertools import combinations

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


# --------------------------------------------------------------- Umeyama ---
def umeyama(src, dst, with_scale=True, weights=None):
    """Least-squares s, R, t with dst ~= s R src + t  (Umeyama 1991). src, dst: (N, 3).
    weights (N,): optional per-point weights (a weight of 0.25 counts a point a quarter as much)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mu_s, mu_d = w @ src, w @ dst
    xs, xd = src - mu_s, dst - mu_d
    cov = (xd * w[:, None]).T @ xs
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:   # avoid a reflection
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = (w * (xs ** 2).sum(axis=1)).sum()
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply(s, R, t, pts):
    return s * np.asarray(pts, float) @ R.T + t


def _wrms(res, w):
    return float(np.sqrt(np.sum(w * res ** 2) / np.sum(w)))


def landmark_fit(touched, mesh_lms, names=None, with_scale=True, flag_mm=10.0, weights=None):
    """Fit landmarks and check them.

    touched, mesh_lms: {name: (3,)} in glasses frame and mesh frame.
    weights: {name: weight}, default 1 (e.g. {"chin": 0.25} for an approximate landmark).
    Returns dict: s, R, t, names, weights, residuals_mm {name: mm}, rms_mm (weighted),
    loo_residuals_mm, flagged [names], swaps [(a, b, rms_if_swapped)].
    """
    names = [n for n in (names or touched) if n in touched and n in mesh_lms]
    if len(names) < 3:
        raise ValueError(f"Need at least 3 landmarks present in both sets, have {names}")
    weights = weights or {}
    w = np.array([float(weights.get(n, 1.0)) for n in names])
    src = np.array([touched[n] for n in names])
    dst = np.array([mesh_lms[n] for n in names])
    s, R, t = umeyama(src, dst, with_scale, w)
    res = np.linalg.norm(apply(s, R, t, src) - dst, axis=1)
    rms = _wrms(res, w)

    # Leave-one-out residual: how far each landmark is from the fit of all the OTHERS
    # (a wrong landmark pulls a fit that includes it, so this shows it more clearly).
    loo = {}
    if len(names) >= 4:
        for i, n in enumerate(names):
            keep = np.arange(len(names)) != i
            s2, R2, t2 = umeyama(src[keep], dst[keep], with_scale, w[keep])
            loo[n] = float(np.linalg.norm(apply(s2, R2, t2, src[i]) - dst[i]))

    # Swapped pair check: re-fit with two touched points exchanged.
    swaps = []
    for i, j in combinations(range(len(names)), 2):
        src2 = src.copy()
        src2[[i, j]] = src2[[j, i]]
        s2, R2, t2 = umeyama(src2, dst, with_scale, w)
        rms2 = _wrms(np.linalg.norm(apply(s2, R2, t2, src2) - dst, axis=1), w)
        if rms > flag_mm / 2 and rms2 < rms / 3:
            swaps.append((names[i], names[j], rms2))

    flagged = [n for n, r in zip(names, res) if r > flag_mm]
    flagged += [n for n, r in loo.items() if r > 2 * flag_mm and n not in flagged]
    for a, b, _ in swaps:
        flagged += [n for n in (a, b) if n not in flagged]
    return {"s": s, "R": R, "t": t, "names": names, "weights": dict(zip(names, w.tolist())),
            "residuals_mm": dict(zip(names, res.tolist())), "loo_residuals_mm": loo,
            "rms_mm": rms, "flagged": flagged, "swaps": swaps}


# ------------------------------------------------------------------- ICP ---
def icp_point_to_plane(points, mesh, s, R, t, anchors=None, anchor_weight=0.5,
                       iterations=50, max_dist_mm=10.0, with_scale=True):
    """Refine p_mesh = s R p + t so `points` (glasses frame) lie on `mesh` (trimesh).

    anchors: optional (src (K,3) glasses frame, dst (K,3) mesh frame[, weights (K,)]) landmark pairs,
             kept as point-to-point terms with weight `anchor_weight` (relative to the
             surface terms; 0.5 = a landmark counts like a surface point with 2x the error,
             in each of its 3 directions). They stop the near-spherical scalp from rotating.
    Outliers: points farther than max_dist_mm from the surface, or with |distance| more
    than 3 robust sigmas (min 1.5 mm), are ignored in each iteration.
    Returns s, R, t, info.
    """
    points = np.asarray(points, float)
    query = trimesh.proximity.ProximityQuery(mesh)
    normals = mesh.face_normals
    it = -1
    for it in range(iterations):
        q = apply(s, R, t, points)
        closest, dist, tri = query.on_surface(q)
        r = np.einsum("ij,ij->i", q - closest, normals[tri])          # signed distance
        med = np.median(r)
        sigma = 1.4826 * np.median(np.abs(r - med))
        inl = (dist < max_dist_mm) & (np.abs(r - med) < max(3 * sigma, 1.5))
        if inl.sum() < 10:
            raise ValueError(f"ICP: only {inl.sum()} traced points near the mesh; check the landmark fit.")

        # Linearised update about the centroid c: q' = q + w x (q-c) + dt + ds (q-c)
        c = q[inl].mean(axis=0)
        qc, n = q[inl] - c, normals[tri[inl]]
        rows = [np.hstack([np.cross(qc, n), n, np.einsum("ij,ij->i", n, qc)[:, None]])]
        rhs = [-r[inl]]
        if anchors is not None and anchor_weight > 0:
            a_src, a_dst = anchors[0], anchors[1]
            a_w = anchors[2] if len(anchors) > 2 else np.ones(len(a_src))
            qa = apply(s, R, t, a_src)
            ac = qa - c
            for k in range(len(qa)):
                skew = np.array([[0, -ac[k, 2], ac[k, 1]], [ac[k, 2], 0, -ac[k, 0]], [-ac[k, 1], ac[k, 0], 0]])
                wk = anchor_weight * np.sqrt(a_w[k])   # sqrt: weights apply to squared errors
                rows.append(wk * np.hstack([-skew, np.eye(3), ac[k][:, None]]))
                rhs.append(-wk * (qa[k] - a_dst[k]))
        J, b = np.vstack(rows), np.concatenate(rhs)
        if not with_scale:
            J = J[:, :6]
        x, *_ = np.linalg.lstsq(J, b, rcond=None)
        w, dt = x[:3], x[3:6]
        ds = x[6] if with_scale else 0.0
        dR = Rotation.from_rotvec(w).as_matrix()
        # compose: new(p) = (1+ds) dR (old(p) - c) + c + dt
        s, R, t = (1 + ds) * s, dR @ R, (1 + ds) * dR @ (t - c) + c + dt
        # converged when the update moves the head by less than ~1 micron
        if np.linalg.norm(w) * 100 < 1e-3 and np.linalg.norm(dt) < 1e-3 and abs(ds) * 100 < 1e-3:
            break

    q = apply(s, R, t, points)
    closest, dist, tri = query.on_surface(q)
    r = np.einsum("ij,ij->i", q - closest, normals[tri])
    med = np.median(r)
    sigma = 1.4826 * np.median(np.abs(r - med))
    inl = (dist < max_dist_mm) & (np.abs(r - med) < max(3 * sigma, 1.5))
    info = {"iterations": it + 1, "n_points": len(points), "n_inliers": int(inl.sum()),
            "rms_mm": float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("nan"),
            "rms_all_mm": float(np.sqrt(np.mean(r ** 2))),
            "mean_signed_mm": float(r[inl].mean()) if inl.any() else float("nan"),
            "distances_mm": r, "inliers": inl}
    return s, R, t, info


# ------------------------------------------------------ point utilities ---
def downsample(points, spacing_mm=2.0):
    """Keep the first point in each spacing_mm cube (traces are dense where the tip lingers)."""
    points = np.asarray(points, float)
    if len(points) == 0 or spacing_mm <= 0:
        return points
    keys = np.floor(points / spacing_mm).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(first)]


def capture_point(points, max_motion_mm=8.0, min_points=5):
    """Average a short capture using the median & 80th-percentile spread so single-frame
    marker swaps don't reject a still touch. Returns (mean, motion_mm, ok, reason)."""
    points = np.asarray(points, float)
    if len(points) < min_points:
        return None, float("nan"), False, f"only {len(points)} frames with both bodies tracked"
    med = np.median(points, axis=0)
    dists = np.linalg.norm(points - med, axis=1)
    inliers = dists <= max(2.0 * np.median(dists), 2.5)
    if inliers.sum() < min_points:
        inliers = np.ones(len(points), dtype=bool)
    clean = points[inliers]
    mean = np.median(clean, axis=0)
    motion = float(np.percentile(np.linalg.norm(clean - mean, axis=1), 80))
    if motion > max_motion_mm:
        return mean, motion, False, f"tip moved {motion:.2f} mm (limit {max_motion_mm:g} mm)"
    return mean, motion, True, "ok"


# ------------------------------------------------------- ball probe ---
def outward_vertex_normals(mesh):
    """Unit vertex normals, flipped if needed so they point out of the head."""
    vn = np.asarray(mesh.vertex_normals, float)
    v = np.asarray(mesh.vertices, float)
    if np.mean(np.einsum("ij,ij->i", v - v.mean(axis=0), vn)) < 0:
        vn = -vn
    return vn


def surface_normals(mesh, pts):
    """Closest points on `mesh` to pts, and smooth outward normals there
    (vertex normals interpolated across the triangle)."""
    pts = np.atleast_2d(np.asarray(pts, float))
    closest, _, tri = trimesh.proximity.ProximityQuery(mesh).on_surface(pts)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[tri], closest)
    n = np.einsum("ij,ijk->ik", bary, outward_vertex_normals(mesh)[mesh.faces[tri]])
    return closest, n / np.linalg.norm(n, axis=1, keepdims=True)


def offset_mesh(mesh, dist_mm):
    """The surface a ball probe's CENTER moves on: every vertex moved dist_mm outward.
    (Approximate in folds tighter than the ball, e.g. inside the ear; the ball can't reach
    there and ICP's outlier rejection drops such points.)"""
    if dist_mm == 0:
        return mesh
    return trimesh.Trimesh(np.asarray(mesh.vertices, float) + dist_mm * outward_vertex_normals(mesh),
                           mesh.faces, process=False)


def offset_landmarks(mesh_lms, mesh, dist_mm):
    """Where the ball center sits when the ball touches each skin landmark: dist_mm out
    along the skin normal."""
    if dist_mm == 0:
        return dict(mesh_lms)
    names = list(mesh_lms)
    closest, n = surface_normals(mesh, [mesh_lms[k] for k in names])
    return {k: closest[i] + dist_mm * n[i] for i, k in enumerate(names)}


def register(touched, trace_points, mesh_lms, skin_mesh, names=None, with_scale=True,
             flag_mm=10.0, icp_iterations=50, max_dist_mm=10.0, anchor_weight=0.5, weights=None,
             probe_radius=0.0):
    """Full registration. touched: {name: (3,)} glasses frame; trace_points (N,3) glasses frame.
    weights: {landmark: weight} for the landmark fit and the ICP anchors.
    probe_radius (mm, real size): the recorded points are the centers of a ball of this
    radius touching the skin, so they are fitted to the skin offset outward by it
    (0 = sharp tip). The offset is s * probe_radius in the mesh frame, because the mesh is
    s times the real head; s is taken from a first landmark fit.
    Returns a dict with everything worth reporting (see register_mocap.py)."""
    target_lms, surface = mesh_lms, skin_mesh
    if probe_radius > 0:
        lm0 = landmark_fit(touched, offset_landmarks(mesh_lms, skin_mesh, probe_radius),
                           names, with_scale, flag_mm, weights)
        off = lm0["s"] * probe_radius
        target_lms = offset_landmarks(mesh_lms, skin_mesh, off)
        surface = offset_mesh(skin_mesh, off)
    lm = landmark_fit(touched, target_lms, names, with_scale, flag_mm, weights)
    out = {"landmark_fit": lm, "s": lm["s"], "R": lm["R"], "t": lm["t"], "icp": None,
           "probe_radius_mm": float(probe_radius), "target_landmarks": target_lms}
    mesh_lms = target_lms
    if icp_iterations > 0 and trace_points is not None and len(trace_points) >= 10:
        src = np.array([touched[n] for n in lm["names"]])
        dst = np.array([mesh_lms[n] for n in lm["names"]])
        s, R, t, info = icp_point_to_plane(trace_points, surface, lm["s"], lm["R"], lm["t"],
                                           anchors=(src, dst, np.array([lm["weights"][n] for n in lm["names"]])),
                                           anchor_weight=anchor_weight,
                                           iterations=icp_iterations, max_dist_mm=max_dist_mm,
                                           with_scale=with_scale)
        out.update({"s": s, "R": R, "t": t, "icp": info})
    # landmark residuals with the final transform
    out["final_landmark_residuals_mm"] = {
        n: float(np.linalg.norm(apply(out["s"], out["R"], out["t"], touched[n]) - mesh_lms[n]))
        for n in lm["names"]}
    return out