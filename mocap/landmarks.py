"""Registration landmarks on the fitted head, in the frame of safe_skull_boundary.stl (mm).

How the positions are found (no re-fit needed)
  fit_skull.py writes the STL with trimesh process=False, so its triangles are
  exactly FLAME's faces in FLAME's order. That gives back every FLAME vertex
  (by index) in the STL's mm frame. The landmarks then use the repo's own
  definitions:
    left_tragus / right_tragus  front-most vertex of FLAME_masks["left_ear"/"right_ear"]
                                on the template (same as fit_skull.py). FLAME +x is the
                                subject's own LEFT.
    nape                        fit_skull.py's nape_idx rule (midline, back of the neck,
                                at the lower hairline)
    nose_tip                    MediaPipe landmark 4 through the repo's
                                mediapipe_landmark_embedding.npz (landmark 1 is not in
                                the 105-point embedding; 4 is the nose tip next to it)
    chin                        NOT available from the repo: MediaPipe 152 is not in the
                                embedding. APPROXIMATE: the most forward midline vertex
                                below the lips on the template (soft-tissue pogonion, the
                                front point of the chin, easy to touch with the pointer).

  The STL has a smooth +3 mm offset on the scalp. The pointer touches skin, so
  the un-offset mesh is rebuilt exactly: about 3200 of the 5023 vertices were not
  moved by the offset, and the exported mesh is linear in FLAME's 20 shape
  components (times the mm scale, minus the mean), so a least-squares refit on
  those vertices recovers all of them (checked: re-applying fit_skull.py's offset
  reproduces the STL to ~0.001 mm). This skin mesh is saved for ICP. Julio's
  official un-offset mesh can replace it (config.yaml paths.skin_mesh).

Usage:  python landmarks.py            -> writes calib/mesh_landmarks.json and calib/skin_mesh_from_stl.stl
        python landmarks.py --check FILE.json   -> print a landmark file (ours or Julio's)
"""
import argparse
import os
import pickle
import sys
import types

import numpy as np
import trimesh
from scipy.spatial import cKDTree

import mocap_io as io

NAMES = ["nose_tip", "chin", "left_tragus", "right_tragus", "nape"]
SAFETY_BUFFER_MM = 3.0       # fit_skull.py SAFETY_BUFFER_MM
SCALP_FALLOFF_M = 0.030      # fit_skull.py smooth_scalp_weights falloff (template units = metres)
NUM_SHAPE_PCS = 20           # fit_skull.py NUM_SHAPE_PCS
MP_NOSE_TIP = 4              # MediaPipe face mesh index used for the nose tip

ALIASES = {  # other spellings accepted in landmark files
    "tragus_left": "left_tragus", "l_tragus": "left_tragus", "lefttragus": "left_tragus",
    "tragus_right": "right_tragus", "r_tragus": "right_tragus", "righttragus": "right_tragus",
    "nose": "nose_tip", "pronasale": "nose_tip", "nosetip": "nose_tip",
    "pogonion": "chin", "menton": "chin", "chin_tip": "chin", "nape_hairline": "nape", "neck_nape": "nape",
}


# ------------------------------------------------------------- FLAME data ---
def _load_pickle_without_chumpy(path):
    """FLAME's .pkl files reference chumpy; stand in a tiny mock (same trick as fit_skull.py)."""
    class _Ch:
        def __setstate__(self, state):
            if isinstance(state, dict):
                self.x = state["x"]
            else:
                self.x = next(s["x"] for s in state if isinstance(s, dict) and "x" in s)

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self.x, dtype=dtype)

    mod, sub = types.ModuleType("chumpy"), types.ModuleType("chumpy.ch")
    sub.Ch = mod.Ch = _Ch
    mod.ch = sub
    saved = {k: sys.modules.get(k) for k in ("chumpy", "chumpy.ch")}
    sys.modules["chumpy"], sys.modules["chumpy.ch"] = mod, sub
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(path, "rb") as f:
                return pickle.load(f, encoding="latin1")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def load_flame(repo_dir):
    model = _load_pickle_without_chumpy(os.path.join(repo_dir, "model", "generic_model.pkl"))
    masks = _load_pickle_without_chumpy(os.path.join(repo_dir, "model", "FLAME_masks.pkl"))
    emb = np.load(os.path.join(repo_dir, "model", "mediapipe_landmark_embedding.npz"),
                  allow_pickle=True, encoding="latin1")
    return {
        "template": np.asarray(model["v_template"], dtype=float),
        "faces": np.asarray(model["f"], dtype=np.int64),
        "masks": {k: np.asarray(v, dtype=np.int64) for k, v in masks.items()},
        "mp_indices": np.asarray(emb["landmark_indices"], dtype=np.int64),
        "mp_face_idx": np.asarray(emb["lmk_face_idx"], dtype=np.int64),
        "mp_bary": np.asarray(emb["lmk_b_coords"], dtype=float),
        "shapedirs": np.asarray(model["shapedirs"], dtype=float)[:, :, :NUM_SHAPE_PCS],
    }


def landmark_definitions(flame):
    """Vertex indices / barycentric points, computed on the template exactly like fit_skull.py."""
    v = flame["template"]
    m = flame["masks"]
    left_ear, right_ear = m["left_ear"], m["right_ear"]
    d = {
        "left_tragus": int(left_ear[np.argmax(v[left_ear, 2])]),
        "right_tragus": int(right_ear[np.argmax(v[right_ear, 2])]),
    }
    nape = np.where((v[:, 1] < -0.05) & (v[:, 1] > -0.09) & (np.abs(v[:, 0]) < 0.015) & (v[:, 2] < -0.04))[0]
    d["nape"] = int(nape[np.argmin(v[nape, 2])])
    # chin (approximate, our own rule): most forward midline vertex 5-30 mm below the lips
    lips_low = v[m["lips"], 1].min()
    mid = np.where((np.abs(v[:, 0]) < 0.004) & (v[:, 1] < lips_low - 0.005) &
                   (v[:, 1] > lips_low - 0.030) & (v[:, 2] > 0))[0]
    d["chin"] = int(mid[np.argmax(v[mid, 2])])
    # nose tip: MediaPipe embedding (face index + barycentric coordinates)
    k = int(np.where(flame["mp_indices"] == MP_NOSE_TIP)[0][0])
    d["nose_tip"] = ("bary", int(flame["mp_face_idx"][k]), flame["mp_bary"][k])
    return d


def scalp_weights(flame):
    """fit_skull.py smooth_scalp_weights: 1 on the scalp, falling to 0 over 30 mm."""
    v = flame["template"]
    dist, _ = cKDTree(v[flame["masks"]["scalp"]]).query(v, k=1)
    return np.clip(1.0 - dist / SCALP_FALLOFF_M, 0.0, 1.0)


# --------------------------------------------------------- STL -> vertices ---
def flame_vertices_from_stl(stl_path, faces):
    """Recover FLAME-indexed vertices from an STL whose triangles are FLAME faces in order."""
    mesh = trimesh.load(stl_path, process=False)
    tri = np.asarray(mesh.triangles)
    if tri.shape[0] != faces.shape[0]:
        raise ValueError(f"{stl_path} has {tri.shape[0]} triangles, FLAME has {faces.shape[0]}: "
                         f"not a FLAME-ordered mesh.")
    V = np.full((faces.max() + 1, 3), np.nan)
    V[faces.reshape(-1)] = tri.reshape(-1, 3)
    # Every copy of a vertex in different triangles must agree, or the order is not FLAME's.
    spread = np.abs(tri.reshape(-1, 3) - V[faces.reshape(-1)]).max()
    if np.isnan(V).any() or spread > 1e-3:
        raise ValueError(f"{stl_path}: triangles do not match FLAME's face order (mismatch {spread:.3g} mm).")
    return V


def _mirror_index(template):
    """fit_skull.py mirror_idx: nearest template vertex after flipping x."""
    m = template.copy()
    m[:, 0] *= -1.0
    _, idx = cKDTree(template).query(m, k=1)
    return idx


def refit_skin_vertices(V_off, flame, weights, num_pcs=NUM_SHAPE_PCS):
    """Exact un-offset mesh: refit the linear FLAME model to the vertices the offset did not move.

    fit_skull.py exports  v = scale * sym(template + shapedirs @ beta) - mean,  then moves the
    scalp out along the normals. sym() (left/right averaging) is linear, so v is linear in
    (scale, scale*beta, mean). Vertices with weight 0 were not moved (about 3200 of 5023), so a
    least-squares fit on them recovers every vertex, scalp included, to float precision.
    Returns (vertices, scale_mm_per_flame_unit, betas, max_fit_residual_mm).
    """
    T = flame["template"]
    mi = _mirror_index(T)

    def sym(X):
        Y = X[mi].copy()
        Y[:, 0] *= -1.0
        return 0.5 * (X + Y)

    basis = [sym(T)] + [sym(flame["shapedirs"][:, :, k]) for k in range(num_pcs)]
    fixed = weights == 0
    A = np.stack([b[fixed].ravel() for b in basis], axis=1)
    shift = np.zeros((3 * fixed.sum(), 3))
    for j in range(3):
        shift[j::3, j] = 1.0
    x, *_ = np.linalg.lstsq(np.hstack([A, shift]), V_off[fixed].ravel(), rcond=None)
    V = sum(x[i] * basis[i] for i in range(len(basis))) + x[len(basis):]
    resid = float(np.abs(V[fixed] - V_off[fixed]).max())
    return V, float(x[0]), x[1:len(basis)] / x[0], resid


def remove_scalp_offset_iterative(V_off, faces, weights, buffer_mm=SAFETY_BUFFER_MM, iters=8):
    """Fallback if the mesh is not this FLAME model: undo v_off = v + n(v) w buffer by iteration.
    Approximate: does not converge at creased vertices near the ears (errors of a few mm there)."""
    off = weights[:, None] * buffer_mm
    v = V_off.copy()
    for _ in range(iters):
        v = V_off - trimesh.Trimesh(v, faces, process=False).vertex_normals * off
    return v


def offset_check(V_skin, V_off, faces, weights, buffer_mm=SAFETY_BUFFER_MM):
    """Re-apply fit_skull.py's offset to the skin mesh; max distance to the STL (mm)."""
    n = trimesh.Trimesh(V_skin, faces, process=False).vertex_normals
    return float(np.linalg.norm(V_skin + n * weights[:, None] * buffer_mm - V_off, axis=1).max())


def point_from_def(V, faces, d):
    if isinstance(d, tuple):  # barycentric point on a face
        _, fi, b = d
        return b @ V[faces[fi]]
    return V[d]


def compute_mesh_landmarks(repo_dir, stl_path):
    """Return dict with landmark positions (skin and boundary), skin mesh and diagnostics."""
    flame = load_flame(repo_dir)
    faces = flame["faces"]
    V_off = flame_vertices_from_stl(stl_path, faces)
    w = scalp_weights(flame)
    V_skin, scale, betas, fit_resid = refit_skin_vertices(V_off, flame, w)
    method = "exact FLAME refit"
    if fit_resid > 0.01:   # not this FLAME model / settings: fall back to the approximate inversion
        V_skin = remove_scalp_offset_iterative(V_off, faces, w)
        method, scale, betas = "APPROXIMATE iterative inversion (FLAME refit failed)", float("nan"), None
    err = offset_check(V_skin, V_off, faces, w)
    defs = landmark_definitions(flame)
    lm_skin, lm_bound, info = {}, {}, {}
    for name in NAMES:
        d = defs[name]
        lm_skin[name] = point_from_def(V_skin, faces, d)
        lm_bound[name] = point_from_def(V_off, faces, d)
        if isinstance(d, tuple):
            info[name] = {"flame_face": d[1], "barycentric": np.round(d[2], 5).tolist()}
        else:
            info[name] = {"flame_vertex": d, "scalp_offset_weight": round(float(w[d]), 3)}
    return {
        "skin": lm_skin, "boundary": lm_bound, "info": info,
        "skin_vertices": V_skin, "faces": faces,
        "unoffset_error_mm": err,
        "unoffset_method": method,
        "flame_scale_mm_per_unit": scale,
        "betas": betas,
        "skin_mean_mm": V_skin.mean(axis=0),  # fit_skull.py centred the un-offset mesh, so ~0
    }


# ------------------------------------------------------------ file loading ---
def _norm_name(n):
    n = str(n).strip().lower().replace("-", "_").replace(" ", "_")
    return ALIASES.get(n, ALIASES.get(n.replace("_", ""), n))


def _xyz(v):
    if isinstance(v, dict):
        for k in ("position_mm", "xyz_mm", "xyz", "position", "pos", "point"):
            if k in v:
                return np.asarray(v[k], dtype=float)
        if all(k in v for k in "xyz"):
            return np.array([v["x"], v["y"], v["z"]], dtype=float)
        raise ValueError(f"no coordinates in {v}")
    return np.asarray(v, dtype=float)


def load_landmarks(path):
    """Load mesh landmarks (mm, STL frame) from our file or Julio's registration_landmarks.json.

    Accepted layouts:
      {"landmarks": {"nose_tip": [x, y, z], ...}}                  (this tool's file)
      {"nose_tip": [x, y, z], ...}
      {"landmarks": {"nose_tip": {"position_mm": [x, y, z]}, ...}}
      {"landmarks": [{"name": "nose_tip", "position": [x, y, z]}, ...]}
    Units: mm, unless the file has "units": "m" / "meters".
    Names are matched loosely (e.g. "Left Tragus", "tragus_left", "pronasale").
    Returns {name: xyz (3,)} plus the raw JSON as the second value.
    """
    data = io.load_json(path)
    raw = data.get("landmarks", data) if isinstance(data, dict) else data
    out = {}
    if isinstance(raw, list):
        for item in raw:
            out[_norm_name(item.get("name") or item.get("label"))] = _xyz(item)
    else:
        for k, v in raw.items():
            if k.startswith("_") or k in ("units", "frame", "source", "notes", "meta"):
                continue
            try:
                out[_norm_name(k)] = _xyz(v)
            except (ValueError, TypeError):
                continue
    units = str(data.get("units", "mm")).lower() if isinstance(data, dict) else "mm"
    if units in ("m", "meter", "meters", "metre", "metres"):
        out = {k: v * 1000.0 for k, v in out.items()}
    bad = [k for k, v in out.items() if v.shape != (3,)]
    if bad:
        raise ValueError(f"{path}: landmarks {bad} are not 3D points")
    return out, data


# --------------------------------------------------------------------- CLI ---
def main(argv=None):
    ap = argparse.ArgumentParser(description="Compute mesh landmarks + un-offset skin mesh from the STL")
    ap.add_argument("--config", default=io.DEFAULT_CONFIG)
    ap.add_argument("--stl", help="safe_skull_boundary.stl (default from config.yaml)")
    ap.add_argument("--check", help="just load and print this landmark JSON")
    args = ap.parse_args(argv)
    cfg = io.load_config(args.config)

    if args.check:
        lms, _ = load_landmarks(args.check)
        for k, v in lms.items():
            print(f"  {k:13s} {np.round(v, 2)}")
        missing = [n for n in NAMES if n not in lms]
        if missing:
            print(f"  missing: {missing}")
        return lms

    stl = args.stl or io.cfg_path(cfg, "boundary_stl")
    res = compute_mesh_landmarks(io.cfg_path(cfg, "skull_repo"), stl)
    calib = io.cfg_path(cfg, "calib_dir")
    skin_path = os.path.join(calib, "skin_mesh_from_stl.stl")
    os.makedirs(calib, exist_ok=True)
    trimesh.Trimesh(res["skin_vertices"], res["faces"], process=False).export(skin_path)

    out = {
        "units": "mm",
        "frame": f"safe_skull_boundary.stl frame ({os.path.abspath(stl)})",
        "surface": "skin (scalp offset removed); use these for pointer touches",
        "approximate": {"chin": True, "nose_tip": False, "left_tragus": False, "right_tragus": False, "nape": False},
        "notes": [
            "Generated by landmarks.py from the STL (FLAME vertex order), not exported by fit_skull.py.",
            "left/right = subject's own left/right (FLAME +x = subject's left).",
            "tragus, nape: fit_skull.py vertex rules; nose_tip: MediaPipe landmark 4 via the repo embedding.",
            "chin: APPROXIMATE own rule (most forward midline point below the lips, soft-tissue pogonion); "
            "MediaPipe 152 is not in the repo's embedding.",
            "Replace with Julio's registration_landmarks.json when it exists (config.yaml paths.landmarks).",
        ],
        "landmarks": {k: np.round(v, 3).tolist() for k, v in res["skin"].items()},
        "landmarks_on_boundary_stl": {k: np.round(v, 3).tolist() for k, v in res["boundary"].items()},
        "definition": res["info"],
        "skin_mesh": os.path.abspath(skin_path),
        "skin_mesh_method": res["unoffset_method"],
        "unoffset_max_error_mm": round(res["unoffset_error_mm"], 5),
        "flame_scale_mm_per_unit": round(res["flame_scale_mm_per_unit"], 3),
        "timestamp": io.timestamp(),
    }
    lm_path = io.save_json(os.path.join(calib, "mesh_landmarks.json"), out)

    print(f"Landmarks in the STL frame (mm, on skin):")
    for k in NAMES:
        b = res["boundary"][k]
        s = res["skin"][k]
        print(f"  {k:13s} {np.round(s, 2)}   (on the +3 mm boundary: {np.linalg.norm(b - s):.2f} mm away)")
    d = res["skin"]
    print(f"  tragus-tragus {np.linalg.norm(d['left_tragus'] - d['right_tragus']):.1f} mm, "
          f"nose-chin {np.linalg.norm(d['nose_tip'] - d['chin']):.1f} mm, "
          f"nose-nape {np.linalg.norm(d['nose_tip'] - d['nape']):.1f} mm")
    print(f"  skin mesh mean {np.round(res['skin_mean_mm'], 3)} mm (fit_skull.py centred it, so ~0 is a check)")
    print(f"  skin mesh: {res['unoffset_method']}; re-offset matches the STL to {res['unoffset_error_mm']:.1e} mm")
    print(f"  fit scale {res['flame_scale_mm_per_unit']:.1f} mm per FLAME unit (FLAME is metric, so ~1000 = adult size)")
    print(f"Saved {lm_path}\n  and {skin_path}")
    return out


if __name__ == "__main__":
    main()
