"""Shared loading / config / pose helpers for the calibration tools (numpy + scipy).

Conventions used everywhere in these tools
  * Units are millimetres internally. Motive streams metres, so positions are
    multiplied by 1000 when loaded.
  * World frame = Motive's frame (Y up, right-handed).
  * A rigid body pose (R, t) maps body-frame points to world:  p_world = R @ p_body + t
  * Quaternions are (qx, qy, qz, qw), which is also scipy's order.
"""
import csv
import json
import os
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from natnet_live import COLUMNS, format_row

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config.yaml")


# ---------------------------------------------------------------- config ---
def load_config(path=DEFAULT_CONFIG):
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg


def cfg_path(cfg, key):
    """Absolute path for cfg['paths'][key] (relative paths are relative to config.yaml)."""
    p = cfg["paths"][key]
    return p if os.path.isabs(p) else os.path.join(cfg["_dir"], p)


def rb_id(cfg, name, override=None):
    """Rigid body ID from config.yaml (or the --id override).

    An entry may name another entry instead of giving a number (pointer: stick), which is
    followed to that entry's Streaming ID."""
    if override is not None:
        return override
    rbs = cfg.get("rigid_bodies", {}) or {}
    key, rid, seen = name, rbs.get(name), {name}
    while isinstance(rid, str):
        if rid in seen or rid not in rbs:
            raise SystemExit(f"rigid_bodies: {key}: {rid!r} in config.yaml is neither a Streaming ID nor "
                             f"another entry ({', '.join(k for k in rbs if k != key)}).")
        seen.add(rid)
        key, rid = rid, rbs[rid]
    if rid is None:
        via = f" ('{name}' is set to '{key}')" if key != name else ""
        raise SystemExit(f"No rigid body ID for '{key}'{via}. Set rigid_bodies: {key}: <Streaming ID> "
                         f"in config.yaml, or pass --id.")
    return int(rid)


def tool_path(cfg, p):
    """A path from config.yaml outside paths: (relative to config.yaml)."""
    return p if (p is None or os.path.isabs(p)) else os.path.join(cfg["_dir"], p)


def pointer_tool(cfg, pointer_id=None):
    """The pointer tool's settings from config.yaml pointer_tools: (probe radius, tip file, Motive name).

    pointer_id given (e.g. from an old session): the tool whose Streaming ID matches it.
    Otherwise: the tool rigid_bodies: pointer: names. Returns {} if nothing matches."""
    rbs = cfg.get("rigid_bodies", {}) or {}
    tools = cfg.get("pointer_tools", {}) or {}
    name = None
    if pointer_id is not None:
        for k in tools:
            if isinstance(rbs.get(k), int) and rbs[k] == int(pointer_id):
                name = k
    else:
        ref = rbs.get("pointer")
        if isinstance(ref, str):
            name = ref
        elif ref is not None:
            name = next((k for k in tools if rbs.get(k) == ref), None)
    if name not in tools:
        return {}
    t = dict(tools[name] or {})
    t["name"] = name
    t["tip_file"] = tool_path(cfg, t.get("tip_file"))
    return t


# ---------------------------------------------------------------- tracks ---
@dataclass
class Track:
    """All samples of one rigid body, sorted by frame, one row per frame."""
    rb_id: int
    frame: np.ndarray      # (N,) int
    t: np.ndarray          # (N,) Motive timestamp, s
    pos_mm: np.ndarray     # (N, 3) mm, world
    quat: np.ndarray       # (N, 4) qx qy qz qw
    valid: np.ndarray      # (N,) bool, Motive's tracking_valid
    err_mm: np.ndarray     # (N,) mean marker error, mm

    def __len__(self):
        return len(self.frame)

    def R(self):
        """(N, 3, 3) rotation matrices body -> world."""
        return Rotation.from_quat(self.quat).as_matrix()

    def subset(self, mask):
        return Track(self.rb_id, self.frame[mask], self.t[mask], self.pos_mm[mask],
                     self.quat[mask], self.valid[mask], self.err_mm[mask])

    def only_valid(self):
        """Drop frames Motive marked tracking_valid = 0 (and any zero quaternions)."""
        ok = self.valid & (np.linalg.norm(self.quat, axis=1) > 0.5)
        return self.subset(ok)


def rows_to_tracks(rows):
    """Rows (logger column order, numbers or strings) -> {rb_id: Track}.

    Frames can arrive out of order over Wi-Fi: sort by frame and keep only the
    first row received for each (frame, rb_id).
    """
    if len(rows) == 0:
        return {}
    a = np.array([[float(v) for v in r] for r in rows], dtype=float)
    tracks = {}
    for rid in np.unique(a[:, 3]).astype(int):
        b = a[a[:, 3] == rid]
        # stable sort keeps arrival order inside a frame, so np.unique picks the first arrival
        b = b[np.argsort(b[:, 1], kind="stable")]
        _, first = np.unique(b[:, 1], return_index=True)
        b = b[first]
        tracks[rid] = Track(rid, b[:, 1].astype(np.int64), b[:, 2], b[:, 4:7] * 1000.0,
                            b[:, 7:11], b[:, 11] > 0.5, b[:, 12] * 1000.0)
    return tracks


def load_csv(path):
    """Read a mocap_logger.py CSV -> {rb_id: Track} (sorted by frame, duplicates dropped)."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != COLUMNS:
            raise ValueError(f"{path}: unexpected columns {header}")
        rows = [r for r in reader if r]
    return rows_to_tracks(rows)


def write_rows_csv(path, rows):
    """Save raw rows in exactly the logger's CSV format (so every tool can replay them)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow(format_row(r))


def get_track(tracks, rid, what="rigid body"):
    if rid not in tracks:
        raise SystemExit(f"{what} ID {rid} is not in the data (found IDs {sorted(tracks)}).")
    return tracks[rid]


# ------------------------------------------------------------ transforms ---
def tip_world(track, tip_body_mm):
    """World position (mm) of a body-frame point for every sample in `track`."""
    return np.einsum("nij,j->ni", track.R(), tip_body_mm) + track.pos_mm


def pair_frames(a, b):
    """Keep only frames present (and valid) in both tracks. Returns (a', b')."""
    a, b = a.only_valid(), b.only_valid()
    common, ia, ib = np.intersect1d(a.frame, b.frame, return_indices=True)
    return a.subset(ia), b.subset(ib)


def tip_in_body_frame(ref, tool, tip_body_mm):
    """Tool-tip positions expressed in the `ref` rigid body's frame (e.g. glasses).

    Only frames where both bodies are tracking-valid are used.
    Returns (frames, points_mm (N, 3)).
    """
    ref, tool = pair_frames(ref, tool)
    p_world = tip_world(tool, tip_body_mm)
    # p_ref = R_ref^T (p_world - t_ref)
    p_ref = np.einsum("nji,nj->ni", ref.R(), p_world - ref.pos_mm)
    return ref.frame, p_ref


def similarity_matrix(s, R, t):
    """4x4 matrix for p' = s R p + t."""
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def apply_T(T, pts):
    pts = np.asarray(pts, dtype=float)
    return pts @ T[:3, :3].T + T[:3, 3]


def save_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


def load_json(path):
    with open(path) as f:
        return json.load(f)


def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S")
