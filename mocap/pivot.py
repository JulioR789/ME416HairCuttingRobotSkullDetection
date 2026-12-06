"""Pivot calibration: find a tool tip from a rigid body rotated about a fixed point.

For every frame i the tip (fixed in the body frame, p_tip) lands on the same
world point (p_pivot):
        R_i @ p_tip + t_i = p_pivot
Stack all frames as one linear least-squares problem:
        [R_i | -I] [p_tip; p_pivot] = -t_i
"""
import numpy as np
from scipy.spatial.transform import Rotation


def solve_pivot(R, t):
    """R (N,3,3) body->world, t (N,3) mm. Returns tip_body, pivot_world, residuals (N,) mm."""
    n = len(R)
    A = np.zeros((3 * n, 6))
    A[:, :3] = R.reshape(3 * n, 3)
    A[:, 3:] = -np.tile(np.eye(3), (n, 1))
    b = -t.reshape(3 * n)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    tip, pivot = x[:3], x[3:]
    resid = np.linalg.norm(np.einsum("nij,j->ni", R, tip) + t - pivot, axis=1)
    return tip, pivot, resid


def rotation_spread(R, max_pairs_frames=300):
    """How much the body rotated, in degrees.

    spread     = largest rotation angle between any two frames
    axis_sd    = std dev of the rotation (about the mean orientation) along its
                 three principal axes, largest first. If the 2nd value is tiny,
                 the body only turned about one axis, and then the tip's position
                 along that axis cannot be determined.
    """
    rots = Rotation.from_matrix(R)
    idx = np.linspace(0, len(R) - 1, min(len(R), max_pairs_frames)).astype(int)
    q = rots[idx].as_quat()
    # angle between two unit quaternions: 2 acos(|q1 . q2|)
    dots = np.clip(np.abs(q @ q.T), 0.0, 1.0)
    spread = np.degrees(2 * np.arccos(dots.min()))
    rel = (rots.mean().inv() * rots).as_rotvec()
    sv = np.linalg.svd(rel - rel.mean(axis=0), compute_uv=False) / np.sqrt(max(len(R) - 1, 1))
    return float(spread), np.degrees(sv)


def calibrate(track, min_spread_deg=30.0, min_second_axis_deg=15.0, outlier_mm=2.0):
    """Pivot-calibrate one Track (from mocap_io). Returns a result dict + list of warnings."""
    n_all = len(track)
    track = track.only_valid()
    n_valid = len(track)
    if n_valid < 50:
        raise ValueError(f"Only {n_valid} tracking-valid frames (of {n_all}); need at least 50.")
    R, t = track.R(), track.pos_mm
    tip, pivot, resid = solve_pivot(R, t)

    # One round of outlier rejection (bumps, slips, marker swaps), then solve again.
    thresh = max(outlier_mm, 4.0 * float(np.median(resid)))
    keep = resid <= thresh
    if keep.sum() >= 50 and not keep.all():
        R, t, frames = R[keep], t[keep], track.frame[keep]
        tip, pivot, resid = solve_pivot(R, t)
    else:
        frames = track.frame
    spread, axis_sd = rotation_spread(R)

    warnings = []
    if spread < min_spread_deg:
        warnings.append(f"Rotation spread is only {spread:.1f} deg (want >= {min_spread_deg:g}). "
                        f"Tilt the tool further in every direction; the result is unreliable.")
    if axis_sd[1] < min_second_axis_deg / 2:
        warnings.append(f"Almost all rotation is about one axis (2nd axis only {axis_sd[1]:.1f} deg std). "
                        f"Rock the tool in two directions (a cone), not just twist or swing it.")
    rms = float(np.sqrt(np.mean(resid ** 2)))
    if rms > 1.0:
        warnings.append(f"RMS {rms:.2f} mm is high; the tip may have slipped, or the pivot was not fixed.")

    result = {
        "rb_id": int(track.rb_id),
        "tip_body_mm": tip.round(4).tolist(),
        "pivot_world_mm": pivot.round(4).tolist(),
        "tip_length_mm": round(float(np.linalg.norm(tip)), 4),
        "rms_mm": round(rms, 4),
        "max_residual_mm": round(float(resid.max()), 4),
        "frames_total": n_all,
        "frames_valid": n_valid,
        "frames_used": int(len(R)),
        "rotation_spread_deg": round(spread, 2),
        "rotation_axis_sd_deg": np.round(axis_sd, 2).tolist(),
        "warnings": warnings,
    }
    return result, resid, frames
