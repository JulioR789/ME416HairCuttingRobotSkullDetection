"""Synthetic mocap data for the tests: logger-format rows and a fake NatNet client."""
import threading
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def pose_row(frame, rb_id, R, t_mm, valid=1, recv=None, stamp=None):
    """One logger row (metres, quaternion xyzw) for a body pose R, t (mm)."""
    q = Rotation.from_matrix(R).as_quat()
    x, y, z = np.asarray(t_mm) / 1000.0
    stamp = frame / 120.0 if stamp is None else stamp
    recv = 1.8e9 + stamp if recv is None else recv
    return [recv, frame, stamp, rb_id, x, y, z, q[0], q[1], q[2], q[3], valid, 0.0002]


def random_rotations_about(R0, n, max_deg, rng, axes=None):
    """n rotations within max_deg of R0, about random axes (or the given single axis)."""
    out = []
    for _ in range(n):
        ax = rng.normal(size=3) if axes is None else np.asarray(axes, float)
        ax /= np.linalg.norm(ax)
        ang = np.radians(rng.uniform(-max_deg, max_deg))
        out.append(Rotation.from_rotvec(ax * ang).as_matrix() @ R0)
    return np.array(out)


def noisy_rotation(R, deg, rng):
    return Rotation.from_rotvec(np.radians(deg) * rng.normal(size=3)).as_matrix() @ R


def pivot_rows(tip_body, pivot_world, n, max_deg, rng, rb_id=5, pos_noise=0.1, rot_noise_deg=0.05,
               axes=None):
    """Rows for a body rotating about a fixed tip, with measurement noise."""
    R0 = Rotation.from_euler("xyz", [20, -30, 10], degrees=True).as_matrix()
    rows = []
    for i, R in enumerate(random_rotations_about(R0, n, max_deg, rng, axes)):
        t = pivot_world - R @ tip_body
        Rm = noisy_rotation(R, rot_noise_deg, rng)
        tm = t + rng.normal(scale=pos_noise, size=3)
        rows.append(pose_row(i, rb_id, Rm, tm))
    return rows


def touch_rows(points_glasses, tip_body, glasses_id, pointer_id, rng, frame0=0, R_g=None, t_g=None,
               jitter_mm=0.0):
    """Rows for glasses + pointer where the pointer tip is at each point (glasses frame).

    One frame per point. The glasses pose is fixed (or given); the pointer orientation
    is random per frame, so the tip math is exercised properly.
    """
    R_g = Rotation.from_euler("xyz", [5, 40, -3], degrees=True).as_matrix() if R_g is None else R_g
    t_g = np.array([150.0, 1600.0, -250.0]) if t_g is None else t_g
    rows = []
    for k, p in enumerate(np.atleast_2d(points_glasses)):
        f = frame0 + k
        p = p + (rng.normal(scale=jitter_mm, size=3) if jitter_mm else 0)
        tip_world = R_g @ p + t_g
        R_p = Rotation.from_euler("xyz", rng.uniform(-40, 40, size=3), degrees=True).as_matrix()
        t_p = tip_world - R_p @ tip_body
        rows.append(pose_row(f, glasses_id, R_g, t_g))
        rows.append(pose_row(f, pointer_id, R_p, t_p))
    return rows


class FakeNatNetClient:
    """Stands in for NatNetClient: calls the listener at `rate` Hz from a thread.

    pose_fn(frame) -> list of (rb_id, R, t_mm, valid) for that frame.
    """

    def __init__(self, pose_fn, rate=240.0, markers_fn=None):
        self.pose_fn, self.rate, self.markers_fn = pose_fn, rate, markers_fn
        self.new_frame_with_data_listener = None
        self._stop = threading.Event()

    # NatNetClient API used by natnet_live.LiveMocap
    def set_server_address(self, a): pass
    def set_client_address(self, a): pass
    def set_use_multicast(self, m): pass
    def set_print_level(self, n): pass
    def connected(self): return True
    def get_server_version(self): return (3, 4, 0, 0)

    def run(self):
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def shutdown(self):
        self._stop.set()

    def _loop(self):
        frame = 0
        while not self._stop.is_set():
            bodies = []
            for rb_id, R, t_mm, valid in self.pose_fn(frame):
                q = Rotation.from_matrix(R).as_quat()
                bodies.append(SimpleNamespace(id_num=rb_id, pos=tuple(np.asarray(t_mm) / 1000.0),
                                              rot=tuple(q), tracking_valid=bool(valid), error=0.0002))
            mocap = SimpleNamespace(rigid_body_data=SimpleNamespace(rigid_body_list=bodies))
            if self.markers_fn:
                # markers_fn(frame) -> list of (rb_id, marker_no, pos_m, param, residual_mm)
                mocap.labeled_marker_data = SimpleNamespace(labeled_marker_list=[
                    SimpleNamespace(id_num=(rb << 16) | k, pos=pos, param=param, residual=res)
                    for rb, k, pos, param, res in self.markers_fn(frame)])
            if self.new_frame_with_data_listener:
                self.new_frame_with_data_listener(
                    {"mocap_data": mocap, "frame_number": frame, "timestamp": frame / self.rate})
            frame += 1
            time.sleep(1.0 / self.rate)
