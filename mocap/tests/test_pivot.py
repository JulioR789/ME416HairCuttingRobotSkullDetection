import json
import os

import numpy as np
import pytest

import mocap_io as io
import natnet_live
import pivot_calibrate
from pivot import calibrate, solve_pivot
from synth import FakeNatNetClient, noisy_rotation, pivot_rows, random_rotations_about

TIP = np.array([12.0, -148.0, 31.0])          # body frame, mm
PIVOT = np.array([210.0, 905.0, -330.0])      # world, mm


def test_exact_solution_without_noise():
    rng = np.random.default_rng(0)
    R = random_rotations_about(np.eye(3), 100, 40, rng)
    t = PIVOT - np.einsum("nij,j->ni", R, TIP)
    tip, piv, resid = solve_pivot(R, t)
    assert np.allclose(tip, TIP, atol=1e-8) and np.allclose(piv, PIVOT, atol=1e-8)
    assert resid.max() < 1e-8


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_recovers_tip_with_noise(seed):
    """0.1 mm position noise and 0.05 deg rotation noise: tip within 0.5 mm."""
    rng = np.random.default_rng(seed)
    tracks = io.rows_to_tracks(pivot_rows(TIP, PIVOT, 1500, 40, rng))
    res, resid, _ = calibrate(tracks[5])
    assert np.linalg.norm(np.array(res["tip_body_mm"]) - TIP) < 0.5
    assert np.linalg.norm(np.array(res["pivot_world_mm"]) - PIVOT) < 0.5
    assert res["rms_mm"] < 0.5
    assert res["warnings"] == []


def test_invalid_frames_are_rejected():
    rng = np.random.default_rng(4)
    rows = pivot_rows(TIP, PIVOT, 600, 40, rng)
    for r in rows[::10]:          # every 10th frame: tracking lost, garbage pose
        r[4:7] = [9.9, 9.9, 9.9]
        r[11] = 0
    res, _, _ = calibrate(io.rows_to_tracks(rows)[5])
    assert res["frames_valid"] == 540
    assert np.linalg.norm(np.array(res["tip_body_mm"]) - TIP) < 0.5


def test_outlier_frames_dropped():
    rng = np.random.default_rng(5)
    rows = pivot_rows(TIP, PIVOT, 600, 40, rng)
    for r in rows[::50]:          # valid but bumped by 15 mm (tip slipped)
        r[4] += 0.015
    res, _, _ = calibrate(io.rows_to_tracks(rows)[5])
    assert res["frames_used"] <= 600 - 12
    assert np.linalg.norm(np.array(res["tip_body_mm"]) - TIP) < 0.5


def test_small_rotation_warns():
    rng = np.random.default_rng(6)
    res, _, _ = calibrate(io.rows_to_tracks(pivot_rows(TIP, PIVOT, 600, 6, rng))[5])
    assert any("spread" in w for w in res["warnings"])


def test_single_axis_rotation_warns():
    rng = np.random.default_rng(7)
    rows = pivot_rows(TIP, PIVOT, 600, 45, rng, axes=[0.0, 0.3, 1.0])
    res, _, _ = calibrate(io.rows_to_tracks(rows)[5])
    assert any("one axis" in w for w in res["warnings"])


def test_cli_from_csv_out_of_order(tmp_path, cfg_file):
    rng = np.random.default_rng(8)
    rows = pivot_rows(TIP, PIVOT, 800, 40, rng)
    rows = rows[::-1] + rows[:50]          # reversed order + duplicated frames
    csv_path = str(tmp_path / "pivot.csv")
    io.write_rows_csv(csv_path, rows)
    out = str(tmp_path / "ptr.json")
    pivot_calibrate.main(["--name", "pointer", "--csv", csv_path, "--config", cfg_file, "--out", out])
    d = json.load(open(out))
    assert d["rb_id"] == 5 and d["frames_total"] == 800
    assert np.linalg.norm(np.array(d["tip_body_mm"]) - TIP) < 0.5
    assert os.path.exists(str(tmp_path / "ptr_residuals.csv"))


def test_live_mode_with_fake_client(tmp_path, cfg_file, monkeypatch):
    rng = np.random.default_rng(9)
    Rs = random_rotations_about(np.eye(3), 5000, 40, rng)

    def poses(frame):
        R = Rs[frame % len(Rs)]
        return [(5, noisy_rotation(R, 0.05, rng), PIVOT - R @ TIP + rng.normal(scale=0.1, size=3), 1),
                (22, np.eye(3), np.zeros(3), 1)]

    monkeypatch.setattr(natnet_live, "make_natnet_client", lambda: FakeNatNetClient(poses, rate=500))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    res = pivot_calibrate.main(["--name", "pointer", "--live", "1.0", "--config", cfg_file])
    assert res["frames_used"] > 100
    assert np.linalg.norm(np.array(res["tip_body_mm"]) - TIP) < 0.5
    assert os.path.exists(os.path.join(str(tmp_path / "calib_dir"), "pointer_tip.json"))
    assert len(os.listdir(str(tmp_path / "logs_dir"))) == 1     # raw recording kept for replay
