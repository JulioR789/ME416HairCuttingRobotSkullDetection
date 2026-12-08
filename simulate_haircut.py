import os
import sys
import types
import json
import time
import pickle
import threading
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
import numpy as np
import trimesh

# Optional pyserial for live ESP32 USB serial bridge
try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


# Mock legacy chumpy module so generic_model.pkl unpickles cleanly on Python 3.13
class _DummyChumpyArray:
    def __setstate__(self, state):
        if isinstance(state, dict) and "x" in state:
            self.x = state["x"]
        elif isinstance(state, tuple):
            for item in state:
                if isinstance(item, dict) and "x" in item:
                    self.x = item["x"]
                    break

    def __array__(self, dtype=None):
        return np.asarray(self.x, dtype=dtype)


_chumpy_mock = types.ModuleType("chumpy")
_chumpy_ch = types.ModuleType("chumpy.ch")
_chumpy_ch.Ch = _DummyChumpyArray
_chumpy_mock.ch = _chumpy_ch
_chumpy_mock.Ch = _DummyChumpyArray
sys.modules["chumpy"] = _chumpy_mock
sys.modules["chumpy.ch"] = _chumpy_ch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STL_PATH = os.path.join(BASE_DIR, "output", "safe_skull_boundary.stl")
MODEL_PATH = os.path.join(BASE_DIR, "model", "generic_model.pkl")
MASKS_PATH = os.path.join(BASE_DIR, "model", "FLAME_masks.pkl")
PORT = 8050

# Mechanical safe travel cap: 40.0 mm max extension (prevents shroud flexing),
# preserving exact 18.75 mm/s actuator velocity (40mm / 60mm * 3200ms = 2133.3ms)
ESP32_MAX_TRAVEL_MM = 40.0
ESP32_SPEED_MM_PER_SEC = 60.0 / 3.2  # 18.75 mm/s
ESP32_MAX_TRAVEL_MS = (ESP32_MAX_TRAVEL_MM / ESP32_SPEED_MM_PER_SEC) * 1000.0  # 2133.3 ms
ESP32_DEADBAND_MM = 5.0


class HardwareBridge:
    """
    Non-blocking, preemptive hardware bridge for the dual-actuator ESP32 controller
    (M1: GPIO 4/2 + M2: GPIO 27/13 driven simultaneously).
    Caps max extension at 40.0 mm and overwrites pending/in-flight commands
    immediately when a newer zone or home command arrives.
    """
    def __init__(self):
        self.lock = threading.Lock()
        self.ser = None
        self.port_name = None
        self.connected = False
        self.last_tx_cmd = "home"
        self.last_rx_line = "[INIT] Waiting for Dual-Actuator ESP32 serial..."
        self.esp32_reported_pos_mm = 0.0
        self.esp32_target_pos_mm = 0.0
        self.esp32_is_moving = False
        self.last_motion_update_t = time.time()
        self.serial_log = []

        # Preemptive latest-command slot (overwrites stale commands)
        self._pending_cmd = None
        self._cmd_event = threading.Event()
        self._worker_started = False

        # Clipper Mocap Pose State (6-DOF: x, y, z in mm + nx, ny, nz shroud axis + tx, ty, tz roll tangent)
        self.mocap_connected = False
        self.mocap_source = "OptiTrack NatNet Stream"
        self.mocap_pose = {
            "x": 0.0, "y": 95.0, "z": 20.0,
            "nx": 0.0, "ny": 1.0, "nz": 0.2,
            "tx": 1.0, "ty": 0.0, "tz": 0.0,
            "has_tangent": False,
            "timestamp": 0.0,
            "valid": False,
        }

    def _start_tx_worker(self):
        if not self._worker_started:
            self._worker_started = True
            threading.Thread(target=self._tx_worker_loop, daemon=True).start()

    def _advance_estimated_position_locked(self):
        now = time.time()
        dt = max(0.0, now - self.last_motion_update_t)
        self.last_motion_update_t = now
        if self.esp32_is_moving:
            diff = self.esp32_target_pos_mm - self.esp32_reported_pos_mm
            step = ESP32_SPEED_MM_PER_SEC * dt
            if abs(diff) <= step:
                self.esp32_reported_pos_mm = self.esp32_target_pos_mm
                self.esp32_is_moving = False
            else:
                self.esp32_reported_pos_mm += (step if diff > 0 else -step)

    def log_line(self, line):
        with self.lock:
            self.serial_log.append(line)
            if len(self.serial_log) > 30:
                self.serial_log.pop(0)

    def list_ports(self):
        if not HAS_SERIAL:
            return []
        return [p.device for p in serial.tools.list_ports.comports()]

    def connect(self, port_name, baud=115200):
        if not HAS_SERIAL:
            return False, "pyserial not installed (run: pip install pyserial)"
        self.disconnect()
        self._start_tx_worker()
        try:
            self.ser = serial.Serial(port_name, baudrate=baud, timeout=0.05, write_timeout=0.1)
            time.sleep(1.5)  # Allow ESP32 auto-reset on serial open
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            self.port_name = port_name
            self.connected = True
            with self.lock:
                self.esp32_reported_pos_mm = 0.0
                self.esp32_target_pos_mm = 0.0
                self.esp32_is_moving = False
                self.last_motion_update_t = time.time()
            self.log_line(f"[HOST] Connected to {port_name} @ {baud} (Dual Sync M1[4,2]+M2[27,13] | Max {ESP32_MAX_TRAVEL_MM:.0f}mm)")
            threading.Thread(target=self._read_loop, daemon=True).start()
            return True, f"Connected to {port_name}"
        except Exception as exc:
            self.ser = None
            self.connected = False
            return False, str(exc)

    def disconnect(self):
        self.connected = False
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
        self.port_name = None

    def send_command(self, cmd_str, preempt=True):
        """
        Clamps any goto target to ESP32_MAX_TRAVEL_MM (40.0 mm), overwrites any
        unsent command in `_pending_cmd`, and preempts active motion immediately.
        """
        cmd_clean = cmd_str.strip()
        if not cmd_clean:
            return

        lower = cmd_clean.lower()
        was_moving = False
        with self.lock:
            self._advance_estimated_position_locked()
            was_moving = self.esp32_is_moving

            if lower.startswith("goto "):
                try:
                    val = float(lower.split()[1])
                    val = max(0.0, min(ESP32_MAX_TRAVEL_MM, val))
                    cmd_clean = f"goto {int(round(val))}"
                    if abs(val - self.esp32_reported_pos_mm) >= ESP32_DEADBAND_MM or preempt:
                        self.esp32_target_pos_mm = val
                        self.esp32_is_moving = abs(val - self.esp32_reported_pos_mm) > 0.5
                except ValueError:
                    pass
            elif lower == "home":
                self.esp32_target_pos_mm = 0.0
                self.esp32_is_moving = True
            elif lower == "stop":
                self.esp32_target_pos_mm = self.esp32_reported_pos_mm
                self.esp32_is_moving = False

            self.last_tx_cmd = cmd_clean
            self._pending_cmd = (cmd_clean, preempt and was_moving and lower != "stop")

        if preempt and was_moving and lower != "stop":
            self.log_line(f"PREEMPT > stop + {cmd_clean}")
        else:
            self.log_line(f"TX > {cmd_clean}")

        self._start_tx_worker()
        self._cmd_event.set()

    def _tx_worker_loop(self):
        while True:
            self._cmd_event.wait()
            self._cmd_event.clear()

            with self.lock:
                item = self._pending_cmd
                self._pending_cmd = None

            if item is None:
                continue

            cmd_clean, send_stop_first = item
            if self.connected and self.ser is not None:
                try:
                    self.ser.reset_output_buffer()
                    if send_stop_first:
                        self.ser.write(b"stop\n")
                        self.ser.flush()
                    self.ser.write((cmd_clean + "\n").encode("utf-8"))
                    self.ser.flush()
                except Exception as exc:
                    self.log_line(f"[ERR] Serial write failed: {exc}")
                    self.disconnect()

    def _read_loop(self):
        while self.connected and self.ser is not None:
            try:
                raw = self.ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                self.log_line(f"RX < {line}")
                with self.lock:
                    self.last_rx_line = line
                    self.last_motion_update_t = time.time()
                    if "Position:" in line:
                        parts = line.split("Position:")[1].strip().split()
                        if parts:
                            try:
                                pos_val = float(parts[0])
                                self.esp32_reported_pos_mm = pos_val
                                if "[STOP]" in line:
                                    if self._pending_cmd is None and not self.esp32_is_moving:
                                        self.esp32_target_pos_mm = pos_val
                                    self.esp32_is_moving = False
                            except ValueError:
                                pass
                    elif "Target:" in line:
                        try:
                            t_str = line.split("Target:")[1].split("mm")[0].strip()
                            self.esp32_target_pos_mm = float(t_str)
                            self.esp32_is_moving = True
                        except ValueError:
                            pass
            except Exception:
                time.sleep(0.02)

    def update_mocap_pose(self, pose_dict):
        with self.lock:
            has_tang = all(k in pose_dict for k in ("tx", "ty", "tz"))
            self.mocap_pose.update({
                "x": float(pose_dict.get("x", self.mocap_pose["x"])),
                "y": float(pose_dict.get("y", self.mocap_pose["y"])),
                "z": float(pose_dict.get("z", self.mocap_pose["z"])),
                "nx": float(pose_dict.get("nx", self.mocap_pose["nx"])),
                "ny": float(pose_dict.get("ny", self.mocap_pose["ny"])),
                "nz": float(pose_dict.get("nz", self.mocap_pose["nz"])),
                "tx": float(pose_dict.get("tx", self.mocap_pose["tx"])),
                "ty": float(pose_dict.get("ty", self.mocap_pose["ty"])),
                "tz": float(pose_dict.get("tz", self.mocap_pose["tz"])),
                "has_tangent": has_tang,
                "timestamp": time.time(),
                "valid": True,
            })
            self.mocap_connected = True

    def get_state(self):
        with self.lock:
            self._advance_estimated_position_locked()
            return {
                "has_pyserial": HAS_SERIAL,
                "ports": self.list_ports(),
                "serial_connected": self.connected,
                "port_name": self.port_name,
                "last_tx_cmd": self.last_tx_cmd,
                "last_rx_line": self.last_rx_line,
                "esp32_reported_pos_mm": round(self.esp32_reported_pos_mm, 2),
                "esp32_target_pos_mm": round(self.esp32_target_pos_mm, 2),
                "esp32_is_moving": self.esp32_is_moving,
                "serial_log": list(self.serial_log[-10:]),
                "mocap_connected": self.mocap_connected,
                "mocap_source": self.mocap_source,
                "mocap_pose": dict(self.mocap_pose),
            }


BRIDGE = HardwareBridge()


def load_canonical_zone_anchors():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(MASKS_PATH)):
        return None

    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f, encoding="latin1")
    with open(MASKS_PATH, "rb") as f:
        masks = pickle.load(f, encoding="latin1")

    v_tmpl = np.asarray(model_data["v_template"], dtype=np.float32)
    vmin = v_tmpl.min(axis=0)
    vmax = v_tmpl.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-5)
    v_norm = (v_tmpl - vmin) / span

    scalp_idx = np.asarray(masks["scalp"], dtype=np.int64)
    ear_idx = np.concatenate([
        np.asarray(masks.get("left_ear", []), dtype=np.int64),
        np.asarray(masks.get("right_ear", []), dtype=np.int64),
    ])

    scalp_pts = np.round(v_norm[scalp_idx[::2]], 4).ravel().tolist()
    ear_pts = np.round(v_norm[ear_idx[::2]], 4).ravel().tolist() if len(ear_idx) > 0 else []

    return {
        "scalp_norm_pts": scalp_pts,
        "ear_norm_pts": ear_pts,
    }


def build_head_and_zones_json():
    has_stl = os.path.exists(DEFAULT_STL_PATH)
    if has_stl:
        mesh = trimesh.load(DEFAULT_STL_PATH, process=False)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        source_name = "output/safe_skull_boundary.stl"
    else:
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=85.0)
        mesh.vertices[:, 0] *= 0.88
        mesh.vertices[:, 1] *= 1.18
        mesh.vertices[:, 2] *= 1.05
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        source_name = "Parametric Head (Upload .STL above)"

    verts = verts - verts.mean(axis=0)

    payload = {
        "vertices": np.round(verts, 2).ravel().tolist(),
        "faces": faces.ravel().tolist(),
        "source_name": source_name,
        "anchors": load_canonical_zone_anchors(),
    }
    return json.dumps(payload)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AutoTrim — 4-Mode Digital Twin & Haircut Simulator</title>
  <style>
    * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
    body { margin: 0; overflow: hidden; background: #0f172a; color: #f1f5f9; display: flex; height: 100vh; }

    #sidebar {
      width: 405px; background: #1e293b; padding: 16px; overflow-y: auto;
      border-right: 1px solid #334155; display: flex; flex-direction: column; gap: 12px; z-index: 10;
    }

    .ui-switcher {
      display: flex; background: #0f172a; border-radius: 10px; padding: 4px; border: 1px solid #334155;
    }
    .ui-tab {
      flex: 1; padding: 8px; text-align: center; font-size: 12px; font-weight: 700;
      border-radius: 7px; cursor: pointer; color: #94a3b8; transition: 0.2s; border: none; background: transparent;
    }
    .ui-tab.active {
      background: #3b82f6; color: #ffffff; box-shadow: 0 2px 8px rgba(59, 130, 246, 0.35);
    }

    /* 4-Mode Digital Twin Control Matrix */
    .twin-box {
      background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 11px 12px;
      display: flex; flex-direction: column; gap: 8px;
    }
    .twin-header { display: flex; justify-content: space-between; align-items: center; }
    .twin-title { font-size: 10.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.7px; color: #94a3b8; }
    .mode-pill {
      font-size: 10.5px; font-weight: 800; padding: 3px 9px; border-radius: 99px;
      background: #1e293b; color: #38bdf8; border: 1px solid #38bdf8;
    }
    .mode-pill.mirror-act { color: #fbbf24; border-color: #fbbf24; }
    .mode-pill.mirror-mocap { color: #c084fc; border-color: #c084fc; }
    .mode-pill.mirror-full { color: #34d399; border-color: #34d399; }

    .switch-row {
      display: flex; align-items: center; justify-content: space-between;
      background: #1e293b; padding: 7px 10px; border-radius: 7px; border: 1px solid #334155;
    }
    .switch-info { display: flex; flex-direction: column; }
    .switch-name { font-size: 12px; font-weight: 700; color: #f8fafc; }
    .switch-sub { font-size: 10.5px; color: #94a3b8; }
    .live-tag {
      font-size: 9.5px; font-weight: 800; background: rgba(192, 132, 252, 0.15);
      color: #c084fc; border: 1px solid rgba(192, 132, 252, 0.4); border-radius: 4px;
      padding: 1px 5px; margin-left: 5px;
    }
    .preempt-tag {
      font-size: 9.5px; font-weight: 800; background: rgba(251, 191, 36, 0.15);
      color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.4); border-radius: 4px;
      padding: 1px 5px; margin-left: 5px;
    }

    /* Toggle Switch */
    .toggle-switch { position: relative; display: inline-block; width: 40px; height: 22px; flex-shrink: 0; }
    .toggle-switch input { opacity: 0; width: 0; height: 0; }
    .slider-round {
      position: absolute; cursor: pointer; inset: 0; background-color: #334155;
      transition: .2s; border-radius: 99px;
    }
    .slider-round:before {
      position: absolute; content: ""; height: 16px; width: 16px; left: 3px; bottom: 3px;
      background-color: white; transition: .2s; border-radius: 50%;
    }
    input:checked + .slider-round { background-color: #10b981; }
    input:checked + .slider-round:before { transform: translateX(18px); }

    .model-bar {
      background: #0f172a; border: 1px dashed #475569; border-radius: 9px; padding: 8px 11px;
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
    }
    .model-info { display: flex; flex-direction: column; overflow: hidden; }
    .model-label { font-size: 10px; text-transform: uppercase; color: #94a3b8; font-weight: 700; letter-spacing: 0.5px; }
    .model-name { font-size: 11.5px; font-weight: 600; color: #38bdf8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .upload-btn {
      background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 6px;
      padding: 5px 9px; font-size: 11px; font-weight: 600; cursor: pointer; white-space: nowrap;
    }
    .upload-btn:hover { background: #334155; border-color: #38bdf8; }

    .brand-header h1 { font-size: 19px; margin: 0; color: #f8fafc; letter-spacing: -0.3px; }
    .brand-header p { font-size: 12px; color: #94a3b8; margin: 3px 0 0 0; line-height: 1.4; }

    .section-title {
      font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.8px;
      color: #94a3b8; margin: 0 0 7px 0;
    }

    .preset-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .preset-card {
      background: #0f172a; border: 2px solid #334155; border-radius: 10px; padding: 10px;
      cursor: pointer; text-align: left; transition: all 0.15s ease; display: flex; flex-direction: column; gap: 3px;
    }
    .preset-card:hover { border-color: #60a5fa; transform: translateY(-1px); }
    .preset-card.selected {
      border-color: #38bdf8; background: rgba(56, 189, 248, 0.12);
      box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.4);
    }
    .preset-top { display: flex; justify-content: space-between; align-items: center; }
    .preset-name { font-size: 13px; font-weight: 700; color: #f8fafc; }
    .preset-badge {
      font-size: 9.5px; font-weight: 700; padding: 2px 6px; border-radius: 99px;
      background: #1e293b; color: #38bdf8; border: 1px solid #334155;
    }
    .preset-desc { font-size: 11px; color: #94a3b8; line-height: 1.3; }
    .preset-specs { font-size: 10.5px; color: #cbd5e1; font-weight: 600; margin-top: 2px; }

    .recipe-summary {
      background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 10px;
      display: flex; flex-direction: column; gap: 7px;
    }
    .recipe-pills { display: flex; gap: 6px; flex-wrap: wrap; }
    .pill {
      background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 5px 7px;
      font-size: 11px; color: #e2e8f0; flex: 1; min-width: 72px; text-align: center;
    }
    .pill span { display: block; font-size: 9.5px; color: #94a3b8; text-transform: uppercase; }
    .pill strong { font-size: 12.5px; color: #38bdf8; }

    .drawer-toggle {
      width: 100%; background: #0f172a; border: 1px solid #334155; color: #cbd5e1;
      padding: 8px 11px; border-radius: 8px; font-size: 11.5px; font-weight: 600;
      cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    }
    .drawer-toggle:hover { border-color: #64748b; }
    .drawer-content {
      display: none; background: #0f172a; border: 1px solid #334155; border-top: none;
      border-radius: 0 0 8px 8px; padding: 11px; margin-top: -6px;
    }
    .drawer-content.open { display: block; }

    .progress-wrap { background: #0f172a; border-radius: 8px; padding: 9px 11px; border: 1px solid #334155; }
    .progress-header { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 5px; }
    .progress-bar-bg { height: 7px; background: #1e293b; border-radius: 99px; overflow: hidden; }
    .progress-bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #38bdf8, #10b981); transition: width 0.15s; }

    .card { background: #0f172a; border: 1px solid #334155; border-radius: 9px; padding: 10px; }
    .card h2 { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; margin: 0 0 7px 0; color: #94a3b8; }
    .zone-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; font-size: 12px; }
    .zone-label { display: flex; align-items: center; gap: 6px; font-weight: 600; }
    .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
    input[type="range"] { width: 105px; accent-color: #38bdf8; }
    .val-tag { width: 72px; text-align: right; font-variant-numeric: tabular-nums; color: #7dd3fc; font-weight: 600; font-size: 11px; }

    .btn-row { display: flex; gap: 7px; flex-wrap: wrap; }
    button.action-btn {
      flex: 1; padding: 10px 11px; border: none; border-radius: 8px; font-weight: 700;
      cursor: pointer; font-size: 12.5px; transition: 0.15s;
    }
    .btn-start { background: linear-gradient(135deg, #10b981, #059669); color: #ffffff; }
    .btn-start:hover { filter: brightness(1.08); }
    .btn-home { background: #0284c7; color: #ffffff; border: 1px solid #38bdf8; }
    .btn-home:hover { background: #0369a1; }
    .btn-reset { background: #334155; color: #f1f5f9; }
    .btn-reset:hover { background: #475569; }
    .btn-mini {
      padding: 6px 9px; border-radius: 6px; border: 1px solid #475569; background: #1e293b;
      color: #e2e8f0; font-size: 11px; font-weight: 600; cursor: pointer;
    }
    .btn-mini:hover { background: #334155; border-color: #38bdf8; }

    .telemetry-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 11.5px; }
    .tele-box { background: #1e293b; padding: 6px 8px; border-radius: 6px; border: 1px solid #334155; }
    .tele-title { color: #94a3b8; font-size: 9.5px; }
    .tele-val { font-size: 12.5px; font-weight: 700; margin-top: 2px; }
    .toggle-row { display: flex; align-items: center; justify-content: space-between; font-size: 11.5px; margin-top: 5px; }

    .serial-box {
      background: #020617; border: 1px solid #334155; border-radius: 6px; padding: 7px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10.5px;
      color: #a5f3fc; height: 86px; overflow-y: auto; line-height: 1.4;
    }
    .serial-controls { display: flex; gap: 5px; margin-bottom: 6px; }
    select, input[type="text"] {
      background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 6px;
      padding: 5px 7px; font-size: 11px; flex: 1;
    }

    #viewport { flex: 1; position: relative; cursor: crosshair; }
    #viewport.orbit-mode { cursor: grab; }
    #viewport.dragging { cursor: grabbing; }

    #floating-bar {
      position: absolute; bottom: 18px; left: 50%; transform: translateX(-50%);
      background: rgba(15, 23, 42, 0.92); backdrop-filter: blur(8px);
      border: 1px solid #334155; border-radius: 99px; padding: 6px 10px;
      display: flex; align-items: center; gap: 8px; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }
    .pill-btn {
      border: none; border-radius: 99px; padding: 7px 14px; font-size: 12px; font-weight: 700;
      cursor: pointer; transition: 0.15s;
    }
    .pill-cut { background: #10b981; color: #042f2e; }
    .pill-orbit { background: #3b82f6; color: #ffffff; }
    .pill-cam { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 6px 10px; }
    .pill-cam:hover { background: #334155; }

    #safety-banner {
      position: absolute; top: 16px; left: 50%; transform: translateX(-50%);
      background: rgba(15, 23, 42, 0.90); border: 1px solid #334155; border-radius: 99px;
      padding: 7px 16px; font-size: 12px; font-weight: 600; pointer-events: none;
      display: flex; align-items: center; gap: 8px; white-space: nowrap;
    }
    .dot-safe { width: 9px; height: 9px; border-radius: 50%; background: #10b981; display: inline-block; }
    .dot-stop { width: 9px; height: 9px; border-radius: 50%; background: #ef4444; display: inline-block; }

    .badge-safe { color: #34d399; }
    .badge-stop { color: #f87171; }
    .badge-move { color: #fbbf24; }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <div id="sidebar">
    <div class="ui-switcher">
      <button class="ui-tab active" id="tab-consumer">End-User App</button>
      <button class="ui-tab" id="tab-engineer">Engineering / Hardware</button>
    </div>

    <!-- 4-MODE HARDWARE / MOCAP MIRRORING SWITCHES -->
    <div class="twin-box">
      <div class="twin-header">
        <span class="twin-title">Digital Twin Sync Mode</span>
        <span class="mode-pill" id="mode-badge">1. FULL SIMULATION</span>
      </div>

      <div class="switch-row">
        <div class="switch-info">
          <span class="switch-name">Mirror Dual ESP32 Actuators <span class="preempt-tag">MAX 40MM</span></span>
          <span class="switch-sub">Synced M1(4/2)+M2(27/13) with >=5mm zone separation</span>
        </div>
        <label class="toggle-switch">
          <input type="checkbox" id="chk-mirror-actuator">
          <span class="slider-round"></span>
        </label>
      </div>

      <div class="switch-row">
        <div class="switch-info">
          <span class="switch-name">Mirror Clipper Mocap <span class="live-tag">6-DOF</span></span>
          <span class="switch-sub" id="mocap-sub-label">Drive clipper position, tilt &amp; twist from Motive</span>
        </div>
        <label class="toggle-switch">
          <input type="checkbox" id="chk-mirror-mocap">
          <span class="slider-round"></span>
        </label>
      </div>
    </div>

    <!-- Fitted Skull STL Upload Bar -->
    <div class="model-bar">
      <div class="model-info">
        <span class="model-label">Active 3D Head Scan (.STL)</span>
        <span class="model-name" id="active-stl-name">Loading...</span>
      </div>
      <label class="upload-btn" for="stl-file-input">Upload .STL</label>
      <input type="file" id="stl-file-input" accept=".stl" style="display:none;" />
    </div>

    <!-- 1. END-USER FACING INTERFACE -->
    <div id="consumer-panel" style="display:flex; flex-direction:column; gap:11px;">
      <div class="brand-header">
        <h1>Choose Your Haircut</h1>
        <p>Home the guard before starting, then select a style preset below (zones maintain &ge;5 mm goto spacing up to 40 mm).</p>
      </div>

      <div>
        <div class="section-title">1. Style Presets</div>
        <div class="preset-grid" id="preset-grid">
          <div class="preset-card selected" data-preset="crew">
            <div class="preset-top">
              <span class="preset-name">Classic Crew</span>
              <span class="preset-badge">Popular</span>
            </div>
            <div class="preset-desc">Neat, textured top with stepped sides &amp; clean nape.</div>
            <div class="preset-specs">Top 1.25" · Sides 0.40"</div>
          </div>

          <div class="preset-card" data-preset="taper">
            <div class="preset-top">
              <span class="preset-name">Executive Taper</span>
              <span class="preset-badge">Medium</span>
            </div>
            <div class="preset-desc">Fuller crown length with natural medium sides.</div>
            <div class="preset-specs">Top 1.50" · Sides 0.80"</div>
          </div>

          <div class="preset-card" data-preset="hightight">
            <div class="preset-top">
              <span class="preset-name">High &amp; Tight</span>
              <span class="preset-badge">Short</span>
            </div>
            <div class="preset-desc">Crisp military-inspired crop with ultra-close fade.</div>
            <div class="preset-specs">Top 0.80" · Sides 0.40"</div>
          </div>

          <div class="preset-card" data-preset="buzz">
            <div class="preset-top">
              <span class="preset-name">Uniform Buzz</span>
              <span class="preset-badge">#3 Guard</span>
            </div>
            <div class="preset-desc">Clean, uniform single-length cut across all zones.</div>
            <div class="preset-specs">All Zones 0.40" (goto 10)</div>
          </div>

          <div class="preset-card" data-preset="crop">
            <div class="preset-top">
              <span class="preset-name">Textured Crop</span>
              <span class="preset-badge">Modern</span>
            </div>
            <div class="preset-desc">Longer crown volume paired with tight back &amp; sides.</div>
            <div class="preset-specs">Top 1.40" · Sides 0.40"</div>
          </div>

          <div class="preset-card" data-preset="trim">
            <div class="preset-top">
              <span class="preset-name">Max Guard Trim</span>
              <span class="preset-badge">40 mm Max</span>
            </div>
            <div class="preset-desc">Maximum safe shroud extension on top with tapered sides.</div>
            <div class="preset-specs">Top 1.55" · Sides 1.00"</div>
          </div>
        </div>
      </div>

      <div>
        <div class="section-title">2. Auto-Configured Guard Settings</div>
        <div class="recipe-summary">
          <div class="recipe-pills">
            <div class="pill"><span>Top</span><strong id="pill-top">1.25"</strong></div>
            <div class="pill"><span>Sides</span><strong id="pill-sides">0.40"</strong></div>
            <div class="pill"><span>Back</span><strong id="pill-back">0.80"</strong></div>
            <div class="pill"><span>Nape</span><strong id="pill-nape">0.20"</strong></div>
          </div>
          <div style="font-size:10.5px; color:#94a3b8; display:flex; justify-content:space-between;">
            <span>Zone Spacing: <b style="color:#34d399;">&ge;5 mm Goto Lock</b></span>
            <span id="active-preset-tag" style="color:#38bdf8; font-weight:600;">Preset: Classic Crew</span>
          </div>
        </div>

        <button class="drawer-toggle" id="btn-drawer" style="margin-top:7px;">
          <span>Customize Zone Lengths (&ge;5 mm Goto Diff)</span>
          <span id="drawer-arrow">▼</span>
        </button>
        <div class="drawer-content" id="drawer-content">
          <div style="font-size:10px; color:#94a3b8; margin-bottom:7px;">
            Distinct zone commands must differ by at least <b>5 mm</b> (e.g. <code>goto 12</code> blocks <code>7–17 mm</code>) so the actuator registers separate stops.
          </div>
          <div class="zone-row">
            <span class="zone-label"><span class="swatch" style="background:#eab308"></span>Top Length</span>
            <input type="range" id="len-1" min="0.20" max="1.55" step="0.01" value="1.26">
            <span class="val-tag" id="val-1">1.26" (32)</span>
          </div>
          <div class="zone-row">
            <span class="zone-label"><span class="swatch" style="background:#22c55e"></span>Left Side</span>
            <input type="range" id="len-2" min="0.15" max="1.55" step="0.01" value="0.39">
            <span class="val-tag" id="val-2">0.39" (10)</span>
          </div>
          <div class="zone-row">
            <span class="zone-label"><span class="swatch" style="background:#3b82f6"></span>Right Side</span>
            <input type="range" id="len-3" min="0.15" max="1.55" step="0.01" value="0.39">
            <span class="val-tag" id="val-3">0.39" (10)</span>
          </div>
          <div class="zone-row">
            <span class="zone-label"><span class="swatch" style="background:#a855f7"></span>Back</span>
            <input type="range" id="len-4" min="0.15" max="1.55" step="0.01" value="0.79">
            <span class="val-tag" id="val-4">0.79" (20)</span>
          </div>
          <div class="zone-row" style="margin-bottom:0;">
            <span class="zone-label"><span class="swatch" style="background:#ef4444"></span>Neckline Taper</span>
            <input type="range" id="len-5" min="0.10" max="1.35" step="0.01" value="0.20">
            <span class="val-tag" id="val-5">0.20" (5)</span>
          </div>
        </div>
      </div>

      <div class="progress-wrap">
        <div class="progress-header">
          <span style="font-weight:600; color:#cbd5e1;">Haircut Completion</span>
          <span id="progress-pct" style="font-weight:700; color:#38bdf8;">0%</span>
        </div>
        <div class="progress-bar-bg">
          <div class="progress-bar-fill" id="progress-fill"></div>
        </div>
      </div>

      <div class="btn-row">
        <button class="action-btn btn-home" id="btn-home-consumer" style="flex:0.55;" title="Retract both actuators to 0 mm zero reference before starting">⌂ Home (0 mm)</button>
        <button class="action-btn btn-start" id="btn-auto-consumer">▶ Start Guided Cut</button>
        <button class="action-btn btn-reset" id="btn-reset-consumer" style="flex:0.42;">Reset</button>
      </div>
    </div>

    <!-- 2. ENGINEERING / HARDWARE & MOCAP INTERFACE -->
    <div id="engineer-panel" class="hidden" style="display:flex; flex-direction:column; gap:10px;">
      <div class="card">
        <h2>Dual-Actuator &amp; Shroud Telemetry (Safe Cap: 40 mm / 2133 ms)</h2>
        <div class="telemetry-grid">
          <div class="tele-box">
            <div class="tele-title">DETECTED ZONE</div>
            <div class="tele-val" id="tele-zone">TOP</div>
          </div>
          <div class="tele-box">
            <div class="tele-title">DUAL ACTUATOR STATE</div>
            <div class="tele-val badge-safe" id="tele-state">BLADE ACTIVE</div>
          </div>
          <div class="tele-box">
            <div class="tele-title">SHROUD STROKE</div>
            <div class="tele-val" id="tele-ext">32.0 mm (1.26")</div>
          </div>
          <div class="tele-box">
            <div class="tele-title">ACTIVE ESP32 CMD</div>
            <div class="tele-val" id="tele-cmd" style="color:#fbbf24;">goto 32</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Dual ESP32 Linear Actuator Link (M1: 4/2 + M2: 27/13)</h2>
        <div class="serial-controls">
          <select id="serial-port-select">
            <option value="">No COM port (Virtual Firmware Mode)</option>
          </select>
          <button class="btn-mini" id="btn-refresh-ports">↻</button>
          <button class="btn-mini" id="btn-connect-serial">Connect</button>
        </div>
        <div class="serial-controls">
          <input type="text" id="manual-cmd-input" placeholder="Send dual cmd: goto 30, goto 40, home, stop, info..." />
          <button class="btn-mini" id="btn-send-cmd">Send</button>
        </div>
        <div class="serial-controls" style="margin-bottom:6px;">
          <button class="action-btn btn-home" id="btn-home-eng" style="padding:7px; font-size:11.5px;">⌂ Home Dual Actuators (0 mm)</button>
          <button class="btn-mini" id="btn-stop-eng" style="background:#7f1d1d; border-color:#ef4444;">STOP</button>
        </div>
        <div class="serial-box" id="serial-log-box">[INIT] Dual-actuator ESP32 bridge ready (M1[4,2] + M2[27,13] | >=5mm zone diff)...</div>
      </div>

      <div class="card" style="border-color:#581c87;">
        <h2 style="color:#c084fc;">Clipper Motion Capture Stream (6-DOF Pose)</h2>
        <div style="font-size:11px; color:#cbd5e1; line-height:1.4; margin-bottom:6px;">
          Receiving <code>POST /api/mocap</code> JSON pose stream (<code>{x, y, z, nx, ny, nz, tx, ty, tz}</code>) from <code>mocap_to_sim.py</code>.
        </div>
        <div class="telemetry-grid">
          <div class="tele-box">
            <div class="tele-title">MOCAP STREAM</div>
            <div class="tele-val" id="tele-mocap-status" style="color:#c084fc;">STANDBY</div>
          </div>
          <div class="tele-box">
            <div class="tele-title">CLIPPER XYZ (MM)</div>
            <div class="tele-val" id="tele-mocap-xyz" style="font-size:11px;">0.0, 95.0, 20.0</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Hair Physics &amp; Overlay Controls</h2>
        <div class="zone-row">
          <span>Starting Hair Length</span>
          <input type="range" id="init-hair" min="1.20" max="3.20" step="0.10" value="2.20">
          <span class="val-tag" id="val-init-hair">2.20"</span>
        </div>
        <div class="toggle-row">
          <label for="toggle-gravity">Natural Gravity Hair Drape</label>
          <input type="checkbox" id="toggle-gravity" checked>
        </div>
        <div class="toggle-row">
          <label for="toggle-vacuum">Flowbee Vacuum Suction Lift</label>
          <input type="checkbox" id="toggle-vacuum" checked>
        </div>
        <div class="toggle-row">
          <label for="toggle-speed">Firmware Travel Speed (40mm / 2.13s)</label>
          <input type="checkbox" id="toggle-speed" checked>
        </div>
        <div class="toggle-row">
          <label for="toggle-zones">Show Zone Colors on Skull</label>
          <input type="checkbox" id="toggle-zones">
        </div>
        <div class="btn-row" style="margin-top:8px;">
          <button class="action-btn btn-start" id="btn-auto-eng" style="padding:7px; font-size:11.5px;">Guided Haircut Pass</button>
          <button class="action-btn btn-reset" id="btn-reset-eng" style="padding:7px; font-size:11.5px;">Reset Hair</button>
        </div>
      </div>
    </div>
  </div>

  <!-- 3D Viewport -->
  <div id="viewport">
    <div id="safety-banner">
      <span class="dot-safe" id="safety-dot"></span>
      <span id="safety-text">Zone: TOP · Guard Set to 1.26" (goto 32)</span>
    </div>

    <div id="floating-bar">
      <button id="btn-mode-toggle" class="pill-btn pill-cut">Mode: Drag Clipper (Space)</button>
      <button class="pill-btn pill-cam" data-view="front">Front</button>
      <button class="pill-btn pill-cam" data-view="left">Left</button>
      <button class="pill-btn pill-cam" data-view="right">Right</button>
      <button class="pill-btn pill-cam" data-view="back">Back</button>
    </div>
  </div>

  <script type="importmap">
    {
      "imports": {
        "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
        "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
      }
    }
  </script>

  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
    import { STLLoader } from 'three/addons/loaders/STLLoader.js';

    const INITIAL_DATA = __HEAD_DATA_JSON__;

    // Safe mechanical extension limit: 40.0 mm (prevents shroud flexing)
    const FW_MAX_TRAVEL_MM = 40.0;
    const FW_SPEED_MM_PER_SEC = 60.0 / 3.2; // 18.75 mm/s
    const FW_DEADBAND_MM = 5.0;

    // Minimum required separation between distinct zone goto commands (in mm).
    // If one zone is at goto 12, no other distinct zone can sit in 8..16 (must be <=7 or >=17).
    const MIN_ZONE_GOTO_DIFF_MM = 5;

    // Anti-bounce zone hysteresis & dwell filtering
    const ZONE_HYSTERESIS_MM = 5.0; // New zone must be >= 5 mm closer than current zone
    const ZONE_DWELL_MS = 160;      // Candidate zone must stay stable for 160 ms before switching

    // All presets use integer goto targets separated by >= 5 mm (or exact equality)
    const HAIRCUT_PRESETS = {
      crew:      { name: "Classic Crew",      top: 32 / 25.4, left: 10 / 25.4, right: 10 / 25.4, back: 20 / 25.4, nape:  5 / 25.4 },
      taper:     { name: "Executive Taper",   top: 35 / 25.4, left: 20 / 25.4, right: 20 / 25.4, back: 25 / 25.4, nape: 10 / 25.4 },
      hightight: { name: "High & Tight",      top: 20 / 25.4, left: 10 / 25.4, right: 10 / 25.4, back: 10 / 25.4, nape:  5 / 25.4 },
      buzz:      { name: "Uniform Buzz",      top: 10 / 25.4, left: 10 / 25.4, right: 10 / 25.4, back: 10 / 25.4, nape: 10 / 25.4 },
      crop:      { name: "Textured Crop",     top: 35 / 25.4, left: 10 / 25.4, right: 10 / 25.4, back: 15 / 25.4, nape:  5 / 25.4 },
      trim:      { name: "Max Guard Trim",    top: 35 / 25.4, left: 25 / 25.4, right: 25 / 25.4, back: 25 / 25.4, nape: 15 / 25.4 },
    };

    const ZONE_NAMES = ["NO_CUT", "TOP", "LEFT", "RIGHT", "BACK", "NAPE", "EAR_GUARD"];
    const ZONE_COLORS = [
      new THREE.Color(0x475569), // 0: NO_CUT
      new THREE.Color(0xeab308), // 1: TOP
      new THREE.Color(0x22c55e), // 2: LEFT
      new THREE.Color(0x3b82f6), // 3: RIGHT
      new THREE.Color(0xa855f7), // 4: BACK
      new THREE.Color(0xef4444), // 5: NAPE
      new THREE.Color(0xf8fafc), // 6: EAR_GUARD
    ];
    const SKIN_COLOR = new THREE.Color(0xd6a384);

    // Scene & Renderer
    const container = document.getElementById('viewport');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0f172a);

    const camera = new THREE.PerspectiveCamera(42, container.clientWidth / container.clientHeight, 1, 2000);
    camera.position.set(240, 75, 275);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 0, 0);

    // =========================================================================
    // 4-MODE DIGITAL TWIN STATE (Dual Actuator Mirror x 6-DOF Clipper Mocap)
    // =========================================================================
    let mirrorActuator = false;
    let mirrorMocap = false;
    let activeDispatchedTargetMm = -999;
    let lastDispatchedZoneId = -1;
    let lastCommandText = "goto 32";
    let pendingFetchController = null;

    // Candidate zone dwell tracker to prevent boundary chatter
    let pendingZoneCandidate = -1;
    let pendingZoneSinceMs = 0;

    const chkActuator = document.getElementById('chk-mirror-actuator');
    const chkMocap = document.getElementById('chk-mirror-mocap');
    const modeBadge = document.getElementById('mode-badge');

    function updateDigitalTwinMode() {
      mirrorActuator = chkActuator.checked;
      mirrorMocap = chkMocap.checked;

      if (!mirrorActuator && !mirrorMocap) {
        modeBadge.textContent = "1. FULL SIMULATION";
        modeBadge.className = "mode-pill";
      } else if (mirrorActuator && !mirrorMocap) {
        modeBadge.textContent = "2. DUAL ACTUATOR MIRROR";
        modeBadge.className = "mode-pill mirror-act";
      } else if (!mirrorActuator && mirrorMocap) {
        modeBadge.textContent = "3. MOCAP MIRROR (6-DOF)";
        modeBadge.className = "mode-pill mirror-mocap";
      } else {
        modeBadge.textContent = "4. FULL SYSTEM MIRROR";
        modeBadge.className = "mode-pill mirror-full";
      }

      document.getElementById('tele-mocap-status').textContent = mirrorMocap ? "6-DOF ACTIVE" : "STANDBY";
      document.getElementById('mocap-sub-label').textContent = mirrorMocap
        ? "Live 6-DOF sync: position, tilt & twist active"
        : "Drive clipper position, tilt & twist from Motive";
    }

    chkActuator.addEventListener('change', () => {
      updateDigitalTwinMode();
      if (mirrorActuator) {
        activeDispatchedTargetMm = -999;
        lastDispatchedZoneId = -1;
        dispatchActuatorCommandForZone(currentDetectedZone, true);
      }
    });
    chkMocap.addEventListener('change', updateDigitalTwinMode);
    updateDigitalTwinMode();

    function sendEsp32Command(cmd, preempt = true) {
      lastCommandText = cmd;
      document.getElementById('tele-cmd').textContent = cmd;

      if (pendingFetchController) {
        try { pendingFetchController.abort(); } catch (e) {}
      }
      pendingFetchController = new AbortController();

      fetch('/api/esp32/cmd', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cmd, preempt }),
        signal: pendingFetchController.signal
      }).catch(() => {});
    }

    function triggerHomeActuator() {
      targetStrokeMm = 0.0;
      activeDispatchedTargetMm = 0.0;
      lastDispatchedZoneId = -1;
      pendingZoneCandidate = -1;
      sendEsp32Command("home", true);
      if (!document.getElementById('toggle-speed').checked) {
        currentStrokeMm = 0.0;
        updateTelescopingKinematics(0.0);
      }
      updateTelemetry(currentDetectedZone);
    }

    document.getElementById('btn-home-consumer').addEventListener('click', triggerHomeActuator);
    document.getElementById('btn-home-eng').addEventListener('click', triggerHomeActuator);
    document.getElementById('btn-stop-eng').addEventListener('click', () => {
      targetStrokeMm = currentStrokeMm;
      sendEsp32Command("stop", false);
    });

    function dispatchActuatorCommandForZone(zoneId, forceSend = false) {
      let desiredMm = 0.0;
      if (zoneId >= 1 && zoneId <= 5) {
        desiredMm = Math.min(FW_MAX_TRAVEL_MM, Math.round(getTargetLengthInches(zoneId) * 25.4));
      } else {
        desiredMm = FW_MAX_TRAVEL_MM;
      }

      const wasMoving = Math.abs(targetStrokeMm - currentStrokeMm) > 1.0;
      targetStrokeMm = desiredMm;

      const roundedMm = Math.round(desiredMm);
      const prevRoundedMm = Math.round(activeDispatchedTargetMm);
      const zoneChangedWithDifferentStroke = (zoneId !== lastDispatchedZoneId) && (roundedMm !== prevRoundedMm);

      if (forceSend || zoneChangedWithDifferentStroke || Math.abs(desiredMm - activeDispatchedTargetMm) >= FW_DEADBAND_MM) {
        activeDispatchedTargetMm = desiredMm;
        lastDispatchedZoneId = zoneId;
        const cmd = (roundedMm === 0) ? "home" : `goto ${roundedMm}`;
        if (mirrorActuator) {
          sendEsp32Command(cmd, wasMoving);
        } else {
          lastCommandText = wasMoving ? `[PREEMPT] ${cmd}` : `[SIM] ${cmd}`;
          document.getElementById('tele-cmd').textContent = lastCommandText;
        }
      }
    }

    // Serial Port Controls & Live Status Polling
    async function refreshSerialPorts() {
      try {
        const res = await fetch('/api/state');
        const st = await res.json();
        const sel = document.getElementById('serial-port-select');
        const prev = sel.value;
        sel.innerHTML = '<option value="">Virtual Firmware Mode (No Board)</option>';
        for (const p of st.ports) {
          const opt = document.createElement('option');
          opt.value = p;
          opt.textContent = p;
          sel.appendChild(opt);
        }
        if (prev) sel.value = prev;
        document.getElementById('btn-connect-serial').textContent = st.serial_connected ? "Disconnect" : "Connect";
      } catch (e) {}
    }

    document.getElementById('btn-refresh-ports').addEventListener('click', refreshSerialPorts);
    document.getElementById('btn-connect-serial').addEventListener('click', async () => {
      const port = document.getElementById('serial-port-select').value;
      const btn = document.getElementById('btn-connect-serial');
      if (btn.textContent === "Disconnect") {
        await fetch('/api/esp32/disconnect', { method: 'POST' });
        refreshSerialPorts();
        return;
      }
      if (!port) return;
      await fetch('/api/esp32/connect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ port })
      });
      refreshSerialPorts();
    });

    document.getElementById('btn-send-cmd').addEventListener('click', () => {
      const inp = document.getElementById('manual-cmd-input');
      if (!inp.value.trim()) return;
      sendEsp32Command(inp.value.trim(), true);
      inp.value = "";
    });

    // Poll backend hardware/mocap state at 20 Hz for responsive 6-DOF tracking
    setInterval(async () => {
      try {
        const res = await fetch('/api/state');
        const st = await res.json();

        if (st.serial_log && st.serial_log.length > 0) {
          const box = document.getElementById('serial-log-box');
          box.textContent = st.serial_log.join('\\n');
          box.scrollTop = box.scrollHeight;
        }

        if (mirrorActuator && st.serial_connected) {
          const hwReported = Math.max(0.0, Math.min(FW_MAX_TRAVEL_MM, st.esp32_reported_pos_mm));
          if (!st.esp32_is_moving && Math.abs(targetStrokeMm - hwReported) < 1.5) {
            currentStrokeMm = hwReported;
            updateTelescopingKinematics(currentStrokeMm);
            updateTelemetry(currentDetectedZone);
          }
        }

        if (mirrorMocap && st.mocap_pose) {
          const mp = st.mocap_pose;
          document.getElementById('tele-mocap-xyz').textContent =
            `${mp.x.toFixed(1)}, ${mp.y.toFixed(1)}, ${mp.z.toFixed(1)}`;
          if (mp.valid) {
            const mPos = new THREE.Vector3(mp.x, mp.y, mp.z);
            const mNorm = new THREE.Vector3(mp.nx, mp.ny, mp.nz).normalize();
            const mTang = mp.has_tangent
              ? new THREE.Vector3(mp.tx, mp.ty, mp.tz).normalize()
              : null;
            moveClipperToSurface(mPos, mNorm, mTang);
          }
        }
      } catch (e) {}
    }, 50);

    refreshSerialPorts();

    // UI Tab Switching
    const tabConsumer = document.getElementById('tab-consumer');
    const tabEngineer = document.getElementById('tab-engineer');
    const consumerPanel = document.getElementById('consumer-panel');
    const engineerPanel = document.getElementById('engineer-panel');

    tabConsumer.addEventListener('click', () => {
      tabConsumer.classList.add('active');
      tabEngineer.classList.remove('active');
      consumerPanel.classList.remove('hidden');
      engineerPanel.classList.add('hidden');
      document.getElementById('toggle-zones').checked = false;
      updateSkullColors(false);
    });

    tabEngineer.addEventListener('click', () => {
      tabEngineer.classList.add('active');
      tabConsumer.classList.remove('active');
      engineerPanel.classList.remove('hidden');
      consumerPanel.classList.add('hidden');
      document.getElementById('toggle-zones').checked = true;
      updateSkullColors(true);
    });

    // Fine-Tune Drawer
    const btnDrawer = document.getElementById('btn-drawer');
    const drawerContent = document.getElementById('drawer-content');
    const drawerArrow = document.getElementById('drawer-arrow');
    btnDrawer.addEventListener('click', () => {
      const isOpen = drawerContent.classList.toggle('open');
      drawerArrow.textContent = isOpen ? "▲" : "▼";
    });

    // Trackpad / Mouse Mode
    let interactionMode = 'clipper';
    const modeBtn = document.getElementById('btn-mode-toggle');

    function setInteractionMode(mode) {
      interactionMode = mode;
      if (mode === 'clipper') {
        controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
        modeBtn.textContent = "Mode: Drag Clipper (Space)";
        modeBtn.className = "pill-btn pill-cut";
        container.classList.remove('orbit-mode');
      } else {
        controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
        modeBtn.textContent = "Mode: Rotate Camera (Space)";
        modeBtn.className = "pill-btn pill-orbit";
        container.classList.add('orbit-mode');
      }
    }
    modeBtn.addEventListener('click', () => setInteractionMode(interactionMode === 'clipper' ? 'orbit' : 'clipper'));
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && document.activeElement.tagName !== 'BUTTON' && document.activeElement.tagName !== 'INPUT') {
        e.preventDefault();
        setInteractionMode(interactionMode === 'clipper' ? 'orbit' : 'clipper');
      }
    });
    setInteractionMode('clipper');

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.15);
    dirLight.position.set(180, 260, 220);
    scene.add(dirLight);
    const backLight = new THREE.DirectionalLight(0x93c5fd, 0.55);
    backLight.position.set(-180, 120, -220);
    scene.add(backLight);

    // =========================================================================
    // DENSE 24,000-STRAND 3-SEGMENT GRAVITY-DRAPING HAIR + SPATIAL ZONE MAPPER
    // =========================================================================
    let activeVerts = null;
    let activeZones = null;
    let skullMesh = null;

    const NUM_HAIRS = 24000;
    let roots = new Float32Array(NUM_HAIRS * 3);
    let hNormals = new Float32Array(NUM_HAIRS * 3);
    let hairZones = new Int32Array(NUM_HAIRS);
    const hairLengthsInches = new Float32Array(NUM_HAIRS);
    const hairTrimmed = new Uint8Array(NUM_HAIRS);

    const hairPositions = new Float32Array(NUM_HAIRS * 18);
    const hairColors = new Float32Array(NUM_HAIRS * 18);
    const hairGeo = new THREE.BufferGeometry();
    hairGeo.setAttribute('position', new THREE.BufferAttribute(hairPositions, 3));
    hairGeo.setAttribute('color', new THREE.BufferAttribute(hairColors, 3));
    const hairLines = new THREE.LineSegments(hairGeo, new THREE.LineBasicMaterial({ vertexColors: true }));
    scene.add(hairLines);

    let guidedCutWaypoints = [];
    let suctionActive = true;

    function updateSkullColors(showZones) {
      if (!skullMesh || !activeVerts || !activeZones) return;
      const colorArr = new Float32Array(activeVerts.length);
      for (let i = 0; i < activeZones.length; i++) {
        const c = showZones ? ZONE_COLORS[activeZones[i]] : SKIN_COLOR;
        colorArr[i * 3] = c.r;
        colorArr[i * 3 + 1] = c.g;
        colorArr[i * 3 + 2] = c.b;
      }
      skullMesh.geometry.setAttribute('color', new THREE.BufferAttribute(colorArr, 3));
      skullMesh.geometry.attributes.color.needsUpdate = true;
    }

    function minDistSqToNormalizedAnchors(nx, ny, nz, anchorFlatArr) {
      let best = Infinity;
      for (let j = 0; j < anchorFlatArr.length; j += 3) {
        const dx = nx - anchorFlatArr[j];
        const dy = ny - anchorFlatArr[j + 1];
        const dz = nz - anchorFlatArr[j + 2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best) best = d2;
      }
      return best;
    }

    function computeZonesAndHairFromMesh(vertsFloat32, facesUint32, sourceLabel) {
      document.getElementById('active-stl-name').textContent = sourceLabel;

      const numVerts = vertsFloat32.length / 3;
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < numVerts; i++) {
        cx += vertsFloat32[i * 3];
        cy += vertsFloat32[i * 3 + 1];
        cz += vertsFloat32[i * 3 + 2];
      }
      cx /= numVerts; cy /= numVerts; cz /= numVerts;

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (let i = 0; i < numVerts; i++) {
        vertsFloat32[i * 3]     -= cx;
        vertsFloat32[i * 3 + 1] -= cy;
        vertsFloat32[i * 3 + 2] -= cz;
        const x = vertsFloat32[i * 3], y = vertsFloat32[i * 3 + 1], z = vertsFloat32[i * 3 + 2];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }

      const spanX = Math.max(maxX - minX, 1e-5);
      const spanY = Math.max(maxY - minY, 1e-5);
      const spanZ = Math.max(maxZ - minZ, 1e-5);

      const zones = new Int32Array(numVerts);
      const anchors = INITIAL_DATA.anchors;
      const scalpAnchors = anchors ? anchors.scalp_norm_pts : null;
      const earAnchors = anchors ? anchors.ear_norm_pts : null;

      for (let i = 0; i < numVerts; i++) {
        const nx = (vertsFloat32[i * 3]     - minX) / spanX;
        const ny = (vertsFloat32[i * 3 + 1] - minY) / spanY;
        const nz = (vertsFloat32[i * 3 + 2] - minZ) / spanZ;

        let isScalp = false;
        let isNearEar = false;

        if (scalpAnchors && scalpAnchors.length > 0) {
          const d2Scalp = minDistSqToNormalizedAnchors(nx, ny, nz, scalpAnchors);
          isScalp = d2Scalp < 0.0085;
          if (earAnchors && earAnchors.length > 0) {
            const d2Ear = minDistSqToNormalizedAnchors(nx, ny, nz, earAnchors);
            isNearEar = d2Ear < 0.0045;
          }
        } else {
          isScalp = (ny > 0.38 && nz < 0.72);
        }

        const inTopOrSides = isScalp && nz >= 0.42 && ny >= 0.50 && nz < 0.76;
        const inBackOrNape = isScalp && nz < 0.42 && ny >= 0.36;
        const inHair = inTopOrSides || inBackOrNape;

        if (inHair && ny >= 0.74) zones[i] = 1;                             // 1: TOP
        else if (inTopOrSides && ny < 0.74 && nx >= 0.5) zones[i] = 2;      // 2: LEFT
        else if (inTopOrSides && ny < 0.74 && nx < 0.5) zones[i] = 3;       // 3: RIGHT
        else if (inBackOrNape && ny < 0.74 && ny >= 0.46) zones[i] = 4;     // 4: BACK
        else if (inBackOrNape && ny < 0.46 && nz < 0.34) zones[i] = 5;      // 5: NAPE

        if (isNearEar && ny < 0.62) {
          zones[i] = 6;                                                     // 6: EAR_GUARD
        }
      }

      if (skullMesh) scene.remove(skullMesh);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(vertsFloat32, 3));
      if (facesUint32) {
        geo.setIndex(new THREE.BufferAttribute(facesUint32, 1));
      }
      geo.computeVertexNormals();

      activeVerts = vertsFloat32;
      activeZones = zones;

      skullMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
        vertexColors: true, roughness: 0.65, metalness: 0.05
      }));
      scene.add(skullMesh);
      updateSkullColors(document.getElementById('toggle-zones').checked);

      const normAttr = geo.attributes.normal.array;
      const numTris = facesUint32 ? (facesUint32.length / 3) : (numVerts / 3);
      const cutTris = [];
      const triAreas = [];
      let totalArea = 0;

      for (let t = 0; t < numTris; t++) {
        const i0 = facesUint32 ? facesUint32[t * 3]     : t * 3;
        const i1 = facesUint32 ? facesUint32[t * 3 + 1] : t * 3 + 1;
        const i2 = facesUint32 ? facesUint32[t * 3 + 2] : t * 3 + 2;

        const z0 = zones[i0], z1 = zones[i1], z2 = zones[i2];
        const cutCount = ((z0 >= 1 && z0 <= 5) ? 1 : 0) + ((z1 >= 1 && z1 <= 5) ? 1 : 0) + ((z2 >= 1 && z2 <= 5) ? 1 : 0);
        if (cutCount >= 2 && z0 !== 6 && z1 !== 6 && z2 !== 6) {
          const ax = vertsFloat32[i0 * 3], ay = vertsFloat32[i0 * 3 + 1], az = vertsFloat32[i0 * 3 + 2];
          const bx = vertsFloat32[i1 * 3] - ax, by = vertsFloat32[i1 * 3 + 1] - ay, bz = vertsFloat32[i1 * 3 + 2] - az;
          const cx2 = vertsFloat32[i2 * 3] - ax, cy2 = vertsFloat32[i2 * 3 + 1] - ay, cz2 = vertsFloat32[i2 * 3 + 2] - az;
          const area = 0.5 * Math.hypot(by * cz2 - bz * cy2, bz * cx2 - bx * cz2, bx * cy2 - by * cx2);
          if (area > 1e-5) {
            const primaryZone = (z0 >= 1 && z0 <= 5) ? z0 : ((z1 >= 1 && z1 <= 5) ? z1 : z2);
            cutTris.push([i0, i1, i2, primaryZone]);
            totalArea += area;
            triAreas.push(totalArea);
          }
        }
      }

      if (cutTris.length > 0) {
        for (let f = 0; f < NUM_HAIRS; f++) {
          const targetA = Math.random() * totalArea;
          let lo = 0, hi = triAreas.length - 1;
          while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (triAreas[mid] < targetA) lo = mid + 1;
            else hi = mid;
          }
          const [i0, i1, i2, pZone] = cutTris[lo];
          const r1 = Math.sqrt(Math.random());
          const r2 = Math.random();
          const w0 = 1.0 - r1, w1 = r1 * (1.0 - r2), w2 = r1 * r2;

          roots[f * 3]     = w0 * vertsFloat32[i0 * 3]     + w1 * vertsFloat32[i1 * 3]     + w2 * vertsFloat32[i2 * 3];
          roots[f * 3 + 1] = w0 * vertsFloat32[i0 * 3 + 1] + w1 * vertsFloat32[i1 * 3 + 1] + w2 * vertsFloat32[i2 * 3 + 1];
          roots[f * 3 + 2] = w0 * vertsFloat32[i0 * 3 + 2] + w1 * vertsFloat32[i1 * 3 + 2] + w2 * vertsFloat32[i2 * 3 + 2];

          let nx = w0 * normAttr[i0 * 3]     + w1 * normAttr[i1 * 3]     + w2 * normAttr[i2 * 3];
          let ny = w0 * normAttr[i0 * 3 + 1] + w1 * normAttr[i1 * 3 + 1] + w2 * normAttr[i2 * 3 + 1];
          let nz = w0 * normAttr[i0 * 3 + 2] + w1 * normAttr[i1 * 3 + 2] + w2 * normAttr[i2 * 3 + 2];
          const nMag = Math.hypot(nx, ny, nz) || 1.0;
          hNormals[f * 3] = nx / nMag;
          hNormals[f * 3 + 1] = ny / nMag;
          hNormals[f * 3 + 2] = nz / nMag;
          hairZones[f] = pZone;
        }
      }

      guidedCutWaypoints = [];
      for (const zId of [1, 2, 3, 4, 5]) {
        const zonePts = [];
        for (let f = 0; f < NUM_HAIRS; f += 20) {
          if (hairZones[f] === zId) {
            zonePts.push({
              pos: new THREE.Vector3(roots[f * 3], roots[f * 3 + 1], roots[f * 3 + 2]),
              norm: new THREE.Vector3(hNormals[f * 3], hNormals[f * 3 + 1], hNormals[f * 3 + 2]),
            });
          }
        }
        zonePts.sort((a, b) => {
          const bandA = Math.round(a.pos.y / 14.0);
          const bandB = Math.round(b.pos.y / 14.0);
          if (bandA !== bandB) return bandB - bandA;
          return (bandA % 2 === 0) ? (b.pos.z - a.pos.z) : (a.pos.z - b.pos.z);
        });
        guidedCutWaypoints.push(...zonePts);
      }

      resetAllHair();
      if (guidedCutWaypoints.length > 0) {
        suctionActive = false;
        moveClipperToSurface(guidedCutWaypoints[0].pos, guidedCutWaypoints[0].norm, null, true);
      }
    }

    document.getElementById('stl-file-input').addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        const loader = new STLLoader();
        const parsedGeo = loader.parse(ev.target.result);
        const posAttr = parsedGeo.attributes.position.array;
        const vertCount = posAttr.length / 3;

        if (!parsedGeo.index) {
          const vertMap = new Map();
          const uniqueVerts = [];
          const indices = new Uint32Array(vertCount);
          for (let i = 0; i < vertCount; i++) {
            const vx = posAttr[i * 3], vy = posAttr[i * 3 + 1], vz = posAttr[i * 3 + 2];
            const key = `${vx.toFixed(2)},${vy.toFixed(2)},${vz.toFixed(2)}`;
            let idx = vertMap.get(key);
            if (idx === undefined) {
              idx = uniqueVerts.length / 3;
              vertMap.set(key, idx);
              uniqueVerts.push(vx, vy, vz);
            }
            indices[i] = idx;
          }
          computeZonesAndHairFromMesh(new Float32Array(uniqueVerts), indices, file.name);
        } else {
          computeZonesAndHairFromMesh(new Float32Array(posAttr), new Uint32Array(parsedGeo.index.array), file.name);
        }
      };
      reader.readAsArrayBuffer(file);
    });

    // Hair & Clipper State
    let clipperPos = new THREE.Vector3(0, 95, 20);
    let clipperNormal = new THREE.Vector3(0, 1, 0.2).normalize();
    let currentStrokeMm = 32.0;
    let targetStrokeMm = 32.0;
    let currentDetectedZone = 1;

    function resetAllHair() {
      const initLen = parseFloat(document.getElementById('init-hair').value);
      hairTrimmed.fill(0);
      for (let i = 0; i < NUM_HAIRS; i++) {
        hairLengthsInches[i] = initLen;
      }
      suctionActive = false;
      updateHairGeometry();
      updateTelemetry(currentDetectedZone);
    }

    function updateHairGeometry() {
      const vacuumOn = document.getElementById('toggle-vacuum').checked && suctionActive;
      const gravityOn = document.getElementById('toggle-gravity').checked;

      for (let i = 0; i < NUM_HAIRS; i++) {
        const rx = roots[i * 3];
        const ry = roots[i * 3 + 1];
        const rz = roots[i * 3 + 2];

        const nx = hNormals[i * 3];
        const ny = hNormals[i * 3 + 1];
        const nz = hNormals[i * 3 + 2];

        const lenMm = hairLengthsInches[i] * 25.4;

        const dx = rx - clipperPos.x;
        const dy = ry - clipperPos.y;
        const dz = rz - clipperPos.z;
        const distToNozzle = Math.sqrt(dx * dx + dy * dy + dz * dz);

        const suctionPull = (vacuumOn && distToNozzle < 48.0) ? (1.0 - distToNozzle / 48.0) : 0.0;
        const gravWeight = gravityOn ? (1.0 - suctionPull) : 0.0;
        const lengthFlex = Math.min(Math.max((lenMm - 4.0) / 36.0, 0.05), 1.45);

        const crownSweepZ = Math.max(0.0, ny - 0.55) * 0.85;
        let gx = nx * 0.35;
        let gy = -1.15;
        let gz = nz * 0.35 + crownSweepZ;
        const gMag = Math.hypot(gx, gy, gz) || 1.0;
        gx /= gMag; gy /= gMag; gz /= gMag;

        const b1 = Math.min(0.45, 0.25 * lengthFlex) * gravWeight;
        const b2 = Math.min(0.78, 0.55 * lengthFlex) * gravWeight;
        const b3 = Math.min(0.94, 0.82 * lengthFlex) * gravWeight;

        let d1x = nx * (1 - b1) + gx * b1;
        let d1y = ny * (1 - b1) + gy * b1;
        let d1z = nz * (1 - b1) + gz * b1;
        let m1 = Math.hypot(d1x, d1y, d1z) || 1.0;
        d1x /= m1; d1y /= m1; d1z /= m1;

        const p1x = rx + d1x * (lenMm * 0.34);
        const p1y = ry + d1y * (lenMm * 0.34);
        const p1z = rz + d1z * (lenMm * 0.34);

        let d2x = nx * (1 - b2) + gx * b2;
        let d2y = ny * (1 - b2) + gy * b2;
        let d2z = nz * (1 - b2) + gz * b2;
        let m2 = Math.hypot(d2x, d2y, d2z) || 1.0;
        d2x /= m2; d2y /= m2; d2z /= m2;

        const p2x = p1x + d2x * (lenMm * 0.34);
        const p2y = p1y + d2y * (lenMm * 0.34);
        const p2z = p1z + d2z * (lenMm * 0.34);

        let d3x = nx * (1 - b3) + gx * b3;
        let d3y = ny * (1 - b3) + gy * b3;
        let d3z = nz * (1 - b3) + gz * b3;
        let m3 = Math.hypot(d3x, d3y, d3z) || 1.0;
        d3x /= m3; d3y /= m3; d3z /= m3;

        const tipX = p2x + d3x * (lenMm * 0.32);
        const tipY = p2y + d3y * (lenMm * 0.32);
        const tipZ = p2z + d3z * (lenMm * 0.32);

        const baseIdx = i * 18;
        hairPositions[baseIdx]      = rx;   hairPositions[baseIdx + 1]  = ry;   hairPositions[baseIdx + 2]  = rz;
        hairPositions[baseIdx + 3]  = p1x;  hairPositions[baseIdx + 4]  = p1y;  hairPositions[baseIdx + 5]  = p1z;
        hairPositions[baseIdx + 6]  = p1x;  hairPositions[baseIdx + 7]  = p1y;  hairPositions[baseIdx + 8]  = p1z;
        hairPositions[baseIdx + 9]  = p2x;  hairPositions[baseIdx + 10] = p2y;  hairPositions[baseIdx + 11] = p2z;
        hairPositions[baseIdx + 12] = p2x;  hairPositions[baseIdx + 13] = p2y;  hairPositions[baseIdx + 14] = p2z;
        hairPositions[baseIdx + 15] = tipX; hairPositions[baseIdx + 16] = tipY; hairPositions[baseIdx + 17] = tipZ;

        const isTrimmed = hairTrimmed[i] === 1;
        const rootR = 0.08, rootG = 0.06, rootB = 0.05;
        const midR  = suctionPull > 0.25 ? 0.42 : (isTrimmed ? 0.24 : 0.19);
        const midG  = suctionPull > 0.25 ? 0.34 : (isTrimmed ? 0.18 : 0.14);
        const midB  = suctionPull > 0.25 ? 0.24 : (isTrimmed ? 0.13 : 0.10);
        const tipR  = suctionPull > 0.25 ? 0.62 : (isTrimmed ? 0.36 : 0.29);
        const tipG  = suctionPull > 0.25 ? 0.52 : (isTrimmed ? 0.28 : 0.22);
        const tipB  = suctionPull > 0.25 ? 0.36 : (isTrimmed ? 0.20 : 0.15);

        hairColors[baseIdx]      = rootR; hairColors[baseIdx + 1]  = rootG; hairColors[baseIdx + 2]  = rootB;
        hairColors[baseIdx + 3]  = midR;  hairColors[baseIdx + 4]  = midG;  hairColors[baseIdx + 5]  = midB;
        hairColors[baseIdx + 6]  = midR;  hairColors[baseIdx + 7]  = midG;  hairColors[baseIdx + 8]  = midB;
        hairColors[baseIdx + 9]  = tipR;  hairColors[baseIdx + 10] = tipG;  hairColors[baseIdx + 11] = tipB;
        hairColors[baseIdx + 12] = tipR;  hairColors[baseIdx + 13] = tipG;  hairColors[baseIdx + 14] = tipB;
        hairColors[baseIdx + 15] = tipR;  hairColors[baseIdx + 16] = tipG;  hairColors[baseIdx + 17] = tipB;
      }
      hairGeo.attributes.position.needsUpdate = true;
      hairGeo.attributes.color.needsUpdate = true;
    }

    // 7-Stage Telescoping Flowbee Shroud + Dual Linear Actuator Assembly
    const endEffector = new THREE.Group();
    const matGreyStage = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.45, metalness: 0.25 });
    const matDarkRim   = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.4, metalness: 0.35 });
    const matRedBase   = new THREE.MeshStandardMaterial({ color: 0x991b1b, roughness: 0.45, metalness: 0.2 });
    const matActuator  = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.35, metalness: 0.6 });
    const matChromeRod = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.15, metalness: 0.9 });
    const matBlade     = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.25, metalness: 0.85 });

    function createRectangularTube(outerW, outerD, wall, height, mat) {
      const shape = new THREE.Shape();
      shape.moveTo(-outerW / 2, -outerD / 2);
      shape.lineTo( outerW / 2, -outerD / 2);
      shape.lineTo( outerW / 2,  outerD / 2);
      shape.lineTo(-outerW / 2,  outerD / 2);
      shape.closePath();

      const hole = new THREE.Path();
      const iw = outerW - 2 * wall;
      const id = outerD - 2 * wall;
      hole.moveTo(-iw / 2, -id / 2);
      hole.lineTo( iw / 2, -id / 2);
      hole.lineTo( iw / 2,  id / 2);
      hole.lineTo(-iw / 2,  id / 2);
      hole.closePath();
      shape.holes.push(hole);

      const geo = new THREE.ExtrudeGeometry(shape, { depth: height, bevelEnabled: false });
      geo.rotateX(-Math.PI / 2);
      return new THREE.Mesh(geo, mat);
    }

    const NUM_STAGES = 7;
    const stageMeshes = [];
    const baseOuterW = 54.0;
    const baseOuterD = 26.0;
    const wallT = 1.35;

    for (let s = 0; s < NUM_STAGES; s++) {
      const w = baseOuterW - s * 2.9;
      const d = baseOuterD - s * 2.5;
      const h = 11.0;
      const m = createRectangularTube(w, d, wallT, h, s === 0 ? matDarkRim : matGreyStage);
      endEffector.add(m);
      stageMeshes.push(m);
    }

    const flangeLip = createRectangularTube(baseOuterW + 4.0, baseOuterD + 4.0, 2.5, 2.0, matDarkRim);
    endEffector.add(flangeLip);

    // Symmetric clevis mounts on BOTH sides (+Z and -Z) for dual-actuator drive
    const clevisZ = baseOuterD / 2 + 4.5;
    const earGeo = new THREE.BoxGeometry(2.4, 9.0, 7.5);
    for (const sideSign of [1, -1]) {
      const zPos = sideSign * clevisZ;
      const earL = new THREE.Mesh(earGeo, matDarkRim);
      earL.position.set(-4.2, 4.5, zPos);
      const earR = new THREE.Mesh(earGeo, matDarkRim);
      earR.position.set( 4.2, 4.5, zPos);
      const pin = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.6, 12.5, 14), matChromeRod);
      pin.rotation.z = Math.PI / 2;
      pin.position.set(0, 6.2, sideSign * (clevisZ + 1.2));
      endEffector.add(earL, earR, pin);
    }

    const movingFlowbeeGroup = new THREE.Group();
    const redW = baseOuterW - NUM_STAGES * 2.9;
    const redD = baseOuterD - NUM_STAGES * 2.5;
    const redAdapter = createRectangularTube(redW, redD, 1.6, 14.0, matRedBase);
    movingFlowbeeGroup.add(redAdapter);

    const bladeBar1 = new THREE.Mesh(new THREE.BoxGeometry(redW - 3.5, 1.2, 2.2), matBlade);
    bladeBar1.position.set(0, 1.2, -2.2);
    const bladeBar2 = new THREE.Mesh(new THREE.BoxGeometry(redW - 3.5, 1.2, 2.2), matBlade);
    bladeBar2.position.set(0, 1.2,  2.2);
    movingFlowbeeGroup.add(bladeBar1, bladeBar2);

    const collarClamp = new THREE.Mesh(new THREE.BoxGeometry(redW + 5.0, 7.0, redD + 5.0), matActuator);
    collarClamp.position.set(0, 15.5, 0);
    movingFlowbeeGroup.add(collarClamp);

    // Dual side arms & dual actuator bodies (+Z and -Z)
    for (const sideSign of [1, -1]) {
      const sideArm = new THREE.Mesh(new THREE.BoxGeometry(16.0, 7.0, 15.0), matActuator);
      sideArm.position.set(0, 15.5, sideSign * ((redD + 5.0) / 2 + 5.5));
      const actuatorBody = new THREE.Mesh(new THREE.BoxGeometry(11.5, 44.0, 11.5), matActuator);
      actuatorBody.position.set(0, 34.0, sideSign * (clevisZ + 1.2));
      movingFlowbeeGroup.add(sideArm, actuatorBody);
    }

    const vacuumHose = new THREE.Mesh(
      new THREE.CylinderGeometry(12.5, 13.5, 36.0, 24),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.7 })
    );
    vacuumHose.position.set(0, 36.0, 0);
    movingFlowbeeGroup.add(vacuumHose);

    endEffector.add(movingFlowbeeGroup);

    const actuatorRod1 = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 2.4, 1.0, 14), matChromeRod);
    const actuatorRod2 = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 2.4, 1.0, 14), matChromeRod);
    endEffector.add(actuatorRod1, actuatorRod2);

    const statusHalo = new THREE.Mesh(
      new THREE.RingGeometry(27.0, 29.0, 32),
      new THREE.MeshBasicMaterial({ color: 0x10b981, side: THREE.DoubleSide })
    );
    statusHalo.rotation.x = -Math.PI / 2;
    statusHalo.position.y = 0.4;
    endEffector.add(statusHalo);

    scene.add(endEffector);

    function updateTelescopingKinematics(strokeMm) {
      const clampedStroke = Math.max(0.0, Math.min(FW_MAX_TRAVEL_MM, strokeMm));
      const perStageShift = clampedStroke / (NUM_STAGES - 1);
      for (let s = 0; s < NUM_STAGES; s++) {
        stageMeshes[s].position.y = s * perStageShift;
      }
      movingFlowbeeGroup.position.y = clampedStroke;

      const rodBottomY = 6.2;
      const rodTopY = clampedStroke + 16.0;
      const rodLen = Math.max(2.0, rodTopY - rodBottomY);
      actuatorRod1.scale.set(1, rodLen, 1);
      actuatorRod1.position.set(0, rodBottomY + rodLen / 2,  (clevisZ + 1.2));
      actuatorRod2.scale.set(1, rodLen, 1);
      actuatorRod2.position.set(0, rodBottomY + rodLen / 2, -(clevisZ + 1.2));
    }

    function getTargetLengthInches(zoneId) {
      if (zoneId >= 1 && zoneId <= 5) {
        return parseFloat(document.getElementById(`len-${zoneId}`).value);
      }
      return 0.0;
    }

    // Enforce that every zone's goto <mm> command differs by at least MIN_ZONE_GOTO_DIFF_MM (5 mm)
    // from all other zones (unless intentionally identical, i.e. diff === 0).
    // Note: NO_CUT / EAR_GUARD uses goto 40, so cutting zones are capped at 35 mm (40 - 5 = 35)
    // to preserve >= 5 mm separation from the 40 mm lockout position as well.
    function enforceMinimumZoneGotoSeparation(changedZoneId) {
      const MAX_CUT_GOTO_MM = 35; // 40 mm lockout - 5 mm min diff
      const MIN_CUT_GOTO_MM = 5;

      const zoneMm = {};
      for (let z = 1; z <= 5; z++) {
        const rawMm = Math.round(parseFloat(document.getElementById(`len-${z}`).value) * 25.4);
        zoneMm[z] = Math.max(MIN_CUT_GOTO_MM, Math.min(MAX_CUT_GOTO_MM, rawMm));
      }

      const anchorMm = zoneMm[changedZoneId];

      // Adjust any other zone whose goto command falls within 1..4 mm of anchorMm
      for (let z = 1; z <= 5; z++) {
        if (z === changedZoneId) continue;
        const diff = zoneMm[z] - anchorMm;
        if (diff !== 0 && Math.abs(diff) < MIN_ZONE_GOTO_DIFF_MM) {
          // Push outside [anchorMm - 4, anchorMm + 4] in the direction it was already offset
          let candidate = diff > 0
            ? anchorMm + MIN_ZONE_GOTO_DIFF_MM
            : anchorMm - MIN_ZONE_GOTO_DIFF_MM;

          if (candidate > MAX_CUT_GOTO_MM) candidate = anchorMm - MIN_ZONE_GOTO_DIFF_MM;
          if (candidate < MIN_CUT_GOTO_MM) candidate = anchorMm + MIN_ZONE_GOTO_DIFF_MM;
          zoneMm[z] = Math.max(MIN_CUT_GOTO_MM, Math.min(MAX_CUT_GOTO_MM, candidate));
        }
      }

      // Second pass: ensure no two non-anchor zones ended up 1..4 mm apart from each other
      const order = [changedZoneId, 1, 2, 3, 4, 5].filter((v, idx, arr) => arr.indexOf(v) === idx);
      for (let i = 1; i < order.length; i++) {
        const z = order[i];
        let val = zoneMm[z];
        let valid = false;
        // Search outward from val (0, +1, -1, +2, -2, ...) for nearest valid goto mm
        for (let step = 0; step <= MAX_CUT_GOTO_MM; step++) {
          const offsets = step === 0 ? [0] : [step, -step];
          for (const off of offsets) {
            const test = val + off;
            if (test < MIN_CUT_GOTO_MM || test > MAX_CUT_GOTO_MM) continue;
            let conflict = false;
            for (let j = 0; j < i; j++) {
              const prevVal = zoneMm[order[j]];
              if (test !== prevVal && Math.abs(test - prevVal) < MIN_ZONE_GOTO_DIFF_MM) {
                conflict = true;
                break;
              }
            }
            if (!conflict) {
              zoneMm[z] = test;
              valid = true;
              break;
            }
          }
          if (valid) break;
        }
      }

      // Write quantized, conflict-free values back to sliders and labels
      for (let z = 1; z <= 5; z++) {
        const inches = zoneMm[z] / 25.4;
        const slider = document.getElementById(`len-${z}`);
        const label = document.getElementById(`val-${z}`);
        slider.value = inches.toFixed(2);
        label.textContent = `${inches.toFixed(2)}" (${zoneMm[z]})`;
      }
    }

    function applyPreset(presetKey) {
      const p = HAIRCUT_PRESETS[presetKey];
      if (!p) return;

      document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('selected'));
      const activeCard = document.querySelector(`.preset-card[data-preset="${presetKey}"]`);
      if (activeCard) activeCard.classList.add('selected');

      const map = { 1: p.top, 2: p.left, 3: p.right, 4: p.back, 5: p.nape };
      for (let z = 1; z <= 5; z++) {
        const slider = document.getElementById(`len-${z}`);
        slider.value = map[z].toFixed(2);
      }
      enforceMinimumZoneGotoSeparation(1);
      syncConsumerSummaryFromSliders(true);

      document.getElementById('active-preset-tag').textContent = `Preset: ${p.name}`;
      if (activeCard) activeCard.classList.add('selected');

      dispatchActuatorCommandForZone(currentDetectedZone, true);
      updateTelemetry(currentDetectedZone);
    }

    document.querySelectorAll('.preset-card').forEach((card) => {
      card.addEventListener('click', () => applyPreset(card.dataset.preset));
    });

    function syncConsumerSummaryFromSliders(keepPresetSelection = false) {
      const t = parseFloat(document.getElementById('len-1').value).toFixed(2);
      const l = parseFloat(document.getElementById('len-2').value).toFixed(2);
      const r = parseFloat(document.getElementById('len-3').value).toFixed(2);
      const b = parseFloat(document.getElementById('len-4').value).toFixed(2);
      const n = parseFloat(document.getElementById('len-5').value).toFixed(2);

      document.getElementById('pill-top').textContent = `${t}"`;
      document.getElementById('pill-sides').textContent = (l === r) ? `${l}"` : `${l}" / ${r}"`;
      document.getElementById('pill-back').textContent = `${b}"`;
      document.getElementById('pill-nape').textContent = `${n}"`;
      if (!keepPresetSelection) {
        document.getElementById('active-preset-tag').textContent = "Preset: Custom Fit";
        document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('selected'));
      }
    }

    function updateTelemetry(zoneId) {
      const zName = ZONE_NAMES[zoneId] || "NO_CUT";
      const teleZone = document.getElementById('tele-zone');
      const teleState = document.getElementById('tele-state');
      const teleExt = document.getElementById('tele-ext');
      const safetyDot = document.getElementById('safety-dot');
      const safetyText = document.getElementById('safety-text');

      teleZone.textContent = zName;
      teleZone.style.color = '#' + ZONE_COLORS[zoneId].getHexString();

      const curInches = currentStrokeMm / 25.4;
      teleExt.textContent = `${currentStrokeMm.toFixed(1)} mm (${curInches.toFixed(2)}")`;

      if (zoneId >= 1 && zoneId <= 5) {
        const isMoving = Math.abs(targetStrokeMm - currentStrokeMm) > 1.0;
        const gotoVal = Math.round(getTargetLengthInches(zoneId) * 25.4);
        teleState.textContent = isMoving ? "DUAL ACTUATING..." : "BLADE ACTIVE";
        teleState.className = isMoving ? "tele-val badge-move" : "tele-val badge-safe";
        statusHalo.material.color.setHex(0x10b981);
        matBlade.emissive.setHex(0x0284c7);

        safetyDot.className = "dot-safe";
        safetyText.textContent = `Cutting ${zName} · Dual Guard: ${getTargetLengthInches(zoneId).toFixed(2)}" (goto ${gotoVal})`;
      } else {
        teleState.textContent = "NO-CUT LOCKOUT";
        teleState.className = "tele-val badge-stop";
        statusHalo.material.color.setHex(0xef4444);
        matBlade.emissive.setHex(0x000000);

        safetyDot.className = "dot-stop";
        safetyText.textContent = `Safety Pause (${zName}) · Blades Off & Dual Guard Extended (goto 40)`;
      }

      let trimmedCount = 0;
      for (let i = 0; i < NUM_HAIRS; i++) trimmedCount += hairTrimmed[i];

      const pct = Math.min(100, Math.round((trimmedCount / NUM_HAIRS) * 100));
      document.getElementById('progress-pct').textContent = `${pct}%`;
      document.getElementById('progress-fill').style.width = `${pct}%`;
    }

    function performCutAtCurrentPosition() {
      if (currentDetectedZone < 1 || currentDetectedZone > 5) return;
      const activeBladeHeightInches = Math.max(
        getTargetLengthInches(currentDetectedZone),
        currentStrokeMm / 25.4
      );
      const cutRadiusSq = 25.0 * 25.0;
      let didCut = false;

      for (let i = 0; i < NUM_HAIRS; i++) {
        const hz = hairZones[i];
        if (hz < 1 || hz > 5) continue;
        const dx = roots[i * 3] - clipperPos.x;
        const dy = roots[i * 3 + 1] - clipperPos.y;
        const dz = roots[i * 3 + 2] - clipperPos.z;
        if (dx * dx + dy * dy + dz * dz <= cutRadiusSq) {
          const safeLen = Math.max(getTargetLengthInches(hz), activeBladeHeightInches);
          if (hairLengthsInches[i] > safeLen + 0.01) {
            hairLengthsInches[i] = safeLen;
            hairTrimmed[i] = 1;
            didCut = true;
          }
        }
      }
      if (didCut) updateHairGeometry();
    }

    function moveClipperToSurface(hitPoint, faceNormal, tangentVec = null, bypassDwell = false) {
      clipperPos.copy(hitPoint);
      clipperNormal.copy(faceNormal).normalize();

      endEffector.position.copy(clipperPos);

      if (tangentVec !== null) {
        // Build full orthonormal 3D basis: +Y = shroud axis (clipperNormal), +X = blade roll tangent, +Z = cross(X, Y)
        const yAxis = clipperNormal.clone();
        const xAxis = tangentVec.clone().sub(yAxis.clone().multiplyScalar(tangentVec.dot(yAxis)));
        if (xAxis.lengthSq() > 1e-6) {
          xAxis.normalize();
          const zAxis = new THREE.Vector3().crossVectors(xAxis, yAxis).normalize();
          const basisMat = new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis);
          endEffector.quaternion.setFromRotationMatrix(basisMat);
        } else {
          endEffector.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), yAxis);
        }
      } else {
        endEffector.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), clipperNormal);
      }

      if (!activeVerts || !activeZones) return;

      // Find closest vertex overall and closest vertex within the currently locked zone
      let bestDistSq = Infinity;
      let rawZone = 0;
      let currentZoneBestDistSq = Infinity;

      for (let i = 0; i < activeZones.length; i++) {
        const dx = activeVerts[i * 3] - hitPoint.x;
        const dy = activeVerts[i * 3 + 1] - hitPoint.y;
        const dz = activeVerts[i * 3 + 2] - hitPoint.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          rawZone = activeZones[i];
        }
        if (activeZones[i] === currentDetectedZone && d2 < currentZoneBestDistSq) {
          currentZoneBestDistSq = d2;
        }
      }

      // 1. Spatial Hysteresis: ignore boundary jitter unless the new zone is >= 5 mm closer
      let candidateZone = rawZone;
      if (!bypassDwell && rawZone !== currentDetectedZone && currentZoneBestDistSq < Infinity) {
        const bestDist = Math.sqrt(bestDistSq);
        const curZoneDist = Math.sqrt(currentZoneBestDistSq);
        if (curZoneDist - bestDist < ZONE_HYSTERESIS_MM) {
          candidateZone = currentDetectedZone;
        }
      }

      // 2. Temporal Dwell Debounce: require candidate zone to hold steady for 160 ms
      const nowMs = performance.now();
      if (bypassDwell || candidateZone === currentDetectedZone) {
        currentDetectedZone = candidateZone;
        pendingZoneCandidate = -1;
        pendingZoneSinceMs = 0;
      } else {
        if (pendingZoneCandidate !== candidateZone) {
          pendingZoneCandidate = candidateZone;
          pendingZoneSinceMs = nowMs;
        } else if (nowMs - pendingZoneSinceMs >= ZONE_DWELL_MS) {
          currentDetectedZone = candidateZone;
          pendingZoneCandidate = -1;
          pendingZoneSinceMs = 0;
        }
      }

      dispatchActuatorCommandForZone(currentDetectedZone);

      if (!document.getElementById('toggle-speed').checked) {
        currentStrokeMm = targetStrokeMm;
        updateTelescopingKinematics(currentStrokeMm);
      }

      performCutAtCurrentPosition();
      updateHairGeometry();
      updateTelemetry(currentDetectedZone);
    }

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let isDraggingClipper = false;

    function raycastHead(clientX, clientY) {
      if (!skullMesh || mirrorMocap) return false;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(skullMesh);
      if (hits.length > 0) {
        const hit = hits[0];
        const worldNormal = hit.face.normal.clone().transformDirection(skullMesh.matrixWorld);
        suctionActive = true;
        moveClipperToSurface(hit.point, worldNormal, null, false);
        return true;
      }
      return false;
    }

    renderer.domElement.addEventListener('pointerdown', (e) => {
      if (interactionMode === 'clipper' && e.button === 0 && !mirrorMocap) {
        isDraggingClipper = true;
        container.classList.add('dragging');
        raycastHead(e.clientX, e.clientY);
      } else if (interactionMode === 'orbit' && e.button === 0) {
        container.classList.add('dragging');
      }
    });

    window.addEventListener('pointermove', (e) => {
      if (interactionMode === 'clipper' && isDraggingClipper && !mirrorMocap) {
        raycastHead(e.clientX, e.clientY);
      }
    });

    window.addEventListener('pointerup', () => {
      if (isDraggingClipper) {
        isDraggingClipper = false;
        suctionActive = false;
        updateHairGeometry();
      }
      container.classList.remove('dragging');
    });

    for (let z = 1; z <= 5; z++) {
      const slider = document.getElementById(`len-${z}`);
      slider.addEventListener('input', () => {
        enforceMinimumZoneGotoSeparation(z);
        syncConsumerSummaryFromSliders(false);
        dispatchActuatorCommandForZone(currentDetectedZone, true);
        updateTelemetry(currentDetectedZone);
      });
    }

    document.getElementById('init-hair').addEventListener('input', (e) => {
      document.getElementById('val-init-hair').textContent = `${parseFloat(e.target.value).toFixed(2)}"`;
      resetAllHair();
    });

    document.getElementById('toggle-zones').addEventListener('change', (e) => {
      updateSkullColors(e.target.checked);
    });

    document.getElementById('toggle-gravity').addEventListener('change', updateHairGeometry);
    document.getElementById('toggle-vacuum').addEventListener('change', updateHairGeometry);

    document.getElementById('btn-reset-consumer').addEventListener('click', resetAllHair);
    document.getElementById('btn-reset-eng').addEventListener('click', resetAllHair);

    const VIEW_PRESETS = {
      front: [0, 30, 340],
      left:  [340, 30, 0],
      right: [-340, 30, 0],
      back:  [0, 30, -340],
    };
    document.querySelectorAll('[data-view]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const [x, y, z] = VIEW_PRESETS[btn.dataset.view];
        camera.position.set(x, y, z);
        controls.target.set(0, 0, 0);
      });
    });

    let demoRunning = false;
    function runGuidedHaircut() {
      if (demoRunning || guidedCutWaypoints.length === 0 || mirrorMocap) return;
      demoRunning = true;
      suctionActive = true;
      let wpIdx = 0;
      const stepSize = Math.max(1, Math.floor(guidedCutWaypoints.length / 260));

      const timer = setInterval(() => {
        if (wpIdx >= guidedCutWaypoints.length || mirrorMocap) {
          clearInterval(timer);
          demoRunning = false;
          suctionActive = false;
          updateHairGeometry();
          return;
        }
        const wp = guidedCutWaypoints[wpIdx];
        moveClipperToSurface(wp.pos, wp.norm, null, true);
        wpIdx += stepSize;
      }, 22);
    }

    document.getElementById('btn-auto-consumer').addEventListener('click', runGuidedHaircut);
    document.getElementById('btn-auto-eng').addEventListener('click', runGuidedHaircut);

    window.addEventListener('resize', () => {
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    });

    let lastTime = performance.now();
    applyPreset('crew');
    computeZonesAndHairFromMesh(
      new Float32Array(INITIAL_DATA.vertices),
      new Uint32Array(INITIAL_DATA.faces),
      INITIAL_DATA.source_name
    );
    updateTelescopingKinematics(currentStrokeMm);

    function animate(now) {
      requestAnimationFrame(animate);
      const dt = Math.min((now - lastTime) / 1000.0, 0.1);
      lastTime = now;

      const realisticSpeed = document.getElementById('toggle-speed').checked;
      if (Math.abs(targetStrokeMm - currentStrokeMm) > 0.1) {
        if (realisticSpeed) {
          const maxStep = FW_SPEED_MM_PER_SEC * dt;
          const diff = targetStrokeMm - currentStrokeMm;
          currentStrokeMm += Math.sign(diff) * Math.min(Math.abs(diff), maxStep);
        } else {
          currentStrokeMm = targetStrokeMm;
        }
        updateTelescopingKinematics(currentStrokeMm);
        performCutAtCurrentPosition();
        updateTelemetry(currentDetectedZone);
      }

      controls.update();
      renderer.render(scene, camera);
    }
    animate(performance.now());
  </script>
</body>
</html>
"""


def main():
    print("Loading fitted skull mesh & launching 4-Mode AutoTrim Digital Twin Simulator...")
    head_json = build_head_and_zones_json()
    html_page = HTML_TEMPLATE.replace("__HEAD_DATA_JSON__", head_json)

    class SimHandler(SimpleHTTPRequestHandler):
        def _send_json(self, obj, status=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/state":
                self._send_json(BRIDGE.get_state())
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html_page.encode("utf-8"))

        def do_POST(self):
            content_len = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                data = {}

            if self.path == "/api/esp32/connect":
                ok, msg = BRIDGE.connect(data.get("port", ""))
                self._send_json({"ok": ok, "message": msg})
            elif self.path == "/api/esp32/disconnect":
                BRIDGE.disconnect()
                self._send_json({"ok": True})
            elif self.path == "/api/esp32/cmd":
                BRIDGE.send_command(data.get("cmd", ""), preempt=bool(data.get("preempt", True)))
                self._send_json({"ok": True})
            elif self.path == "/api/mocap":
                BRIDGE.update_mocap_pose(data)
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "Not found"}, status=404)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", PORT), SimHandler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Simulator running at {url} — opening in your browser...")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSimulator stopped.")
        BRIDGE.disconnect()
        server.server_close()


if __name__ == "__main__":
    main()