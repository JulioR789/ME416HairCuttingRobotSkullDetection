"""Live NatNet connection shared by mocap_logger.py, pivot_calibrate.py and register_mocap.py.

Standard library only (so mocap_logger.py still runs without numpy).

Rows are lists in the same order as the logger's CSV columns (COLUMNS), with
numbers kept as numbers: positions in metres, exactly as Motive streams them.
"""
import collections
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.join(HERE, "vendor", "natnet_sdk_4.5.1", "NatNetSDK", "Samples", "PythonClient")

COLUMNS = ["recv_time_unix_s", "frame", "motive_timestamp_s", "rb_id",
           "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
           "tracking_valid", "mean_marker_error_m"]

# One row per rigid-body marker per frame, from Motive's labeled-marker stream (needs
# Motive > Streaming > "Labeled Markers" on). Motive labels a rigid body's markers with
# model_id = the rigid body's Streaming ID and marker = 1..N in the body's definition order
# (the same numbering as request_rigid_body_descriptions and Motive's Constraints list).
# visible = 0 when Motive flags the marker occluded (its position is then the body's
# model-solved guess). A marker missing from the frame entirely is also hidden.
MARKER_COLUMNS = ["recv_time_unix_s", "frame", "rb_id", "marker", "visible",
                  "x_m", "y_m", "z_m", "residual_mm", "param"]


def format_marker_row(row):
    recv, frame, rb_id, marker, visible, x, y, z, resid, param = row
    return [f"{recv:.6f}", frame, rb_id, marker, visible,
            f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", f"{resid:.3f}", param]


def marker_rows(mocap, recv, frame):
    """Labeled markers that belong to an asset (model_id > 0) -> MARKER_COLUMNS rows."""
    lm = getattr(mocap, "labeled_marker_data", None)
    out = []
    for m in (getattr(lm, "labeled_marker_list", None) or []):
        model_id, marker = m.id_num >> 16, m.id_num & 0xFFFF
        if model_id <= 0:
            continue
        param = int(m.param)
        x, y, z = m.pos
        # The SDK already converts the residual to mm (x1000) when decoding.
        out.append([recv, frame, model_id, marker, 0 if param & 0x01 else 1,
                    x, y, z, float(m.residual), param])
    return out


def format_row(row):
    """Row (numbers) -> list of strings for csv.writer, same precision as the logger."""
    recv, frame, stamp, rb_id, x, y, z, qx, qy, qz, qw, valid, err = row
    return [f"{recv:.6f}", frame, f"{stamp:.6f}", rb_id,
            f"{x:.6f}", f"{y:.6f}", f"{z:.6f}",
            f"{qx:.6f}", f"{qy:.6f}", f"{qz:.6f}", f"{qw:.6f}",
            valid, f"{err:.6f}"]


# The SDK prints a line for every frame, so its prints are not shown. The last ones are
# kept here, because the SDK reports socket errors by print() followed by sys.exit(1).
SDK_MESSAGES = collections.deque(maxlen=20)


def make_natnet_client():
    """Import OptiTrack's NatNetClient.py from vendor/ and return a new client."""
    if SDK_DIR not in sys.path:
        sys.path.insert(0, SDK_DIR)
    import NatNetClient as natnet_module
    natnet_module.print = lambda *args, **kwargs: SDK_MESSAGES.append(" ".join(str(a) for a in args))
    return natnet_module.NatNetClient()


def route_ip_to(server, port=1510):
    """This computer's IP on the interface that routes to `server` (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((server, port))
            return s.getsockname()[0]
        except OSError:
            return None


def resolve_client_ip(server, client):
    """'auto' / empty -> the local IP that routes to the Motive PC. A fixed IP is checked
    to belong to this computer (the SDK's unicast socket binds to it)."""
    if client in (None, "", "auto"):
        ip = route_ip_to(server)
        if not ip:
            raise SystemExit(f"No network route to the Motive PC {server}. Is this laptop on the lab network?")
        return ip
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind((client, 0))
    except OSError:
        guess = route_ip_to(server)
        raise SystemExit(
            f"Client IP {client} is not an address of this computer (it changes when Wi-Fi gives you a "
            f"new address).\n  The address that routes to Motive ({server}) is now: {guess or 'none found'}\n"
            f"  Fix: set natnet.client to auto in config.yaml (mocap_logger.py: --client auto).")
    return client


class LiveMocap:
    """Keeps the newest pose of every rigid body and can record rows on demand.

    on_row(row) is an optional extra callback (the logger uses it to write CSV).
    on_markers(rows) is called once per frame with that frame's rigid-body marker rows
    (MARKER_COLUMNS), if given.
    client_factory lets the tests swap in a fake NatNet client (default: make_natnet_client).
    """

    def __init__(self, server, client, multicast=False, on_row=None, client_factory=None,
                 on_markers=None):
        self.server, self.client_ip, self.multicast = server, client, multicast
        self.on_row = on_row
        self.on_markers = on_markers    # optional: called with this frame's marker rows
        self.client_factory = client_factory
        self.lock = threading.Lock()
        self.latest = {}          # rb_id -> newest row
        self.frames = 0
        self._recording = None    # list of rows while recording, else None
        self._closed = False
        self.client = None
        wall0, perf0 = time.time(), time.perf_counter()
        # High-resolution laptop clock: wall time anchored once, then perf_counter.
        self.now = lambda: wall0 + (time.perf_counter() - perf0)

    # ---- connection -------------------------------------------------------
    def start(self, wait_s=1.0):
        if self.client_factory is None:
            self.client_ip = resolve_client_ip(self.server, self.client_ip)
            print(f"NatNet: Motive {self.server}, this laptop {self.client_ip}, "
                  f"{'multicast' if self.multicast else 'unicast'}")
        c = (self.client_factory or make_natnet_client)()
        c.set_server_address(self.server)
        c.set_client_address(self.client_ip)
        c.set_use_multicast(self.multicast)
        c.set_print_level(0)
        c.new_frame_with_data_listener = self._on_frame
        self.client = c
        SDK_MESSAGES.clear()
        try:
            ok = c.run()
        except SystemExit:
            msgs = "\n  ".join(SDK_MESSAGES) or "(no message)"
            raise SystemExit(f"NatNet SDK could not open its sockets:\n  {msgs}") from None
        if not ok:
            raise SystemExit("Could not open sockets. Is another NatNet client using the ports? "
                             "Is the client IP this laptop's IP?")
        time.sleep(wait_s)
        if not c.connected():
            c.shutdown()
            raise SystemExit("No reply from Motive. Check Streaming is ON, the IPs, and the firewall.")
        return self

    def server_version(self):
        return self.client.get_server_version()

    def stop(self):
        with self.lock:
            self._closed = True
        if self.client is not None:
            self.client.shutdown()

    # ---- frame callback (runs on the NatNet thread) ------------------------
    def _on_frame(self, data):
        recv = self.now()
        mocap = data["mocap_data"]
        frame, stamp = data["frame_number"], data["timestamp"]
        bodies = mocap.rigid_body_data.rigid_body_list if mocap.rigid_body_data else []
        with self.lock:
            if self._closed:
                return
            self.frames += 1
            for rb in bodies:
                x, y, z = rb.pos
                qx, qy, qz, qw = rb.rot
                row = [recv, frame, stamp, rb.id_num, x, y, z, qx, qy, qz, qw,
                       1 if rb.tracking_valid else 0, rb.error]
                self.latest[rb.id_num] = row
                if self._recording is not None:
                    self._recording.append(row)
                if self.on_row is not None:
                    self.on_row(row, self.frames)
            if self.on_markers is not None:
                self.on_markers(marker_rows(mocap, recv, frame))

    # ---- recording helpers --------------------------------------------------
    def start_recording(self):
        with self.lock:
            self._recording = []

    def stop_recording(self):
        with self.lock:
            rows, self._recording = self._recording or [], None
        return rows

    def take_recording(self):
        """Return the rows recorded so far and keep recording into an empty buffer."""
        with self.lock:
            rows = self._recording or []
            if self._recording is not None:
                self._recording = []
        return rows

    def record(self, seconds):
        """Block for `seconds` and return every row received meanwhile."""
        self.start_recording()
        time.sleep(seconds)
        return self.stop_recording()

    def wait_for_bodies(self, ids, timeout=3.0):
        """Return the list of ids NOT seen as tracking-valid within `timeout`."""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self.lock:
                missing = [i for i in ids if i not in self.latest or not self.latest[i][11]]
            if not missing:
                return []
            time.sleep(0.05)
        return missing


# ---- model descriptions (rigid body marker layout) ---------------------------
def request_rigid_body_descriptions(live, timeout=3.0):
    """Ask Motive for its model definitions and return {rb_id: {"name", "markers_m": [(x,y,z), ...]}}.

    Marker positions are Motive's rigid body definition: offsets from the rigid body's pivot,
    in the rigid-body frame (metres), i.e. the same frame as the streamed pose.
    The SDK decodes the reply but doesn't hand it to the caller, so its decoder is wrapped.
    """
    c = live.client
    got = {}
    attr = "_NatNetClient__unpack_data_descriptions"
    original = getattr(c, attr)

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        got["descs"] = result[1]
        return result

    setattr(c, attr, capture)
    try:
        c.send_request(c.command_socket, c.NAT_REQUEST_MODELDEF, "", (c.server_ip_address, c.command_port))
        t0 = time.perf_counter()
        while "descs" not in got and time.perf_counter() - t0 < timeout:
            time.sleep(0.02)
    finally:
        setattr(c, attr, original)
    if "descs" not in got:
        raise SystemExit("Motive did not send its model definitions (NAT_MODELDEF) within "
                         f"{timeout:g} s.")
    out = {}
    for rb in got["descs"].rigid_body_list:
        name = rb.sz_name.decode() if isinstance(rb.sz_name, bytes) else str(rb.sz_name)
        out[int(rb.id_num)] = {"name": name, "markers_m": [tuple(float(v) for v in m.pos)
                                                          for m in rb.rb_marker_list]}
    return out
