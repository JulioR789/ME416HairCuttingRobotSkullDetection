import sys
import time
import threading

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("ERROR: pyserial is not installed. Run: pip install pyserial")
    sys.exit(1)

BAUD_RATE = 115200
MAX_TRAVEL_TIME_MS = 3200
MAX_TRAVEL_DISTANCE_MM = 60.0
DEADBAND_MM = 5.0

# Preset zone lengths in inches -> converted to mm for quick testing
ZONE_PRESETS_INCHES = {
    "top": 1.25,    # 31.75 mm -> goto 32
    "left": 0.40,   # 10.16 mm -> goto 10
    "right": 0.40,  # 10.16 mm -> goto 10
    "back": 0.40,   # 10.16 mm -> goto 10
    "nape": 0.25,   #  6.35 mm -> goto 6
    "nocut": 2.36,  # 60.00 mm -> goto 60 (full standoff)
}


def find_esp32_port():
    """Auto-detects available serial COM ports and picks the most likely ESP32 USB bridge."""
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        return None

    print("Detected serial ports:")
    for i, p in enumerate(ports):
        print(f"  [{i}] {p.device} — {p.description}")

    # Prefer common ESP32 USB-to-UART chip descriptions (CP210x, CH340, FTDI, USB Serial)
    esp_keywords = ("cp210", "ch340", "ch910", "ftdi", "usb serial", "uart", "esp32")
    for p in ports:
        desc = f"{p.description} {p.manufacturer or ''}".lower()
        if any(kw in desc for kw in esp_keywords):
            return p.device

    if len(ports) == 1:
        return ports[0].device

    choice = input(f"Select port index [0-{len(ports)-1}] (default 0): ").strip()
    idx = int(choice) if choice.isdigit() and int(choice) < len(ports) else 0
    return ports[idx].device


class ESP32ActuatorTester:
    def __init__(self, port):
        self.port = port
        self.ser = None
        self.running = False
        self.host_expected_mm = 0.0
        self.esp32_reported_mm = 0.0
        self.last_cmd_time = None
        self.expected_duration_ms = 0

    def connect(self):
        print(f"\nConnecting to {self.port} at {BAUD_RATE} baud...")
        self.ser = serial.Serial(self.port, baudrate=BAUD_RATE, timeout=0.05)
        self.running = True
        threading.Thread(target=self._reader_loop, daemon=True).start()
        # Wait for ESP32 boot banner after serial open reset
        time.sleep(1.8)

    def _reader_loop(self):
        while self.running and self.ser and self.ser.is_open:
            try:
                raw = self.ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue

                timestamp = time.strftime("%H:%M:%S")
                print(f"\r[{timestamp}] ESP32 < {line}\n> ", end="", flush=True)

                # Parse firmware position confirmation: "[STOP] Position: 32 mm"
                if "[STOP] Position:" in line:
                    try:
                        pos_str = line.split("Position:")[1].split("mm")[0].strip()
                        self.esp32_reported_mm = float(pos_str)
                        if self.last_cmd_time is not None:
                            elapsed_ms = (time.time() - self.last_cmd_time) * 1000.0
                            print(
                                f"\r[VERIFY] Actual elapsed: {elapsed_ms:.0f} ms "
                                f"(Expected ~{self.expected_duration_ms} ms) | "
                                f"ESP32 pos: {self.esp32_reported_mm:.0f} mm | "
                                f"Host target: {self.host_expected_mm:.0f} mm\n> ",
                                end="",
                                flush=True,
                            )
                            self.last_cmd_time = None
                    except ValueError:
                        pass
            except Exception:
                time.sleep(0.05)

    def send(self, cmd):
        cmd = cmd.strip()
        if not cmd:
            return
        lower = cmd.lower()

        # Track expected travel time & position locally to compare against ESP32 feedback
        if lower.startswith("goto "):
            try:
                target = max(0.0, min(MAX_TRAVEL_DISTANCE_MM, float(lower.split()[1])))
                diff = abs(target - self.host_expected_mm)
                if diff >= DEADBAND_MM:
                    self.expected_duration_ms = int((diff / MAX_TRAVEL_DISTANCE_MM) * MAX_TRAVEL_TIME_MS)
                    self.host_expected_mm = target
                    self.last_cmd_time = time.time()
                else:
                    self.expected_duration_ms = 0
                    self.last_cmd_time = None
            except ValueError:
                pass
        elif lower == "home":
            self.expected_duration_ms = MAX_TRAVEL_TIME_MS
            self.host_expected_mm = 0.0
            self.last_cmd_time = time.time()
        elif lower.startswith("extend "):
            try:
                dur = int(lower.split()[1])
                self.expected_duration_ms = dur
                self.host_expected_mm = min(
                    MAX_TRAVEL_DISTANCE_MM,
                    self.host_expected_mm + (dur / MAX_TRAVEL_TIME_MS) * MAX_TRAVEL_DISTANCE_MM,
                )
                self.last_cmd_time = time.time()
            except ValueError:
                pass
        elif lower.startswith("retract "):
            try:
                dur = int(lower.split()[1])
                self.expected_duration_ms = dur
                self.host_expected_mm = max(
                    0.0,
                    self.host_expected_mm - (dur / MAX_TRAVEL_TIME_MS) * MAX_TRAVEL_DISTANCE_MM,
                )
                self.last_cmd_time = time.time()
            except ValueError:
                pass

        self.ser.write((cmd + "\n").encode("utf-8"))

    def run_sweep_test(self):
        """Automated step test across zone positions to verify travel accuracy & deadband."""
        print("\n=== RUNNING AUTOMATED ACCURACY SWEEP TEST ===")
        steps = [
            ("home", 3.8),
            ("goto 32", 2.3),   # TOP (1.25")
            ("goto 34", 0.6),   # Within 5mm deadband -> should print "Already at target position"
            ("goto 10", 1.8),   # SIDES / BACK (0.40")
            ("goto 60", 3.3),   # NO_CUT full standoff
            ("home", 3.8),      # Return to 0mm
        ]
        for cmd, wait_s in steps:
            print(f"\n[TEST] Sending: '{cmd}'")
            self.send(cmd)
            time.sleep(wait_s)
        print("\n=== SWEEP TEST COMPLETE ===\n")

    def close(self):
        self.running = False
        if self.ser and self.ser.is_open:
            self.ser.close()


def main():
    port = find_esp32_port()
    if not port:
        print("No serial ports found. Plug in your ESP32 via USB (and close Arduino Serial Monitor) and retry.")
        sys.exit(1)

    tester = ESP32ActuatorTester(port)
    try:
        tester.connect()
        print("\nCommands (identical to Arduino Serial Monitor + Python test shortcuts):")
        print("  goto <0-60>        - Move to exact mm (e.g., 'goto 30', 'goto 60')")
        print("  home               - Return to 0 mm (fully retracted)")
        print("  extend <ms>        - Extend for milliseconds (e.g., 'extend 1600')")
        print("  retract <ms>       - Retract for milliseconds (e.g., 'retract 1600')")
        print("  stop               - Stop immediately")
        print("  info               - Query ESP32 status")
        print("  zone <name>        - Send zone preset (top, left, right, back, nape, nocut)")
        print("  sweep              - Run automated multi-position & deadband accuracy test")
        print("  quit               - Exit\n")

        while True:
            user_in = input("> ").strip()
            if not user_in:
                continue
            low = user_in.lower()
            if low in ("quit", "exit"):
                break
            elif low == "sweep":
                tester.run_sweep_test()
            elif low.startswith("zone "):
                z_name = low.split(maxsplit=1)[1]
                if z_name in ZONE_PRESETS_INCHES:
                    mm = round(ZONE_PRESETS_INCHES[z_name] * 25.4)
                    print(f"[ZONE] {z_name.upper()} ({ZONE_PRESETS_INCHES[z_name]:.2f}\") -> sending 'goto {mm}'")
                    tester.send(f"goto {mm}")
                else:
                    print(f"Unknown zone '{z_name}'. Valid: {', '.join(ZONE_PRESETS_INCHES.keys())}")
            else:
                tester.send(user_in)
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        tester.close()


if __name__ == "__main__":
    main()