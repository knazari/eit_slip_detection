"""
arm_DataCollection.py
=====================
Combined UR5 cylindrical scan + force-limited pressing + EIT/force data capture,
with real-time VisPy visualisation (EIT mesh, force bars, scan progress).

Architecture
------------
  Main thread     : VisPy event loop + canvas (required by Qt)
  Scan thread     : sequential robot control (blocking movel calls)
  Recorder thread : continuous EIT + force writer — saves EVERY frame
  Force thread    : NI-DAQmx ring-buffer acquisition (daemon)
  EIT stream      : amodo_eit background streaming (daemon)

The recorder thread runs from scan start to scan end and tags every EIT frame
with the current scan phase (baseline / transit / approach / pressing /
dwelling / retract).  This gives you the full time-series — including idle
baseline frames — needed for EIT reconstruction.

Keys (VisPy window must have focus):
  Q  — abort scan, stop robot, quit

CSV columns (one row per EIT frame, recorded continuously):
  phase | point_idx | col_idx | row_idx | alpha_deg | z_mm |
  tcp_x_mm | tcp_y_mm | tcp_z_mm | press_depth_mm | timestamp_s |
  Fx | Fy | Fz | Tx | Ty | Tz | eit_ch_0 … eit_ch_207
"""

import csv
import math
import time
import queue
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import serial

import nidaqmx
from nidaqmx.constants import AcquisitionType
from scipy.signal import butter, sosfiltfilt

import pyeit.mesh as mesh
import pyeit.eit.protocol as protocol
import pyeit.eit.bp as bp

import URBasic
import ARIA_EITSYS_FW.Python.amodo_eit as eit
from ARIA_EITSYS_FW.Python.utils import print_info, print_warning, print_error

from vispy import app, scene

# ===============================================================================
# ARM / SCAN CONFIGURATION
# ===============================================================================

ROBOT_IP          = "169.254.76.5"
# INITIAL_POSITION  = [-0.498, -0.102, 0.446, 2.229, 2.221, 0]
INITIAL_POSITION  = [-0.461, -0.079, 0.148, 2.229, 2.220, 0]
HOME_RX, HOME_RY  = 2.229, 2.221

CYLINDER_CENTRE_X = -0.572
CYLINDER_CENTRE_Y = -0.079
CYLINDER_RADIUS   = 0.016   # m

N_ANGLES   = 40
N_HEIGHTS  = 12
Z_TOP      = 0.415           # m
Z_BOTTOM   = Z_TOP - 0.055  # m

APPROACH_CLEARANCE = 0.004  # m
PRESS_DEPTH        = 0.005  # m
# PRESS_DEPTH        = 0.006  # m
PRESS_STEP         = 0.001  # m  (1 mm per force-checked sub-step)
FORCE_LIMIT_N      = 5.0    # N  (force magnitude threshold)
DWELL_TIME         = 1.0    # s

SAFE_Z = Z_TOP + 0.050

ROTATE_SPEED   = 0.03;  ROTATE_ACCEL   = 0.05
TRANSIT_SPEED  = 0.05;  TRANSIT_ACCEL  = 0.10
APPROACH_SPEED = 0.03;  APPROACH_ACCEL = 0.05
PRESS_SPEED    = 0.005; PRESS_ACCEL    = 0.05
RETRACT_SPEED  = 0.01;  RETRACT_ACCEL  = 0.05

# ===============================================================================
# FORCE SENSOR CONFIGURATION
# ===============================================================================

DAQ_DEVICE       = "Dev1"
DAQ_CHANNELS     = ["ai0", "ai1", "ai2"]#, "ai3", "ai4", "ai5"]
SAMPLE_RATE      = 2600
SAMPLES_PER_READ = 26
BUFFER_SIZE      = 26000
VOLTAGE_SCALING  = 0.032
FILTER_CUTOFF_HZ = 40

# CALIBRATION_MATRIX = np.array([
#     [ 2.792168191,  0.115797332, -2.485212270, -37.546617700,  0.030840735,  36.550459290],
#     [-0.389492650, 42.577690120,  2.535232767, -21.453301400,  -3.788663480, -21.395116700],
#     [60.232215840, -1.413852120, 59.832975870,   0.596193548,  60.164001280,   0.653726313],
#     [-0.028203730,  0.910380207, -2.071419030,  -0.478986150,   2.099582569,  -0.433084920],
#     [ 2.410217915, -0.056155140, -1.158583940,   0.801226223,  -1.261772320,  -0.808731680],
#     [-0.001844810, -1.328327540, -0.047889410,  -1.345714670,  -0.026464630,  -1.321034410],
# ])

CALIBRATION_MATRIX = np.array([
    [ 2.792168191,  0.115797332, -2.485212270],
    [-0.389492650, 42.577690120,  2.535232767],
    [60.232215840, -1.413852120, 59.832975870],
])

# ===============================================================================
# EIT CONFIGURATION
# ===============================================================================

NUM_ELECTRODES    = 4 # 4
MESH_ELEMENT_SIZE = 0.08
STIM_FREQ_KHZ     = 1000
PERIODS_PER_MEAS  = 124 # 124
TX_GAIN           = 32
RX_GAIN           = 16

# ===============================================================================
# === SLIP EXPERIMENT CONFIG ===
# ===============================================================================
CONTACT_FORCE_THRESHOLD = 1.0   # N → detect contact
TARGET_NORMAL_FORCE     = 3.0   # N → pressing level

SHEAR_DISTANCE = 0.010          # 10 mm upward motion
SHEAR_SPEED    = 0.0005         # VERY slow (0.5 mm/s)

HOLD_TIME      = 2.0

EIT_QUEUE_MAXSIZE = 200000
EIT_WRITE_BATCH_SIZE = 300
ROBOT_POSE_UPDATE_HZ = 100

# ===============================================================================
# OUTPUT
# ===============================================================================

SAVE_DIR = Path("scan_data")

def _make_csv_path() -> Path:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SAVE_DIR / f"cylinder_scan_{ts}.csv"

def _csv_header(n_eit: int) -> list:
    return (["phase", "point_idx", "col_idx", "row_idx", "alpha_deg", "z_mm",
             "tcp_x_mm", "tcp_y_mm", "tcp_z_mm", "press_depth_mm", "timestamp_s"]
            + ["Fx", "Fy", "Fz"]
            + [f"eit_ch_{i}" for i in range(n_eit)])

# ===============================================================================
# ROTATION HELPERS
# ===============================================================================

def _aa_to_R(rv) -> np.ndarray:
    rv = np.array(rv, dtype=float)
    theta = np.linalg.norm(rv)
    if theta < 1e-9:
        return np.eye(3)
    axis = rv / theta
    c, s = math.cos(theta), math.sin(theta)
    K = np.array([[0, -axis[2],  axis[1]],
                  [axis[2],  0, -axis[0]],
                  [-axis[1], axis[0],  0]])
    return c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * K

def _R_to_aa(R) -> np.ndarray:
    cos_t = np.clip((np.trace(R) - 1) / 2, -1, 1)
    t = math.acos(cos_t)
    if t < 1e-9:
        return np.zeros(3)
    if abs(t - math.pi) < 1e-6:
        d = np.diag(R)
        ax = np.sqrt(np.maximum((d + 1) / 2, 0))
        if R[0, 1] + R[1, 0] < 0: ax[1] = -ax[1]
        if R[0, 2] + R[2, 0] < 0: ax[2] = -ax[2]
    else:
        ax = np.array([R[2, 1] - R[1, 2],
                       R[0, 2] - R[2, 0],
                       R[1, 0] - R[0, 1]]) / (2 * math.sin(t))
    return ax / np.linalg.norm(ax) * t

_R_HOME = _aa_to_R([HOME_RX, HOME_RY, 0.0])

def _orientation_rv(alpha: float):
    rv = _R_to_aa(_R_HOME @ _aa_to_R([0, 0, -alpha]))
    return float(rv[0]), float(rv[1]), float(rv[2])

# ===============================================================================
# POSE BUILDERS
# ===============================================================================

def _pose_axis(alpha, z):
    rx, ry, rz = _orientation_rv(alpha)
    return [CYLINDER_CENTRE_X, CYLINDER_CENTRE_Y, z, rx, ry, rz]

def _pose_approach(alpha, z):
    rx, ry, rz = _orientation_rv(alpha)
    r = CYLINDER_RADIUS + APPROACH_CLEARANCE
    return [CYLINDER_CENTRE_X - r * math.cos(alpha),
            CYLINDER_CENTRE_Y - r * math.sin(alpha), z, rx, ry, rz]

def _pose_surface(alpha, z):
    rx, ry, rz = _orientation_rv(alpha)
    return [CYLINDER_CENTRE_X - CYLINDER_RADIUS * math.cos(alpha),
            CYLINDER_CENTRE_Y - CYLINDER_RADIUS * math.sin(alpha), z, rx, ry, rz]

def _pose_press_depth(alpha, z, depth):
    rx, ry, rz = _orientation_rv(alpha)
    r = CYLINDER_RADIUS - depth
    return [CYLINDER_CENTRE_X - r * math.cos(alpha),
            CYLINDER_CENTRE_Y - r * math.sin(alpha), z, rx, ry, rz]

# ===============================================================================
# FORCE SENSOR  (background NI-DAQmx thread)
# ===============================================================================

class ForceSensor:
    def __init__(self):
        self._ref_voltage  = None
        self.latest_forces = np.zeros(3)

        self._task    = None
        self._running = False

        self._csv_writer = None
        self._csv_file   = None

        self._sample_count = 0
        self._t0 = time.time()

    def attach_csv(self, csv_writer, csv_file):
        self._csv_writer = csv_writer
        self._csv_file   = csv_file

    def start(self):
        self._task = nidaqmx.Task()

        for ch in DAQ_CHANNELS:
            self._task.ai_channels.add_ai_voltage_chan(
                f"{DAQ_DEVICE}/{ch}",
                terminal_config=nidaqmx.constants.TerminalConfiguration.RSE)

        self._task.timing.cfg_samp_clk_timing(
            rate=SAMPLE_RATE,
            sample_mode=AcquisitionType.CONTINUOUS,
            samps_per_chan=BUFFER_SIZE)

        self._task.in_stream.input_buf_size = BUFFER_SIZE

        self._task.register_every_n_samples_acquired_into_buffer_event(
            SAMPLES_PER_READ,
            self._daq_callback
        )

        self._running = True
        self._task.start()

        print_info("Force sensor started.")

    def stop(self):
        self._running = False
        if self._task:
            try:
                self._task.stop()
                self._task.close()
            except Exception:
                pass

        print_info("Force sensor stopped.")

    def _daq_callback(self, task_handle, event_type, n_samples, callback_data):
        try:
            raw = np.array(
                self._task.read(number_of_samples_per_channel=n_samples)
            )

            if raw.ndim == 1:
                raw = raw.reshape(1, -1)

            raw = raw.T  # (N, 6)
            n = raw.shape[0]

            # Reference voltage
            if self._ref_voltage is None:
                self._ref_voltage = np.mean(raw, axis=0)
                print_info("Force reference voltage set.")

            # Convert to force
            voltage = (raw - self._ref_voltage) * VOLTAGE_SCALING
            forces  = (CALIBRATION_MATRIX @ voltage.T).T

            # Timestamp reconstruction
            t_end   = time.time()
            t_start = t_end - n / SAMPLE_RATE
            timestamps = np.linspace(t_start, t_end, n, endpoint=False)

            for i in range(n):
                f = forces[i]
                self.latest_forces = f

                # 🔥 WRITE DIRECTLY TO CSV
                if self._csv_writer is not None:
                    row = [f"{timestamps[i]:.6f}"] + [f"{v:.6f}" for v in f]
                    self._csv_writer.writerow(row)

                self._sample_count += 1

            # flush periodically (not every sample)
            if self._csv_file is not None:
                if self._sample_count % 200 == 0:
                    self._csv_file.flush()

            # print actual frequency
            now = time.time()
            if now - self._t0 > 1.0:
                freq = self._sample_count / (now - self._t0)
                print_info(f"Force sampling: {freq:.1f} Hz")
                self._sample_count = 0
                self._t0 = now

        except Exception as e:
            print_error(f"Force DAQ callback error: {e}")

        return 0

    @property
    def force_magnitude(self):
        return float(np.linalg.norm(self.latest_forces[:3]))
    

# def _force_recorder(force_sensor, csv_writer, csv_file):
#     last_idx = 0

#     while not (scan_state["done"] or scan_state["abort"]):
#         with force_sensor._lock:
#             buf = list(force_sensor._buf)

#         if last_idx >= len(buf):
#             time.sleep(0.002)
#             continue

#         new_samples = buf[last_idx:]
#         last_idx = len(buf)

#         for t, f in new_samples:
#             row = [f"{t:.6f}"] + [f"{v:.6f}" for v in f]
#             csv_writer.writerow(row)

#         csv_file.flush()

# ===============================================================================
# SHARED SCAN STATE  (scan thread writes, recorder + VisPy timer read)
# ===============================================================================

scan_state = {
    # Phase tag written to every CSV row — use this to find baseline/press frames
    "phase":         "init",
    # "init" | "baseline" | "transit" | "approach" | "pressing" | "dwelling" | "retract" | "done"

    "point":         0,
    "total":         N_ANGLES * N_HEIGHTS,
    "col":           0,
    "row_h":         0,
    "alpha_deg":     0.0,
    "z_mm":          0.0,
    "depth_mm":      0.0,
    "status":        "Initialising…",
    "force_limited": False,
    "frames_saved":  0,
    "done":          False,
    "abort":         False,
    "error":         None,
    "tcp": [0, 0, 0, 0, 0, 0],
}

# ===============================================================================
# CONTINUOUS EIT RECORDER  (runs in its own thread throughout the entire scan)
# ===============================================================================

# def _eit_recorder(device, force_sensor, robotModel, csv_writer, csv_file):
#     """
#     Saves every new EIT frame for the full duration of the scan.
#     Each row is tagged with scan_state["phase"] so you can later select:
#       - phase == "baseline"  → pre-scan reference frames
#       - phase == "dwelling"  → frames captured at each pressed position
#       - phase == "transit"   → frames while arm is moving (usually discarded)
#     """
#     last_frame    = None
#     last_eit_time = time.time()

#     while not (scan_state["done"] or scan_state["abort"]):
#         result = device.latest_frame
#         if result is None:
#             time.sleep(0.005)
#             continue

#         frame, clipping = result

#         # Skip duplicate frames (EIT device repeats until a new measurement)
#         if last_frame is not None and np.array_equal(frame, last_frame):
#             time.sleep(0.002)
#             continue

#         last_frame = frame
#         now        = time.time()
#         # mean_f     = force_sensor.mean_forces_since(last_eit_time)
#         f = force_sensor.latest_forces
#         last_eit_time = now

#         tcp = robotModel.ActualTCPPose()
#         if tcp is None:
#             tcp = [0] * 6

#         row = (
#             [scan_state["phase"],
#              scan_state["point"],
#              scan_state["col"],
#              scan_state["row_h"],
#              scan_state["alpha_deg"],
#              scan_state["z_mm"],
#              round(tcp[0] * 1e3, 3),
#              round(tcp[1] * 1e3, 3),
#              round(tcp[2] * 1e3, 3),
#              scan_state["depth_mm"],
#              f"{now:.6f}"]
#             + [f"{v:.6f}" for v in f]
#             + [f"{v:.8e}" for v in frame]
#         )
#         csv_writer.writerow(row)
#         csv_file.flush()
#         scan_state["frames_saved"] += 1

#         if clipping:
#             print_warning("EIT clipping detected.")

eit_queue = queue.Queue(maxsize=EIT_QUEUE_MAXSIZE)

def _get_scan_snapshot(force_sensor):
    tcp = scan_state.get("tcp", [0, 0, 0, 0, 0, 0])
    f = force_sensor.latest_forces.copy()

    return {
        "phase": scan_state["phase"],
        "point": scan_state["point"],
        "col": scan_state["col"],
        "row_h": scan_state["row_h"],
        "alpha_deg": scan_state["alpha_deg"],
        "z_mm": scan_state["z_mm"],
        "depth_mm": scan_state["depth_mm"],
        "tcp": tcp,
        "force": f,
    }


def make_eit_callback(force_sensor):
    def _callback(result):
        try:
            if result is None:
                return

            if isinstance(result, tuple):
                frame, clipping = result
            else:
                frame, clipping = result, False

            frame = np.asarray(frame, dtype=float).copy()
            timestamp = time.time()
            snapshot = _get_scan_snapshot(force_sensor)

            try:
                eit_queue.put_nowait((timestamp, frame, clipping, snapshot))
            except queue.Full:
                print_warning("EIT queue full — dropping frame.")

        except Exception as e:
            print_error(f"EIT callback error: {e}")

    return _callback


def _robot_pose_updater(robotModel):
    dt = 1.0 / ROBOT_POSE_UPDATE_HZ

    while not (scan_state["done"] or scan_state["abort"]):
        try:
            tcp = robotModel.ActualTCPPose()
            if tcp is not None:
                scan_state["tcp"] = list(tcp)
        except Exception:
            pass

        time.sleep(dt)


def _eit_recorder(csv_writer, csv_file):
    batch = []
    saved = 0
    t0 = time.time()

    while True:
        if (scan_state["done"] or scan_state["abort"]) and eit_queue.empty():
            break

        try:
            timestamp, frame, clipping, snapshot = eit_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        tcp = snapshot["tcp"]
        f = snapshot["force"]

        row = (
            [
                snapshot["phase"],
                snapshot["point"],
                snapshot["col"],
                snapshot["row_h"],
                snapshot["alpha_deg"],
                snapshot["z_mm"],
                round(tcp[0] * 1e3, 3),
                round(tcp[1] * 1e3, 3),
                round(tcp[2] * 1e3, 3),
                snapshot["depth_mm"],
                f"{timestamp:.6f}",
            ]
            + [f"{v:.6f}" for v in f]
            + [f"{v:.8e}" for v in frame]
        )

        batch.append(row)
        saved += 1

        if len(batch) >= EIT_WRITE_BATCH_SIZE:
            csv_writer.writerows(batch)
            batch.clear()

        scan_state["frames_saved"] = saved

        now = time.time()
        if now - t0 >= 1.0:
            print_info(f"EIT saved: {saved / (now - t0):.1f} Hz")
            saved = 0
            t0 = now

        if clipping:
            print_warning("EIT clipping detected.")

    if batch:
        csv_writer.writerows(batch)

    csv_file.flush()


# ===============================================================================
# STEP-BY-STEP PRESS  with force safety
# ===============================================================================

def press_stepwise(robot, alpha, z, force_sensor) -> float:
    n_steps  = max(1, round(PRESS_DEPTH / PRESS_STEP))
    achieved = 0.0
    scan_state["phase"] = "pressing"
    for step in range(1, n_steps + 1):
        if scan_state["abort"]:
            break
        depth = min(step * PRESS_STEP, PRESS_DEPTH)
        robot.movel(_pose_press_depth(alpha, z, depth),
                    a=PRESS_ACCEL, v=PRESS_SPEED, wait=True)
        fmag = force_sensor.force_magnitude
        scan_state["depth_mm"]      = round(depth * 1e3, 3)
        scan_state["force_limited"] = False
        if fmag >= FORCE_LIMIT_N:
            print_warning(f"    Force limit: {fmag:.2f} N — holding at {achieved*1e3:.1f} mm")
            achieved = max(0.0, (step - 1) * PRESS_STEP)
            robot.movel(_pose_press_depth(alpha, z, achieved),
                        a=RETRACT_ACCEL, v=RETRACT_SPEED, wait=True)
            scan_state["depth_mm"]      = round(achieved * 1e3, 3)
            scan_state["force_limited"] = True
            break
        achieved = depth
    return achieved

# ===============================================================================
# SCAN WORKER  (runs in background thread — sets phase, recorder saves frames)
# ===============================================================================

def _scan_worker(robot, robotModel):

    try:
        scan_state["phase"] = "baseline"
        scan_state["status"] = "Baseline..."
        time.sleep(2.0)

        # Move to initial
        scan_state["phase"] = "transit"
        scan_state["status"] = "Moving to initial pose"
        robot.movel(INITIAL_POSITION, a=TRANSIT_ACCEL, v=TRANSIT_SPEED, wait=True)

        time.sleep(0.5)

        # === APPROACH ===
        scan_state["phase"] = "approach"
        scan_state["status"] = "Approaching surface"

        approach_pose = INITIAL_POSITION.copy()
        # approach_pose[2] -= 0.03  # move down 3 cm
        approach_pose[0] -= 0.013  # move forward 1.3 cm

        robot.movel(approach_pose, a=APPROACH_ACCEL, v=APPROACH_SPEED, wait=True)

        # === CONTACT DETECTION ===
        scan_state["phase"] = "contact"
        scan_state["status"] = "Finding contact"

        contact_pose = approach_pose.copy()

        while not scan_state["abort"]:
            contact_pose[0] -= 0.0005  # step down 0.5 mm
            robot.movel(contact_pose, a=PRESS_ACCEL, v=PRESS_SPEED, wait=True)

            fz = force_sensor_ref[0].latest_forces[2]

            if abs(fz) > CONTACT_FORCE_THRESHOLD:
                print_info(f"Contact detected: Fz={fz:.2f}")
                break

        # === REACH TARGET NORMAL FORCE ===
        scan_state["status"] = "Reaching normal force"

        while not scan_state["abort"]:
            contact_pose[0] -= 0.0005
            robot.movel(contact_pose, a=PRESS_ACCEL, v=PRESS_SPEED, wait=True)

            fz = force_sensor_ref[0].latest_forces[2]
            if abs(fz) >= TARGET_NORMAL_FORCE:
                print_info(f"Target force reached: Fz={fz:.2f}")
                break

        time.sleep(1.0)

        # === SHEAR MOTION (SLIP GENERATION) ===
        scan_state["phase"] = "shear_motion"
        scan_state["status"] = "Slow upward motion (slip)"

        shear_pose = contact_pose.copy()
        start_z = shear_pose[2]
        target_z = start_z + SHEAR_DISTANCE

        while shear_pose[2] < target_z and not scan_state["abort"]:
            shear_pose[2] += 0.005  # 5 mm step
            robot.movel(shear_pose, a=0.01, v=SHEAR_SPEED, wait=True)

        # === HOLD AFTER SLIP ===
        scan_state["phase"] = "hold"
        scan_state["status"] = "Holding after slip"
        time.sleep(HOLD_TIME)

        # === RETRACT ===
        scan_state["phase"] = "retract"
        scan_state["status"] = "Retracting"

        robot.movel(INITIAL_POSITION, a=RETRACT_ACCEL, v=RETRACT_SPEED, wait=True)

        scan_state["phase"] = "done"
        scan_state["done"] = True
        scan_state["status"] = "Experiment complete"

    except Exception as e:
        scan_state["error"] = str(e)
        import traceback; traceback.print_exc()
        try:
            robot.stopl(a=0.5)
        except:
            pass

# Module-level reference so _scan_worker can reach the force sensor
force_sensor_ref = [None]

# ===============================================================================
# MAIN
# ===============================================================================

def main():
    # ── EIT setup ─────────────────────────────────────────────────────────────
    devices = eit.get_connected_devices()
    if not devices:
        print_error("No Amodo EIT device found. Aborting.")
        return
    if len(devices) > 1:
        print_warning("Multiple EIT devices; using first.")
    device = devices[0]

    mesh_obj     = mesh.create(NUM_ELECTRODES, h0=MESH_ELEMENT_SIZE)
    pts          = mesh_obj.node
    tri          = mesh_obj.element
    protocol_obj = protocol.create(
        NUM_ELECTRODES, dist_exc=1, step_meas=1, parser_meas="rotate_meas")
    eit_solver   = bp.BP(mesh_obj, protocol_obj)
    eit_solver.setup(weight="none")

    electrode_configs = []
    for i_exc, exc_pair in enumerate(protocol_obj.ex_mat):
        A, B = exc_pair
        for M, N in protocol_obj.meas_mat[i_exc]:
            off = 1
            electrode_configs.append(
                (A + off, B + off, M + off, N + off, TX_GAIN, RX_GAIN))

    # ── Force sensor ──────────────────────────────────────────────────────────
    force_sensor = ForceSensor()
    force_sensor_ref[0] = force_sensor
    force_sensor.start()

    print_info("Waiting for force reference…")
    t0 = time.time()
    while force_sensor._ref_voltage is None:
        if time.time() - t0 > 10:
            print_error("Force sensor did not initialise. Aborting.")
            force_sensor.stop()
            return
        time.sleep(0.05)

    # ── Robot ─────────────────────────────────────────────────────────────────
    print_info("Connecting to robot…")
    robotModel = URBasic.robotModel.RobotModel()
    robot      = URBasic.urScriptExt.UrScriptExt(host=ROBOT_IP, robotModel=robotModel)
    robot.reset_error()
    time.sleep(1)
    for _ in range(50):
        if robotModel.ActualTCPPose() is not None: break
        time.sleep(0.1)
    print_info("Robot connected.")

    csv_path = _make_csv_path()
    print_info(f"Output: {csv_path}")

    force_csv_path = csv_path.with_name(csv_path.stem + "_force.csv")

    try:
      with device, open(csv_path, "w", newline="") as csv_file, open(force_csv_path, "w", newline="") as force_file:
        print_info(f"EIT device: {device.port}, v{device.version}")
        device.set_stimulation_frequency(STIM_FREQ_KHZ)
        device.set_electrode_configurations(electrode_configs)
        device.set_num_periods_to_sample_per_measurement(PERIODS_PER_MEAS)

        force_writer = csv.writer(force_file)
        force_writer.writerow(["timestamp_s", "Fx", "Fy", "Fz"])#, "Tx", "Ty", "Tz"])
        force_sensor.attach_csv(force_writer, force_file)

        print_info("Capturing EIT baseline…")
        # device.start_streaming(lambda _: None)
        device.start_streaming(make_eit_callback(force_sensor))
        while device.latest_frame is None:
            time.sleep(0.01)

        baseline_frame, _ = device.latest_frame
        baseline_frame = np.array([x if x > 1e-12 else 1e-12 for x in baseline_frame])
        n_eit = len(baseline_frame)
        print_info(f"EIT baseline: {n_eit} channels.")

        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(_csv_header(n_eit))

        # ── VisPy app ─────────────────────────────────────────────────────
        backend = app.use_app("pyqt6")
        qapp    = backend.native
        qapp.setApplicationName("EIT + Force — Cylinder Scan")

        canvas = scene.SceneCanvas(
            keys="interactive", show=True,
            bgcolor="black", size=(1300, 820),
            title="EIT + Force — Cylinder Scan",
        )
        grid = canvas.central_widget.add_grid(margin=0)
        grid.spacing = 4

        # Row 0: EIT mesh + colourbar
        mesh_grid = grid.add_grid(row=0, col=0)
        mesh_grid.spacing = 0
        mesh_view = mesh_grid.add_view(row=0, col=0)
        mesh_view.camera = "panzoom"
        mesh_view.camera.set_range(x=(-1.0, 1.0), y=(-1.1, 1.1))
        mesh_view.camera.aspect = 1.0
        cbar = scene.ColorBarWidget(
            cmap="viridis", orientation="left",
            border_width=0.0, label_color="white", padding=(0.05, 0.3))
        for t in cbar.ticks: t.font_size = 8
        mesh_grid.add_widget(cbar, row=0, col=1)

        n_pts = pts.shape[0]; n_tri = tri.shape[0]
        def field_to_face(v):
            return v[tri].mean(axis=1) if v.shape[0] == n_pts else v
        cmap_fn  = matplotlib.colormaps["viridis"]
        norm_obj = matplotlib.colors.Normalize(vmin=-1e-12, vmax=1e-12)
        def to_colors(vals):
            v = max(np.max(np.abs(vals)), 1e-12)
            norm_obj.vmin, norm_obj.vmax = -v, v
            return cmap_fn(norm_obj(vals)).astype(np.float32)

        ds0     = eit_solver.solve(baseline_frame, baseline_frame, normalize=True)
        colors0 = to_colors(field_to_face(np.real(ds0)))
        mesh_visual = scene.visuals.Mesh(
            vertices=pts, faces=tri, face_colors=colors0,
            shading=None, parent=mesh_view.scene)

        # Row 1: EIT raw voltage line
        line_grid = grid.add_grid(row=1, col=0, spacing=0, margin=0)
        line_view = line_grid.add_view(row=0, col=1, margin=0, padding=0)
        line_view.camera = scene.cameras.PanZoomCamera(aspect=None, interactive=False)
        yax = scene.AxisWidget(orientation="left", tick_font_size=6,
                               tick_label_margin=5, axis_width=1)
        yax.width_max = 60
        line_grid.add_widget(yax, row=0, col=0)
        yax.link_view(line_view)
        line_x    = np.arange(n_eit)
        line_plot = scene.visuals.Line(
            pos=np.column_stack((line_x, baseline_frame)),
            color="cyan", width=1, parent=line_view.scene)

        # Row 2: Force bars
        force_grid = grid.add_grid(row=2, col=0, spacing=0, margin=0)
        force_view = force_grid.add_view(row=0, col=1, margin=0, padding=0)
        force_view.camera = scene.cameras.PanZoomCamera(aspect=None, interactive=False)
        force_view.camera.set_range(x=(-0.8, 5.8), y=(-6, 6))
        fyax = scene.AxisWidget(orientation="left", tick_font_size=6,
                                tick_label_margin=5, axis_width=1)
        fyax.width_max = 60
        force_grid.add_widget(fyax, row=0, col=0)
        fyax.link_view(force_view)
        BAR_COLORS = [
            [1, 0.2, 0.2, 1], [0.2, 1, 0.2, 1], [0.2, 0.5, 1, 1],
            [0.9, 0.5, 0.1, 1], [0.8, 0.2, 0.8, 1], [0.5, 0.9, 0.9, 1],
        ]
        bar_visuals = []
        for bi in range(3):
            bv = scene.visuals.Rectangle(
                center=(bi, 0), width=0.4, height=0.01,
                color=BAR_COLORS[bi], parent=force_view.scene)
            bar_visuals.append(bv)
            scene.visuals.Text(
                ["Fx", "Fy", "Fz"][bi],
                pos=(bi, -5.3), color="white", font_size=7,
                anchor_x="center", parent=force_view.scene)
        for bi in range(3):
            for sign in (+1, -1):
                scene.visuals.Line(
                    pos=np.array([[bi - 0.25, sign * FORCE_LIMIT_N],
                                  [bi + 0.25, sign * FORCE_LIMIT_N]]),
                    color=(1, 0, 0, 0.8), width=2, parent=force_view.scene)

        # Row 3: Scan progress bar
        prog_grid = grid.add_grid(row=3, col=0, spacing=0, margin=0)
        prog_view = prog_grid.add_view(row=0, col=0, margin=0, padding=0)
        prog_view.camera = scene.cameras.PanZoomCamera(aspect=None, interactive=False)
        prog_view.camera.set_range(x=(0, 1), y=(0, 1))
        scene.visuals.Rectangle(
            center=(0.5, 0.5), width=1.0, height=0.8,
            color=(0.15, 0.15, 0.15, 1), parent=prog_view.scene)
        prog_bar = scene.visuals.Rectangle(
            center=(0.0, 0.5), width=1e-4, height=0.6,
            color=(0.2, 0.7, 0.3, 1), parent=prog_view.scene)
        prog_text = scene.visuals.Text(
            scan_state["status"], color="white", font_size=8,
            pos=(0.5, 0.5), anchor_x="center", anchor_y="center",
            parent=prog_view.scene)
        force_warn = scene.visuals.Text(
            "", color=(1, 0.3, 0.3, 1), font_size=7,
            pos=(0.5, 0.15), anchor_x="center", anchor_y="center",
            parent=prog_view.scene)

        # Row 4: Status label
        status_label = scene.Label(
            "Scan running — Q to abort", color="white", font_size=9)
        grid.add_widget(status_label, row=4, col=0)

        # Phase colour indicator (background tint changes with phase)
        PHASE_COLORS = {
            "baseline": (0.0, 0.2, 0.4, 1),
            "transit":  (0.15, 0.15, 0.15, 1),
            "approach": (0.2, 0.2, 0.0, 1),
            "pressing": (0.3, 0.1, 0.0, 1),
            "dwelling": (0.0, 0.3, 0.0, 1),
            "retract":  (0.1, 0.1, 0.2, 1),
            "done":     (0.0, 0.3, 0.1, 1),
        }

        # ── Key handler ───────────────────────────────────────────────────
        def on_key_press(event):
            if event.key == "Q":
                print_warning("Abort requested.")
                scan_state["abort"] = True
                timer.stop()
                try: robot.stopl(a=0.5, wait=True)
                except Exception: pass
                app.quit()
        canvas.connect(on_key_press)

        # ── VisPy timer (60 Hz display update) ────────────────────────────
        _fps_count = [0]; _fps_t = [time.perf_counter()]

        def update(event):
            result = device.latest_frame
            if result is None:
                return
            frame, clipping = result

            # EIT line
            line_plot.set_data(pos=np.column_stack((line_x, frame)))
            y_lo, y_hi = frame.min(), frame.max()
            yr = max(y_hi - y_lo, 1e-12)
            line_view.camera.set_range(
                x=(0, n_eit - 1),
                y=(y_lo - yr * 0.05, y_hi + yr * 0.05), margin=1e-4)

            # EIT mesh
            cf = np.array([x if x > 1e-12 else 1e-12 for x in frame])
            ds = eit_solver.solve(cf, baseline_frame, normalize=True)
            colors = to_colors(field_to_face(np.real(ds)))
            cbar.clim = (round(norm_obj.vmin, 4), round(norm_obj.vmax, 4))
            if colors.shape[0] == n_tri:
                mesh_visual.set_data(vertices=pts, faces=tri, face_colors=colors)

            # Force bars
            f6 = force_sensor.latest_forces
            for bi, bv in enumerate(bar_visuals):
                h  = max(abs(float(f6[bi])), 0.05)
                bv.center = (bi, float(f6[bi]) / 2.0)
                bv.height = h

            # Progress bar
            total = scan_state["total"]
            done  = scan_state["point"]
            frac  = done / total if total > 0 else 0.0
            prog_bar.center = (frac / 2, 0.5)
            prog_bar.width  = max(frac, 1e-4)
            prog_text.text  = (f"[{scan_state['phase'].upper()}]  "
                               f"{scan_state['status']}  |  "
                               f"{scan_state['frames_saved']} frames")
            force_warn.text = (
                f"⚠ Force limit hit  |F|={force_sensor.force_magnitude:.2f} N"
                if scan_state["force_limited"] else "")

            # Canvas background tint by phase
            bg = PHASE_COLORS.get(scan_state["phase"], (0.0, 0.0, 0.0, 1))
            canvas.bgcolor = bg

            # Status bar
            fmag     = force_sensor.force_magnitude
            clip_str = "  ⚠ CLIPPING" if clipping else ""
            status_label.text = (
                f"[{scan_state['phase']}]  "
                f"Point {done}/{total}  |  "
                f"F=[{f6[0]:.2f} {f6[1]:.2f} {f6[2]:.2f}] N  |F|={fmag:.2f} N"
                f"{clip_str}  |  {scan_state['frames_saved']} frames  |  Q=abort"
            )

            # FPS log every 2 s
            _fps_count[0] += 1
            elapsed = time.perf_counter() - _fps_t[0]
            if elapsed >= 2.0:
                print_info(f"[{scan_state['phase']}] "
                           f"Display {_fps_count[0]/elapsed:.1f} FPS | "
                           f"F=[{f6[0]:.2f},{f6[1]:.2f},{f6[2]:.2f}] N | "
                           f"{scan_state['frames_saved']} frames saved")
                _fps_count[0] = 0; _fps_t[0] = time.perf_counter()

            if scan_state["done"] or scan_state["error"]:
                time.sleep(2)
                timer.stop()
                app.quit()

        timer = app.Timer(interval=1 / 60.0, connect=update, start=True)

        # ── Launch recorder thread (continuous EIT save) ───────────────────
        # recorder_thread = threading.Thread(
        #     target=_eit_recorder,
        #     args=(device, force_sensor, robotModel, csv_writer, csv_file),
        #     daemon=True, name="EITRecorder")
        # recorder_thread.start()

        pose_thread = threading.Thread(
            target=_robot_pose_updater,
            args=(robotModel,),
            daemon=True,
            name="RobotPoseUpdater",
                )
        pose_thread.start()

        recorder_thread = threading.Thread(
            target=_eit_recorder,
            args=(csv_writer, csv_file),
            daemon=True,
            name="EITRecorder",
        )
        recorder_thread.start()

        # force_thread = threading.Thread(
        #     target=_force_recorder,
        #     args=(force_sensor, force_writer, force_file),
        #     daemon=True,
        #     name="ForceRecorder"
        # )
        # force_thread.start()

        # ── Launch scan worker ─────────────────────────────────────────────
        scan_thread = threading.Thread(
            target=_scan_worker,
            args=(robot, robotModel),
            daemon=True, name="ScanWorker")
        scan_thread.start()

        print_info("Live view running. Press Q to abort.")
        app.run()

        scan_thread.join(timeout=15)
        recorder_thread.join(timeout=5)

    except KeyboardInterrupt:
        print_warning("Interrupted.")
        scan_state["abort"] = True
        try: robot.stopl(a=0.5, wait=True)
        except Exception: pass

    except serial.SerialException as e:
        print_error(f"Serial error: {e}")

    except Exception as e:
        print_error(f"Unexpected error: {e}")
        import traceback; traceback.print_exc()

    finally:
        force_sensor.stop()
        try: robot.close()
        except Exception: pass
        print_info(f"Done. Data saved to: {csv_path}")


if __name__ == "__main__":
    main()
