import time
import numpy as np
import threading
from collections import deque

import nidaqmx
from nidaqmx.constants import AcquisitionType

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# =============================================================================
# CONFIG
# =============================================================================

DAQ_DEVICE       = "Dev1"
DAQ_CHANNELS     = ["ai0", "ai1", "ai2", "ai3", "ai4", "ai5"]

SAMPLE_RATE      = 1600
SAMPLES_PER_READ = 32
BUFFER_SIZE      = 3200

VOLTAGE_SCALING  = 0.032

CALIBRATION_MATRIX = np.array([
    [ 2.792168191,  0.115797332, -2.485212270, -37.546617700,  0.030840735,  36.550459290],
    [-0.389492650, 42.577690120,  2.535232767, -21.453301400,  -3.788663480, -21.395116700],
    [60.232215840, -1.413852120, 59.832975870,   0.596193548,  60.164001280,   0.653726313],
    [-0.028203730,  0.910380207, -2.071419030,  -0.478986150,   2.099582569,  -0.433084920],
    [ 2.410217915, -0.056155140, -1.158583940,   0.801226223,  -1.261772320,  -0.808731680],
    [-0.001844810, -1.328327540, -0.047889410,  -1.345714670,  -0.026464630,  -1.321034410],
])

# =============================================================================
# BUFFER
# =============================================================================

buffer = deque(maxlen=5000)
ref_voltage = None

sample_counter = 0
start_time = time.time()

# =============================================================================
# DAQ THREAD
# =============================================================================

def daq_loop():
    global ref_voltage, sample_counter

    task = nidaqmx.Task()

    for ch in DAQ_CHANNELS:
        task.ai_channels.add_ai_voltage_chan(
            f"{DAQ_DEVICE}/{ch}",
            terminal_config=nidaqmx.constants.TerminalConfiguration.RSE)

    task.timing.cfg_samp_clk_timing(
        rate=SAMPLE_RATE,
        sample_mode=AcquisitionType.CONTINUOUS,
        samps_per_chan=BUFFER_SIZE)

    task.start()

    print("DAQ started")

    while True:
        raw = np.array(task.read(number_of_samples_per_channel=SAMPLES_PER_READ))

        if raw.ndim == 1:
            raw = raw.reshape(1, -1)

        raw = raw.T  # shape: (N, 6)

        # set reference once
        if ref_voltage is None:
            ref_voltage = np.mean(raw, axis=0)
            print("Reference voltage set")

        voltage = (raw - ref_voltage) * VOLTAGE_SCALING
        forces  = (CALIBRATION_MATRIX @ voltage.T).T

        for f in forces:
            buffer.append(f)
            sample_counter += 1


# =============================================================================
# PLOTTING
# =============================================================================

fig, axes = plt.subplots(3, 1, figsize=(10, 8))

lines = []
labels = ["Fz", "Fx", "Fy"]

for i, ax in enumerate(axes):
    line, = ax.plot([], [])
    lines.append(line)
    ax.set_ylabel(labels[i])
    ax.grid(True)

axes[-1].set_xlabel("Samples")

# =============================================================================
# UPDATE FUNCTION
# =============================================================================

def update(frame):
    global start_time, sample_counter

    if len(buffer) < 10:
        return lines

    data = np.array(buffer)

    Fz = data[:, 2]
    Fx = data[:, 0]
    Fy = data[:, 1]

    signals = [Fz, Fx, Fy]

    for i, sig in enumerate(signals):
        lines[i].set_data(np.arange(len(sig)), sig)
        axes[i].set_xlim(0, len(sig))
        axes[i].set_ylim(sig.min() - 0.5, sig.max() + 0.5)

    # 🔥 print frequency every second
    now = time.time()
    elapsed = now - start_time

    if elapsed > 1.0:
        freq = sample_counter / elapsed
        print(f"Sampling frequency: {freq:.1f} Hz")

        sample_counter = 0
        start_time = now

    return lines


# =============================================================================
# RUN
# =============================================================================

threading.Thread(target=daq_loop, daemon=True).start()

ani = FuncAnimation(fig, update, interval=50)

plt.tight_layout()
plt.show()