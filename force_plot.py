import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# USER INPUT
# =============================================================================

file_path = "scan_data/cylinder_scan_20260509_130137.csv"

# =============================================================================
# LOAD DATA
# =============================================================================

print("Loading data...")

df = pd.read_csv(file_path)

# =============================================================================
# TIME (already synchronized)
# =============================================================================

df["time"] = pd.to_numeric(df["timestamp_s"])
df["time"] -= df["time"].iloc[0]

t = df["time"].values

# =============================================================================
# FORCE DATA (from SAME CSV)
# =============================================================================

Fx = df["Fx"].values
Fy = df["Fy"].values
Fz = df["Fz"].values

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

axes[0].plot(t[0:-1], Fz[0:-1], label="Fz (Normal)")
axes[1].plot(t[0:-1], Fx[0:-1], label="Fx (Shear X)", alpha=0.99)
axes[2].plot(t[0:-1], Fy[0:-1], label="Fy (Shear Y)", alpha=0.99)

plt.show()


# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.signal import savgol_filter

# # =============================================================================
# # USER INPUT
# # =============================================================================

# file_path = "scan_data/cylinder_scan_20260509_130137.csv"

# # =============================================================================
# # LOAD DATA
# # =============================================================================

# print("Loading data...")
# df = pd.read_csv(file_path)

# # =============================================================================
# # TIME
# # =============================================================================

# df["time"] = pd.to_numeric(df["timestamp_s"])
# df["time"] -= df["time"].iloc[0]
# t = df["time"].values

# # =============================================================================
# # FORCE DATA
# # =============================================================================

# Fx = df["Fx"].values
# Fy = df["Fy"].values
# Fz = df["Fz"].values

# # =============================================================================
# # 🔧 FILTERING (Savitzky-Golay)
# # =============================================================================

# # window must be odd → tune this (VERY IMPORTANT)
# window = 101   # try 51–201 depending on noise
# poly   = 3

# Fx_smooth = savgol_filter(Fx, window, poly)
# Fy_smooth = savgol_filter(Fy, window, poly)
# Fz_smooth = savgol_filter(Fz, window, poly)

# # =============================================================================
# # ⚡ DERIVATIVES (Slip indicators)
# # =============================================================================

# dt = np.mean(np.diff(t))

# dFx = savgol_filter(Fx, window, poly, deriv=1, delta=dt)
# dFy = savgol_filter(Fy, window, poly, deriv=1, delta=dt)

# # Optional combined shear derivative magnitude
# dF_shear = np.sqrt(dFx**2 + dFy**2)

# # =============================================================================
# # 📊 PLOTTING
# # =============================================================================

# fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

# # -------------------------------------------------------------------------
# # 1. NORMAL FORCE
# # -------------------------------------------------------------------------

# axes[0].plot(t, Fz, alpha=0.3, label="Raw Fz")
# axes[0].plot(t, Fz_smooth, linewidth=2, label="Smoothed Fz")
# axes[0].set_ylabel("Fz (N)")
# axes[0].set_title("Normal Force")
# axes[0].legend()
# axes[0].grid(True)

# # -------------------------------------------------------------------------
# # 2. SHEAR FORCES (Fx, Fy)
# # -------------------------------------------------------------------------

# axes[1].plot(t, Fx, alpha=0.2, label="Raw Fx")
# axes[1].plot(t, Fy, alpha=0.2, label="Raw Fy")

# axes[1].plot(t, Fx_smooth, linewidth=2, label="Fx smooth")
# axes[1].plot(t, Fy_smooth, linewidth=2, label="Fy smooth")

# axes[1].set_ylabel("Shear Force (N)")
# axes[1].set_title("Shear Forces")
# axes[1].legend()
# axes[1].grid(True)

# # -------------------------------------------------------------------------
# # 3. DERIVATIVES (KEY FOR SLIP)
# # -------------------------------------------------------------------------

# axes[2].plot(t, dFx, label="dFx/dt")
# axes[2].plot(t, dFy, label="dFy/dt")

# axes[2].set_ylabel("Force rate (N/s)")
# axes[2].set_title("Shear Force Derivatives (Slip Indicators)")
# axes[2].legend()
# axes[2].grid(True)

# # -------------------------------------------------------------------------
# # 4. COMBINED SLIP SIGNAL
# # -------------------------------------------------------------------------

# axes[3].plot(t, dF_shear, color="black", linewidth=2, label="|dF_shear|")

# # Optional threshold
# threshold = np.percentile(dF_shear, 95)
# axes[3].axhline(threshold, color='r', linestyle='--', label="Slip threshold")

# axes[3].set_ylabel("Magnitude")
# axes[3].set_title("Slip Detection Signal")
# axes[3].legend()
# axes[3].grid(True)

# # -------------------------------------------------------------------------
# # FINAL
# # -------------------------------------------------------------------------

# axes[3].set_xlabel("Time (s)")
# plt.tight_layout()
# plt.show()