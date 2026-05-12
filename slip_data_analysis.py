import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d

# =============================================================================
# FILES
# =============================================================================

# force_file = "scan_data/cylinder_scan_20260509_164631_force.csv"
# main_file  = "scan_data/cylinder_scan_20260509_164631.csv"

force_file = "scan_data/cylinder_scan_20260512_132324_force.csv"
main_file  = "scan_data/cylinder_scan_20260512_132324.csv"

# =============================================================================
# LOAD DATA
# =============================================================================

print("Loading data...")

df_force = pd.read_csv(force_file)
df_main  = pd.read_csv(main_file)

# =============================================================================
# CREATE NORMALIZED TIME (KEY STEP)
# =============================================================================

N_force = len(df_force)
N_main  = len(df_main)

t_force = np.linspace(0, 1, N_force)   # reference timeline
t_main  = np.linspace(0, 1, N_main)

# =============================================================================
# FORCE DATA (REFERENCE)
# =============================================================================

print(N_force)
Fx = df_force["Fx"].values
Fy = df_force["Fy"].values
Fz = df_force["Fz"].values

# =============================================================================
# MAIN DATA (TO UPSAMPLE)
# =============================================================================

tcp_z = df_main["tcp_z_mm"].values

eit_cols = [c for c in df_main.columns if "eit_ch_" in c]
eit_data = df_main[eit_cols].values

# =============================================================================
# 🔁 UPSAMPLING (INTERPOLATION)
# =============================================================================

print("Upsampling main data to match force data...")

# --- Robot Z ---
interp_z = interp1d(t_main, tcp_z, kind="linear")
tcp_z_up = interp_z(t_force)

# --- EIT (channel-wise interpolation) ---
eit_up = np.zeros((N_force, eit_data.shape[1]))

for i in range(eit_data.shape[1]):
    f = interp1d(t_main, eit_data[:, i], kind="linear")
    eit_up[:, i] = f(t_force)

# =============================================================================
# 🔧 SMOOTHING
# =============================================================================

window = 40 # 40   # tune this (depends on noise)
poly   = 3

Fx_s = savgol_filter(Fx, window, poly)
Fy_s = savgol_filter(Fy, window, poly)
Fz_s = savgol_filter(Fz, window, poly)

tcp_z_s = savgol_filter(tcp_z_up, window, poly)

# EIT mean (after normalization)
eit_up_sub_mean = eit_up - np.mean(eit_up, axis=0)
eit_mean = np.mean(eit_up_sub_mean, axis=1)
eit_mean_s = savgol_filter(eit_mean, window, poly)

# =============================================================================
# ⚡ DERIVATIVES (SLIP DETECTION)
# =============================================================================

dt = 1.0 / N_force

dFx = savgol_filter(Fx, window, poly, deriv=1, delta=dt)
dFy = savgol_filter(Fy, window, poly, deriv=1, delta=dt)
dF_shear = np.sqrt(dFx**2 + dFy**2)

# =============================================================================
# 📊 PLOTTING
# =============================================================================

# fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

# # -------------------------------------------------------------------------
# # 1. NORMAL FORCE
# # -------------------------------------------------------------------------

# axes[0].plot(t_force[:], Fz[:], label="Fz")
# axes[0].plot(t_force[:], Fy[:], label="Fy")
# axes[0].plot(t_force[:], Fx[:], label="Fx")
# axes[0].set_title("Normal Force")
# axes[0].legend()
# axes[0].grid(True)

# # -------------------------------------------------------------------------
# # 2. SHEAR FORCES
# # -------------------------------------------------------------------------

# Fx[:2500] = 0
# axes[1].plot(t_force[:], abs(Fx[:])/abs(Fz[:]), label="Fx/Fz")

# axes[1].set_title("Shear Forces")
# axes[1].legend()
# axes[1].grid(True)

# # -------------------------------------------------------------------------
# # 3. ROBOT MOTION (SLIP REFERENCE)
# # -------------------------------------------------------------------------

# axes[2].plot(t_force[:], tcp_z_s[:], color="black", linewidth=2, label="TCP Z")
# axes[2].set_title("Robot Z Motion (Slip Reference)")
# axes[2].legend()
# axes[2].grid(True)

# # -------------------------------------------------------------------------
# # 4. EIT SIGNAL
# # -------------------------------------------------------------------------

# axes[3].plot(t_force[:], eit_mean_s[:], color="green", label="Mean EIT")
# axes[3].set_title("EIT Signal")
# axes[3].legend()
# axes[3].grid(True)


# # -------------------------------------------------------------------------
# # FINAL
# # -------------------------------------------------------------------------

# axes[-1].set_xlabel("Normalized Time (0 → 1)")
# plt.tight_layout()



plt.figure()
plt.plot(t_force[:], Fx_s[:], c = 'black', label="Fx")
plt.axvspan(0.3928, 0.3935, 0, 1, facecolor='grey', alpha=0.5)
plt.title("Shear X Force")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(t_force[:], Fy_s[:], c = 'black', label="Fy")
plt.axvspan(0.3928, 0.3935, 0, 1, facecolor='grey', alpha=0.5)
plt.title("Shear Y Force")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(t_force[:], Fz_s[:], c = 'black', label="Fz")
plt.axvspan(0.3928, 0.3935, 0, 1, facecolor='grey', alpha=0.5)
plt.title("Normal Force")
plt.legend()
plt.grid(True)
# plt.savefig("C:\Users\Kiyanoush\OneDrive - University College London\Desktop\Folders\EIT_projects\eit_slip_detection\data_viz\normal.png")

plt.figure()
plt.plot(t_force[35000:50000], dF_shear[35000:50000], c = 'black', label="Derivative of shear force")
plt.axvspan(0.39, 0.395, 0, 1, facecolor='green', alpha=0.5)
plt.title("$\sqrt{dF_x^2 + dF_y^2}$")
plt.legend()
plt.grid(True)


plt.figure()
plt.plot(t_force[35000:50000], abs(Fx_s[35000:50000])/abs(Fz_s[35000:50000]), c = 'black', label="Fx / Fz")
plt.axvspan(0.3928, 0.3935, 0, 1, facecolor='grey', alpha=0.5)
plt.title("Shear to Normal Force Ratio")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(t_force[35000:50000], tcp_z_s[35000:50000], c = 'black', label="Z")
plt.axvspan(0.3928, 0.3935, 0, 1, facecolor='grey', alpha=0.5)
plt.title("Robot Z Position")
plt.legend()
plt.grid(True)


# my_path = os.path.dirname(os.path.abspath(__file__))

plt.figure()
eit_data_upsampled = np.array(eit_up)
print(eit_up.shape)
plt.plot(t_force[35000:50000], eit_data_upsampled[35000:50000])
plt.axvspan(0.3928, 0.3935, 0, 1, facecolor='grey', alpha=0.5)
plt.title("eit signals")
# plt.legend()
plt.grid(True)

# plt.show()
plt.figure()
for i in range(eit_up.shape[1]):
    plt.plot(t_force[43550:44200], savgol_filter(eit_data_upsampled[43550:44200, i], window, poly) , c="black")
    plt.axvspan(0.3928, 0.3935, 0, 1, facecolor='grey', alpha=0.5)
    plt.title("eit signal_" + str(i))
    # plt.legend()
    plt.grid(True)
    # plt.savefig(my_path + '/data_viz/eit/eit_' + str(i) + ".png")
    plt.figure()



dt_eit = 1.0 / N_force
dEIT = savgol_filter(
    eit_data_upsampled,
    window_length=window,
    polyorder=poly,
    deriv=1,
    delta=dt_eit,
    axis=0
)

eit_derivative_energy = np.linalg.norm(dEIT, axis=1)

plt.figure()
plt.plot(t_force[40000:50000], eit_derivative_energy[40000:50000], c="black")
plt.axvspan(0.390, 0.395, 0, 1, facecolor='grey', alpha=0.5)
plt.title("$\sqrt{sum(dEit_i^2)}$")
plt.grid(True)
plt.show()



# eit_baseline = np.mean(eit_up[1:1000, :], axis=0)
# EIT_rel = (eit_up - eit_baseline) / (np.abs(eit_baseline) + 1e-12)
# eit_mag = np.linalg.norm(EIT_rel, axis=1)

# dt_eit = 1.0 / N_force

# dEIT_mag = savgol_filter(
#     eit_mag,
#     window_length=window,
#     polyorder=poly,
#     deriv=1,
#     delta=dt_eit
# )

# dEIT_mag_abs = np.abs(dEIT_mag)

# plt.figure()
# plt.plot(t_force[40000:50000], dEIT_mag_abs[40000:50000], c="black")
# plt.axvspan(0.390, 0.395, 0, 1, facecolor='grey', alpha=0.5)
# plt.title("$\sqrt{sum(dEit_i^2)}$")
# plt.grid(True)
# plt.show()



# from sklearn.decomposition import PCA

# pca = PCA(n_components=3)
# Z = pca.fit_transform(EIT_rel)

# dZ = savgol_filter(
#     Z,
#     window_length=window,
#     polyorder=poly,
#     deriv=1,
#     delta=dt_eit,
#     axis=0
# )

# pca_derivative_energy = np.linalg.norm(dZ, axis=1)

# plt.figure()
# plt.plot(t_force[40000:50000], pca_derivative_energy[40000:50000], c="black")
# plt.axvspan(0.390, 0.395, 0, 1, facecolor='grey', alpha=0.5)
# plt.title("$\sqrt{sum(d PCA^2)}$")
# plt.grid(True)
# plt.show()



# plt.figure()
# plt.plot(t_main[], eit_data)
# plt.show()