from pathlib import Path
from numpy import (load, sqrt, sum, zeros, float32, float64, column_stack)
import matplotlib.pyplot as plt
import matplotlib as mpl

from tensorflow.keras.models import load_model

mpl.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 13,
    "axes.linewidth"   : 1.2,
    "xtick.direction"  : "in",
    "ytick.direction"  : "in",
    "xtick.major.size" : 4,
    "ytick.major.size" : 4,
    "legend.frameon"   : False,
})

# ─── CONFIG ──────────────────────────────────────────────────────────────────

R_TRAIN_MAX = 3.2

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
PLOT_DIR = Path(__file__).parent

U_tilde    = load(DATA_DIR / "U_tilde.npy")
X_coef_LF  = load(DATA_DIR / "X_coef_LF.npy")
X_coef_HF  = load(DATA_DIR / "X_coef_HF.npy")
X_LF       = load(DATA_DIR / "X_LF.npy",  mmap_mode="r")
X_HF       = load(DATA_DIR / "X_HF.npy",  mmap_mode="r")
r_values   = load(DATA_DIR / "r_values.npy")

lstm_model  = load_model(DATA_DIR / "lstm_hf.keras")
lstm_X_mean = load(DATA_DIR / "lstm_X_mean.npy")
lstm_X_std  = load(DATA_DIR / "lstm_X_std.npy")
lstm_Y_mean = load(DATA_DIR / "lstm_Y_mean.npy")
lstm_Y_std  = load(DATA_DIR / "lstm_Y_std.npy")

n_pod  = X_coef_LF.shape[0]
N_geom = len(r_values)

# ── LSTM full-sequence inference ──────────────────────────────────────────────

r_col       = r_values.reshape(-1, 1).astype(float32)
X_in        = column_stack([X_coef_LF.T, r_col]).astype(float32)
X_in_n      = (X_in - lstm_X_mean) / lstm_X_std
Y_pred_n    = lstm_model.predict(X_in_n.reshape(1, -1, n_pod + 1), verbose=0)[0]
Y_lstm_pred = (Y_pred_n * lstm_Y_std + lstm_Y_mean)   # (N_geom, n_pod)

# ── Compute errors ────────────────────────────────────────────────────────────

err_lf   = zeros(N_geom)
err_lstm = zeros(N_geom)
err_pod  = zeros(N_geom)

for i in range(N_geom):
    print(f"  [{i+1}/{N_geom}]", end="\r", flush=True)

    rho_hf     = X_HF[:, i].astype(float64)
    rho_lf     = X_LF[:, i].astype(float64)
    rho_hf_pod = U_tilde @ X_coef_HF[:, i]
    rho_lstm   = U_tilde @ Y_lstm_pred[i].astype(float64)

    l2_hf       = sqrt(sum(rho_hf**2))
    err_lf[i]   = sqrt(sum((rho_lf    - rho_hf)**2)) / l2_hf
    err_lstm[i] = sqrt(sum((rho_lstm   - rho_hf)**2)) / l2_hf
    err_pod[i]  = sqrt(sum((rho_hf_pod - rho_hf)**2)) / l2_hf

print()

# ── Plot ──────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.semilogy(r_values, 100 * err_lf,   color="steelblue", lw=1.8, label="LF")
ax.semilogy(r_values, 100 * err_pod,  color="grey",       lw=1.8, label="POD floor", ls="--")
ax.semilogy(r_values, 100 * err_lstm, color="tomato",     lw=1.8, label="LSTM")

ax.axvline(R_TRAIN_MAX, color="k", lw=1.2, ls=":", label=f"$r_{{\\rm train}}={R_TRAIN_MAX}$ Å")

ax.set_xlabel("Bond length $r$ (Å)")
ax.set_ylabel("Relative $L_2$ error (\\%)")
ax.legend()
ax.set_xlim(r_values[0], r_values[-1])

plt.tight_layout()
plt.savefig(PLOT_DIR / "error_plot.pdf", dpi=300, bbox_inches="tight")
plt.show()
