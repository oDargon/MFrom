from pathlib import Path
from re import search
from numpy import (load, argmin, abs, float32, float64, column_stack)

from tensorflow.keras.models import load_model

from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_grid_view

# ─── CONFIG ──────────────────────────────────────────────────────────────────

R_TARGETS = [1.3, 2.1, 3.3]

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
LUS_DIR  = Path(__file__).parent.parent / "LUS_files" / "pVTZ"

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

n_pod = X_coef_LF.shape[0]

lus_files = sorted(LUS_DIR.glob("HCl_r*.lus"),
                   key=lambda f: float(search(r"HCl_r([\d.]+)\.lus", f.name).group(1)))

# ── LSTM full-sequence inference ──────────────────────────────────────────────

r_col       = r_values.reshape(-1, 1).astype(float32)
X_in        = column_stack([X_coef_LF.T, r_col]).astype(float32)
X_in_n      = (X_in - lstm_X_mean) / lstm_X_std
Y_pred_n    = lstm_model.predict(X_in_n.reshape(1, -1, n_pod + 1), verbose=0)[0]
Y_lstm_pred = (Y_pred_n * lstm_Y_std + lstm_Y_mean)   # (N_geom, n_pod)

# ─────────────────────────────────────────────────────────────────────────────

r_idxs = [int(argmin(abs(r_values - rt))) for rt in R_TARGETS]

for i in range(len(R_TARGETS)):
    idx    = r_idxs[i]
    r_val  = r_values[idx]
    print(f"\nr = {r_val:.3f} Å  (idx {idx})")

    rho_hf     = X_HF[:, idx].astype(float64)
    rho_lf     = X_LF[:, idx].astype(float64)
    rho_hf_pod = U_tilde @ X_coef_HF[:, idx]
    rho_lstm   = U_tilde @ Y_lstm_pred[idx].astype(float64)

    grid = LUS_Grid("hf", str(lus_files[idx]), mode="full")

    print("  [1/3] ρ_LF − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lf - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [2/3] ρ_LSTM − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lstm - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [3/3] ρ_HF,POD − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_hf_pod - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

print("\nDone.")
