from pathlib import Path
from re import search
from numpy import (load, linspace, sqrt, sum, argmin,
                   column_stack, float32, float64)

from tensorflow.keras.models import load_model

from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_grid_view

# ─── CONFIG ──────────────────────────────────────────────────────────────────

N_PROBES = 20

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
LUS_DIR  = Path(__file__).parent.parent / "LUS_files" / "pVTZ"

U_tilde    = load(DATA_DIR / "U_tilde.npy")
X_coef_LF  = load(DATA_DIR / "X_coef_LF.npy")
X_coef_HF  = load(DATA_DIR / "X_coef_HF.npy")
X_LF       = load(DATA_DIR / "X_LF.npy",  mmap_mode="r")
X_HF       = load(DATA_DIR / "X_HF.npy",  mmap_mode="r")
r_values   = load(DATA_DIR / "r_values.npy")
train_mask = load(DATA_DIR / "r_train_mask.npy")

lstm_model  = load_model(DATA_DIR / "lstm_hf.keras")
lstm_X_mean = load(DATA_DIR / "lstm_X_mean.npy")
lstm_X_std  = load(DATA_DIR / "lstm_X_std.npy")
lstm_Y_mean = load(DATA_DIR / "lstm_Y_mean.npy")
lstm_Y_std  = load(DATA_DIR / "lstm_Y_std.npy")

n_pod = X_coef_LF.shape[0]

lus_files = sorted(LUS_DIR.glob("HCl_r*.lus"),
                   key=lambda f: float(search(r"HCl_r([\d.]+)\.lus", f.name).group(1)))

# ── LSTM full-sequence inference ──────────────────────────────────────────────
# Run all geometries in r-order so the LSTM carries hidden state into extrap.

r_col        = r_values.reshape(-1, 1).astype(float32)
X_in         = column_stack([X_coef_LF.T, r_col]).astype(float32)   # (N_geom, n_pod+1)
X_in_n       = (X_in - lstm_X_mean) / lstm_X_std
Y_pred_n     = lstm_model.predict(X_in_n.reshape(1, -1, n_pod + 1), verbose=0)[0]
Y_lstm_pred  = (Y_pred_n * lstm_Y_std + lstm_Y_mean)                 # (N_geom, n_pod)

# ── 20 equidistant probe indices ──────────────────────────────────────────────

r_targets  = linspace(r_values[0], r_values[-1], N_PROBES)
probe_idxs = [int(argmin(abs(r_values - rt))) for rt in r_targets]

# ─────────────────────────────────────────────────────────────────────────────

for idx in probe_idxs:

    r_val = r_values[idx]
    tag   = "TRAIN" if train_mask[idx] else "TEST "

    x_coef_lf   = X_coef_LF[:, idx]
    x_coef_hf   = X_coef_HF[:, idx]
    x_coef_lstm = Y_lstm_pred[idx].astype(float64)

    rho_hf      = X_HF[:, idx]
    rho_lf      = X_LF[:, idx]
    rho_lf_pod  = U_tilde @ x_coef_lf
    rho_hf_pod  = U_tilde @ x_coef_hf   # optimal: HF projected onto its own basis
    rho_lstm    = U_tilde @ x_coef_lstm

    l2_hf        = sqrt(sum(rho_hf**2))
    err_lf       = sqrt(sum((rho_lf     - rho_hf)**2)) / l2_hf
    err_lf_pod   = sqrt(sum((rho_lf_pod - rho_hf)**2)) / l2_hf
    err_hf_pod   = sqrt(sum((rho_hf_pod - rho_hf)**2)) / l2_hf
    err_lstm     = sqrt(sum((rho_lstm   - rho_hf)**2)) / l2_hf

    # ── Print ─────────────────────────────────────────────────────────────────
    print("═" * 60)
    print(f"  r = {r_val:.3f} Å   [{tag}]   idx {idx+1}/{len(r_values)}")
    print(f"  L2 rel  ρ_LF      vs ρ_HF : {err_lf:.4e}   (raw STO-3G)")
    print(f"  L2 rel  ρ_LF_pod  vs ρ_HF : {err_lf_pod:.4e}   (LF on HF basis)")
    print(f"  L2 rel  ρ_HF_pod  vs ρ_HF : {err_hf_pod:.4e}   (HF on HF basis — POD floor)")
    print(f"  L2 rel  ρ_LSTM    vs ρ_HF : {err_lstm:.4e}   (LSTM)")
    print()

    # ── 3D views ──────────────────────────────────────────────────────────────
    grid = LUS_Grid("hf", str(lus_files[idx]), mode="full")

    print("  [1/4] ρ_LF − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lf - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [2/4] ρ_LF_pod − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lf_pod - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [3/4] ρ_HF_pod − ρ_HF  (POD floor)  → close to continue")
    grid.orbital_vals[-1] = rho_hf_pod - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [4/4] ρ_LSTM − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lstm - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

print("═" * 72)
print("Done.")
