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

nn_model  = load_model(DATA_DIR / "nn_correction.keras")
nn_X_mean = load(DATA_DIR / "nn_X_mean.npy")
nn_X_std  = load(DATA_DIR / "nn_X_std.npy")
nn_Y_mean = load(DATA_DIR / "nn_Y_mean.npy")
nn_Y_std  = load(DATA_DIR / "nn_Y_std.npy")

n_pod = X_coef_LF.shape[0]

lus_files = sorted(LUS_DIR.glob("HCl_r*.lus"),
                   key=lambda f: float(search(r"HCl_r([\d.]+)\.lus", f.name).group(1)))

# ── NN: run all geometries through in one batch ───────────────────────────────

r_col     = r_values.reshape(-1, 1).astype(float32)
X_in      = column_stack([X_coef_LF.T, r_col]).astype(float32)   # (N_geom, n_pod+1)
X_in_n    = (X_in - nn_X_mean) / nn_X_std
Y_nn_n    = nn_model.predict(X_in_n, verbose=0)
Y_nn_pred = (Y_nn_n * nn_Y_std + nn_Y_mean)                       # (N_geom, n_pod)

# ── 20 equidistant probe indices ──────────────────────────────────────────────

r_targets  = linspace(r_values[0], r_values[-1], N_PROBES)
probe_idxs = [int(argmin(abs(r_values - rt))) for rt in r_targets]

# ─────────────────────────────────────────────────────────────────────────────

for idx in probe_idxs:

    r_val = r_values[idx]
    tag   = "TRAIN" if train_mask[idx] else "TEST "

    x_coef_lf = X_coef_LF[:, idx]
    x_coef_hf = X_coef_HF[:, idx]
    x_coef_nn = Y_nn_pred[idx].astype(float64)

    rho_hf     = X_HF[:, idx]
    rho_lf     = X_LF[:, idx]
    rho_lf_pod = U_tilde @ x_coef_lf
    rho_hf_pod = U_tilde @ x_coef_hf
    rho_nn     = U_tilde @ x_coef_nn

    l2_hf      = sqrt(sum(rho_hf**2))
    err_lf     = sqrt(sum((rho_lf     - rho_hf)**2)) / l2_hf
    err_lf_pod = sqrt(sum((rho_lf_pod - rho_hf)**2)) / l2_hf
    err_hf_pod = sqrt(sum((rho_hf_pod - rho_hf)**2)) / l2_hf
    err_nn     = sqrt(sum((rho_nn     - rho_hf)**2)) / l2_hf

    # ── Print ─────────────────────────────────────────────────────────────────
    print("═" * 60)
    print(f"  r = {r_val:.3f} Å   [{tag}]   idx {idx+1}/{len(r_values)}")
    print(f"  L2 rel  ρ_LF      vs ρ_HF : {err_lf:.4e}   (raw STO-3G)")
    print(f"  L2 rel  ρ_LF_pod  vs ρ_HF : {err_lf_pod:.4e}   (LF on HF basis)")
    print(f"  L2 rel  ρ_HF_pod  vs ρ_HF : {err_hf_pod:.4e}   (HF on HF basis — POD floor)")
    print(f"  L2 rel  ρ_NN      vs ρ_HF : {err_nn:.4e}   (feedforward)")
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

    print("  [4/4] ρ_NN − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_nn - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

print("═" * 60)
print("Done.")
