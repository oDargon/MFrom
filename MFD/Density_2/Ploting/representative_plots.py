from pathlib import Path
from re import search
from numpy import (load, sqrt, sum, float32, float64, column_stack,
                   argmin, abs, array)

from tensorflow.keras.models import load_model

from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_grid_view

# ─── CONFIG ──────────────────────────────────────────────────────────────────
# Case 1: phi = 0, interior (t1, t2) values
# Case 2: same (t1, t2), phi = 90  (dihedral changed)

CASES = [
    (75.0, 105.0,  0.0),
    (75.0, 105.0, 90.0),
]

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
HF_DIR   = Path(__file__).parent.parent / "LUS_files" / "pVTZ"
LF_DIR   = Path(__file__).parent.parent / "LUS_files" / "STO-3G"

U_tilde    = load(DATA_DIR / "U_tilde.npy")
X_coef_LF  = load(DATA_DIR / "X_coef_LF.npy")
X_coef_HF  = load(DATA_DIR / "X_coef_HF.npy")
X_LF       = load(DATA_DIR / "X_LF.npy",  mmap_mode="r")
X_HF       = load(DATA_DIR / "X_HF.npy",  mmap_mode="r")
params     = load(DATA_DIR / "params.npy")
train_mask = load(DATA_DIR / "train_mask.npy")

nn_model  = load_model(DATA_DIR / "nn_correction.keras")
nn_X_mean = load(DATA_DIR / "nn_X_mean.npy")
nn_X_std  = load(DATA_DIR / "nn_X_std.npy")
nn_Y_mean = load(DATA_DIR / "nn_Y_mean.npy")
nn_Y_std  = load(DATA_DIR / "nn_Y_std.npy")

_pat = r"H2O2_t1_([\d.]+)_t2_([\d.]+)_phi_([\d.]+)\.lus"

hf_files = {
    (float(search(_pat, f.name).group(1)),
     float(search(_pat, f.name).group(2)),
     float(search(_pat, f.name).group(3))): f
    for f in HF_DIR.glob("H2O2_*.lus")
}
lf_files = {
    (float(search(_pat, f.name).group(1)),
     float(search(_pat, f.name).group(2)),
     float(search(_pat, f.name).group(3))): f
    for f in LF_DIR.glob("H2O2_*.lus")
}

# ── NN: run all geometries through in one batch ───────────────────────────────

X_in      = column_stack([X_coef_LF.T, params]).astype(float32)
X_in_n    = (X_in - nn_X_mean) / nn_X_std
Y_nn_n    = nn_model.predict(X_in_n, verbose=0)
Y_nn_pred = (Y_nn_n * nn_Y_std + nn_Y_mean)

# ─────────────────────────────────────────────────────────────────────────────

for i in range(len(CASES)):
    t1_q, t2_q, phi_q = CASES[i]

    dists = abs(params[:, 0] - t1_q) + abs(params[:, 1] - t2_q) + abs(params[:, 2] - phi_q)
    idx   = int(argmin(dists))
    t1, t2, phi = params[idx]
    tag   = "TRAIN" if train_mask[idx] else "TEST"

    rho_hf     = X_HF[:, idx].astype(float64)
    rho_lf     = X_LF[:, idx].astype(float64)
    rho_hf_pod = U_tilde @ X_coef_HF[:, idx]
    rho_nn     = U_tilde @ Y_nn_pred[idx].astype(float64)

    l2_hf      = sqrt(sum(rho_hf**2))
    err_lf     = sqrt(sum((rho_lf    - rho_hf)**2)) / l2_hf
    err_hf_pod = sqrt(sum((rho_hf_pod - rho_hf)**2)) / l2_hf
    err_nn     = sqrt(sum((rho_nn    - rho_hf)**2)) / l2_hf

    print("═" * 60)
    print(f"  Case {i+1}: t1={t1:.1f}  t2={t2:.1f}  phi={phi:.1f}   [{tag}]")
    print(f"  err LF     : {err_lf:.4e}")
    print(f"  err POD    : {err_hf_pod:.4e}")
    print(f"  err NN     : {err_nn:.4e}")

    p_key    = (t1, t2, phi)
    lus_path = hf_files[p_key] if p_key in hf_files else lf_files[p_key]
    grid     = LUS_Grid("hf", str(lus_path), mode="full")

    print("  [1/3] ρ_HF (ground truth)  → close to continue")
    grid.orbital_vals[-1] = rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [2/3] ρ_LF − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lf - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [3/3] ρ_NN − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_nn - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

print("\nDone.")
