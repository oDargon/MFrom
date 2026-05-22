from pathlib import Path
from re import search
from numpy import load, sqrt, sum, float32, float64, column_stack, where
from numpy.random import default_rng

from tensorflow.keras.models import load_model

from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_grid_view

# ─── CONFIG ──────────────────────────────────────────────────────────────────

N_PROBES = 20
SEED     = 0

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
LF_DIR   = Path(__file__).parent.parent / "LUS_files" / "STO-3G"
HF_DIR   = Path(__file__).parent.parent / "LUS_files" / "pVTZ"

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

N_geom = params.shape[0]

# ── NN: run all geometries through in one batch ───────────────────────────────

X_in      = column_stack([X_coef_LF.T, params]).astype(float32)
X_in_n    = (X_in - nn_X_mean) / nn_X_std
Y_nn_n    = nn_model.predict(X_in_n, verbose=0)
Y_nn_pred = (Y_nn_n * nn_Y_std + nn_Y_mean)

# ── Random probe indices from test set ───────────────────────────────────────

test_idxs  = where(~train_mask)[0]
rng        = default_rng(SEED)
probe_idxs = rng.choice(test_idxs, size=N_PROBES, replace=False)

# ─────────────────────────────────────────────────────────────────────────────

for idx in probe_idxs:

    t1, t2, phi = params[idx]
    tag         = "TRAIN" if train_mask[idx] else "TEST "
    p_key       = (t1, t2, phi)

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

    print("═" * 60)
    print(f"  t1={t1:.1f}  t2={t2:.1f}  phi={phi:.1f}   [{tag}]   idx {idx+1}/{N_geom}")
    print(f"  L2 rel  ρ_LF      vs ρ_HF : {err_lf:.4e}   (raw STO-3G)")
    print(f"  L2 rel  ρ_HF_pod  vs ρ_HF : {err_hf_pod:.4e}   (POD floor)")
    print(f"  L2 rel  ρ_LF_pod  vs ρ_HF : {err_lf_pod:.4e}   (LF on HF basis)")
    print(f"  L2 rel  ρ_NN      vs ρ_HF : {err_nn:.4e}   (feedforward)")
    print()

    lus_path = hf_files[p_key] if p_key in hf_files else lf_files[p_key]
    grid     = LUS_Grid("hf", str(lus_path), mode="full")

    print("  [1/4] ρ_LF − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lf - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [2/4] ρ_HF_pod − ρ_HF  (POD floor)  → close to continue")
    grid.orbital_vals[-1] = rho_hf_pod - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [3/4] ρ_LF_pod − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_lf_pod - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

    print("  [4/4] ρ_NN − ρ_HF  → close to continue")
    grid.orbital_vals[-1] = rho_nn - rho_hf
    grid.density_vals     = grid.orbital_vals[-1]
    show_grid_view(grid)

print("═" * 60)
print("Done.")
