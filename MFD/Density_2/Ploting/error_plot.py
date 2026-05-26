from pathlib import Path
from numpy import (load, sqrt, sum, zeros, argsort, float32, float64,
                   column_stack, arange)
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

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
PLOT_DIR = Path(__file__).parent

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

N_geom = params.shape[0]

# ── NN: run all geometries through in one batch ───────────────────────────────

X_in      = column_stack([X_coef_LF.T, params]).astype(float32)
X_in_n    = (X_in - nn_X_mean) / nn_X_std
Y_nn_n    = nn_model.predict(X_in_n, verbose=0)
Y_nn_pred = (Y_nn_n * nn_Y_std + nn_Y_mean)

# ── Compute errors for all geometries ─────────────────────────────────────────

err_lf  = zeros(N_geom)
err_nn  = zeros(N_geom)
err_pod = zeros(N_geom)

for i in range(N_geom):
    print(f"  [{i+1}/{N_geom}]", end="\r", flush=True)

    rho_hf     = X_HF[:, i].astype(float64)
    rho_lf     = X_LF[:, i].astype(float64)
    rho_hf_pod = U_tilde @ X_coef_HF[:, i]
    rho_nn     = U_tilde @ Y_nn_pred[i].astype(float64)

    l2_hf      = sqrt(sum(rho_hf**2))
    err_lf[i]  = sqrt(sum((rho_lf    - rho_hf)**2)) / l2_hf
    err_nn[i]  = sqrt(sum((rho_nn    - rho_hf)**2)) / l2_hf
    err_pod[i] = sqrt(sum((rho_hf_pod - rho_hf)**2)) / l2_hf

print()

# ── Plot: test set only, sorted by LF error ───────────────────────────────────

test_idxs = ~train_mask
order     = argsort(err_lf[test_idxs])
x_axis    = arange(1, test_idxs.sum() + 1)

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.semilogy(x_axis, 100 * err_lf[test_idxs][order],  "o", color="steelblue",
            ms=3, lw=0, label="LF")
ax.semilogy(x_axis, 100 * err_pod[test_idxs][order], "o", color="grey",
            ms=3, lw=0, label="POD floor")
ax.semilogy(x_axis, 100 * err_nn[test_idxs][order],  "o", color="tomato",
            ms=3, lw=0, label="NN")

ax.set_xlabel("Test geometry (sorted by LF error)")
ax.set_ylabel("Relative $L_2$ error (\\%)")
ax.set_xlim(1, x_axis[-1])

plt.tight_layout()
plt.savefig(PLOT_DIR / "error_plot.pdf", dpi=300, bbox_inches="tight")
plt.show()
