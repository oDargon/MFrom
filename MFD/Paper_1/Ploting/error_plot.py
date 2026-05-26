from pathlib import Path
from numpy import load, zeros, sqrt, sum, arange, full, float32, mean
import matplotlib.pyplot as plt
import matplotlib as mpl

from tensorflow.keras.models import load_model
from MFD.Multy.pod import lift_lf_to_hf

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

T_TRAIN  = 40
DT       = 0.05
N_LF     = 32
N_HF     = 100
N_MU     = 10

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
PLOT_DIR = Path(__file__).parent

X_LF      = load(DATA_DIR / "X_LF.npy")
X_HF      = load(DATA_DIR / "X_HF.npy")
U_tilde   = load(DATA_DIR / "U_tilde.npy")
mu_values = load(DATA_DIR / "mu_values.npy")
lstm      = load_model(DATA_DIR / "lstm.keras")

n_steps_full = X_LF.shape[1] // N_MU
n_pod        = U_tilde.shape[1]
t_axis       = arange(n_steps_full) * DT

err_lf  = zeros((N_MU, n_steps_full))
err_pod = zeros((N_MU, n_steps_full))
err_mf  = zeros((N_MU, n_steps_full))

for i in range(N_MU):
    print(f"mu {i+1}/{N_MU} = {mu_values[i]:.3f}", end="\r", flush=True)

    cols      = slice(i * n_steps_full, (i+1) * n_steps_full)
    hf_block  = X_HF[:, cols]                              # (N_HF^2, n_steps)
    lf_lifted = lift_lf_to_hf(X_LF[:, cols], N_LF, N_HF)  # (N_HF^2, n_steps)

    l2_hf = sqrt(sum(hf_block**2, axis=0))                 # (n_steps,)

    # LF error
    err_lf[i]  = sqrt(sum((lf_lifted - hf_block)**2, axis=0)) / l2_hf

    # POD floor (HF projected onto POD basis)
    coef_hf    = U_tilde.T @ hf_block
    hf_recon   = U_tilde @ coef_hf
    err_pod[i] = sqrt(sum((hf_recon - hf_block)**2, axis=0)) / l2_hf

    # MF-POD (LSTM prediction) — full-sequence inference
    coef_lf   = U_tilde.T @ lf_lifted                      # (n_pod, n_steps)
    lstm_in   = zeros((n_steps_full, n_pod + 2), dtype=float32)
    lstm_in[:, 0]  = (t_axis).astype(float32)
    lstm_in[:, 1]  = float32(mu_values[i])
    lstm_in[:, 2:] = coef_lf.T.astype(float32)

    Y_pred    = lstm.predict(lstm_in.reshape(1, n_steps_full, -1), verbose=0)[0]  # (n_steps, n_pod)
    mf_block  = U_tilde @ Y_pred.T                         # (N_HF^2, n_steps)
    err_mf[i] = sqrt(sum((mf_block - hf_block)**2, axis=0)) / l2_hf

print()

mean_lf  = 100 * mean(err_lf,  axis=0)
mean_pod = 100 * mean(err_pod, axis=0)
mean_mf  = 100 * mean(err_mf,  axis=0)

# ── Plot ──────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.semilogy(t_axis, mean_lf,  color="steelblue", lw=1.8, label="LF")
ax.semilogy(t_axis, mean_pod, color="grey",       lw=1.8, label="POD floor", ls="--")
ax.semilogy(t_axis, mean_mf,  color="tomato",     lw=1.8, label="MF-POD")

ax.axvline(T_TRAIN, color="k", lw=1.2, ls=":", label=f"$t_{{train}}={T_TRAIN}$")

ax.set_xlabel("Time $t$")
ax.set_ylabel("Mean relative $L_2$ error (\\%)")
ax.legend()
ax.set_xlim(t_axis[0], t_axis[-1])

plt.tight_layout()
plt.savefig(PLOT_DIR / "error_plot.pdf", dpi=300, bbox_inches="tight")
plt.show()
