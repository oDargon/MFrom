from pathlib import Path
from numpy import load, arange, full, float32, abs
from numpy.linalg import norm
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec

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
})

# ─── CONFIG ──────────────────────────────────────────────────────────────────

MU_IDXS  = [3, 8]              # mu = 0.833, 1.389
T_SNAPS  = [45.0, 75.0]
K        = 133
DT       = 0.05
N_LF     = 32
N_HF     = 100
L        = 10
CMAP_SOL = "RdBu_r"
CMAP_ERR = "Oranges"

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
PLOT_DIR = Path(__file__).parent

X_LF      = load(DATA_DIR / "X_LF.npy")
X_HF      = load(DATA_DIR / "X_HF.npy")
U_tilde   = load(DATA_DIR / "U_tilde.npy")
mu_values = load(DATA_DIR / "mu_values.npy")
lstm      = load_model(DATA_DIR / "lstm.keras")

n_steps_full = X_LF.shape[1] // len(mu_values)
n_pod        = U_tilde.shape[1]
extent       = [-L, L, -L, L]
ticks        = [-10, 0, 10]

# ── Build (mu, t) cases ───────────────────────────────────────────────────────
# rows: (mu0,t0), (mu0,t1), (mu1,t0), (mu1,t1)

cases = []
for mi in MU_IDXS:
    for t_snap in T_SNAPS:
        cases.append((mi, t_snap))

n_rows = len(cases)

lf_panels  = []
mf_panels  = []
hf_panels  = []
err_panels = []

for mi, t_snap in cases:
    mu_val   = mu_values[mi]
    step_idx = int(t_snap / DT) - 1

    # HF ground truth
    hf_col  = mi * n_steps_full + step_idx
    hf_snap = X_HF[:, hf_col].reshape(N_HF, N_HF)

    # LF snapshot (lifted) for display
    lf_col   = mi * n_steps_full + step_idx
    lf_snap  = lift_lf_to_hf(X_LF[:, [lf_col]], N_LF, N_HF)[:, 0].reshape(N_HF, N_HF)

    # K-window of LF for LSTM input
    win_start = mi * n_steps_full + step_idx - K + 1
    win_cols  = [win_start + k for k in range(K)]
    X_lf_win  = lift_lf_to_hf(X_LF[:, win_cols], N_LF, N_HF)   # (N_HF^2, K)
    coef_lf   = U_tilde.T @ X_lf_win                             # (n_pod, K)

    t_abs     = (step_idx - K + 1 + arange(K)) * DT
    lstm_in   = full((K, n_pod + 2), 0.0, dtype=float32)
    for k in range(K):
        lstm_in[k, 0]  = t_abs[k]
        lstm_in[k, 1]  = mu_val
        lstm_in[k, 2:] = coef_lf[:, k].astype(float32)

    Y_pred  = lstm.predict(lstm_in.reshape(1, K, -1), verbose=0)[0, -1, :]
    mf_snap = (U_tilde @ Y_pred).reshape(N_HF, N_HF)
    err     = abs(mf_snap - hf_snap)

    lf_panels.append(lf_snap)
    mf_panels.append(mf_snap)
    hf_panels.append(hf_snap)
    err_panels.append(err)

# Per-row color scales
sol_vmaxs = [
    max(abs(lf_panels[r]).max(), abs(mf_panels[r]).max(), abs(hf_panels[r]).max())
    for r in range(n_rows)
]
err_vmaxs = [err_panels[r].max() for r in range(n_rows)]

# ── Plot ──────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(13, 10))
gs  = GridSpec(n_rows, 5, figure=fig,
               width_ratios=[1, 1, 1, 1, 0.04],
               hspace=0.15, wspace=0.12)

col_axes = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(n_rows)]
cax_errs = [fig.add_subplot(gs[r, 4]) for r in range(n_rows)]

col_labels = ["LF (lifted)", "MF-POD", "HF", "Error"]
row_labels = [
    f"$\\mu={mu_values[mi]:.3f},\\ t={t:.0f}$"
    for mi, t in cases
]

for r in range(n_rows):
    mi, t_snap = cases[r]

    im_lf  = col_axes[r][0].imshow(lf_panels[r],  cmap=CMAP_SOL, origin="lower",
                                    extent=extent, vmin=-sol_vmaxs[r], vmax=sol_vmaxs[r], aspect="equal")
    im_mf  = col_axes[r][1].imshow(mf_panels[r],  cmap=CMAP_SOL, origin="lower",
                                    extent=extent, vmin=-sol_vmaxs[r], vmax=sol_vmaxs[r], aspect="equal")
    im_hf  = col_axes[r][2].imshow(hf_panels[r],  cmap=CMAP_SOL, origin="lower",
                                    extent=extent, vmin=-sol_vmaxs[r], vmax=sol_vmaxs[r], aspect="equal")
    im_err = col_axes[r][3].imshow(err_panels[r], cmap=CMAP_ERR, origin="lower",
                                    extent=extent, vmin=0,              vmax=err_vmaxs[r], aspect="equal")

    col_axes[r][0].set_ylabel(row_labels[r], fontsize=13)

    for c in range(4):
        col_axes[r][c].set_xticks(ticks)
        col_axes[r][c].set_yticks(ticks)
        if c > 0:
            col_axes[r][c].set_yticklabels([])
        if r < n_rows - 1:
            col_axes[r][c].set_xticklabels([])

    if r == 0:
        for c in range(4):
            col_axes[r][c].set_title(col_labels[c])

    fig.colorbar(im_err, cax=cax_errs[r])

plt.savefig(PLOT_DIR / "comparison_plot.pdf", dpi=300, bbox_inches="tight")
plt.show()
