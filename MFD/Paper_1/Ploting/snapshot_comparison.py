from pathlib import Path
from numpy import load, abs, linspace
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec

mpl.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 14,
    "axes.linewidth"   : 1.2,
    "xtick.direction"  : "in",
    "ytick.direction"  : "in",
    "xtick.major.size" : 4,
    "ytick.major.size" : 4,
})

# ─── CONFIG ──────────────────────────────────────────────────────────────────

MU_IDXS  = [0, 7, 9]
MU_VALS  = [0.5, 1.28, 1.5]
T_SNAP   = 40.0
DT       = 0.05
N_LF     = 32
N_HF     = 100
L        = 10
CMAP     = "RdBu_r"

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
PLOT_DIR = Path(__file__).parent

X_LF = load(DATA_DIR / "X_LF.npy")
X_HF = load(DATA_DIR / "X_HF.npy")

n_steps_full = X_LF.shape[1] // 10
step_idx     = int(T_SNAP / DT) - 1

lf_snaps = [X_LF[:, MU_IDXS[j] * n_steps_full + step_idx].reshape(N_LF, N_LF) for j in range(3)]
hf_snaps = [X_HF[:, MU_IDXS[j] * n_steps_full + step_idx].reshape(N_HF, N_HF) for j in range(3)]

extent = [-L, L, -L, L]
ticks  = [-10, -5, 0, 5, 10]

lf_vmax = max(abs(lf_snaps[j]).max() for j in range(3))
hf_vmax = max(abs(hf_snaps[j]).max() for j in range(3))

# ── Layout: 2 rows × 3 image cols + 1 narrow colorbar col ────────────────────

fig = plt.figure(figsize=(10, 6))
gs  = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.04],
               hspace=0.3, wspace=0.08)

axes   = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]
cax_lf = fig.add_subplot(gs[0, 3])
cax_hf = fig.add_subplot(gs[1, 3])

for j in range(3):
    im_lf = axes[0][j].imshow(lf_snaps[j], cmap=CMAP, origin="lower", extent=extent,
                               vmin=-lf_vmax, vmax=lf_vmax, aspect="equal")
    im_hf = axes[1][j].imshow(hf_snaps[j], cmap=CMAP, origin="lower", extent=extent,
                               vmin=-hf_vmax, vmax=hf_vmax, aspect="equal")

    axes[0][j].set_title(f"$\\mu = {MU_VALS[j]}$")

    for r in range(2):
        axes[r][j].set_xticks(ticks)
        axes[r][j].set_yticks(ticks)
        if j > 0:
            axes[r][j].set_yticklabels([])

fig.colorbar(im_lf, cax=cax_lf)
fig.colorbar(im_hf, cax=cax_hf)

axes[0][0].set_ylabel("LF", fontsize=18)
axes[1][0].set_ylabel("HF", fontsize=18)

plt.savefig(PLOT_DIR / "snapshot_comparison.pdf", dpi=300, bbox_inches="tight")
plt.show()
