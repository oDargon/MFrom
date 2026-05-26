from pathlib import Path
from numpy import load, cumsum
from numpy.linalg import svd
import matplotlib.pyplot as plt
import matplotlib as mpl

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

DATA_DIR   = Path(__file__).parent.parent / "Data"
PLOT_DIR   = Path(__file__).parent

X_HF       = load(DATA_DIR / "X_HF.npy",       mmap_mode="r")
train_mask = load(DATA_DIR / "r_train_mask.npy")

print("Running SVD on HF training snapshots...")
_, sigma, _ = svd(X_HF[:, train_mask], full_matrices=False)

variance = cumsum(sigma**2) / (sigma**2).sum()
n_modes  = len(sigma)
modes    = range(1, n_modes + 1)

print(f"  {n_modes} modes")
print(f"  1 mode  captures {variance[0]:.6f} variance")
print(f"  47 modes capture {variance[46]:.6f} variance")

# ── Plot ──────────────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

ax1.semilogy(modes, sigma, "o-", color="steelblue", lw=1.8, ms=4)
ax1.set_xlabel("Mode index $k$")
ax1.set_ylabel("Singular value $\\sigma_k$")
ax1.set_title("Singular value decay")
ax1.set_xlim(1, n_modes)

ax2.plot(modes, variance, "o-", color="steelblue", lw=1.8, ms=4)
ax2.axhline(1.0, color="grey", lw=1, ls=":")
ax2.set_xlabel("Number of modes $k$")
ax2.set_ylabel("Cumulative variance")
ax2.set_title("Variance captured")
ax2.set_xlim(1, n_modes)
ax2.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(PLOT_DIR / "pod_convergence.pdf", dpi=300, bbox_inches="tight")
plt.show()
