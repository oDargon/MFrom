from pathlib import Path
from numpy import load, cumsum, arange
from numpy.linalg import svd
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 12,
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
N_MU     = 10
K_CUTOFF = 40

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR  = Path(__file__).parent.parent / "Data"
PLOT_DIR  = Path(__file__).parent

X_HF      = load(DATA_DIR / "X_HF.npy")
mu_values = load(DATA_DIR / "mu_values.npy")

n_steps_full  = X_HF.shape[1] // N_MU
n_steps_train = int(T_TRAIN / DT)

train_cols = []
for i in range(N_MU):
    for j in range(n_steps_train):
        train_cols.append(i * n_steps_full + j)

X_HF_train = X_HF[:, train_cols]

print(f"Training snapshots : {X_HF_train.shape[1]}  ({N_MU} x {n_steps_train})")
print("Running SVD...")

_, sigma, _ = svd(X_HF_train, full_matrices=False)

variance  = cumsum(sigma**2) / (sigma**2).sum()
modes     = arange(1, len(sigma) + 1)

sigma    = sigma[:K_CUTOFF]
variance = variance[:K_CUTOFF]
modes    = modes[:K_CUTOFF]

print(f"  {len(sigma)} modes total")
print(f"  1 mode  captures {variance[0]:.6f} variance")
print(f"  5 modes capture  {variance[4]:.6f} variance")
print(f"  9 modes capture  {variance[8]:.6f} variance")

# ── Plot ──────────────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

ax1.semilogy(modes, sigma, "o-", color="steelblue", lw=1.8, ms=4)
ax1.set_xlabel("Mode index $k$")
ax1.set_ylabel("Singular value $\\sigma_k$")
ax1.set_title("Singular value decay")
ax1.set_xlim(1, K_CUTOFF)

ax2.plot(modes, variance, "o-", color="steelblue", lw=1.8, ms=4)
ax2.axhline(1.0, color="grey", lw=1, ls=":")
ax2.set_xlabel("Number of modes $k$")
ax2.set_ylabel("Cumulative variance")
ax2.set_title("Variance captured")
ax2.set_xlim(1, K_CUTOFF)
ax2.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(PLOT_DIR / "pod_convergence.pdf", dpi=300, bbox_inches="tight")
plt.show()
