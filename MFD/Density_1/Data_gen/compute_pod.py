from numpy import load, save, cumsum
from pathlib import Path
import matplotlib.pyplot as plt

from MFD.Multy.pod import compute_pod, pod_project

# ─── CONFIG ──────────────────────────────────────────────────────────────────

R_TRAIN_MAX  = 3.2    # Angstrom — only HF snapshots with r <= this build the POD basis

N_POD        = None   # set to an integer to fix the number of modes
POD_TOL      = 1e-3   # used only when N_POD is None — captures 1 - tol^2 of variance

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"

X_LF     = load(DATA_DIR / "X_LF.npy",    mmap_mode="r")   # (N_points, N_geom)
X_HF     = load(DATA_DIR / "X_HF.npy",    mmap_mode="r")
r_values = load(DATA_DIR / "r_values.npy")

# ── Training split ────────────────────────────────────────────────────────────

train_mask = r_values <= R_TRAIN_MAX
n_train    = train_mask.sum()
r_train    = r_values[train_mask]

print(f"Total geometries : {len(r_values)}")
print(f"Training region  : r <= {R_TRAIN_MAX} Å  →  {n_train} snapshots")
print(f"  r_train = {r_train[0]:.3f} … {r_train[-1]:.3f} Å")
print()

X_HF_train = X_HF[:, train_mask]   # fancy index → copy, not a memmap view

# ── POD basis from HF training snapshots ─────────────────────────────────────

print("Computing POD basis from HF training snapshots...")
U_tilde, sigma, n_pod = compute_pod(X_HF_train, tol=POD_TOL, n_components=N_POD)

variance = cumsum(sigma**2) / (sigma**2).sum()

print(f"  Retained {n_pod} modes")
print(f"  Variance captured: {variance[n_pod-1]:.6f}")
print()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.semilogy(range(1, len(sigma)+1), sigma, "o-", markersize=4)
ax1.axvline(n_pod, color="r", linestyle="--", label=f"n_pod = {n_pod}")
ax1.set_xlabel("Mode index")
ax1.set_ylabel("Singular value")
ax1.set_title("Singular value decay")
ax1.legend()

ax2.plot(range(1, len(sigma)+1), variance, "o-", markersize=4)
ax2.axvline(n_pod, color="r", linestyle="--", label=f"n_pod = {n_pod}")
ax2.axhline(1 - POD_TOL**2, color="grey", linestyle=":", label=f"tol threshold")
ax2.set_xlabel("Mode index")
ax2.set_ylabel("Cumulative variance")
ax2.set_title("Variance captured")
ax2.legend()

plt.tight_layout()
plt.show()

# ── Project all geometries (LF and HF) onto the basis ────────────────────────

print("Projecting all snapshots onto POD basis...")
X_coef_HF = pod_project(U_tilde, X_HF)   # (n_pod, N_geom)
X_coef_LF = pod_project(U_tilde, X_LF)

print(f"  X_coef_HF shape: {X_coef_HF.shape}")
print(f"  X_coef_LF shape: {X_coef_LF.shape}")

# ── Save ──────────────────────────────────────────────────────────────────────

save(DATA_DIR / "U_tilde.npy",     U_tilde)
save(DATA_DIR / "X_coef_HF.npy",  X_coef_HF)
save(DATA_DIR / "X_coef_LF.npy",  X_coef_LF)
save(DATA_DIR / "r_train_mask.npy", train_mask)

print(f"\nSaved to {DATA_DIR}/")
