from pathlib import Path
from numpy import load, save, cumsum, zeros, bool_
from numpy.random import default_rng
import matplotlib.pyplot as plt

from MFD.Multy.pod import compute_pod, pod_project

# ─── CONFIG ──────────────────────────────────────────────────────────────────

TEST_FRAC = 0.2
SEED      = 42

N_POD     = None   # set to an integer to fix the number of modes
POD_TOL   = 1e-3   # used only when N_POD is None

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"

X_LF   = load(DATA_DIR / "X_LF.npy", mmap_mode="r")   # (N_points, N_geom)
X_HF   = load(DATA_DIR / "X_HF.npy", mmap_mode="r")
params = load(DATA_DIR / "params.npy")                  # (N_geom, 3)

N_geom = params.shape[0]

# ── Random train/test split ───────────────────────────────────────────────────

rng                   = default_rng(SEED)
n_test                = max(1, int(N_geom * TEST_FRAC))
test_idxs             = rng.choice(N_geom, size=n_test, replace=False)
train_mask            = zeros(N_geom, dtype=bool_)
train_mask[:]         = True
train_mask[test_idxs] = False
n_train               = train_mask.sum()

print(f"Total geometries : {N_geom}")
print(f"Train            : {n_train}")
print(f"Test             : {n_test}")
print()

# ── POD basis from HF training snapshots ─────────────────────────────────────

print("Computing POD basis from HF training snapshots...")
U_tilde, sigma, n_pod = compute_pod(X_HF[:, train_mask], tol=POD_TOL, n_components=N_POD)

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
ax2.axhline(1 - POD_TOL**2, color="grey", linestyle=":", label="tol threshold")
ax2.set_xlabel("Mode index")
ax2.set_ylabel("Cumulative variance")
ax2.set_title("Variance captured")
ax2.legend()

plt.tight_layout()
plt.show()

# ── Project all geometries onto the basis ─────────────────────────────────────

print("Projecting all snapshots onto POD basis...")
X_coef_HF = pod_project(U_tilde, X_HF)
X_coef_LF = pod_project(U_tilde, X_LF)

print(f"  X_coef_HF shape: {X_coef_HF.shape}")
print(f"  X_coef_LF shape: {X_coef_LF.shape}")

# ── Save ──────────────────────────────────────────────────────────────────────

save(DATA_DIR / "U_tilde.npy",    U_tilde)
save(DATA_DIR / "X_coef_HF.npy", X_coef_HF)
save(DATA_DIR / "X_coef_LF.npy", X_coef_LF)
save(DATA_DIR / "train_mask.npy", train_mask)

print(f"\nSaved to {DATA_DIR}/")
