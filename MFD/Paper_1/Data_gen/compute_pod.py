from pathlib import Path
from numpy import load, save, arange

from MFD.Multy.pod import compute_pod, pod_project, lift_lf_to_hf

# ─── CONFIG ──────────────────────────────────────────────────────────────────

T_TRAIN  = 40
DT       = 0.05
N_LF     = 32
N_HF     = 100
N_POD    = 9
N_MU     = 10

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"

X_LF      = load(DATA_DIR / "X_LF.npy")
X_HF      = load(DATA_DIR / "X_HF.npy")

n_steps_full  = X_LF.shape[1] // N_MU
n_steps_train = int(T_TRAIN / DT)

train_cols = []
for i in range(N_MU):
    for j in range(n_steps_train):
        train_cols.append(i * n_steps_full + j)

X_LF_train = X_LF[:, train_cols]
X_HF_train = X_HF[:, train_cols]

print(f"Training snapshots : {len(train_cols)}  ({N_MU} x {n_steps_train})")
print("Lifting LF to HF resolution...")
X_LF_lifted = lift_lf_to_hf(X_LF_train, N_LF, N_HF)

print("Computing POD basis...")
U_tilde, sigma, n_pod = compute_pod(X_HF_train, n_components=N_POD)
print(f"  n_pod = {n_pod}")

print("Projecting onto basis...")
X_coef_HF = pod_project(U_tilde, X_HF_train)
X_coef_LF = pod_project(U_tilde, X_LF_lifted)

save(DATA_DIR / "U_tilde.npy",    U_tilde)
save(DATA_DIR / "X_coef_HF.npy", X_coef_HF)
save(DATA_DIR / "X_coef_LF.npy", X_coef_LF)

print(f"\nSaved to {DATA_DIR}/")
print(f"  U_tilde   : {U_tilde.shape}")
print(f"  X_coef_HF : {X_coef_HF.shape}")
print(f"  X_coef_LF : {X_coef_LF.shape}")
