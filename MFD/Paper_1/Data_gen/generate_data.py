from pathlib import Path
from numpy import linspace, zeros, save, float64

from MFD.Paper_1.Data_gen.react_diffu import solve_react_diffu

# ─── CONFIG ──────────────────────────────────────────────────────────────────

N_LF   = 32
N_HF   = 100
D_LF   = 0.1
D_HF   = 0.05
L      = 10
DT     = 0.05
T      = 80
MU_MIN = 0.5
MU_MAX = 1.5
N_MU   = 10

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"
DATA_DIR.mkdir(exist_ok=True)

mu_values = linspace(MU_MIN, MU_MAX, N_MU)
n_steps   = int(T / DT)

X_LF = zeros((N_LF**2, N_MU * n_steps), dtype=float64)
X_HF = zeros((N_HF**2, N_MU * n_steps), dtype=float64)

for i in range(N_MU):
    mu = mu_values[i]
    print(f"\n── mu {i+1}/{N_MU} = {mu:.3f} ─────────────────────────────────")

    print("  LF...")
    X_LF[:, i*n_steps : (i+1)*n_steps] = solve_react_diffu(mu, N=N_LF, L=L, d=D_LF, dt=DT, T=T)

    print("  HF...")
    X_HF[:, i*n_steps : (i+1)*n_steps] = solve_react_diffu(mu, N=N_HF, L=L, d=D_HF, dt=DT, T=T)

save(DATA_DIR / "X_LF.npy",       X_LF)
save(DATA_DIR / "X_HF.npy",       X_HF)
save(DATA_DIR / "mu_values.npy",  mu_values)

print(f"\nSaved X_LF  → {DATA_DIR}/X_LF.npy   shape {X_LF.shape}")
print(f"Saved X_HF  → {DATA_DIR}/X_HF.npy   shape {X_HF.shape}")
print(f"Saved mu    → {DATA_DIR}/mu_values.npy")
