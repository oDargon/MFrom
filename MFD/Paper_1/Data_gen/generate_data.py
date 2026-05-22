from MFD.Paper_1.Data_gen.react_diffu import solve_react_diffu
from MFD.Paper_1.evolution_plot import evolution_plot
from numpy import linspace, hstack, save, load

mu_values = linspace(0.5, 1.5, 10)
n_steps   = int(80 / 0.05)   # 1600

snapshots_all = []
for mu in mu_values:
    X = solve_react_diffu(mu, N= 32, L=10, d=0.1, dt=0.05, T=80)
    snapshots_all.append(X)

X_all = hstack(snapshots_all)
save("lf_snapshots_all.npy", X_all)
print(f"Saved. Shape: {X_all.shape}")

# X_all = load("hf_snapshots_all.npy")
# for i, mu in enumerate(mu_values):
#     X_mu = X_all[:, i*n_steps : (i+1)*n_steps]
#     evolution_plot(X_mu, title=f"mu = {mu:.3f}")
