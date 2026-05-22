from MFD.Paper_1.Data_gen.react_diffu import solve_react_diffu
from evolution_plot import evolution_plot
from numpy import save

mu = 1.66

X = solve_react_diffu(mu)
save("u_snapshots.npy", X)
print(f"Saved. Shape: {X.shape}")
evolution_plot(X)
