from numpy import load, int32, sqrt
from pod import compute_pod, pod_project, pod_reconstruct
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

n_steps = int(80 / 0.05)

X_hf_all = load("hf_snapshots_all.npy")
N_hf     = int32(sqrt(X_hf_all.shape[0]))
X_hf     = X_hf_all[:, :n_steps]

U_tilde, sigma, n_pod = compute_pod(X_hf, tol=1e-4)
print(f"n_pod = {n_pod}")

X_coef  = pod_project(U_tilde, X_hf)
X_recon = pod_reconstruct(U_tilde, X_coef)

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
plt.subplots_adjust(bottom=0.15)

im_orig  = axes[0].imshow(X_hf[:, 0].reshape(N_hf, N_hf),    cmap="viridis", origin="lower")
axes[0].set_title("HF original")
fig.colorbar(im_orig, ax=axes[0])

im_recon = axes[1].imshow(X_recon[:, 0].reshape(N_hf, N_hf), cmap="viridis", origin="lower")
axes[1].set_title(f"POD reconstructed  (n_pod={n_pod})")
fig.colorbar(im_recon, ax=axes[1])

ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
slider    = Slider(ax_slider, "timestep", 0, n_steps - 1, valinit=0, valstep=1)

def update(val):
    t = int(val)
    im_orig.set_data(X_hf[:, t].reshape(N_hf, N_hf))
    im_recon.set_data(X_recon[:, t].reshape(N_hf, N_hf))
    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()
