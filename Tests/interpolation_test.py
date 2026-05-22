from numpy import load, int32, sqrt, linspace
from pod import lift_lf_to_hf
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

n_steps = int(80 / 0.05)

X_lf_all = load("lf_snapshots_all.npy")
X_hf_all = load("hf_snapshots_all.npy")

N_lf = int32(sqrt(X_lf_all.shape[0]))
N_hf = int32(sqrt(X_hf_all.shape[0]))

X_lf = X_lf_all[:, :n_steps]
X_hf = X_hf_all[:, :n_steps]
X_li = lift_lf_to_hf(X_lf, N_lf, N_hf)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
plt.subplots_adjust(bottom=0.15)

im_lf = axes[0].imshow(X_lf[:, 0].reshape(N_lf, N_lf), cmap="viridis", origin="lower")
axes[0].set_title("LF raw")

im_li = axes[1].imshow(X_li[:, 0].reshape(N_hf, N_hf), cmap="viridis", origin="lower")
axes[1].set_title("LF interpolated")

im_hf = axes[2].imshow(X_hf[:, 0].reshape(N_hf, N_hf), cmap="viridis", origin="lower")
axes[2].set_title("HF")

ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
slider    = Slider(ax_slider, "timestep", 0, n_steps - 1, valinit=0, valstep=1)

def update(val):
    t = int(val)
    im_lf.set_data(X_lf[:, t].reshape(N_lf, N_lf))
    im_li.set_data(X_li[:, t].reshape(N_hf, N_hf))
    im_hf.set_data(X_hf[:, t].reshape(N_hf, N_hf))
    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()
