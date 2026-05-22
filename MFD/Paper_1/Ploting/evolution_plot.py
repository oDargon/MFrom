from numpy import sqrt, int32
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def evolution_plot(snapshots, title=""):
    n_flat, n_steps = snapshots.shape
    N = int32(sqrt(n_flat))

    fig, ax = plt.subplots()
    fig.suptitle(title)
    plt.subplots_adjust(bottom=0.15)
    im = ax.imshow(snapshots[:, 0].reshape(N, N), cmap="viridis", origin="lower")
    plt.colorbar(im, ax=ax)

    ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
    slider    = Slider(ax_slider, "timestep", 0, n_steps-1, valinit=0, valstep=1)

    def update(val):
        im.set_data(snapshots[:, int(val)].reshape(N, N))
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()
