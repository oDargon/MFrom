from pathlib import Path
from re import search
import numpy as np

from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_grid_view


DATA_DIR = Path(__file__).parent.parent / "MFD" / "Density_1" / "Data"
LUS_DIR  = Path(__file__).parent.parent / "MFD" / "Density_1" / "LUS_files" / "pVTZ"

X_HF     = np.load(DATA_DIR / "X_HF.npy",    mmap_mode="r")
r_values = np.load(DATA_DIR / "r_values.npy")

lus_files = sorted(LUS_DIR.glob("HCl_r*.lus"),
                   key=lambda f: float(search(r"HCl_r([\d.]+)\.lus", f.name).group(1)))

for i, (f, r) in enumerate(zip(lus_files, r_values)):
    grid = LUS_Grid("hf", str(f), mode="full")

    diff    = np.abs(grid.density_vals - X_HF[:, i])
    max_err = diff.max()

    print(f"[{i+1}/{len(r_values)}]  r = {r:.3f} Å   max|Δρ| = {max_err:.3e}")

    show_grid_view(grid)
