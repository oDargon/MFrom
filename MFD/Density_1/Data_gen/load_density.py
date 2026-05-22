from pathlib import Path
from re import search
from numpy import array, save, float64
from numpy.lib.format import open_memmap

from MFD.DzV.lus_import import LUS_Grid


LF_DIR  = Path(__file__).parent.parent / "LUS_files" / "STO-3G"
HF_DIR  = Path(__file__).parent.parent / "LUS_files" / "pVTZ"
OUT_DIR = Path(__file__).parent.parent / "Data"
OUT_DIR.mkdir(exist_ok=True)

lf_files = sorted(LF_DIR.glob("HCl_r*.lus"), key=lambda f: float(search(r"HCl_r([\d.]+)\.lus", f.name).group(1)))
hf_files = sorted(HF_DIR.glob("HCl_r*.lus"), key=lambda f: float(search(r"HCl_r([\d.]+)\.lus", f.name).group(1)))

r_values = array([float(search(r"HCl_r([\d.]+)\.lus", f.name).group(1)) for f in hf_files])
N_geom   = len(hf_files)

print(f"Found {N_geom} geometries,  r = {r_values[0]:.3f} to {r_values[-1]:.3f} Å")

# Peek at one file to get grid size
_probe   = LUS_Grid("probe", str(hf_files[0]), mode="density")
N_points = len(_probe.density_vals)
del _probe

print(f"Grid size: {N_points} points per geometry")

# Pre-allocate on-disk arrays (Fortran order = contiguous column writes)
X_LF = open_memmap(OUT_DIR / "X_LF.npy", mode="w+", dtype=float64,
                   shape=(N_points, N_geom), fortran_order=True)
X_HF = open_memmap(OUT_DIR / "X_HF.npy", mode="w+", dtype=float64,
                   shape=(N_points, N_geom), fortran_order=True)

for i, (lf_file, hf_file) in enumerate(zip(lf_files, hf_files)):
    print(f"  [{i+1:2d}/{N_geom}]  r = {r_values[i]:.3f} Å", end="\r")
    lf_grid = LUS_Grid("lf", str(lf_file), mode="density")
    hf_grid = LUS_Grid("hf", str(hf_file), mode="density")
    X_LF[:, i] = lf_grid.density_vals
    X_HF[:, i] = hf_grid.density_vals
    del lf_grid, hf_grid

del X_LF, X_HF  # flush to disk

save(OUT_DIR / "r_values.npy", r_values)

print(f"\nDone. Saved X_LF.npy, X_HF.npy, r_values.npy to {OUT_DIR}/")
