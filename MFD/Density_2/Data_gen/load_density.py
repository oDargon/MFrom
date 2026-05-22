from pathlib import Path
from re import search
from numpy import (array, save, float64, zeros)
from numpy.lib.format import open_memmap
from scipy.spatial import KDTree

from MFD.DzV.lus_import import LUS_Grid

# ─── CONFIG ──────────────────────────────────────────────────────────────────

K_NEIGHBORS = 8   # nearest pVTZ neighbors used for IDW interpolation of missing points

# ─────────────────────────────────────────────────────────────────────────────

LF_DIR  = Path(__file__).parent.parent / "LUS_files" / "STO-3G"
HF_DIR  = Path(__file__).parent.parent / "LUS_files" / "pVTZ"
OUT_DIR = Path(__file__).parent.parent / "Data"
OUT_DIR.mkdir(exist_ok=True)

_pat = r"H2O2_t1_([\d.]+)_t2_([\d.]+)_phi_([\d.]+)\.lus"

def _parse(f):
    m = search(_pat, f.name)
    return float(m.group(1)), float(m.group(2)), float(m.group(3))

lf_files = sorted(LF_DIR.glob("H2O2_*.lus"), key=_parse)
hf_files = {_parse(f): f for f in HF_DIR.glob("H2O2_*.lus")}

params = array([_parse(f) for f in lf_files], dtype=float64)   # (N_geom, 3)
N_geom = len(lf_files)

# Probe first LF file to get grid size
_probe = LUS_Grid("hf", str(lf_files[0]), mode="density")
N_points = len(_probe.density_vals) 
print(f"Grid points : {N_points}")
print(f"Geometries  : {N_geom}")

missing = [tuple(p) for p in params if tuple(p) not in hf_files]
print(f"Missing pVTZ: {len(missing)}")
for m in missing:
    print(f"  t1={m[0]:.1f}  t2={m[1]:.1f}  phi={m[2]:.1f}")
print()

# Build KDTree over available pVTZ parameter coordinates for IDW queries
hf_params  = array(list(hf_files.keys()), dtype=float64)   # (N_hf, 3)
hf_paths   = list(hf_files.values())
hf_tree    = KDTree(hf_params)

# ─── Allocate output arrays ───────────────────────────────────────────────────

X_LF = open_memmap(OUT_DIR / "X_LF.npy", mode="w+", dtype=float64,
                   shape=(N_points, N_geom), fortran_order=True)
X_HF = open_memmap(OUT_DIR / "X_HF.npy", mode="w+", dtype=float64,
                   shape=(N_points, N_geom), fortran_order=True)

# ─── Fill columns ─────────────────────────────────────────────────────────────

for i in range(N_geom):
    p = params[i]
    print(f"  [{i+1}/{N_geom}]  t1={p[0]:.1f}  t2={p[1]:.1f}  phi={p[2]:.1f}", end="\r", flush=True)

    X_LF[:, i] = LUS_Grid("hf", str(lf_files[i]), mode="density").density_vals

    if tuple(p) in hf_files:
        X_HF[:, i] = LUS_Grid("hf", str(hf_files[tuple(p)]), mode="density").density_vals
    else:
        # IDW from K nearest available pVTZ points
        dists, idxs = hf_tree.query(p, k=K_NEIGHBORS)
        weights = 1.0 / dists**2
        weights /= weights.sum()
        rho = zeros(N_points, dtype=float64)
        for k in range(K_NEIGHBORS):
            rho += weights[k] * LUS_Grid("hf", str(hf_paths[idxs[k]]), mode="density").density_vals
        X_HF[:, i] = rho

save(OUT_DIR / "params.npy", params)

print()
print(f"Saved X_LF  → {OUT_DIR}/X_LF.npy   shape {X_LF.shape}")
print(f"Saved X_HF  → {OUT_DIR}/X_HF.npy   shape {X_HF.shape}")
print(f"Saved params→ {OUT_DIR}/params.npy  shape {params.shape}  (t1, t2, phi) per geometry")
