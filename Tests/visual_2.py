from pathlib import Path
from numpy import max, abs, mean

from MFD.DzV.lus_import import LUS_Grid

from MFD.DzV.interpolation import process_grids


script_dir = Path(__file__).parent.parent / "Files"

file1      = script_dir / "HCL-STO-3G.lus"
file2      = script_dir / "HCL-pVTZ.lus"



g1 = LUS_Grid("g1", file1)
g2 = LUS_Grid("g2", file2)

# Manual difference
g_manual = g2.copy()
g_manual.density_vals     = g2.density_vals - g1.density_vals
g_manual.orbital_vals[-1] = g_manual.density_vals

# process_grids difference
g_proc = process_grids(g1, g2)

diff = g_manual.density_vals - g_proc.density_vals
print(f"max abs diff : {max(abs(diff)):.6e}")
print(f"mean abs diff: {mean(abs(diff)):.6e}")