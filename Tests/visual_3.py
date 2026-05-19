from pathlib import Path
from numpy import abs, sqrt, sum
from numpy.linalg import det

from MFD.DzV.lus_import import LUS_Grid


script_dir = Path(__file__).parent.parent / "Files"

file1      = script_dir / "HCL-STO-3G.lus"
file2      = script_dir / "HCL-pVTZ.lus"


g1 = LUS_Grid("g1", file1)
g2 = LUS_Grid("g2", file2)

diff     = g2.density_vals - g1.density_vals
l2_diff  = sqrt(sum(diff**2))
l2_ref   = sqrt(sum(g2.density_vals**2))
l2_pct   = (l2_diff / l2_ref) * 100

voxel_g1 = abs(det(g1.normal_axis))
voxel_g2 = abs(det(g2.normal_axis))

charge_g1 = sum(g1.density_vals) * voxel_g1
charge_g2 = sum(g2.density_vals) * voxel_g2

print(f"STO-3G total charge: {charge_g1:.6f}")
print(f"pVTZ   total charge: {charge_g2:.6f}")
print(f"Mean abs deviation  : {sum(abs(diff)) / len(diff):.6e}")
print(f"L2 difference       : {l2_diff:.6e}")
print(f"L2 % difference     : {l2_pct:.4f}%  (relative to pVTZ)")
