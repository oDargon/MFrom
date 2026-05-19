from pathlib import Path

from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_multiple_grids_view


script_dir = Path(__file__).parent.parent / "Files"
file1      = script_dir / "2water_orig.lus"
file2      = script_dir / "1water_orig.lus"
file3      = script_dir / "1water_trans.lus"
file4      = script_dir / "1water_trans_rot.lus"

grid1 = LUS_Grid("g1", file1)
grid2 = LUS_Grid("g2", file2)
grid3 = LUS_Grid("g3", file3)
grid4 = LUS_Grid("g4", file4)

show_multiple_grids_view([grid3 , grid1])