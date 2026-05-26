from pathlib import Path

from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_grid_view

LUS_FILE = Path(__file__).parent.parent / "LUS_files" / "pVTZ" / "HCl_r3.300.lus"

grid = LUS_Grid("hf", str(LUS_FILE), mode="full")
show_grid_view(grid)
