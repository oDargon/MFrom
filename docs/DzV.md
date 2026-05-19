# DzV — LUS Grid Utilities

Package for loading, manipulating, and visualizing `.lus` orbital/density grid files.

```python
from MFD.DzV.lus_import import LUS_Grid
from MFD.DzV.lus_ploter import show_grid_view, show_multiple_grids_view
```

---

## Loading a grid

```python
grid = LUS_Grid(name, filename, mode="full", grids_to_load=None)
```

| Parameter | Description |
|---|---|
| `name` | Label for the grid (e.g. `"HOMO"`) |
| `filename` | Path to the `.lus` file |
| `mode` | `"full"` loads all orbitals + density, `"density"` loads only density, `"nothing"` loads metadata only |
| `grids_to_load` | Optional list of specific orbital indices to load |

---

## Visualizer

### Single grid

```python
show_grid_view(grid)
```

#### Hotkeys

| Key | Action |
|---|---|
| `i` | Next orbital |
| `k` | Previous orbital |
| `d` | Jump to density (last grid) |
| `s` | Toggle isosurface visibility |
| `b` | Toggle bounding box visibility |
| `m` | Toggle molecule visibility |
| `v` | Toggle all of the above |

There is also a slider to control the iso value (range 0.0–0.2, default 0.04).

---

### Multiple grids

```python
show_multiple_grids_view([grid1, grid2, ...])
```

Each grid is assigned an index (0, 1, 2, ...) in the order passed to the function.

Hotkeys work by holding a **command key** together with a **digit** for the target grid, or `a` to apply to all grids at once.

#### Per-grid (hold command + digit)

| Keys | Action |
|---|---|
| `i` + `0`–`9` | Next orbital on grid N |
| `k` + `0`–`9` | Previous orbital on grid N |
| `d` + `0`–`9` | Jump to density on grid N |
| `s` + `0`–`9` | Toggle isosurface on grid N |
| `b` + `0`–`9` | Toggle bounding box on grid N |
| `m` + `0`–`9` | Toggle molecule on grid N |
| `v` + `0`–`9` | Toggle all visibility on grid N |

#### All grids at once (hold `a` + command)

| Keys | Action |
|---|---|
| `a` + `i` | Next orbital on all grids |
| `a` + `k` | Previous orbital on all grids |
| `a` + `d` | Jump to density on all grids |
| `a` + `s` | Toggle isosurface on all grids |
| `a` + `b` | Toggle bounding box on all grids |
| `a` + `m` | Toggle molecule on all grids |

> Warning: plotting more than 10 grids simultaneously will cause some shortcuts to stop working.
