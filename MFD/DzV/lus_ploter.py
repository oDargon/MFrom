from numpy import array, column_stack
from .atom_data import ATOM_DATA
from .lus_import import LUS_Grid
import pyvista as pv
from .constants import *
from numpy.linalg import norm
from .grid_intersection import *
import warnings
pv.global_theme.allow_empty_mesh = True

class Grid_Render:
    def __init__(self, lus_grid: LUS_Grid, plotter: pv.plotter, name=None):
        self.lus_grid     = lus_grid              
        self.name         = name
        self.mode         = lus_grid.mode
        self.plotter      = plotter

        self.x            = lus_grid.real_x_coords
        self.y            = lus_grid.real_y_coords
        self.z            = lus_grid.real_z_coords
        self.orbital_vals = [arr.reshape(lus_grid.net_points).transpose(2, 1, 0).ravel(order="C") for arr in lus_grid.orbital_vals] #Lus_grid data is stroed in C style order, VTK needs Fortran style

        self.atoms        = [a.capitalize() for a in lus_grid.atoms_list]
        self.atoms_coords = lus_grid.atoms_coords_au
        self.num_grids    = lus_grid.N_of_Grids

        
        self.display_iso         = True
        self.display_box         = True
        self.display_molecule    = True
        self.display             = True

        self.grid                = None
        self.iso                 = 0.04
        self.iso_actor_pos       = None
        self.iso_actor_neg       = None
        self.current_orbital_idx = 0
        self.atom_actors         = []
        self.bond_actors         = []
        self.grid_vertex_actor   = None
        self.edges_actors        = []


        self.initialize_renderer()



    def initialize_renderer(self):
        if (self.mode != "None"):            
            self.grid = pv.StructuredGrid(self.x, self.y, self.z)

            if (self.mode != "Density"):
                for i in range(self.num_grids - 1):
                    self.grid[f"orbital_{i}"] = self.orbital_vals[i]

            self.grid["density"] = self.orbital_vals[-1]
            self.grid.set_active_scalars("density")
            self.current_orbital_idx = self.num_grids - 1


            # print(self.grid.point_data.keys())

            mesh_1               = self.grid.contour([self.iso])
            self.iso_actor_pos   = self.plotter.add_mesh(mesh_1, color = "red", opacity=0.5, smooth_shading=True, show_scalar_bar=False)
            mesh_2               = self.grid.contour([-self.iso])
            self.iso_actor_neg   = self.plotter.add_mesh(mesh_2, color = "blue", opacity=0.5, smooth_shading=True, show_scalar_bar=False)

        else:
            print("Lus_grid is empty, cannot create renderer.")
            return

        # Corners of the grid
        corners = [
        self.lus_grid.origin,
        self.lus_grid.origin + self.lus_grid.axis[0],
        self.lus_grid.origin + self.lus_grid.axis[1],
        self.lus_grid.origin + self.lus_grid.axis[2],
        self.lus_grid.origin + self.lus_grid.axis[0] + self.lus_grid.axis[1],
        self.lus_grid.origin + self.lus_grid.axis[0] + self.lus_grid.axis[2],
        self.lus_grid.origin + self.lus_grid.axis[1] + self.lus_grid.axis[2],
        self.lus_grid.origin + self.lus_grid.axis[0] + self.lus_grid.axis[1] + self.lus_grid.axis[2]
        ]

        corners = array(corners)

        corner_points = pv.PolyData(corners)
        self.grid_vertex_actor = self.plotter.add_mesh(
            corner_points,
            color='blue',
            point_size=15,
            render_points_as_spheres=True,
        )

        edges = [
            [0,1],[0,2],[0,3],
            [1,4],[1,5],
            [2,4],[2,6],
            [3,5],[3,6],
            [4,7],[5,7],[6,7]
        ]

        # Create edge lines and add to plotter
        for e in edges:
            line  = pv.Line(corners[e[0]], corners[e[1]])
            actor = self.plotter.add_mesh(line, color='black', line_width=2)
            self.edges_actors.append(actor)

        # Atoms
        for i in range(len(self.atoms)):
            # print(self.atoms[i],ATOM_DATA[self.atoms[i]]["radius"], ATOM_DATA[self.atoms[i]]["color"], self.atoms_coords[i])
            sphere = pv.Sphere(radius=ATOM_DATA[self.atoms[i]]["radius"], center=self.atoms_coords[i], theta_resolution=16, phi_resolution=16)
            actor  = self.plotter.add_mesh(sphere, color=ATOM_DATA[self.atoms[i]]["color"], smooth_shading=True)
            self.atom_actors.append(actor)

        # Bonds
        for i in range(len(self.atoms)):
            for j in range(i + 1, len(self.atoms)):

                # ---- bond criterion ----
                r1 = ATOM_DATA[self.atoms[i]]["bond_length"] * ANGSTROM_TO_AU
                r2 = ATOM_DATA[self.atoms[j]]["bond_length"] * ANGSTROM_TO_AU
                cutoff = BOND_SCALE_FACTOR * (r1 + r2)

                d = norm(self.atoms_coords[i] - self.atoms_coords[j])
                if d > cutoff:
                    continue

                # ---- geometry ----
                p1  = self.atoms_coords[i]
                p2  = self.atoms_coords[j]
                mid = 0.5 * (p1 + p2)

                # ---- half bond (atom i) ----
                cyl1 = self._make_bond_cylinder(p1, mid)
                a1   = self.plotter.add_mesh(
                    cyl1,
                    color=ATOM_DATA[self.atoms[i]]["color"],
                    smooth_shading=True,
                )

                # ---- half bond (atom j) ----
                cyl2 = self._make_bond_cylinder(mid, p2)
                a2   = self.plotter.add_mesh(
                    cyl2,
                    color=ATOM_DATA[self.atoms[j]]["color"],
                    smooth_shading=True,
                )

                self.bond_actors.extend([a1, a2])

    def set_iso(self, new_iso):
        self.iso   = new_iso
        mesh_1     = self.grid.contour([self.iso])
        self.iso_actor_pos.mapper.SetInputData(mesh_1)
        mesh_2     = self.grid.contour([-self.iso])
        self.iso_actor_neg.mapper.SetInputData(mesh_2)

    def set_orbital(self, idx):
        if idx == self.num_grids - 1:
            self.grid.set_active_scalars("density")
            mesh_1 = self.grid.contour([self.iso])
            self.iso_actor_pos.mapper.SetInputData(mesh_1)
            mesh_2 = self.grid.contour([-self.iso])
            self.iso_actor_neg.mapper.SetInputData(mesh_2)
        else:
            self.grid.set_active_scalars(f"orbital_{idx}")
            mesh_1 = self.grid.contour([self.iso])
            self.iso_actor_pos.mapper.SetInputData(mesh_1)
            mesh_2 = self.grid.contour([-self.iso])
            self.iso_actor_neg.mapper.SetInputData(mesh_2)
        self.current_orbital_idx = idx

    def is_bonded(self,i, j):
        r1 = ATOM_DATA[self.atoms[i]]["radius"] * ANGSTROM_TO_AU
        r2 = ATOM_DATA[self.atoms[j]]["radius"] * ANGSTROM_TO_AU
        cutoff = BOND_SCALE_FACTOR * (r1 + r2)

        dist = norm(self.atoms_coords[i] - self.atoms_coords[j])
        return dist < cutoff
    
    def _make_bond_cylinder(self, start, end, radius=0.15):
        direction  = end - start
        length     = norm(direction)
        direction /= length
        center     = (start + end) / 2

        return pv.Cylinder(
            center=center,
            direction=direction,
            radius=radius,
            height=length,
            resolution=24,
        )
    
    def toggle_bounding_box_visibility(self):
        self.display_box = not self.display_box

        self.grid_vertex_actor.SetVisibility(self.display_box)

        for i in range (len(self.edges_actors)):
            self.edges_actors[i].SetVisibility(self.display_box)

        
    def toggle_molecule_visibility(self):
        self.display_molecule = not self.display_molecule

        for i in range (len(self.atom_actors)):
            self.atom_actors[i].SetVisibility(self.display_molecule)

        for i in range (len(self.bond_actors)):
            self.bond_actors[i].SetVisibility(self.display_molecule)

        
    def toggle_isosurafce_visibility(self):
        self.display_iso = not self.display_iso

        self.iso_actor_pos.SetVisibility(self.display_iso)
        self.iso_actor_neg.SetVisibility(self.display_iso)

    def toggle_visibility(self):
        self.toggle_bounding_box_visibility()
        self.toggle_isosurafce_visibility()
        self.toggle_molecule_visibility()




def show_grid_view(grid: LUS_Grid, plotter: pv.Plotter | None = None):

    owns_plotter  = plotter is None
    pl            = plotter if plotter is not None else pv.Plotter()
    grid_renderer = Grid_Render(grid, pl)

    # --- Sliders ---
    def iso_slider_callback(value):
        grid_renderer.set_iso(value)
        pl.render()

    pl.add_slider_widget(
        callback=iso_slider_callback,
        rng=[0.0, 0.2],
        value=0.04,
        title="Iso Value",
        pointa=(0.2, 0.05),
        pointb=(0.8, 0.05)
    )

    # --- Key events ---
    def next_orbital():
        current_idx = grid_renderer.current_orbital_idx
        new_idx = (current_idx + 1) % grid_renderer.num_grids
        grid_renderer.set_orbital(new_idx)
        pl.render()

    def prev_orbital():
        current_idx = grid_renderer.current_orbital_idx
        new_idx = (current_idx - 1) % grid_renderer.num_grids
        grid_renderer.set_orbital(new_idx)
        pl.render()

    def density_orbital():
        new_idx = grid_renderer.num_grids - 1
        grid_renderer.set_orbital(new_idx)
        pl.render()

    def toggle_iso():
        grid_renderer.toggle_isosurafce_visibility()
        pl.render()

    def toggle_box():
        grid_renderer.toggle_bounding_box_visibility()
        pl.render()

    def toggle_molecule():
        grid_renderer.toggle_molecule_visibility()
        pl.render()

    def toggle_visibility():
        grid_renderer.toggle_visibility()
        pl.render()

    pl.add_key_event("i", next_orbital)
    pl.add_key_event("k", prev_orbital)
    pl.add_key_event("d", density_orbital)

    pl.add_key_event("s", toggle_iso)
    pl.add_key_event("b", toggle_box)
    pl.add_key_event("m", toggle_molecule)
    pl.add_key_event("v", toggle_visibility)
    

    # --- Point picking ---
    def print_corner_info(point, actor):
        print(f"Point clicked at: {point}")

    pl.enable_point_picking(callback=print_corner_info, use_picker=True, show_message=True)

    # --- Misc ---
    pl.show_axes()
    pl.show()

def show_multiple_grids_view(grids: list[LUS_Grid], plotter: pv.Plotter | None = None):

    if len(grids) > 10:
        warnings.warn("You are trying to plot more than 10 seperate grids at the same time, some of the shortcut commands will not work", UserWarning, stacklevel=2)

    owns_plotter = plotter is None
    pl           = plotter if plotter is not None else pv.Plotter()

    N            = len(grids)
    renderers    = []

    for i in range(N):
        renderer = Grid_Render(grids[i], pl)
        renderers.append(renderer)

    # --- Key events ---
    pressed_keys = set()


    def key_press_callback(key):
        pressed_keys.add(key)

        if "i" in pressed_keys:
            for key in pressed_keys:
                if key.isdigit() and int(key) < N:
                    current_idx = renderers[int(key)].current_orbital_idx
                    new_idx     = (current_idx + 1) % renderers[int(key)].num_grids
                    renderers[int(key)].set_orbital(new_idx)

        if "k" in pressed_keys:
            for key in pressed_keys:
                if key.isdigit() and int(key) < N:
                    current_idx = renderers[int(key)].current_orbital_idx
                    new_idx     = (current_idx - 1) % renderers[int(key)].num_grids
                    renderers[int(key)].set_orbital(new_idx)

        if "d" in pressed_keys:
            for key in pressed_keys:
                if key.isdigit() and int(key) < N:
                    new_idx = renderers[int(key)].num_grids - 1
                    renderers[int(key)].set_orbital(new_idx)

        if "s" in pressed_keys:
            for key in pressed_keys:
                if key.isdigit() and int(key) < N:
                    renderers[int(key)].toggle_isosurafce_visibility()
        
        if "b" in pressed_keys:
            for key in pressed_keys:
                if key.isdigit() and int(key) < N:
                    renderers[int(key)].toggle_bounding_box_visibility()

        if "m" in pressed_keys:
            for key in pressed_keys:
                if key.isdigit() and int(key) < N:
                    renderers[int(key)].toggle_molecule_visibility()

        if "v" in pressed_keys:
            for key in pressed_keys:
                if key.isdigit() and int(key) < N:
                    renderers[int(key)].toggle_visibility()

        if "a" in pressed_keys:
            if "i" in pressed_keys:
                for i in range(N):
                    current_idx = renderers[i].current_orbital_idx
                    new_idx     = (current_idx + 1) % renderers[i].num_grids
                    renderers[i].set_orbital(new_idx)
            if "k" in pressed_keys:
                for i in range(N):
                    current_idx = renderers[i].current_orbital_idx
                    new_idx     = (current_idx - 1) % renderers[i].num_grids
                    renderers[i].set_orbital(new_idx)
            if "d" in pressed_keys:
                for i in range(N):
                    new_idx = renderers[i].num_grids - 1
                    renderers[i].set_orbital(new_idx)
            elif "s" in pressed_keys:
                for i in range(N):
                    renderers[i].toggle_isosurafce_visibility()
            elif "b" in pressed_keys:
                for i in range(N):
                    renderers[i].toggle_bounding_box_visibility()
            elif "m" in pressed_keys:
                for i in range(N):
                    renderers[i].toggle_molecule_visibility()
            elif "m" in pressed_keys:
                for i in range(N):
                    renderers[i].toggle_visibility()
        pl.render()
            

            
    def key_release_callback(key):
        pressed_keys.discard(key)

    pl.iren.add_observer("KeyPressEvent", lambda obj, evt: key_press_callback(obj.GetKeySym()))
    pl.iren.add_observer("KeyReleaseEvent", lambda obj, evt: key_release_callback(obj.GetKeySym()))

    # --- Sliders ---
    def iso_slider_callback(value):
        for i in range(N):
            renderers[i].set_iso(value)
        pl.render()

    pl.add_slider_widget(
        callback=iso_slider_callback,
        rng=[0.0, 0.2],
        value=0.04,
        title="Iso Value",
        pointa=(0.2, 0.05),
        pointb=(0.8, 0.05)
    )
    # --- Point picking ---
    def print_corner_info(point, actor):
        print(f"Point clicked at: {point}")

    pl.enable_point_picking(callback=print_corner_info, use_picker=True, show_message=True)

    # --- Misc ---
    pl.show_axes()
    pl.show()

def show_grid_intersection(grid1: LUS_Grid, grid2: LUS_Grid, plotter: pv.Plotter | None = None):
    owns_plotter = plotter is None
    pl           = plotter if plotter is not None else pv.Plotter()

    X = grid2.real_x_coords
    Y = grid2.real_y_coords
    Z = grid2.real_z_coords

    mask = create_intersection_mask(grid1, grid2)

    points = column_stack((
        X[mask],
        Y[mask],
        Z[mask]
    ))

    cloud = pv.PolyData(points)

    pl.add_points(
        cloud,
        render_points_as_spheres=True,
        point_size=5,
        color="orange"
    )

    show_multiple_grids_view([grid1, grid2], plotter=pl)


