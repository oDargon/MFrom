from numpy import ndarray, array, zeros, float64, frombuffer, empty, arange, meshgrid, transpose, asarray
import re
import os
from .constants import *


class LUS_Grid:

    def __init__(
        self,
        name: str   ,
        filename: str,
        mode: str           = "full",       # 'nothing', 'density', 'full'
        grids_to_load: list = None             # optional list of specific grids
    ):
        """
        Initialize a LUS_Grid object.

        :param name: Optional name for the grid (e.g., 'HOMO')
        :param filename: Optional path to the .lus file
        :param mode: Loading mode: 'nothing', 'density', or 'full'
        :param grids_to_load: Optional list of specific grids to load
        """
        self.name            = name
        self.filename        = filename
        self.mode            = mode
        self.grids_to_load   = grids_to_load


        self.num_atoms       = 0
        self.atoms_list      = []
        self.atoms_coords    = []
        self.atoms_coords_au = 0
        self.N_of_MO         = 0
        self.N_of_Grids      = 0
        self.N_of_Points     = 0
        self.Block_Size      = 0
        self.N_Blocks        = 0
        self.block_rest      = 0
        self.Is_cuoff        = 0
        self.CutOff          = 0
        self.N_P             = 0
        self.net_points      = zeros((3,), dtype=int)
        self.origin          = zeros((3,), dtype=float64)
        self.axis            = zeros((3,3), dtype=float64)
        self.normal_axis     = zeros((3,3), dtype=float64) # Normalized axes with number of segments


        self.density_bytes   = 0
        self.full_data       = 0
        self.density_vals    = 0
        self.orbital_vals    = []
        self.real_x_coords   = None
        self.real_y_coords   = None
        self.real_z_coords   = None


        self.load_from_file()


    def load_from_file(self):
        
        self.load_metadata_from_file()

        if (self.mode != "nothing"):
            self.density_bytes = self.find_density_offset()
            self.orbital_vals = [None]*self.N_of_Grids

            if (self.mode == "density"):
                self.load_some_grid(self.N_of_Grids-1)
                self.density_vals = self.orbital_vals[-1]

            elif (self.mode == "full"):
                for i in range(self.N_of_Grids):
                    self.load_some_grid(i)
                self.density_vals = self.orbital_vals[-1]

            self.construct_realspace_coords()
            # self.load_full_density()
    
    def load_metadata_from_file(self):
        """
        Reads the .lus file line by line until <DENSITY> is found.
        Collects all lines before <DENSITY> as metadata.
        Raises an exception if <DENSITY> is not found.
        """
        metadata = []

        
        try:
            with open(self.filename, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    stripped = line.strip()

                    # Stop at <DENSITY>
                    if stripped == "<DENSITY>":
                        # Found start of density, stop collecting metadata
                        break

                    # Otherwise, collect the line as metadata
                    metadata.append(line)

                else:
                    # EOF reached without finding <DENSITY>
                    raise ValueError("Start of density not found in file.")

            # print(f"Collected {len(metadata)} metadata lines before <DENSITY>.")

        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {self.filename}")
        

        idx           = 0
        stripped_line = metadata[idx].strip()
        split         = 0

        try:
            self.num_atoms = int(stripped_line)
        except ValueError:
            raise ValueError(f"Expected a number of atoms on the first line, got: {stripped_line}")

        idx +=2
        
        for i in range(self.num_atoms):
            stripped_line = metadata[idx+i].strip()
            split         = stripped_line.split()
            self.atoms_list.append(split[0])
            self.atoms_coords.append(array([float64(split[1]), float64(split[2]), float64(split[3])]))

        self.atoms_coords_au = array(self.atoms_coords.copy())*ANGSTROM_TO_AU
        idx += self.num_atoms

        stripped_line = metadata[idx].strip()

        # Check if it is exactly "<GRID>"
        if stripped_line != "<GRID>":
            raise ValueError(f"Expected '<GRID>' after atom coordinates, got: {stripped_line}")

        idx += 1
        stripped_line = metadata[idx].strip()
        split         = re.split(r"[ =]+", stripped_line)

        # print(split)

        self.N_of_MO     = int(split[1])
        self.N_of_Grids  = int(split[3])
        self.N_of_Points = int(split[5])
        self.Block_Size  = int(split[7])
        self.N_Blocks    = int(split[9])
        self.Is_cuoff    = int(split[11])
        self.CutOff      = float64(split[13])
        self.N_P         = int(split[15])

        idx                 += 2
        stripped_line        = metadata[idx].strip()
        split                = stripped_line.split()
        self.net_points[0:3] = [int(x) for x in split[1:4]]  

        idx                 += 1
        stripped_line        = metadata[idx].strip()
        split                = stripped_line.split()
        self.origin[0:3]     = [float(x) for x in split[1:4]]   

        for i in range(3):
            idx                += 1
            stripped_line       = metadata[idx].strip()
            split               = stripped_line.split()
            self.axis[i, 0:3]   = [float(x) for x in split[1:4]]  
            self.normal_axis[i] = self.axis[i]/(self.net_points[i]-1)

        self.block_rest = self.N_of_Points-self.Block_Size*(self.N_Blocks-1)

    def load_full_density(self):
        """
        Loads the full binary density block from the .lus file into self.full_data.
        Assumes self.density_bytes contains the starting byte offset of <DENSITY>.
        """
        if self.density_bytes == 0:
            raise ValueError("Density offset not set. Cannot load density.")

        total_vals = self.N_of_Points * self.N_of_Grids

        with open(self.filename, "rb") as f:
            # Move to the start of the density block
            f.seek(self.density_bytes)

            # Read the expected number of bytes (float64 = 8 bytes each)
            binary_content = f.read(total_vals * 8)

            if len(binary_content) != total_vals * 8:
                raise ValueError(
                    f"Read {len(binary_content)} bytes, but expected {total_vals*8} bytes."
                )

            # Convert to NumPy array
            self.full_data = frombuffer(binary_content, dtype=float64)
            
    def load_some_grid(self, number):
        """
        Loads a particular grids density data.
        Assumes self.density_bytes contains the starting byte offset of <DENSITY>.
        """
        if self.density_bytes == 0:
            raise ValueError("Density offset not set. Cannot load density.")
        
        self.orbital_vals[number] = empty(self.N_P)

        with open(self.filename, "rb") as f:
            # Move to the start of the density block

            for i in range(self.N_Blocks-1):
                start = self.density_bytes + (self.N_of_Grids*self.Block_Size*i + self.Block_Size*number)*8
                end   = self.density_bytes + (self.N_of_Grids*self.Block_Size*i + self.Block_Size*(number+1))*8

                f.seek(start)
                self.orbital_vals[number][i*self.Block_Size:(i+1)*self.Block_Size] = frombuffer( f.read(end-start), dtype=float64 )

            start = self.density_bytes + (self.N_of_Grids*self.Block_Size*(self.N_Blocks-1) + self.block_rest*number)*8
            end   = self.density_bytes + (self.N_of_Grids*self.Block_Size*(self.N_Blocks-1) + self.block_rest*(number+1))*8

            f.seek(start)
            self.orbital_vals[number][(self.N_Blocks-1)*self.Block_Size:] = frombuffer( f.read(end-start), dtype=float64 )

    def find_density_offset(self):
        """
        Returns the byte offset of the start of the density binary block.
        """
        with open(self.filename, "rb") as f:
            for line in f:
                if line.strip() == b"<DENSITY>":
                    return f.tell()  # next byte after <DENSITY>
            else:
                raise ValueError("Start of density not found in file.")
    
    def print_metadata(self):
        """
        Prints the relevant metadata of the LUS_Grid object in a readable format.
        """
        print(f"\n=== Metadata for LUS_Grid '{self.name}' ===")
        print(f"Filename: {self.filename}")
        print(f"Mode: {self.mode}")
        if self.grids_to_load:
            print(f"Grids to load: {self.grids_to_load}")
        print(f"\nNumber of atoms: {self.num_atoms}")

        print("\nAtoms and coordinates:")
        for atom, coord in zip(self.atoms_list, self.atoms_coords):
            # Format coordinates nicely
            coords_str = ", ".join(f"{float(c):.4f}" for c in coord)
            print(f"  {atom}: ({coords_str})")

        print("\nGrid information:")
        print(f"  Number of MOs: {self.N_of_MO}")
        print(f"  Number of Grids: {self.N_of_Grids}")
        print(f"  Number of Points: {self.N_of_Points}")
        print(f"  Block Size: {self.Block_Size}")
        print(f"  Number of Blocks: {self.N_Blocks}")
        print(f"  Is Cutoff: {self.Is_cuoff}")
        print(f"  Cutoff: {self.CutOff}")
        print(f"  N_P: {self.N_P}")

        print("\nNet points:")
        print(f"  {self.net_points}")

        print("\nOrigin:")
        print(f"  {self.origin}")

        print("\nAxes:")
        for i, ax in enumerate(self.axis):
            ax_str = ", ".join(f"{float(v):.4f}" for v in ax)
            print(f"  Axis {i}: ({ax_str})")

        print("=== End of metadata ===\n")

    def construct_realspace_coords(self):

        i, j, k = meshgrid(
            arange(self.net_points[0]),
            arange(self.net_points[1]),
            arange(self.net_points[2]),
            indexing="ij"
        )

        points = (
            self.origin[None, None, None, :]
            + i[..., None] * self.normal_axis[0]
            + j[..., None] * self.normal_axis[1]
            + k[..., None] * self.normal_axis[2]
        )

        self.real_x_coords = points[...,0]
        self.real_y_coords = points[...,1]
        self.real_z_coords = points[...,2]

    def copy(self, include_data=True):
        """
        Returns a deep copy of this LUS_Grid object.
        
        :param include_data: If False, do not copy heavy density arrays (orbital_vals, full_data)
        """
        new_grid = LUS_Grid(self.name, self.filename, self.mode, self.grids_to_load.copy() if self.grids_to_load else None)
        
        simple_attrs = [
            "num_atoms", "N_of_MO", "N_of_Grids", "N_of_Points",
            "Block_Size", "N_Blocks", "block_rest",
            "Is_cuoff", "CutOff", "N_P"
        ]
        for attr in simple_attrs:
            setattr(new_grid, attr, getattr(self, attr))

        # Step 3: copy lists
        new_grid.atoms_list      = self.atoms_list.copy()
        new_grid.atoms_coords    = [array(c, copy=True) for c in self.atoms_coords]
        new_grid.atoms_coords_au = array(self.atoms_coords_au, copy=True)
        
        # Step 4: copy arrays
        new_grid.net_points  = array(self.net_points, copy=True)
        new_grid.origin      = array(self.origin, copy=True)
        new_grid.axis        = array(self.axis, copy=True)
        new_grid.normal_axis = array(self.normal_axis, copy=True)

        # Step 5: copy density/orbital arrays if requested
        if include_data:
            new_grid.density_bytes = self.density_bytes
            new_grid.full_data     = array(self.full_data, copy=True) if isinstance(self.full_data, ndarray) else self.full_data
            new_grid.density_vals  = array(self.density_vals, copy=True) if isinstance(self.density_vals, ndarray) else self.density_vals
            new_grid.orbital_vals  = [array(g, copy=True) if isinstance(g, ndarray) else g for g in self.orbital_vals]
            
            new_grid.real_x_coords = array(self.real_x_coords, copy=True) if self.real_x_coords is not None else None
            new_grid.real_y_coords = array(self.real_y_coords, copy=True) if self.real_y_coords is not None else None
            new_grid.real_z_coords = array(self.real_z_coords, copy=True) if self.real_z_coords is not None else None
        else:
            # skip heavy data
            new_grid.density_bytes = 0
            new_grid.full_data     = None
            new_grid.density_vals  = None
            new_grid.orbital_vals  = [None]*self.N_of_Grids
            new_grid.real_x_coords = None
            new_grid.real_y_coords = None
            new_grid.real_z_coords = None

        return new_grid

    def remap_atoms(self, mapping):
        """
        Remaps atoms using a destination mapping:
        mapping[old_index] = new_index
        """
        if len(mapping) != 2*self.num_atoms:
            raise ValueError("Mapping length must match number of atoms time 2.")

        new_atoms_list   = [None] * self.num_atoms
        new_atoms_coords = [None] * self.num_atoms

        for i in range(self.num_atoms):
            new_atoms_list[mapping[2*i+1]]   = self.atoms_list[mapping[2*i]]
            new_atoms_coords[mapping[2*i+1]] = self.atoms_coords[mapping[2*i]]

        self.atoms_list      = new_atoms_list
        self.atoms_coords    = new_atoms_coords
        self.atoms_coords_au = array(self.atoms_coords) * ANGSTROM_TO_AU

    def export_lus_file(self, directory: str = None, filename: str = "out.lus"):
        """
        Write the grid back to a .lus-like file, closely following the original C implementation.
        Includes molecular preamble (atoms + coordinates).
        """

        # ---- PATH HANDLING ----
        if directory:
            os.makedirs(directory, exist_ok=True)
            filepath = os.path.join(directory, filename)
        else:
            filepath = filename

        npoints = int(self.N_of_Points)

        # ---- TEXT PART (PREAMBLE + GRID HEADER) ----
        with open(filepath, "w", encoding="ascii") as f:
            # ---- MOLECULE PREAMBLE ----
            print(self.num_atoms)
            f.write(f"{self.num_atoms:10d}\n\n")

            for label, coord in zip(self.atoms_list, self.atoms_coords):
                f.write(
                    f" {label:<2s}"
                    f" {coord[0]:14.8f}"
                    f" {coord[1]:14.8f}"
                    f" {coord[2]:14.8f}\n"
                )

            # ---- GRID HEADER ----
            f.write("<GRID>\n")
            f.write(" N_of_MO=1")
            f.write(" N_of_Grids=1")
            f.write(f" N_of_Points={npoints}")
            f.write(f" Block_Size={npoints}")
            f.write(" N_Blocks=1")
            f.write(" Is_cutoff=0")
            f.write(" CutOff=0.0")
            f.write(f" N_P={npoints}\n")

            f.write(" N_INDEX= 0 0 0 0 0 0 0\n")

            f.write(
                f" Net= {int(self.net_points[0])}"
                f" {int(self.net_points[1])}"
                f" {int(self.net_points[2])}\n"
            )

            f.write(
                f" Origin= {self.origin[0]:.15f}"
                f" {self.origin[1]:.15f}"
                f" {self.origin[2]:.15f}\n"
            )

            f.write(
                f" Axis_1= {self.axis[0,0]:.15f}"
                f" {self.axis[0,1]:.15f}"
                f" {self.axis[0,2]:.15f}\n"
            )

            f.write(
                f" Axis_2= {self.axis[1,0]:.15f}"
                f" {self.axis[1,1]:.15f}"
                f" {self.axis[1,2]:.15f}\n"
            )

            f.write(
                f" Axis_3= {self.axis[2,0]:.15f}"
                f" {self.axis[2,1]:.15f}"
                f" {self.axis[2,2]:.15f}\n"
            )

            f.write(f" ORBOFF= {npoints * 8}\n")
            f.write(" GridName=  Density (difference)\n")
            f.write("<DENSITY>\n")

        # ---- BINARY DENSITY PART ----
        with open(filepath, "ab") as f:
            density = asarray(self.density_vals, dtype=float64)
            density.tofile(f)

            f.write(b"\n</DENSITY>\n</GRID>\n")



        










            
            




