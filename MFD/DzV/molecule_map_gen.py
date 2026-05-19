from typing import Optional
from .lus_import import *

def build_molecule_string(atoms):
    return "".join(f"{a}0" for a in atoms)

def parse_map(raw_map: str):
    try:
        return [int(x) for x in raw_map.split(",")]
    except ValueError:
        raise ValueError("Invalid character in atom map")
    
def generate_map(mol1_str, mol2_str):
    index = mol2_str.find(mol1_str)
    if index == -1:
        raise RuntimeError(
            "Automatic molecule map detection failed; please provide a manual map")

    atom_offset = index // 2
    size_1      = len(mol1_str) // 2

    return [val for i in range(size_1) for val in (i, i + atom_offset)]

def generate_map_from_grids(start, targ):

    if start.num_atoms > targ.num_atoms:
        raise ValueError("Reference grid has more atoms than target grid")

    mol1_str = "".join(f"{a}0" for a in start.atoms_list)
    mol2_str = "".join(f"{a}0" for a in targ.atoms_list)

    index = mol2_str.find(mol1_str)
    if index == -1:
        raise RuntimeError("Automatic molecule map detection failed; start molecule not found in target molecule")

    atom_offset = index // 2
    size_1      = start.num_atoms

    mapping = []
    for i in range(size_1):
        mapping.extend([i, i + atom_offset])

    return [mapping, atom_offset]


def map_grids(start: LUS_Grid, targ: LUS_Grid, in_map: Optional[str] = None):
    """
    Maps start grids molecules to those of targ grid, mutating the original order of start vi .remap_atoms()
    """

    if start.num_atoms > targ.num_atoms:
        raise ValueError(
            "Reference molecule larger than target molecule; "
            "please interchange their order"
        )

    mol1_str = build_molecule_string(start.atoms_list)
    mol2_str = build_molecule_string(targ.atoms_list)

    if in_map is None:
        mapping = generate_map(mol1_str, mol2_str)
    else:
        mapping = parse_map(in_map)

    if len(mapping) != 2 * start.num_atoms:
        raise ValueError(
            "Atom map must contain exactly 2 x atom_count integers")

    # Apply mapping directly to target grid
    targ.remap_atoms(mapping)