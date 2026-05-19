from numpy.linalg import svd, det
from numpy import dot, array, eye, sign
from .lus_import import LUS_Grid
from .constants import *

def kabsch_transform(start, targ):

    start_centroid  = start.mean(axis=0)
    target_centroid = targ.mean(axis=0)

    # print("centroids:", start_centroid, target_centroid)

    start_centered  = start - start_centroid
    target_centered = targ - target_centroid

    H = start_centered.T @ target_centered

    U, S, Vt = svd(H)

    d = sign(det(Vt.T @ U.T))
    D = eye(start.shape[1])
    D[-1, -1] = d

    R = Vt.T @ D @ U.T
    t = target_centroid - R @ start_centroid

    return R, t

def apply_kabsch_to_vec(vec, R, t):
    return (R @ vec) + t


def apply_kabsch_to_grid(grid: LUS_Grid, R, t):

    for i in range(grid.num_atoms):
        grid.atoms_coords[i]    = apply_kabsch_to_vec(grid.atoms_coords[i], R, t/ANGSTROM_TO_AU)
        grid.atoms_coords_au[i] = apply_kabsch_to_vec(grid.atoms_coords_au[i], R, t)
        
    for i in range(3):
        grid.axis[i]        = R @ grid.axis[i]
        grid.normal_axis[i] = R @ grid.normal_axis[i]

    grid.origin = apply_kabsch_to_vec(grid.origin, R, t)
    grid.construct_realspace_coords()

    