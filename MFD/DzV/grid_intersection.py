from numpy.linalg import norm
from numpy import array, dot, ones_like, vstack, hstack
from .lus_import import *


def creat_grid_verticies(grid: LUS_Grid):
    """ Create the 8 verticies of the grid box """
    o  = grid.origin
    a1 = grid.axis[0]
    a2 = grid.axis[1]
    a3 = grid.axis[2]

    v0 = o
    v1 = o + a1
    v2 = o + a2
    v3 = o + a3
    v4 = o + a1 + a2
    v5 = o + a1 + a3
    v6 = o + a2 + a3
    v7 = o + a1 + a2 + a3

    return array([v0, v1, v2, v3, v4, v5, v6, v7])

def create_planes_from_grid(grid):

    o = grid.origin
    a1, a2, a3 = grid.axis

    # Normalize axis directions
    n1 = a1 / norm(a1)
    n2 = a2 / norm(a2)
    n3 = a3 / norm(a3)

    normals = array([
        +n1, -n1,
        +n2, -n2,
        +n3, -n3
    ])

    offsets = array([
        dot(+n1, o + a1),
        dot(-n1, o),
        dot(+n2, o + a2),
        dot(-n2, o),
        dot(+n3, o + a3),
        dot(-n3, o),
    ])

    return normals, offsets

def intersect_box_planes(grid1, grid2):
    n1, d1 = create_planes_from_grid(grid1)
    n2, d2 = create_planes_from_grid(grid2)
    return vstack([n1, n2]), hstack([d1, d2])

def create_points_inside_planes_mesh(X, Y, Z, normals, offsets):
    mask = ones_like(X, dtype=bool)

    for n, d in zip(normals, offsets):
        mask &= (n[0] * X + n[1] * Y + n[2] * Z) <= d
        if not mask.any():
            break

    return mask

def create_intersection_mask(start: LUS_Grid, targ: LUS_Grid):
    normals, offsets = intersect_box_planes(start, targ)

    X = targ.real_x_coords
    Y = targ.real_y_coords
    Z = targ.real_z_coords

    return create_points_inside_planes_mesh(X, Y, Z, normals, offsets)