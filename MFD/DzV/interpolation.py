from .lus_import import *
from .kabsch_algo import *
from .grid_intersection import *
from .molecule_map_gen import *
from numpy import array, column_stack, floor, clip, reshape, zeros_like, asarray
from scipy.ndimage import map_coordinates


def world_to_grid_transform_gen(grid: LUS_Grid):
    o = grid.origin

    a1 = grid.normal_axis[0]/dot(grid.normal_axis[0],grid.normal_axis[0])
    a2 = grid.normal_axis[1]/dot(grid.normal_axis[1],grid.normal_axis[1])
    a3 = grid.normal_axis[2]/dot(grid.normal_axis[2],grid.normal_axis[2])

    def transform(points):
        rel = points - o
        i = rel @ a1
        j = rel @ a2
        k = rel @ a3
        return column_stack((i, j, k))

    return transform

def trilinear_interpolate(density, ijk):
    """
    density : (nx, ny, nz) array
    ijk     : (N, 3) fractional indices
    returns : (N,) interpolated values
    """

    i, j, k = ijk.T

    # Base indices
    i0 = floor(i).astype(int)
    j0 = floor(j).astype(int)
    k0 = floor(k).astype(int)

    i1 = i0 + 1
    j1 = j0 + 1
    k1 = k0 + 1

    nx, ny, nz = density.shape

    # Clamp to valid range
    i0 = clip(i0, 0, nx - 1)
    i1 = clip(i1, 0, nx - 1)
    j0 = clip(j0, 0, ny - 1)
    j1 = clip(j1, 0, ny - 1)
    k0 = clip(k0, 0, nz - 1)
    k1 = clip(k1, 0, nz - 1)

    # Fractional part
    di = i - i0
    dj = j - j0
    dk = k - k0

    # Corner samples
    c000 = density[i0, j0, k0]
    c100 = density[i1, j0, k0]
    c010 = density[i0, j1, k0]
    c110 = density[i1, j1, k0]
    c001 = density[i0, j0, k1]
    c101 = density[i1, j0, k1]
    c011 = density[i0, j1, k1]
    c111 = density[i1, j1, k1]

    # Interpolate
    c00 = c000 * (1 - di) + c100 * di
    c10 = c010 * (1 - di) + c110 * di
    c01 = c001 * (1 - di) + c101 * di
    c11 = c011 * (1 - di) + c111 * di

    c0 = c00 * (1 - dj) + c10 * dj
    c1 = c01 * (1 - dj) + c11 * dj

    return c0 * (1 - dk) + c1 * dk

def tricubic_interpolate(density, ijk):
    """
    density : (nx, ny, nz) array
    ijk     : (N, 3) fractional indices
    returns : (N,) interpolated values
    """

    nx, ny, nz = density.shape
    i, j, k = ijk.T

    i0 = floor(i).astype(int)
    j0 = floor(j).astype(int)
    k0 = floor(k).astype(int)

    di = i - i0
    dj = j - j0
    dk = k - k0

    def cubic_weights(t):
        t = abs(t)
        w = zeros_like(t)
        m1 = t <= 1
        m2 = (t > 1) & (t < 2)
        w[m1] = 1.5*t[m1]**3 - 2.5*t[m1]**2 + 1
        w[m2] = -0.5*t[m2]**3 + 2.5*t[m2]**2 - 4*t[m2] + 2
        return w

    wi = array([cubic_weights(di - n) for n in (-1, 0, 1, 2)])
    wj = array([cubic_weights(dj - n) for n in (-1, 0, 1, 2)])
    wk = array([cubic_weights(dk - n) for n in (-1, 0, 1, 2)])

    result = zeros_like(di)

    for a in range(4):
        ia = clip(i0 + a - 1, 0, nx - 1)
        for b in range(4):
            jb = clip(j0 + b - 1, 0, ny - 1)
            for c in range(4):
                kc = clip(k0 + c - 1, 0, nz - 1)
                result += (
                    wi[a] * wj[b] * wk[c] *
                    density[ia, jb, kc]
                )

    return result


def tricubic_bspline_interpolate(density, ijk, mode='nearest'):
    """
    density : (nx, ny, nz) array
    ijk     : (N, 3) fractional indices
    mode    : boundary handling ('nearest', 'mirror', 'wrap', ...)
    returns : (N,) interpolated values

    Uses cubic B-spline interpolation (order=3).
    """

    # map_coordinates expects coords with shape (ndim, N)
    coords = asarray(ijk, dtype=float).T

    return map_coordinates(
        density,
        coords,
        order=3,        # cubic B-spline
        mode=mode,
        prefilter=True # important: enables spline prefiltering
    )



def process_grids(mat, targ, rho_factor=-1.0, atom_map=None, interpolation="trilinear", mutate_mat=False, nonlinear=False):
    """
    Combine densities from `mat` into `targ` under rigid alignment.
    `targ` is never mutated; the result is written into a copy.
    """
    # --- Mutability control ---
    mat_work = mat if mutate_mat else mat.copy()
    result   = targ.copy()

    # --- Optional atom remapping ---
    offset = 0
    if atom_map is None:
        atom_map, offset = generate_map_from_grids(mat_work, result)
    mat_work.remap_atoms(atom_map)
    

    # --- Alignment (mutates mat_work) ---
    R, t = kabsch_transform(mat_work.atoms_coords_au, result.atoms_coords_au[offset:mat_work.num_atoms])
    apply_kabsch_to_grid(mat_work, R, t)

    # --- Intersection mask ---
    mask = create_intersection_mask(mat_work, result)

    # --- Prepare densities ---
    nx, ny, nz = mat_work.net_points
    mat_density_3d = mat_work.density_vals.reshape((nx, ny, nz), order="C")

    tnx, tny, tnz = result.net_points
    result_density_3d = result.density_vals.reshape((tnx, tny, tnz), order="C")

    # --- World → mat grid transform ---
    world_to_mat = world_to_grid_transform_gen(mat_work)

    points = column_stack((
        result.real_x_coords[mask],
        result.real_y_coords[mask],
        result.real_z_coords[mask]
    ))

    ijk = world_to_mat(points)

    # --- Interpolation ---
    if interpolation == "trilinear":
        rho = trilinear_interpolate(mat_density_3d, ijk)
    elif interpolation == "tricubic":
        rho = tricubic_interpolate(mat_density_3d, ijk)
    elif interpolation == "bspline":
        rho = tricubic_bspline_interpolate(mat_density_3d, ijk)
    else:
        raise NotImplementedError(f"Interpolation '{interpolation}' not supported")

    # --- Density combination ---
    result_density_3d[mask] += rho_factor * rho

    result.density_vals = result_density_3d.ravel(order="C")
    result.orbital_vals[-1] = result.density_vals

    return result
