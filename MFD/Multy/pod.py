from numpy import cumsum, sum, searchsorted
from numpy.linalg import svd
from scipy.ndimage import zoom


def compute_pod(X, tol=1e-2, n_components=None):
    U, sigma, _ = svd(X, full_matrices=False)

    if n_components is not None:
        n_pod = int(n_components)
    else:
        energy = cumsum(sigma ** 2) / sum(sigma ** 2)
        n_pod = int(searchsorted(energy, 1.0 - tol ** 2)) + 1

    return U[:, :n_pod], sigma, n_pod


def pod_project(U_tilde, X):
    return U_tilde.T @ X


def pod_reconstruct(U_tilde, X_coef):
    return U_tilde @ X_coef


def lift_lf_to_hf(X_lf, N_lf, N_hf, method="linear"):
    order       = 1 if method == "linear" else 0
    factor      = N_hf / N_lf
    n_snapshots = X_lf.shape[1]

    X_3d     = X_lf.reshape(N_lf, N_lf, n_snapshots)
    X_zoomed = zoom(X_3d, (factor, factor, 1), order=order)

    return X_zoomed.reshape(N_hf * N_hf, n_snapshots)
