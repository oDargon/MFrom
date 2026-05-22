from numpy import linspace, meshgrid, sqrt, tanh, cos, arctan2, pi, real, zeros, sin
from numpy.fft import fft2, ifft2, fftfreq


def solve_react_diffu(mu, N=100, L=10, d=0.05, dt=0.05, T=80):
    x       = linspace(-L, L, N, endpoint=False)
    XX, YY  = meshgrid(x, x)
    k       = fftfreq(N, d=2*L/N) * 2 * pi
    KX, KY  = meshgrid(k, k)
    K2      = KX**2 + KY**2

    def laplacian(f):
        return real(ifft2(-K2 * fft2(f)))

    def rhs(u, v):
        r2 = u**2 + v**2
        return (1-r2)*u + mu*r2*v + d*laplacian(u), -mu*r2*u + (1-r2)*v + d*laplacian(v)

    def rk4_step(u, v):
        k1u, k1v = rhs(u,           v          )
        k2u, k2v = rhs(u+dt/2*k1u, v+dt/2*k1v)
        k3u, k3v = rhs(u+dt/2*k2u, v+dt/2*k2v)
        k4u, k4v = rhs(u+dt*k3u,   v+dt*k3v  )
        return u + dt/6*(k1u+2*k2u+2*k3u+k4u), v + dt/6*(k1v+2*k2v+2*k3v+k4v)

    r, theta = sqrt(XX**2 + YY**2), arctan2(YY, XX)
    u = tanh(r) * cos(theta - r)
    v = tanh(r) * sin(theta - r)

    n_steps   = int(T / dt)
    snapshots = zeros((N*N, n_steps))
    milestone = n_steps // 10

    print(f"solve_react_diffu | mu={mu}, N={N}, L={L}")
    for i in range(n_steps):
        u, v            = rk4_step(u, v)
        snapshots[:, i] = u.ravel()
        if (i + 1) % milestone == 0:
            print(f"  {(i + 1) * 100 // n_steps}%")

    return snapshots
