"""The seven dynamical systems (paper Sec. IV D, Table II) and how their trajectories are generated."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------- vector fields


def duffing(delta, alpha, beta=1.0):
    """x'' + delta x' + alpha x + beta x^3 = 0."""
    def f(t, s):
        x, v = s
        return [v, -delta * v - alpha * x - beta * x ** 3]
    return f


def van_der_pol(mu):
    """x'' - mu (1 - x^2) x' + x = 0."""
    def f(t, s):
        x, v = s
        return [v, mu * (1 - x ** 2) * v - x]
    return f


def lorenz63(sigma, rho, beta):
    def f(t, s):
        x, y, z = s
        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]
    return f


def rossler(a, b, c):
    def f(t, s):
        x, y, z = s
        return [-y - z, x + a * y, b + z * (x - c)]
    return f


def thomas(b):
    def f(t, s):
        x, y, z = s
        return [np.sin(y) - b * x, np.sin(z) - b * y, np.sin(x) - b * z]
    return f


def integrate(f, x0, dt, n_steps, t_warmup=0.0):
    """Trajectory x(k dt), k = 0..n_steps, with RK45 (rtol 1e-5, atol 1e-7), the settings of the datasets.

    With t_warmup > 0 the state is first integrated for t_warmup time units and that segment is
    discarded, so trajectories of the chaotic attractors start on the attractor."""
    if t_warmup > 0:
        x0 = solve_ivp(f, (0.0, t_warmup), x0, method="RK45", rtol=1e-5, atol=1e-7).y[:, -1].tolist()
    t = np.linspace(0.0, n_steps * dt, n_steps + 1)
    sol = solve_ivp(f, (0.0, t[-1]), x0, t_eval=t, method="RK45", rtol=1e-5, atol=1e-7)
    return sol.y.T


# ---------------------------------------------------------------------------- Kuramoto-Sivashinsky


def kuramoto_sivashinsky(a, b, alpha=16.0, n_grid=50, dt=0.5 / 99, n_steps=99, internal_dt=0.002):
    """u_t + 4 u_zzzz + alpha (u_zz + u u_z) = 0 on z in [0, 2 pi), periodic, u(z, 0) = a sin z + b exp(cos z).

    Fourier pseudospectral in space, ETDRK4 in time (Kassam & Trefethen 2005): the linear part, with
    Fourier multiplier alpha k^2 - 4 k^4, is integrated exactly; the nonlinear term alpha u u_z =
    (alpha / 2) (u^2)_z is explicit. Each output step dt is split into ceil(dt / internal_dt) substeps."""
    z = np.linspace(0.0, 2 * np.pi, n_grid, endpoint=False)
    k = 2 * np.pi * np.fft.fftfreq(n_grid, d=2 * np.pi / n_grid)    # integer wavenumbers
    n_sub = int(np.ceil(dt / internal_dt))
    h = dt / n_sub

    lin = alpha * k ** 2 - 4.0 * k ** 4
    E, E2 = np.exp(h * lin), np.exp(h * lin / 2)
    # ETDRK4 coefficients by contour integrals (M = 16 points), stable where lin is near 0
    r = np.exp(1j * np.pi * (np.arange(1, 17) - 0.5) / 16)
    LR = h * lin[:, None] + r[None, :]
    Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1))
    f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1))
    f3 = h * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1))
    g = -0.5j * alpha * k                       # -alpha u u_z = g * FFT(u^2)

    def nonlinear(v):
        return g * np.fft.fft(np.real(np.fft.ifft(v)) ** 2)

    u0 = a * np.sin(z) + b * np.exp(np.cos(z))
    v = np.fft.fft(u0)
    traj = [u0]
    for _ in range(n_steps):
        for _ in range(n_sub):
            Nv = nonlinear(v)
            sa = E2 * v + Q * Nv
            Na = nonlinear(sa)
            sb = E2 * v + Q * Na
            Nb = nonlinear(sb)
            sc = E2 * sa + Q * (2 * Nb - Nv)
            Nc = nonlinear(sc)
            v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        traj.append(np.real(np.fft.ifft(v)))
    return np.array(traj)


# ---------------------------------------------------------------------------- initial conditions


def uniform_box(*ranges):
    """One coordinate after the other, uniform on [lo, hi]."""
    return lambda rng: np.array([rng.uniform(lo, hi) for lo, hi in ranges])


def box_frame(inner, outer):
    """Uniform on the planar frame inner <= max(|x|, |v|) <= outer (rejection sampling)."""
    def sample(rng):
        while True:
            p = rng.uniform(-outer, outer, size=2)
            if not np.all(np.abs(p) < inner):
                return p
    return sample


def annulus(r_in, r_out):
    """Uniform by area on r_in <= sqrt(x^2 + v^2) <= r_out."""
    def sample(rng):
        theta = rng.uniform(0.0, 2 * np.pi)
        r = np.sqrt(rng.uniform(0.0, 1.0) * (r_out ** 2 - r_in ** 2) + r_in ** 2)
        return np.array([r * np.cos(theta), r * np.sin(theta)])
    return sample


# ---------------------------------------------------------------------------- dataset specifications


@dataclass(frozen=True)
class System:
    """A dataset: n_traj trajectories of n_steps + 1 states, sampled every dt.

    The trajectories are split into train / val / test at the trajectory level (split_seed). Models are
    fitted and selected on the snapshot pairs whose source time lies in [0, t_window], and scored over the
    first `horizon` steps of the rollouts in that window (None: the whole window)."""
    name: str
    dt: float
    n_steps: int
    n_traj: int
    sample_ic: Callable
    simulate: Callable                          # x0 -> trajectory [n_steps + 1, n]
    gen_seed: int
    split_seed: int
    split: tuple = (0.8, 0.1, 0.1)
    t_window: float | None = 2.5
    horizon: int | None = None


def ode_system(f, dt, n_steps, t_warmup=0.0):
    return lambda x0: integrate(f, list(x0), dt, n_steps, t_warmup)


DW = dict(delta=0.5, alpha=-1.0)
SW = dict(delta=0.5, alpha=1.0)
VDP_MU = 1.0
LORENZ = dict(sigma=10.0, rho=28.0, beta=2.6666666666667)   # 8/3 to 13 digits, as in the generated data
ROSSLER = dict(a=0.2, b=0.2, c=5.7)
THOMAS_B = 0.208186

SYSTEMS = {
    "duffing_sw": System("duffing_sw", 0.25, 50, 1250, uniform_box((-2, 2), (-2, 2)),
                         ode_system(duffing(**SW), 0.25, 50), gen_seed=44, split_seed=44),
    "duffing_dw": System("duffing_dw", 0.25, 50, 1250, uniform_box((-2, 2), (-2, 2)),
                         ode_system(duffing(**DW), 0.25, 50), gen_seed=42, split_seed=42),
    "vdp": System("vdp", 0.25, 40, 1250, annulus(0.2, 3.5),
                  ode_system(van_der_pol(VDP_MU), 0.25, 40), gen_seed=10, split_seed=11),
    "lorenz": System("lorenz", 0.05, 400, 1250, uniform_box((-20, 20), (-20, 20), (0, 50)),
                     ode_system(lorenz63(**LORENZ), 0.05, 400, t_warmup=20.0), gen_seed=63, split_seed=63,
                     horizon=22),
    "rossler": System("rossler", 0.05, 1200, 1250, uniform_box((-15, 15), (-15, 15), (0, 30)),
                      ode_system(rossler(**ROSSLER), 0.05, 1200, t_warmup=150.0), gen_seed=57, split_seed=57),
    "thomas": System("thomas", 0.1, 2000, 1250, uniform_box((-2, 4), (-2, 4), (-2, 4)),
                     ode_system(thomas(THOMAS_B), 0.1, 2000, t_warmup=400.0), gen_seed=208, split_seed=208,
                     t_window=5.0),
    "ks": System("ks", 0.5 / 99, 99, 100, uniform_box((0.8, 1.0), (0.5, 1.0)),
                 lambda ab: kuramoto_sivashinsky(*ab), gen_seed=42, split_seed=42,
                 split=(0.7, 0.15, 0.15), t_window=None),
}

# Transient out-of-distribution test sets (planar systems; Table II and App. D); 125 test trajectories each
TRANSIENT = {
    "duffing_sw": System("duffing_sw_transient", 0.25, 70, 1250, box_frame(3.5, 4.5),
                         ode_system(duffing(**SW), 0.25, 70), gen_seed=44, split_seed=43),
    "duffing_dw": System("duffing_dw_transient", 0.25, 70, 1250, box_frame(3.5, 4.5),
                         ode_system(duffing(**DW), 0.25, 70), gen_seed=43, split_seed=43),
    "vdp": System("vdp_transient", 0.25, 70, 1250, annulus(5.5, 6.0),
                  ode_system(van_der_pol(VDP_MU), 0.25, 70), gen_seed=55, split_seed=56),
    "duffing_dw_I": System("duffing_dw_transient_I", 0.25, 70, 1250, box_frame(2.5, 3.0),
                           ode_system(duffing(**DW), 0.25, 70), gen_seed=400, split_seed=400),
    "duffing_dw_II": System("duffing_dw_transient_II", 0.25, 70, 1250, box_frame(3.0, 3.5),
                            ode_system(duffing(**DW), 0.25, 70), gen_seed=401, split_seed=401),
    "duffing_dw_III": System("duffing_dw_transient_III", 0.25, 70, 1250, box_frame(3.5, 4.0),
                             ode_system(duffing(**DW), 0.25, 70), gen_seed=402, split_seed=402),
}
