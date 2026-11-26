"""Spectral diagnostics (paper App. C): eigenpairs of K, their ResDMD residuals, and the principal
eigenvalues of K and of the Jacobian of the reprojected surrogate at the known equilibria."""
import numpy as np
import torch
from scipy.integrate import solve_ivp

from kind.koopman import as_tensor


def eigenpairs(K, PX, n):
    """Eigenvalues lambda_j and the eigenfunctions phi_j = w_j^* psi_bar (w_j left eigenvectors of K), as the
    coefficient matrix Xi with phi_j(x) = psi_bar(x)^T Xi[:, j]. Also, on the evaluation states PX:
      s_j       RMS of phi_j (eigenfunctions are compared at unit RMS);
      w_j       contribution to the state prediction, s_j ||B v_j|| (v_j right eigenvectors, w^* v = I);
      constant  index of the eigenfunction most aligned with the constant function (excluded from counts)."""
    lam, Xi = np.linalg.eig(K.T)                     # K^T xi = lambda xi, so xi = conj(w)
    phi = PX @ Xi
    s = np.sqrt(np.mean(np.abs(phi) ** 2, axis=0))
    constant = int(np.argmax(np.abs(phi.mean(axis=0)) / s))
    B = np.zeros((K.shape[0], n))
    B[:n] = np.eye(n)
    Bv = np.linalg.solve(Xi, B)                      # row j = (B v_j)^T
    return dict(lam=lam, Xi=Xi, s=s, w=s * np.linalg.norm(Bv, axis=1), constant=constant,
                cond_V=float(np.linalg.cond(Xi)))


def residuals(PX, PY, lam, Xi):
    """ResDMD residual of every eigenpair on the pairs (PX, PY): RMS(phi_j(y) - lambda_j phi_j(x)) / RMS(phi_j)
    (paper Eq. C1 with phi_j at unit RMS; on a grid with y = F(x) this is E_j of Eq. C2)."""
    px, py = PX @ Xi, PY @ Xi
    return np.sqrt(np.mean(np.abs(py - lam * px) ** 2, axis=0)) / np.sqrt(np.mean(np.abs(px) ** 2, axis=0))


def verified_fractions(eig, res, tau):
    """Fraction of the non-constant eigenpairs with residual < tau, and the same fraction weighted by w_j."""
    keep = np.arange(len(res)) != eig["constant"]
    ok = res[keep] < tau
    w = eig["w"][keep]
    return float(ok.mean()), float(w[ok].sum() / w.sum())


# ---------------------------------------------------------------------------- the reprojected surrogate


def jacobian_fd(f, x, h=1e-6):
    """Central finite differences (the TPS dictionary is not differentiable by autograd at the centres)."""
    return np.stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))], axis=1)


def surrogate_fixed_point(model, x_star, iters=50, tol=1e-12, max_dist=0.5):
    """Fixed point of F_hat near x_star by Newton, and D F_hat there (paper Eq. 26). Falls back to x_star if
    Newton does not converge or wanders off by more than max_dist."""
    def f(x):
        with torch.no_grad():
            return model.surrogate(as_tensor(x)[None])[0].numpy()

    x = np.array(x_star, dtype=float)
    found = False
    for _ in range(iters):
        J, g = jacobian_fd(f, x), f(x) - x
        if not (np.isfinite(J).all() and np.isfinite(g).all()):
            break
        if np.linalg.norm(g) < tol:
            found = True
            break
        x = x - np.linalg.solve(J - np.eye(len(x)), g)
        if np.linalg.norm(x - x_star) > max_dist:
            break
    if not found:
        x = np.array(x_star, dtype=float)
    return x, jacobian_fd(f, x), found


# ---------------------------------------------------------------------------- reference eigenvalues


def duffing_principal(delta, alpha, beta=1.0):
    """Eigenvalue nu = -delta/2 + i sqrt(k - delta^2/4) of the linearization at the stable equilibria,
    k = alpha + 3 beta x*^2 (SW: x* = 0; DW: x* = +-1). The Koopman eigenvalue of the flow map is e^{nu dt}."""
    x_eq = np.sqrt(-alpha / beta) if alpha < 0 else 0.0
    return complex(-delta / 2, np.sqrt(alpha + 3 * beta * x_eq ** 2 - delta ** 2 / 4)), x_eq


def vdp_floquet(mu, rtol=1e-12, atol=1e-12):
    """Period T and Floquet exponent of the Van der Pol limit cycle from the monodromy matrix (variational
    equation over one period). The principal Koopman eigenvalues are i 2 pi / T and the Floquet exponent."""
    f = lambda t, z: [z[1], mu * (1 - z[0] ** 2) * z[1] - z[0]]
    z0 = solve_ivp(f, (0, 200), [2.0, 0.0], rtol=rtol, atol=atol).y[:, -1]
    crossing = lambda t, z: z[1]
    crossing.direction = -1                           # maximum of x
    sol = solve_ivp(f, (0, 40), z0, events=crossing, rtol=rtol, atol=atol)
    T, p0 = sol.t_events[0][-1] - sol.t_events[0][-2], sol.y_events[0][-1]

    def variational(t, z):
        x, v = z[:2]
        J = np.array([[0, 1], [-2 * mu * x * v - 1, mu * (1 - x ** 2)]])
        return np.concatenate([f(t, z[:2]), (J @ z[2:].reshape(2, 2)).ravel()])
    out = solve_ivp(variational, (0, T), np.concatenate([p0, np.eye(2).ravel()]), rtol=rtol, atol=atol)
    multipliers = np.linalg.eigvals(out.y[2:, -1].reshape(2, 2))
    m = multipliers[np.argmax(np.abs(multipliers - 1))]   # the other multiplier is 1
    return T, float(np.log(np.real(m)) / T)


def cycle_eigenvalue(lam, omega_dt):
    """The eigenvalue of K nearest to the limit-cycle eigenvalue e^{i omega dt} in the complex plane, as for the
    principal eigenvalues of App. C; matching the angle alone can pick a spurious eigenvalue of small modulus."""
    return lam[np.argmin(np.abs(lam - np.exp(1j * omega_dt)))]
