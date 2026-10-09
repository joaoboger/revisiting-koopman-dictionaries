"""Koopman matrix and the two prediction protocols (paper Secs. III and IV A).

Convention (as in the paper): lifted states are column vectors, psi_bar(F(x)) ~ K psi_bar(x), with
psi_bar = [x, 1, psi_2, ..., psi_d] and the state read out by B = [I_n 0]. In code, batches are rows, so a
lifted batch Z [B, N] advances as Z K^T, and the first n rows of K are the state rows used by reprojection.
"""
import numpy as np
import torch

from kind import dictionaries


def ridge_koopman(PX, PY, gamma_rel):
    """K = argmin ||PY - PX K^T||_F^2 + lambda ||K||_F^2 with lambda = gamma_rel tr(G) / N (paper Eq. 27).

    PX, PY: lifted snapshot pairs [M, N]. With G = PX^T PX / M and A = PX^T PY / M, K^T = (G + lambda I)^-1 A,
    solved by Cholesky. The penalty is a sum over rows of K, so every row is an independent ridge regression
    (paper Eq. 20): the state rows of K do not depend on the nonlinear rows."""
    M, N = PX.shape
    G = PX.T @ PX / M
    A = PX.T @ PY / M
    lam = gamma_rel * torch.trace(G) / N
    L, info = torch.linalg.cholesky_ex(G + lam * torch.eye(N, dtype=G.dtype, device=G.device))
    if info != 0:
        raise np.linalg.LinAlgError(f"G + lambda I is not positive definite (gamma_rel = {gamma_rel})")
    return torch.cholesky_solve(A, L).T


class KoopmanModel(torch.nn.Module):
    """A dictionary psi_bar and its Koopman matrix K [N, N]."""

    def __init__(self, dictionary, K, n):
        super().__init__()
        self.dictionary = dictionary
        self.register_buffer("K", K)
        self.n = n

    def lift(self, x):
        return self.dictionary(x)

    def surrogate(self, x):
        """F_hat(x) = B K psi_bar(x) = K_xx x + K_xpsi psi(x) (paper Eq. 14): one reprojected step."""
        return self.lift(x) @ self.K[:self.n].T

    def one_step(self, x):
        """K psi_bar(x), the lifted one-step prediction [B, N]."""
        return self.lift(x) @ self.K.T


def as_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


@torch.no_grad()
def matrix_power(model, x0, steps):
    """x_k = B K^k psi_bar(x0) (paper Eq. 10): lift once, propagate linearly, read out the state rows.
    Returns [B, steps + 1, n] with x0 first."""
    z = model.lift(as_tensor(x0))
    out = [z[:, :model.n]]
    for _ in range(steps):
        z = z @ model.K.T
        out.append(z[:, :model.n])
    return torch.stack(out, dim=1).numpy()


@torch.no_grad()
def reprojection(model, x0, steps):
    """x_{k+1} = F_hat(x_k) (paper Eq. 15): read out the state and lift it again at every step."""
    x = as_tensor(x0)
    out = [x]
    for _ in range(steps):
        x = model.surrogate(x)
        out.append(x)
    return torch.stack(out, dim=1).numpy()


PROTOCOLS = {"matrix_power": matrix_power, "reprojection": reprojection}


def rollout(model, x0, steps, protocol):
    return PROTOCOLS[protocol](model, x0, steps)


# ---------------------------------------------------------------------------- saving and loading


def save(path, model, spec, **info):
    """Spec (to rebuild the dictionary), its parameters and buffers, K, and free-form info."""
    torch.save({"spec": spec, "n": model.n, "state": model.dictionary.state_dict(), "K": model.K, "info": info},
               path)


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    dictionary = dictionaries.build(ckpt["spec"], ckpt["n"])
    dictionary.load_state_dict(ckpt["state"])
    dictionary.eval()
    return KoopmanModel(dictionary, ckpt["K"], ckpt["n"]), ckpt
