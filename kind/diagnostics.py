"""One-step diagnostics of a fitted model (paper Secs. III D and IV G, App. E): the one-step state error,
the centred closure residual of the nonlinear observables, effective rank and conditioning."""
import numpy as np
import torch

from kind.koopman import KoopmanModel, as_tensor


def lift(model, X):
    with torch.no_grad():
        return model.lift(as_tensor(X)).numpy()


def one_step_error(model, X, Y, sigma):
    """sqrt(mean_m ||F_hat(x_m) - y_m||^2) / sigma: the state rows of the closure residual."""
    pred = lift(model, X) @ model.K[:model.n].numpy().T
    return float(np.sqrt(np.mean(np.sum((pred - Y) ** 2, axis=1))) / sigma)


def centred_closure(model, X, Y):
    """||Psi_Y - K_psi. Psi_X||_F / ||Psi_Y - mean||_F over the nonlinear observables, without the constant
    (paper Eq. 25), with the model's own lower block row K_psi. (undefined, nan, if all are constant)."""
    PX, PY = lift(model, X), lift(model, Y)
    nl = slice(model.n + 1, None)
    R = PY[:, nl] - PX @ model.K[nl].numpy().T
    centred = PY[:, nl] - PY[:, nl].mean(axis=0)
    return float(np.linalg.norm(R) / np.linalg.norm(centred)) if np.linalg.norm(centred) > 0 else np.nan


def effective_rank(F):
    """exp(entropy of the normalized singular values) of the features F [M, k], each scaled to unit norm
    (Roy & Vetterli 2007)."""
    F = F / np.maximum(np.linalg.norm(F, axis=0, keepdims=True), 1e-300)
    s = np.linalg.svd(F, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def redundancy(model, X):
    """Effective rank of the nonlinear features and the condition number of the correlation-normalized Gram
    matrix of psi_bar, on the training states."""
    PX = lift(model, X)
    G = PX.T @ PX / len(PX)
    d = np.sqrt(np.diag(G))
    return dict(erank=effective_rank(PX[:, model.n + 1:]), cond_G=float(np.linalg.cond(G / np.outer(d, d))))


def without_lower_block(model):
    """The same dictionary with the rows of K of the constant and nonlinear observables set to zero
    (K_psi. = 0): reprojection must be unchanged, matrix power not (paper Sec. V B)."""
    K0 = model.K.clone()
    K0[model.n:] = 0.0
    return KoopmanModel(model.dictionary, K0, model.n)
