"""The statements of paper Sec. III, checked numerically on small random models."""
import numpy as np
import pytest
import torch

from kind import diagnostics, dictionaries, koopman, systems
from kind.koopman import KoopmanModel, as_tensor, ridge_koopman


@pytest.fixture(scope="module")
def duffing_pairs():
    rng = np.random.default_rng(0)
    x0 = rng.uniform(-2, 2, size=(60, 2))
    traj = np.stack([systems.integrate(systems.duffing(**systems.DW), list(x), 0.25, 10) for x in x0])
    return traj[:, :-1].reshape(-1, 2), traj[:, 1:].reshape(-1, 2)


@pytest.fixture(scope="module")
def model(duffing_pairs):
    X, Y = duffing_pairs
    torch.manual_seed(0)
    d = dictionaries.MLP(2, n_features=8, depth=2, width=16)
    with torch.no_grad():
        K = ridge_koopman(d(as_tensor(X)), d(as_tensor(Y)), 1e-6)
    return KoopmanModel(d, K, 2)


def test_protocols_agree_at_first_step(model, duffing_pairs):
    x0 = duffing_pairs[0][:20]
    mp, rp = koopman.matrix_power(model, x0, 1), koopman.reprojection(model, x0, 1)
    assert np.allclose(mp, rp, rtol=0, atol=1e-12)


def test_protocol_divergence(model, duffing_pairs):
    """Eq. 18: x_lin_k - x_cp_k = sum_{j=0}^{k-2} B K^{k-1-j} r(x_cp_j), r(x) = K psi_bar(x) - psi_bar(F_hat(x))."""
    x0, k = duffing_pairs[0][:20], 6
    mp, rp = koopman.matrix_power(model, x0, k), koopman.reprojection(model, x0, k)
    K = model.K.numpy()
    with torch.no_grad():
        r = [(model.one_step(as_tensor(rp[:, j])) - model.lift(model.surrogate(as_tensor(rp[:, j])))).numpy()
             for j in range(k)]
    predicted = sum(r[j] @ np.linalg.matrix_power(K, k - 1 - j).T for j in range(k - 1))[:, :2]
    assert np.allclose(mp[:, k] - rp[:, k], predicted, atol=1e-8)
    assert np.allclose(np.stack(r)[..., :2], 0, atol=1e-12)                 # B r = 0


def test_state_rows_are_a_separate_regression(model, duffing_pairs):
    """Eq. 20-21: the state rows of the ridge K are the ridge regression of Y on psi_bar(X) alone."""
    X, Y = duffing_pairs
    with torch.no_grad():
        PX = model.lift(as_tensor(X))
    gamma = 1e-6
    G = PX.T @ PX / len(X)
    lam = gamma * torch.trace(G) / G.shape[0]
    C = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype), PX.T @ as_tensor(Y) / len(X)).T
    with torch.no_grad():
        K = ridge_koopman(PX, model.lift(as_tensor(Y)), gamma)
    assert torch.allclose(K[:2], C, rtol=1e-8, atol=1e-10)


def test_lower_block_ablation(model, duffing_pairs):
    """Reprojection uses only the state rows of K: zeroing the others leaves it unchanged."""
    x0 = duffing_pairs[0][:20]
    ablated = diagnostics.without_lower_block(model)
    assert np.array_equal(koopman.reprojection(model, x0, 8), koopman.reprojection(ablated, x0, 8))
    assert not np.allclose(koopman.matrix_power(model, x0, 8), koopman.matrix_power(ablated, x0, 8))


class Quadratic(dictionaries.Dictionary):
    def features(self, x):
        return torch.stack([x[:, 0] ** 2, x[:, 0] * x[:, 1], x[:, 1] ** 2], dim=1)


def test_exact_closure_makes_both_protocols_exact():
    """For linear dynamics, [x, 1, x1^2, x1 x2, x2^2] spans an invariant subspace: both protocols are exact."""
    A = np.array([[0.9, 0.2], [-0.1, 0.8]])
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    d = Quadratic()
    with torch.no_grad():
        K = ridge_koopman(d(as_tensor(X)), d(as_tensor(X @ A.T)), 0.0)
    m = KoopmanModel(d, K, 2)
    x0 = rng.normal(size=(5, 2))
    true = np.stack([x0 @ np.linalg.matrix_power(A, k).T for k in range(11)], axis=1)
    for p in koopman.PROTOCOLS:
        assert np.allclose(koopman.rollout(m, x0, 10, p), true, atol=1e-9)
