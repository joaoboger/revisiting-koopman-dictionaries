"""Dictionary sizes and parameter counts as stated in the paper (Sec. IV, Tables XXI-XXII)."""
import numpy as np
import pytest
import torch

from kind import dictionaries
from kind.koopman import as_tensor

X2, X3, X50 = (np.random.default_rng(0).normal(size=(300, n)) for n in (2, 3, 50))


@pytest.mark.parametrize("spec, X, N", [
    (dict(kind="hermite", degree=4), X2, 25),
    (dict(kind="hermite", degree=2, drop_top=True), X3, 26),
    (dict(kind="gaussian", width_factor=2.0), X2, 25),
    (dict(kind="tps"), X3, 26),
    (dict(kind="pod_quadratic", rank=10), X50, 101),
    (dict(kind="pod_gauss", rank=4, width_factor=1.0), X50, 101),
    (dict(kind="mlp"), X2, 25),
    (dict(kind="mixfunn"), X3, 26),
])
def test_lifted_dimension_and_layout(spec, X, N):
    if spec["kind"].startswith("pod"):
        spec = dict(spec, n_features=50)
    np.random.seed(0)
    d = dictionaries.build(spec, X.shape[1])
    d.fit(X)
    with torch.no_grad():
        Z = d(as_tensor(X))
    n = X.shape[1]
    assert Z.shape == (len(X), N)
    assert torch.equal(Z[:, :n], as_tensor(X)) and torch.all(Z[:, n] == 1)


@pytest.mark.parametrize("n, n_features, bank, second_order, count", [
    (2, 22, "full", True, 2904), (2, 22, "full", False, 704), (2, 22, "reduced", True, 2904),
    (3, 22, "full", True, 4136), (3, 22, "reduced", False, 880), (50, 50, "reduced", False, 20800)])
def test_mixfunn_parameters(n, n_features, bank, second_order, count):
    d = dictionaries.MixFunn(n, n_features, bank=bank, second_order=second_order)
    assert dictionaries.n_parameters(d) == count


def test_masked_functions_do_not_contribute():
    """With the reduced bank, changing the weights of sqrt/log/inv/exp+ leaves the features unchanged."""
    torch.manual_seed(0)
    d = dictionaries.MixFunn(2, 22, bank="reduced", second_order=True)
    x = as_tensor(X2)
    with torch.no_grad():
        before = d.features(x)
        w = d.project1.weight.view(22, 8, 2)
        w[:, 3:6] += 1.0                                   # exp+, sqrt, log
        after = d.features(x)
    assert torch.equal(before, after)
