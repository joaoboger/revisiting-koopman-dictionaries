"""State-inclusive dictionaries psi_bar(x) = [x, 1, psi_2(x), ..., psi_d(x)] (paper Eq. 9 and Secs. IV B-C).

Every dictionary maps states [B, n] to lifted states [B, N], N = n + d, in float64: the state block first
(read out by B = [I_n 0]), then the constant, then the d - 1 nonlinear features. Fixed dictionaries take
their data-dependent parts (centres, input standardization, POD basis) from the training states in fit().
"""
import itertools

import numpy as np
import torch
import torch.nn as nn
from scipy.cluster.vq import kmeans


class Dictionary(nn.Module):
    """Base class: subclasses define features(x), the d - 1 nonlinear observables."""

    def forward(self, x):
        return torch.cat([x, torch.ones_like(x[:, :1]), self.features(x)], dim=1)

    def fit(self, X):
        """Data-dependent parts from the training states X [M, n] (numpy). Nothing to fit by default."""


# ---------------------------------------------------------------------------- fixed dictionaries


class Standardized(Dictionary):
    """Features computed on z = (x - mean) / std, with mean and std of the training states (std = 0 -> 1).
    Without standardization mean = 0 and std = 1, which leaves x unchanged."""

    def __init__(self, n, standardize):
        super().__init__()
        self.standardize = standardize
        self.register_buffer("mean", torch.zeros(n, dtype=torch.float64))
        self.register_buffer("std", torch.ones(n, dtype=torch.float64))

    def fit_standardization(self, X):
        if self.standardize:
            std = X.std(axis=0)
            self.mean = torch.tensor(X.mean(axis=0))
            self.std = torch.tensor(np.where(std > 0, std, 1.0))
        return (X - self.mean.numpy()) / self.std.numpy()

    def z(self, x):
        return (x - self.mean) / self.std


def sq_dist(z, centers):
    """Squared Euclidean distances [B, k] between inputs [B, m] and centres [k, m]."""
    return ((z[:, None, :] - centers[None, :, :]) ** 2).sum(-1)


def select_centers(Z, k, method):
    """k centres from the (standardized) training states: k-means (scipy, numpy's global RNG) or k distinct
    training states drawn uniformly without replacement."""
    if method == "kmeans":
        return kmeans(Z, k)[0]
    unique = np.unique(Z, axis=0)
    return unique[np.sort(np.random.choice(len(unique), k, replace=False))]


def median_nn_distance(C):
    """Median over centres of the distance to the nearest other centre (h in the Gaussian width)."""
    d = np.linalg.norm(C[:, None] - C[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


class ThinPlateSpline(Standardized):
    """phi_i(x) = r_i^2 log(r_i + eps), r_i = ||z - c_i||, eps = 1e-4."""

    def __init__(self, n, n_features=22, standardize=False, centers="kmeans", eps=1e-4):
        super().__init__(n, standardize)
        self.method, self.eps = centers, eps
        self.register_buffer("centers", torch.zeros(n_features, n, dtype=torch.float64))

    def fit(self, X):
        self.centers = torch.tensor(select_centers(self.fit_standardization(X), len(self.centers), self.method))

    def features(self, x):
        r = torch.sqrt(sq_dist(self.z(x), self.centers))
        return torch.special.xlogy(r ** 2, r + self.eps)


class Gaussian(Standardized):
    """phi_i(x) = exp(-||z - c_i||^2 / (c h)^2), h = median nearest-neighbour distance between centres."""

    def __init__(self, n, n_features=22, standardize=False, width_factor=1.0, centers="kmeans"):
        super().__init__(n, standardize)
        self.method, self.width_factor = centers, width_factor
        self.register_buffer("centers", torch.zeros(n_features, n, dtype=torch.float64))
        self.register_buffer("inv_width2", torch.tensor(1.0, dtype=torch.float64))

    def fit(self, X):
        C = select_centers(self.fit_standardization(X), len(self.centers), self.method)
        self.centers = torch.tensor(C)
        self.inv_width2 = torch.tensor(1.0 / (self.width_factor * median_nn_distance(C)) ** 2)

    def features(self, x):
        return torch.exp(-self.inv_width2 * sq_dist(self.z(x), self.centers))


def hermite_1d(x, degree):
    """Probabilists' Hermite polynomials He_0..He_degree: He_{k+1} = x He_k - k He_{k-1}."""
    He = [torch.ones_like(x), x]
    for k in range(1, degree):
        He.append(x * He[k] - k * He[k - 1])
    return He


class Hermite(Standardized):
    """Products He_{m_1}(z_1) ... He_{m_n}(z_n) over the square truncation 0 <= m_i <= degree, without the
    constant and the n linear terms (already in psi_bar). drop_top removes the products of highest total
    degree (3-D, degree 2: He2 He2 He2, giving N = 26)."""

    def __init__(self, n, degree, standardize=False, drop_top=False):
        super().__init__(n, standardize)
        trivial = {(0,) * n} | {tuple(int(i == j) for j in range(n)) for i in range(n)}
        self.exponents = [m for m in itertools.product(range(degree + 1), repeat=n) if m not in trivial]
        if drop_top:
            top = max(map(sum, self.exponents))
            self.exponents = [m for m in self.exponents if sum(m) < top]
        self.degree = degree

    def fit(self, X):
        self.fit_standardization(X)

    def features(self, x):
        z = self.z(x)
        He = [hermite_1d(z[:, i], self.degree) for i in range(z.shape[1])]
        return torch.stack([torch.prod(torch.stack([He[i][m] for i, m in enumerate(ms)]), 0)
                            for ms in self.exponents], dim=1)


class POD(Standardized):
    """Kuramoto-Sivashinsky dictionaries on the leading POD coefficients a = (x - x_mean) V_r of the training
    states (optionally standardized): kind 'tps' or 'gauss' with n_features k-means centres in a-space, or
    'quadratic', all a_i a_j with i <= j < q plus a_i a_q for the first few i, n_features products in total
    (q = 9: 45 + 5 = 50)."""

    def __init__(self, n, kind, rank, n_features=50, standardize=False, width_factor=1.0, eps=1e-4):
        super().__init__(rank, standardize)
        self.kind, self.width_factor, self.eps = kind, width_factor, eps
        self.register_buffer("x_mean", torch.zeros(n, dtype=torch.float64))
        self.register_buffer("basis", torch.zeros(n, rank, dtype=torch.float64))
        self.register_buffer("centers", torch.zeros(n_features, rank, dtype=torch.float64))
        self.register_buffer("inv_width2", torch.tensor(1.0, dtype=torch.float64))
        if kind == "quadratic":
            q = max(k for k in range(n_features + 2) if k * (k + 1) // 2 <= n_features)
            pairs = [(i, j) for i in range(q) for j in range(i, q)]
            self.pairs = pairs + [(i, q) for i in range(n_features - len(pairs))]

    def fit(self, X):
        self.x_mean = torch.tensor(X.mean(axis=0))
        self.basis = torch.tensor(np.linalg.svd(X - X.mean(axis=0), full_matrices=False)[2][:self.basis.shape[1]].T)
        A = self.fit_standardization((X - X.mean(axis=0)) @ self.basis.numpy())
        if self.kind != "quadratic":
            C = select_centers(A, len(self.centers), "kmeans")
            self.centers = torch.tensor(C)
            self.inv_width2 = torch.tensor(1.0 / (self.width_factor * median_nn_distance(C)) ** 2)

    def features(self, x):
        a = self.z((x - self.x_mean) @ self.basis)
        if self.kind == "quadratic":
            i, j = zip(*self.pairs)
            return a[:, list(i)] * a[:, list(j)]
        d2 = sq_dist(a, self.centers)
        if self.kind == "tps":
            r = torch.sqrt(d2)
            return torch.special.xlogy(r ** 2, r + self.eps)
        return torch.exp(-self.inv_width2 * d2)


# ---------------------------------------------------------------------------- learned dictionaries


ACTIVATIONS = {"tanh": torch.tanh, "silu": nn.functional.silu, "relu": torch.relu}


class MLP(Dictionary):
    """Residual MLP of EDMD with dictionary learning (Li et al. 2017):
    h_0 = W_in x,  h_{l+1} = h_l + sigma(W_l h_l + b_l) (l < depth),  psi(x) = W_out h_depth + b_out."""

    def __init__(self, n, n_features=22, depth=3, width=100, activation="tanh"):
        super().__init__()
        self.input_layer = nn.Linear(n, width, bias=False)
        self.hidden_layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.output_layer = nn.Linear(width, n_features)
        self.activation = ACTIVATIONS[activation]
        self.double()

    def features(self, x):
        h = self.input_layer(x)
        for layer in self.hidden_layers:
            h = h + self.activation(layer(h))
        return self.output_layer(h)


ETA = 1e-4      # scale of the exponentials, recommended by the MixFunn developers


def mixfunn_bank(eta=ETA):
    """The elementary functions of the mixed-function neurons (paper Sec. IV C)."""
    return {
        "sin": torch.sin,
        "cos": torch.cos,
        "exp-": lambda z: torch.exp(-eta * torch.abs(z)),
        "exp+": lambda z: torch.exp(eta * torch.abs(z)),
        "sqrt": lambda z: torch.sqrt(0.01 + torch.relu(z)),
        "log": lambda z: torch.log(0.1 + torch.relu(z)),
        "id": lambda z: z,
        "inv": lambda z: z / (z ** 2 + 1e-4),
    }


BANKS = {"full": list(mixfunn_bank()),
         "reduced": ["sin", "cos", "exp-", "id"],
         "no_exp": ["sin", "cos", "sqrt", "log", "id", "inv"],
         "trig_id": ["sin", "cos", "id"]}


def with_products(x):
    """[x_i, x_i x_j (i < j)]: the quadratic pre-activation inputs of the second-order neurons."""
    i, j = torch.triu_indices(x.shape[1], x.shape[1], offset=1)
    return torch.cat([x, x[:, i] * x[:, j]], dim=1)


class MixFunn(Dictionary):
    """One mixed-function layer (Farias et al. 2025) producing the d - 1 features.

    For feature k and each of the q bank functions f_r, a first-order neuron evaluates f_r(a_kr . x + b_kr).
    With second_order, two more sets of neurons with quadratic pre-activations (inputs [x_i, x_i x_j]) give
    g_kr and g'_kr, and their products g_kr g'_ks (r <= s) are added to the candidates. Feature k is the
    softmax-gated mixture of its candidates, psi_k = sum_c softmax(-p_k / T)_c h_kc, T = 0.5. Functions
    outside `bank` are masked: their gate is zero, also in every product that involves them."""

    def __init__(self, n, n_features=22, bank="full", second_order=True, eta=ETA, temperature=0.5):
        super().__init__()
        self.functions = list(mixfunn_bank(eta).values())
        q, d = len(self.functions), n_features
        self.q, self.d, self.second_order, self.temperature = q, d, second_order, temperature
        self.project1 = nn.Linear(n, q * d)
        if second_order:
            n2 = n + n * (n - 1) // 2
            self.project2_1 = nn.Linear(n2, q * d)
            self.project2_2 = nn.Linear(n2, q * d)
        self.register_buffer("pairs", torch.triu_indices(q, q, offset=0), persistent=False)
        n_candidates = q + (self.pairs.shape[1] if second_order else 0)
        self.gate_logits = nn.Parameter(torch.randn(d, n_candidates) * 0.01)
        mask = torch.tensor([name in BANKS[bank] for name in mixfunn_bank()])
        if second_order:
            mask = torch.cat([mask, mask[self.pairs[0]] & mask[self.pairs[1]]])
        self.register_buffer("mask", mask, persistent=False)
        self.double()

    def bank(self, z):
        """[B, d * q] pre-activations -> [B, d, q], function r applied to slot r."""
        z = z.view(z.shape[0], self.d, self.q)
        return torch.stack([f(z[:, :, r]) for r, f in enumerate(self.functions)], dim=2)

    def features(self, x):
        h = self.bank(self.project1(x))
        if self.second_order:
            x2 = with_products(x)
            g1, g2 = self.bank(self.project2_1(x2)), self.bank(self.project2_2(x2))
            products = g1[:, :, self.pairs[0]] * g2[:, :, self.pairs[1]]
            h = torch.cat([h, products], dim=2)
        logits = (-self.gate_logits / self.temperature).masked_fill(~self.mask, float("-inf"))
        h = torch.where(self.mask, h, torch.zeros((), dtype=h.dtype))
        return torch.sum(torch.softmax(logits, dim=1) * h, dim=2)


# ---------------------------------------------------------------------------- construction from a spec


def build(spec, n):
    """A dictionary from its spec, e.g. {"kind": "gaussian", "width_factor": 4, "standardize": true}."""
    spec = dict(spec)
    kind = spec.pop("kind")
    classes = {"tps": ThinPlateSpline, "gaussian": Gaussian, "hermite": Hermite, "mlp": MLP, "mixfunn": MixFunn}
    if kind.startswith("pod_"):
        return POD(n, kind[4:], **spec)
    return classes[kind](n, **spec)


def n_parameters(dictionary):
    """Trainable parameters (a masked MixFunn function keeps its pre-activation weights, so it still counts)."""
    return sum(p.numel() for p in dictionary.parameters())
