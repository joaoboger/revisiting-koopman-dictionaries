"""The weak-statistics estimators of EXP-kind-019 on processes whose correlation functions are known."""
import numpy as np

from kind import metrics


def test_conditional_mean_gives_ar1_correlation_while_its_pathwise_error_saturates():
    # AR(1) x' = a x + noise, stationary variance 1: E[x_k | x_0] = a^k x_0, so C(k) = a^k exactly
    a, L, B = 0.9, 60, 50_000
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=(B, 1))
    pred = a ** np.arange(L + 1)[None, :, None] * x0[:, None]
    C = metrics.lagged_corr(pred, x0, x0.mean(axis=0))
    assert np.allclose(C[:, 0], a ** np.arange(L + 1), atol=0.02)
    # the same predictor tends to the mean pathwise: its error tends to the mean predictor's (sqrt(1 - a^2k) -> 1)
    truth = [x0]
    for _ in range(L):
        truth.append(a * truth[-1] + np.sqrt(1 - a ** 2) * rng.normal(size=(B, 1)))
    err = np.sqrt(np.mean((pred - np.stack(truth, axis=1)) ** 2, axis=0))[:, 0]
    assert abs(err[-1] - 1) < 0.02 and abs(err[10] - np.sqrt(1 - a ** 20)) < 0.02


def test_spectrum_peaks_at_the_oscillation_frequency():
    L, k0 = 256, 20                                     # cos with 20 periods over 2L samples
    C = np.cos(2 * np.pi * k0 * np.arange(L + 1) / (2 * L))[:, None]
    S = metrics.corr_spectrum(C)
    assert S[:, 0].argmax() == k0 and np.isclose(S.sum(), 1)
    assert metrics.tv_distance(S, S) == 0


def test_time_autocov_of_a_sine():
    t = np.arange(4000)
    x = np.sin(2 * np.pi * t / 50)[None, :, None]
    ac = metrics.time_autocov(x, 100)
    assert np.allclose(ac[:, 0], 0.5 * np.cos(2 * np.pi * np.arange(101) / 50), atol=0.02)
