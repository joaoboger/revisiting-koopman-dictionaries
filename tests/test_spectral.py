"""The eigenvalue of K reported for the Van der Pol limit cycle (paper Sec. V C)."""
import numpy as np
import pytest

from kind.spectral import cycle_eigenvalue


def test_cycle_eigenvalue_is_nearest_to_the_unit_circle_target():
    # MLP seed 1 of the paper's selection: a spurious near-zero eigenvalue at almost the exact angle and the
    # cycle eigenvalue just off it; the angle-only pick reported |lambda| = 0.021 instead of 1.004.
    w = 0.2357
    lam = np.array([1.0, 0.021 * np.exp(1j * 0.235), 0.021 * np.exp(-1j * 0.235),
                    1.004 * np.exp(1j * 0.230), 1.004 * np.exp(-1j * 0.230), 0.5])
    assert abs(cycle_eigenvalue(lam, w)) == pytest.approx(1.004)
