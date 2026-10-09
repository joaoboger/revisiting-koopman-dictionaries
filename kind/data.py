"""Datasets: trajectories, trajectory-level splits, time windows, snapshot pairs and holdout regions."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from kind.systems import SYSTEMS, TRANSIENT, System

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def generate(system: System):
    """All trajectories of a dataset, [n_traj, n_steps + 1, n]. Initial conditions are drawn in order from
    numpy's default_rng(gen_seed)."""
    rng = np.random.default_rng(system.gen_seed)
    ics = [system.sample_ic(rng) for _ in range(system.n_traj)]
    return np.stack([system.simulate(x0) for x0 in ics])


def split_indices(n_traj, fractions, seed):
    """Trajectory indices of train, val, test: test first, then val out of the rest (sklearn, shuffled)."""
    train, val, test = fractions
    rest, test_idx = train_test_split(np.arange(n_traj), test_size=test, random_state=seed, shuffle=True)
    train_idx, val_idx = train_test_split(rest, test_size=val / (train + val), random_state=seed, shuffle=True)
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def path(name):
    return DATA_DIR / f"{name}.npz"


def save(name, trajectories, dt):
    DATA_DIR.mkdir(exist_ok=True)
    np.savez_compressed(path(name), x=trajectories, dt=dt)


@dataclass
class Dataset:
    """Trajectories of one split, [n_traj, n_steps + 1, n], in the order of the split."""
    x: np.ndarray
    dt: float

    def pairs(self):
        """Snapshot pairs (x_k, x_{k+1}) of every trajectory, trajectory-major: X, Y of shape [M, n]."""
        n = self.x.shape[-1]
        return self.x[:, :-1].reshape(-1, n), self.x[:, 1:].reshape(-1, n)


def n_window_steps(system: System):
    """Number of snapshot pairs per trajectory whose source time lies in [0, t_window]."""
    if system.t_window is None:
        return system.n_steps
    return int(np.floor(system.t_window / system.dt + 1e-9)) + 1


def load(name, split, window=True, system=None):
    """One split of a dataset. With window=True the trajectories are cut to the pairs of the training window
    (Lorenz-63: 51 pairs, the selection horizon of 22 steps is applied when scoring)."""
    system = system or SYSTEMS.get(name) or TRANSIENT[name]
    z = np.load(path(system.name))
    idx = split_indices(system.n_traj, system.split, system.split_seed)[split]
    x = z["x"][idx]
    if window:
        x = x[:, :n_window_steps(system) + 1]
    return Dataset(x, float(z["dt"]))


# ---------------------------------------------------------------------------- holdout regions (Table III)


def in_box(states, x, v):
    return (states[..., 0] >= x[0]) & (states[..., 0] <= x[1]) & (states[..., 1] >= v[0]) & (states[..., 1] <= v[1])


def in_annulus(states, r_in, r_out):
    r = np.hypot(states[..., 0], states[..., 1])
    return (r >= r_in) & (r <= r_out)


@dataclass(frozen=True)
class Holdout:
    """A region removed from the train and val pairs of a planar dataset (source or target inside it)."""
    name: str
    system: str
    split_seed: int
    region: object                              # states [..., 2] -> bool

    def keep(self, X, Y):
        return ~(self.region(X) | self.region(Y))


HOLDOUTS = {
    "dw_x1": Holdout("dw_x1", "duffing_dw", 402, lambda s: in_box(s, (0.7, 1.3), (-0.3, 0.3))),
    "dw_both": Holdout("dw_both", "duffing_dw", 402, lambda s: in_box(s, (0.7, 1.3), (-0.3, 0.3))
                       | in_box(s, (-1.3, -0.7), (-0.3, 0.3))),
    "dw_saddle": Holdout("dw_saddle", "duffing_dw", 402, lambda s: in_box(s, (-0.3, 0.3), (-0.5, 0.5))),
    "dw_xneg1": Holdout("dw_xneg1", "duffing_dw", 402, lambda s: in_box(s, (-1.3, -0.7), (-0.3, 0.3))),
    "sw_attractor": Holdout("sw_attractor", "duffing_sw", 44, lambda s: in_box(s, (-0.15, 0.15), (-0.15, 0.15))),
    "sw_attractor_large": Holdout("sw_attractor_large", "duffing_sw", 44,
                                  lambda s: in_box(s, (-0.3, 0.3), (-0.3, 0.3))),
    "sw_shell": Holdout("sw_shell", "duffing_sw", 44, lambda s: in_annulus(s, 0.8, 1.2)),
    "vdp_arc": Holdout("vdp_arc", "vdp", 11, lambda s: in_box(s, (1.3, 10.0), (-1.0, 1.0))),
    "vdp_interior": Holdout("vdp_interior", "vdp", 11, lambda s: in_annulus(s, 0.0, 1.5)),
}

# The no-hole controls: the same trajectories and split seed, nothing removed
CONTROLS = {"duffing_dw": 402, "duffing_sw": 44, "vdp": 11}


def whole_trajectories(system, split, split_seed):
    """One split of a planar dataset under another split seed, over the whole generated time span."""
    s = SYSTEMS[system]
    z = np.load(path(s.name))
    return Dataset(z["x"][split_indices(s.n_traj, s.split, split_seed)[split]], float(z["dt"]))


def holdout_pairs(system, split, split_seed, holdout=None):
    """Snapshot pairs (X, Y) of the whole trajectories, without those that touch the holdout region."""
    X, Y = whole_trajectories(system, split, split_seed).pairs()
    if holdout is None:
        return X, Y
    keep = holdout.keep(X, Y)
    return X[keep], Y[keep]
