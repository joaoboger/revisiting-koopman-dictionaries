"""Bookkeeping: the selected configurations (configs/selected.csv) and where their trained models live."""
import json
from pathlib import Path

import pandas as pd

from kind import koopman, train

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "configs" / "selected.csv"
FIXED = ("Gaussian", "TPS", "Hermite", "POD-Gaussian", "POD-TPS", "POD-quadratic")
LEARNED = ("MLP", "MixFunn")


def selected():
    """One row per system, dictionary and protocol: the configuration selected on validation data."""
    return pd.read_csv(SELECTED)


def jobs(rows):
    """Distinct (row, seed) trainings: a configuration selected for both protocols is trained once."""
    rows = rows.drop_duplicates(["system", "config"])
    return [(r, seed) for r in rows.to_dict("records") for seed in range(int(r["n_seeds"]))]


def model_path(models_dir, system, config, seed):
    return Path(models_dir) / system / f"{config}_s{seed}.pt"


def fit_row(row, X, Y, Xval, Yval, seed, **overrides):
    """Fit one configuration of configs/selected.csv (training settings of the learned ones included)."""
    spec = json.loads(row["spec"])
    training = {}
    if spec["kind"] in train.LEARNED:
        training = dict(lr=float(row["lr"]), betas=json.loads(row["betas"]))
    training.update(overrides)
    return train.fit(spec, X, Y, Xval, Yval, float(row["gamma_rel"]), seed, **training)


def load_models(models_dir, row):
    """The trained models of a selected configuration, one per seed."""
    return [koopman.load(model_path(models_dir, row["system"], row["config"], s))[0] for s in range(int(row["n_seeds"]))]
