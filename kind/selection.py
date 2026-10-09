"""Validation-only selection, separately for each protocol (paper Sec. IV F).

Input: one row per trained (system, dictionary, config, seed) with its validation RMSE under both protocols
over the selection horizon, max |eigenvalue| of K (mu_max), and whether reprojected rollouts from every
validation initial condition stay bounded over the whole trajectory (`bounded`)."""
import numpy as np
import pandas as pd

MU_MAX = 1.02
DETERMINISTIC = ("Hermite", "POD-quadratic")      # no random centres or weights: a single seed


def bounded(rollouts, X_train, factor=3.0):
    """Every state finite and within `factor` half-widths of the centre of the training bounding box."""
    lo, hi = X_train.min(axis=0), X_train.max(axis=0)
    with np.errstate(invalid="ignore"):
        ratio = np.abs(rollouts - (lo + hi) / 2) / ((hi - lo) / 2)
    return bool(np.isfinite(rollouts).all() and (ratio <= factor).all())


def config_summary(runs, protocol, rule="protocol", full_seeds=True):
    """Per configuration: mean and std (ddof 0) of the validation RMSE over seeds, and eligibility:
    every seed trained with a finite validation error, and
      matrix power:  max_j |lambda_j(K)| <= 1.02 for every seed;
      reprojection:  bounded rollouts for every seed (the spectrum of K is not used).
    The 'uniform' rule (App. D) requires both stability criteria under both protocols. A configuration competes
    only with all its seeds (3; 1 for the deterministic dictionaries), unless full_seeds=False."""
    err = f"val_rmse_{protocol}"
    g = runs.groupby(["system", "dictionary", "config"], sort=False)
    s = g.agg(val_rmse=(err, "mean"), val_rmse_std=(err, lambda e: float(np.std(e, ddof=0))), n_seeds=("seed", "nunique"),
              n_params=("n_params", "first"), passed=("status", lambda st: bool((st == "passed").all())),
              finite=(err, lambda e: bool(np.isfinite(e).all())), mu_max=("mu_max", "max"),
              bounded=("bounded", lambda b: bool((b == True).all()))).reset_index()  # noqa: E712
    if rule == "uniform":
        stable = (s.mu_max <= MU_MAX) & s.bounded
    else:
        stable = s.mu_max <= MU_MAX if protocol == "matrix_power" else s.bounded
    full = (s.n_seeds == np.where(s.dictionary.isin(DETERMINISTIC), 1, 3)) | (not full_seeds)
    s["eligible"] = s.passed & s.finite & stable & full
    s["protocol"] = protocol
    return s


def select(runs, rule="protocol"):
    """The eligible configuration with the lowest mean validation RMSE, per system, dictionary and protocol;
    ties go to fewer parameters, then to the first configuration name."""
    out = []
    for protocol in ("matrix_power", "reprojection"):
        s = config_summary(runs, protocol, rule)
        s = s[s.eligible].sort_values(["val_rmse", "n_params", "config"])
        out.append(s.groupby(["system", "dictionary"], sort=False).head(1))
    return pd.concat(out, ignore_index=True)
