"""Generalization of the planar systems (paper Secs. IV E and V D, Fig. 7, Table III, supplementary tables).

Holdouts: the selected configurations are retrained, without re-selection, on the whole generated time span
of the train and val pairs that remain after removing a region (kind.data.HOLDOUTS), and on the same
trajectories without a hole (the controls). Both are tested on the unmasked test trajectories, which cross
the hole: rho = RMSE(hole) / RMSE(control) per seed, median over seeds. The transient frames test the
controls on initial conditions outside the training region: rho = RMSE(transient) / RMSE(own test).

    python scripts/generalization.py train [--device cuda --workers 4]   # writes models/generalization/
    python scripts/generalization.py evaluate [--models models/generalization]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kind import data, koopman, metrics, runs, systems
from kind.data import CONTROLS, HOLDOUTS
from kind.systems import TRANSIENT

MAIN = ["dw_x1", "dw_both", "dw_saddle", "sw_attractor", "sw_attractor_large", "sw_shell", "vdp_arc", "vdp_interior"]
RADIAL, GLOBAL = ["Gaussian", "TPS"], ["Hermite", "MLP", "MixFunn"]


def cases():
    """(case name, system, split seed, holdout or None)."""
    out = [(f"control_{s}", s, seed, None) for s, seed in CONTROLS.items()]
    return out + [(h.name, h.system, h.split_seed, h) for h in HOLDOUTS.values()]


def train_one(job):
    (case, system, split_seed, holdout), row, seed, out, device = job
    path = runs.model_path(out, case, row["config"], seed)
    if path.exists():
        return f"{path} exists"
    torch.set_num_threads(1)
    train, val = (data.load_holdout(system, s, split_seed, holdout) for s in ("train", "val"))
    X, Y = train if holdout else train.pairs()
    Xv, Yv = val if holdout else val.pairs()
    overrides = dict(device=device) if row["dictionary"] in runs.LEARNED else {}
    model, info = runs.fit_row(row, X, Y, Xv, Yv, seed, **overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    koopman.save(path, model, json.loads(row["spec"]), case=case, config=row["config"], seed=seed,
                 **{k: v for k, v in info.items() if k != "history"})
    return str(path)


def settled(system, pred, true):
    if system == "vdp":
        return metrics.settled_vdp(pred, true)
    alpha = {"duffing_sw": systems.SW, "duffing_dw": systems.DW}[system]["alpha"]
    return metrics.settled_duffing(pred, true, metrics.duffing_equilibria(alpha))


def evaluate(models, out):
    rows = []
    transient = {"duffing_sw": ["duffing_sw"], "duffing_dw": ["duffing_dw", "duffing_dw_I", "duffing_dw_II",
                                                              "duffing_dw_III"], "vdp": ["vdp"]}
    for case, system, split_seed, holdout in cases():
        tests = {case: data.load_holdout(system, "test", split_seed).x}
        if holdout is None:
            tests.update({TRANSIENT[t].name: data.load(TRANSIENT[t].name, "test", window=False, system=TRANSIENT[t]).x
                          for t in transient[system]})
        sel = runs.selected()
        for row in sel[sel.system == system].to_dict("records"):
            for seed in range(int(row["n_seeds"])):
                model = koopman.load(runs.model_path(models, case, row["config"], seed))[0]
                for test_set, x in tests.items():
                    with np.errstate(all="ignore"):
                        pred = koopman.rollout(model, x[:, 0], x.shape[1] - 1, row["protocol"])
                    rows.append(dict(test_set=test_set, case=case, system=system, dictionary=row["dictionary"],
                                     protocol=row["protocol"], config=row["config"], seed=seed,
                                     **metrics.generalization_metrics(pred, x), settled=settled(system, pred, x)))
    d = pd.DataFrame(rows)
    d.to_csv(out / "generalization_runs.csv", index=False)

    # rho per seed: a hole against its control, a transient frame against the control's own test set
    keys = ["system", "dictionary", "protocol", "config", "seed"]
    is_control = d.case.str.startswith("control")
    control = d[is_control & (d.test_set == d.case)][keys + ["rmse"]].rename(columns={"rmse": "rmse_control"})
    d = d[~(is_control & (d.test_set == d.case))].merge(control, on=keys)
    d["rho"] = d.rmse / d.rmse_control
    s = d.groupby(["test_set", "dictionary", "protocol"]).agg(
        rho=("rho", "median"), settled=("settled", "mean"), rmse=("rmse", "mean"),
        rmse_std=("rmse", lambda v: float(np.std(v, ddof=0))), n_seeds=("seed", "count")).reset_index()
    s.to_csv(out / "generalization.csv", index=False)
    print(s.pivot_table(index=["protocol", "test_set"], columns="dictionary", values="rho").round(2).to_string(), "\n")

    holes = s[s.test_set.isin(MAIN)]
    for p, g in holes.groupby("protocol"):
        rho = g.pivot(index="test_set", columns="dictionary", values="rho")
        worse = int((rho[RADIAL].min(axis=1) > rho[GLOBAL].max(axis=1)).sum())
        dwsw = rho.loc[[h for h in MAIN if not h.startswith("vdp")]]
        print(f"{p}: radial rho above all global ones on {worse}/8 holes; DW and SW holes rho "
              f"{dwsw.min().min():.2f}-{dwsw.max().max():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train", "evaluate"])
    ap.add_argument("--models", default="models/generalization")
    ap.add_argument("--out", default="results/final")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.command == "train":
        sel = runs.selected()
        todo = [(c, r, s, a.models, a.device) for c in cases() for r, s in runs.jobs(sel[sel.system == c[1]])]
        print(f"{len(todo)} trainings")
        with Pool(a.workers) as pool:
            for msg in pool.imap_unordered(train_one, todo):
                print(msg, flush=True)
    else:
        out = Path(a.out) / "generalization"
        out.mkdir(parents=True, exist_ok=True)
        evaluate(a.models, out)
