"""One-factor ablation of the MixFunn configuration selected for reprojection (paper App. E, Table XXI).

Each variant changes one factor of the selected configuration and is retrained with 3 seeds and at most 300
epochs (shorter than the selection's 1000), together with the unchanged configuration ("base") as the
reference. Lorenz-63 and Kuramoto-Sivashinsky were selected with the reduced bank (KS also without second-order
neurons), so their bank variant restores the full bank.

    python scripts/ablation.py train [--systems duffing_dw vdp] [--device cuda --workers 2]
    python scripts/ablation.py evaluate
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kind import data, dictionaries, koopman, metrics, runs
from kind.systems import SYSTEMS

VARIANTS = {"base": {}, "reduced": {"bank": "reduced"}, "full": {"bank": "full"}, "no_second": {"second_order": False},
            "no_exp": {"bank": "no_exp"}, "trig_id": {"bank": "trig_id"}}
PLAN = {"duffing_dw": ["base", "reduced", "no_second", "no_exp", "trig_id"],
        "vdp": ["base", "reduced", "no_second"],
        "lorenz": ["base", "full", "no_second"],
        "rossler": ["base", "reduced", "no_second"],
        "thomas": ["base", "reduced", "no_second"],
        "ks": ["base", "full", "trig_id"]}
EPOCHS, SEEDS = 300, (0, 1, 2)


def base_row(system):
    sel = runs.selected()
    return sel[(sel.system == system) & (sel.dictionary == "MixFunn") & (sel.protocol == "reprojection")].iloc[0].to_dict()


def train_one(job):
    system, variant, seed, out, device = job
    path = Path(out) / system / f"{variant}_s{seed}.pt"
    if path.exists():
        return f"{path} exists"
    torch.set_num_threads(1)
    row = base_row(system)
    row["spec"] = json.dumps({**json.loads(row["spec"]), **VARIANTS[variant]})
    X, Y = data.load(system, "train").pairs()
    Xv, Yv = data.load(system, "val").pairs()
    model, info = runs.fit_row(row, X, Y, Xv, Yv, seed, epochs=EPOCHS, device=device)
    path.parent.mkdir(parents=True, exist_ok=True)
    koopman.save(path, model, json.loads(row["spec"]), system=system, variant=variant, seed=seed,
                 **{k: v for k, v in info.items() if k != "history"})
    return str(path)


def evaluate(models, out):
    rows = []
    for system, variants in PLAN.items():
        x = data.load(system, "test").x
        for variant in variants:
            for seed in SEEDS:
                path = Path(models) / system / f"{variant}_s{seed}.pt"
                if not path.exists():
                    continue
                model = koopman.load(path)[0]
                rows.append(dict(system=system, variant=variant, seed=seed,
                                 n_params=dictionaries.n_parameters(model.dictionary),
                                 **{p: metrics.rmse(koopman.rollout(model, x[:, 0], x.shape[1] - 1, p), x,
                                                    SYSTEMS[system].horizon) for p in koopman.PROTOCOLS}))
    d = pd.DataFrame(rows)
    d.to_csv(out / "ablation_runs.csv", index=False)
    s = d.groupby(["system", "variant"], sort=False).agg(
        n_params=("n_params", "first"), **{f"{p}_{k}": (p, f) for p in koopman.PROTOCOLS
                                          for k, f in (("mean", "mean"), ("std", lambda v: float(np.std(v, ddof=0))))})
    for p in koopman.PROTOCOLS:
        base = s.xs("base", level="variant")
        b_mean = s.index.get_level_values("system").map(base[f"{p}_mean"])
        b_std = s.index.get_level_values("system").map(base[f"{p}_std"])
        s[f"{p}_ratio"] = s[f"{p}_mean"] / b_mean
        s[f"{p}_beyond_spread"] = np.abs(s[f"{p}_mean"] - b_mean) > s[f"{p}_std"] + b_std
    s.to_csv(out / "ablation.csv")
    print(s.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train", "evaluate"])
    ap.add_argument("--systems", nargs="*", default=list(PLAN))
    ap.add_argument("--models", default="models/ablation")
    ap.add_argument("--out", default="results/retrained")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.command == "train":
        todo = [(s, v, seed, a.models, a.device) for s in a.systems for v in PLAN[s] for seed in SEEDS]
        with Pool(a.workers) as pool:
            for msg in pool.imap_unordered(train_one, todo):
                print(msg, flush=True)
    else:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        evaluate(a.models, out)
