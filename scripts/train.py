"""Train every selected configuration (configs/selected.csv) on the training window, all its seeds.

    python scripts/train.py --out models/retrained                     # everything (learned: hours on a GPU)
    python scripts/train.py --systems duffing_dw --dictionaries MixFunn --device cuda

Fixed dictionaries take seconds. A learned dictionary takes about 5-40 minutes on a GPU on the planar systems
and up to about 1.5 h on the 3-D attractors. Existing models are skipped.
"""
import argparse
import json
import time
from multiprocessing import Pool

import torch

from kind import data, koopman, runs


def run(job):
    row, seed, out, device = job
    path = runs.model_path(out, row["system"], row["config"], seed)
    if path.exists():
        return f"{path} exists"
    torch.set_num_threads(1)
    X, Y = data.load(row["system"], "train").pairs()
    Xv, Yv = data.load(row["system"], "val").pairs()
    t0 = time.time()
    overrides = dict(device=device) if row["dictionary"] in runs.LEARNED else {}
    model, info = runs.fit_row(row, X, Y, Xv, Yv, seed, **overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    koopman.save(path, model, json.loads(row["spec"]),
                 system=row["system"], config=row["config"], seed=seed, gamma_rel=row["gamma_rel"],
                 **{k: v for k, v in info.items() if k != "history"})
    return f"{path} ({time.time() - t0:.0f} s)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/retrained")
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--dictionaries", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    rows = runs.selected()
    if a.systems:
        rows = rows[rows.system.isin(a.systems)]
    if a.dictionaries:
        rows = rows[rows.dictionary.isin(a.dictionaries)]
    todo = [(r, s, a.out, a.device) for r, s in runs.jobs(rows)]
    print(f"{len(todo)} trainings")
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(run, todo):
            print(msg, flush=True)
