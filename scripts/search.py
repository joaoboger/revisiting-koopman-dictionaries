"""Hyperparameter search and validation-only selection (paper Sec. IV F, App. D).

Every configuration is fitted on the training window and scored on the validation trajectories under both
protocols, with the stability information the selection rule needs (kind.selection). The validation results of
every configuration trained for the paper are in results/search/validation_runs.csv; `select` applies the rule
to that file and reproduces configs/selected.csv.

  fixed     the full grid (3 seeds; Hermite and POD-quadratic are deterministic, 1 seed)
  learned   MLP or MixFunn, in stages, seed 0 unless stated:
              A          MLP: 3 anchors (Li et al. default, two parameter-matched nets) + 21 scrambled-Sobol points
                         of the grid (KS: default, largest net, 6 Sobol points); MixFunn: full factorial (KS: 8)
              extension  the architectures of the defaults and of the 3 best Stage A configurations per protocol
                         (under the protocol and the uniform rule) at gamma_rel in {1e-8, 1e-6, 1e-5, 1e-4}
              seeds      seeds 1 and 2 for the 3 best seed-0 configurations per protocol (both rules)
            The original search ran these stages with separate scripts and a slightly different bookkeeping of
            the top-3 lists, so this may train a few configurations more or fewer than validation_runs.csv lists.
  select    the selection from a validation table (default: the paper's)

    python scripts/search.py fixed duffing_dw
    python scripts/search.py learned duffing_dw MixFunn --device cuda
    python scripts/search.py select [--runs results/search/validation_runs.csv]
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from kind import data, dictionaries, koopman, metrics, runs, selection
from kind.systems import SYSTEMS

OUT = Path("results/search")
RIDGES = [0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0]
LEARNED_RIDGES = [1e-3, 1e-2, 1e-1]
EXTENSION_RIDGES = [1e-8, 1e-6, 1e-5, 1e-4]
PLANAR_3D = ["duffing_sw", "duffing_dw", "vdp", "lorenz", "rossler", "thomas"]


def config(name, dictionary, spec, gamma_rel, lr=None, betas=None):
    return dict(config=name, dictionary=dictionary, spec=json.dumps(spec), gamma_rel=gamma_rel, lr=lr,
                betas=json.dumps(betas) if betas else None)


def inputs(z):
    return "z" if z else "raw"


# ---------------------------------------------------------------------------- grids


def fixed_grid(system):
    n = 50 if system == "ks" else 22
    out = []
    if system == "ks":
        for r, z, g in itertools.product([2, 3, 4, 6, 10, 16], [False, True], RIDGES):
            out.append(config(f"podtps_p{r}_{inputs(z)}_r{g:g}", "POD-TPS",
                              dict(kind="pod_tps", rank=r, n_features=n, standardize=z), g))
            for c in [0.25, 0.5, 1, 2, 4, 8]:
                out.append(config(f"podgauss_p{r}_c{c:g}_{inputs(z)}_r{g:g}", "POD-Gaussian",
                                  dict(kind="pod_gauss", rank=r, n_features=n, standardize=z, width_factor=c), g))
        for z, g in itertools.product([False, True], RIDGES):
            out.append(config(f"podquad_q9_{inputs(z)}_r{g:g}", "POD-quadratic",
                              dict(kind="pod_quadratic", rank=10, n_features=n, standardize=z), g))
        return out
    three_d = system in ("lorenz", "rossler", "thomas")
    for z, g in itertools.product([False, True], RIDGES):
        out.append(config(f"hermite{'26' if three_d else ''}_{inputs(z)}_r{g:g}", "Hermite",
                          dict(kind="hermite", degree=2 if three_d else 4, standardize=z, drop_top=three_d), g))
        for c in [0.5, 1, 2, 4, 8, 16, 32]:
            out.append(config(f"gauss_c{c:g}_{inputs(z)}_r{g:g}", "Gaussian",
                              dict(kind="gaussian", n_features=n, standardize=z, width_factor=float(c)), g))
    for centers, z, g in itertools.product(["kmeans", "random"], [False, True], RIDGES + [10.0]):
        out.append(config(f"tps_{centers}_{inputs(z)}_r{g:g}", "TPS",
                          dict(kind="tps", n_features=n, standardize=z, centers=centers), g))
    return out


MLP_LEVELS = [[2, 3, 4], [32, 64, 128, 256], ["tanh", "silu", "relu"], [1e-4, 1e-3], LEARNED_RIDGES]


def mlp(system, depth, width, activation, lr, g):
    spec = dict(kind="mlp", n_features=50 if system == "ks" else 22, depth=depth, width=width, activation=activation)
    return config(f"d{depth}w{width}_{activation}_lr{lr:g}_r{g:g}", "MLP", spec, g, lr, [0.9, 0.999])


def mlp_stage_a(system):
    """Anchors, then the first distinct points of a scrambled Sobol sequence mapped onto the grid levels.
    (The original default anchor used an absolute ridge lambda = 0.1; here gamma_rel = 0.1.)"""
    anchors = [(3, 100, "tanh", 1e-4, 0.1), (2, 32, "tanh", 1e-4, 0.1), (3, 32, "tanh", 1e-4, 0.1)]
    seen, sobol = {mlp(system, *a)["config"] for a in anchors}, []
    for u in qmc.Sobol(d=5, scramble=True, seed=0).random(256):
        p = [lv[min(int(x * len(lv)), len(lv) - 1)] for x, lv in zip(u, MLP_LEVELS)]
        if mlp(system, *p)["config"] not in seen:
            seen.add(mlp(system, *p)["config"])
            sobol.append(p)
    if system == "ks":
        return [mlp(system, *p) for p in [anchors[0], (4, 256, "tanh", 1e-4, 0.1)] + sobol[:6]]
    return [mlp(system, *p) for p in anchors + sobol[:21]]


def mixfunn(system, name, lr, g, bank, second_order):
    spec = dict(kind="mixfunn", n_features=50 if system == "ks" else 22, bank=bank, second_order=second_order)
    return config(name, "MixFunn", spec, g, lr, [0.9, 0.9])


def mixfunn_stage_a(system):
    """Full factorial; index i = 12 lr + 4 ridge + 2 bank + second order (0 = on), e.g. A12 = lr 1e-2, full, on."""
    out = []
    for i, (lr, g, bank, so) in enumerate(itertools.product([1e-3, 1e-2], LEARNED_RIDGES, ["full", "reduced"],
                                                             [True, False])):
        if system != "ks" or (lr == 1e-2 and g >= 1e-2):
            out.append(mixfunn(system, f"mixfunn_A_{i:02d}", lr, g, bank, so))
    return out


def extension(system, family, cfgs):
    """The same architectures (everything but the ridge) at the extension ridges."""
    out = []
    for c in cfgs:
        spec = json.loads(c["spec"])
        for g in EXTENSION_RIDGES:
            if family == "MLP":
                out.append(mlp(system, spec["depth"], spec["width"], spec["activation"], c["lr"], g))
            else:
                i = int(re.search(r"A_?(\d\d)", c["config"]).group(1))
                base = 12 * (i // 12) + i % 4                               # the same architecture at ridge 1e-3
                out.append(mixfunn(system, f"mixfunn_X_A{base:02d}_r{g:g}", c["lr"], g, spec["bank"],
                                   spec["second_order"]))
    return list({c["config"]: c for c in out}.values())


# ---------------------------------------------------------------------------- training and validation


def validate(model, system, val, val_full, box):
    """Validation RMSE of both protocols over the selection horizon, max |eigenvalue| of K, and whether the
    reprojected rollouts from every validation initial condition stay bounded over the whole trajectory."""
    s = SYSTEMS[system]
    out = {f"val_rmse_{p}": metrics.rmse(koopman.rollout(model, val[:, 0], val.shape[1] - 1, p), val, s.horizon)
           for p in koopman.PROTOCOLS}
    with np.errstate(all="ignore"):
        long = koopman.reprojection(model, val_full[:, 0], val_full.shape[1] - 1)
    out.update(mu_max=float(np.abs(np.linalg.eigvals(model.K.numpy())).max()), bounded=selection.bounded(long, box))
    return out


def run(system, cfgs, seeds, device):
    path = OUT / f"{system}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["config", "seed"])
    X, Y = data.load(system, "train").pairs()
    Xv, Yv = data.load(system, "val").pairs()
    val, val_full = data.load(system, "val").x, data.load(system, "val", window=False).x
    box = data.load(system, "train", window=False).x.reshape(-1, X.shape[1])
    for c in cfgs:
        for seed in seeds:
            if ((done.config == c["config"]) & (done.seed == seed)).any():
                continue
            row = dict(system=system, dictionary=c["dictionary"], config=c["config"], seed=seed)
            try:
                model, _ = runs.fit_row(c, X, Y, Xv, Yv, seed, **({"device": device} if c["lr"] else {}))
                row.update(status="passed", n_params=dictionaries.n_parameters(model.dictionary),
                           **validate(model, system, val, val_full, box))
            except np.linalg.LinAlgError:
                row.update(status="failed")
            pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(row, flush=True)
    return pd.read_csv(path)


def defaults(system, family, stage_a):
    """MLP: the anchors (KS: default and largest net); MixFunn: A12, the architecture of the original MixFunn."""
    if family == "MLP":
        return stage_a[:2] if system == "ks" else stage_a[:3]
    return [c for c in stage_a if c["config"] == "mixfunn_A_12"]


def top3(table, cfgs, family):
    """The 3 best seed-0 configurations per protocol under both rules (single-seed eligibility)."""
    t = table[(table.dictionary == family) & (table.seed == 0)]
    names = set()
    for rule, protocol in itertools.product(["protocol", "uniform"], koopman.PROTOCOLS):
        s = selection.config_summary(t, protocol, rule, full_seeds=False)
        names |= set(s[s.eligible].nsmallest(3, "val_rmse").config)
    return [c for c in cfgs if c["config"] in names]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fixed", "learned", "select"])
    ap.add_argument("system", nargs="?")
    ap.add_argument("family", nargs="?", choices=["MLP", "MixFunn"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--runs", default=str(OUT / "validation_runs.csv"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.command == "fixed":
        cfgs = fixed_grid(a.system)
        run(a.system, [c for c in cfgs if c["dictionary"] in selection.DETERMINISTIC], [0], a.device)
        run(a.system, [c for c in cfgs if c["dictionary"] not in selection.DETERMINISTIC], [0, 1, 2], a.device)
    elif a.command == "learned":
        stage_a = mlp_stage_a(a.system) if a.family == "MLP" else mixfunn_stage_a(a.system)
        table = run(a.system, stage_a, [0], a.device)
        ext = extension(a.system, a.family, defaults(a.system, a.family, stage_a) + top3(table, stage_a, a.family))
        table = run(a.system, ext, [0], a.device)
        run(a.system, top3(table, stage_a + ext, a.family), [1, 2], a.device)
    else:
        chosen = selection.select(pd.read_csv(a.runs))
        chosen.to_csv(OUT / "selected_from_runs.csv", index=False)
        ref = runs.selected()
        m = ref.merge(chosen, on=["system", "dictionary", "protocol"], suffixes=("", "_new"))
        print(f"{int((m.config == m.config_new).sum())} of {len(ref)} selections equal configs/selected.csv")
