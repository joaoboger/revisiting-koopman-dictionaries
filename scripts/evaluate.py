"""Test evaluation of the selected configurations (paper Table IV, Fig. 4, Sec. V A).

Every model is rolled out from the first state of each test trajectory, inside the training window, under
both protocols; the RMSE is pooled over trajectories, steps 0..horizon and components. Each protocol's
selected configuration is scored under that protocol, mean and std (ddof 0) over its seeds.

    python scripts/evaluate.py                          # the paper's models (models/final)
    python scripts/evaluate.py --models models/retrained --out results/retrained
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kind import data, koopman, metrics, runs
from kind.systems import SYSTEMS

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="models/final")
ap.add_argument("--out", default="results/final")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

rows, no_skill = [], []
for name, system in SYSTEMS.items():
    test = data.load(name, "test").x
    x0, steps = test[:, 0], test.shape[1] - 1
    no_skill.append(dict(system=name, horizon=system.horizon or steps,
                         **metrics.no_skill(data.load(name, "train").pairs()[0], test, system.horizon)))
    for row, seed in runs.jobs(runs.selected().query("system == @name")):
        model = koopman.load(runs.model_path(a.models, name, row["config"], seed))[0]
        rmse = {p: metrics.rmse(koopman.rollout(model, x0, steps, p), test, system.horizon) for p in koopman.PROTOCOLS}
        rows.append(dict(system=name, dictionary=row["dictionary"], config=row["config"], seed=seed,
                         **{f"rmse_{p}": v for p, v in rmse.items()}))
runs_df = pd.DataFrame(rows)
runs_df.to_csv(out / "test_runs.csv", index=False)
pd.DataFrame(no_skill).to_csv(out / "no_skill.csv", index=False)

# each protocol's selection, scored under that protocol
sel = runs.selected().merge(runs_df, on=["system", "dictionary", "config"])
sel["rmse"] = [r[f"rmse_{r['protocol']}"] for _, r in sel.iterrows()]
table = sel.groupby(["system", "protocol", "dictionary"], sort=False).rmse.agg(
    mean="mean", std=lambda e: float(np.std(e, ddof=0)), n_seeds="count").reset_index()
table.to_csv(out / "table_main.csv", index=False)

wide = table.assign(cell=[f"{m:.3g} ({s:.2g})" for m, s in zip(table["mean"], table["std"])])
print(wide.pivot(index=["system", "protocol"], columns="dictionary", values="cell").to_string(), "\n")

# Fig. 4 and Sec. V A: best fixed / best learned, MixFunn / MLP, protocol gap
best = table.assign(fixed=table.dictionary.isin(runs.FIXED))
summary = []
for (s, p), g in best.groupby(["system", "protocol"], sort=False):
    m = g.set_index("dictionary")["mean"]
    summary.append(dict(system=s, protocol=p, fixed_over_learned=g[g.fixed]["mean"].min() / g[~g.fixed]["mean"].min(),
                        mixfunn_over_mlp=m["MixFunn"] / m["MLP"]))
summary = pd.DataFrame(summary)
summary.to_csv(out / "ratios.csv", index=False)
gm = lambda v: float(np.exp(np.mean(np.log(v))))
for p, g in summary.groupby("protocol"):
    print(f"{p}: best fixed / best learned {g.fixed_over_learned.min():.2f}-{g.fixed_over_learned.max():.3g} "
          f"(geometric mean {gm(g.fixed_over_learned):.2f}); MixFunn / MLP geometric mean {gm(g.mixfunn_over_mlp):.2f}")
own = table.pivot(index=["system", "dictionary"], columns="protocol", values="mean")
gap = (own["matrix_power"] / own["reprojection"]).dropna()
print(f"protocol gap MP / RP: median {gap.median():.1f}, learned "
      f"{gap[gap.index.get_level_values(1).isin(runs.LEARNED)].min():.1f}-"
      f"{gap[gap.index.get_level_values(1).isin(runs.LEARNED)].max():.0f}")
