"""Analyses of the selected models, no retraining (paper Secs. V B and V C, Figs. 5 and 6, Table V, App. E).

  diagnostics  one-step state error, centred closure residual, effective rank, cond(G), normalized test errors
               of both protocols, protocol gap, lower-block ablation; Spearman correlations (Fig. 5)
  limitmap     double well: limit of every grid initial condition under both protocols vs the true basins (Fig. 6)
  vdp          Van der Pol: modulus of the eigenvalue of K at the limit-cycle frequency, settled % at step 50
  lyapunov     largest Lyapunov exponents of the attractors (Benettin method)
  vpt          valid prediction time on the whole test trajectories (Table V; needs lyapunov)

    python scripts/analyses.py [diagnostics limitmap vdp lyapunov vpt] [--models models/final] [--out results/final]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr

from kind import data, diagnostics, koopman, metrics, runs, systems
from kind.spectral import cycle_eigenvalue, vdp_floquet
from kind.systems import SYSTEMS


def ode(f, x0, dt, steps):
    """Accurate reference trajectories [m, steps + 1, n] (DOP853, rtol 1e-10)."""
    t = dt * np.arange(steps + 1)
    return np.stack([solve_ivp(f, (0, t[-1]), x, t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12).y.T for x in x0])


def selected_models(models_dir, system=None):
    """(row of configs/selected.csv, seed, model) for each protocol's selection."""
    rows = runs.selected()
    if system:
        rows = rows[rows.system == system]
    for row in rows.to_dict("records"):
        for seed, model in enumerate(runs.load_models(models_dir, row)):
            yield row, seed, model


def cmd_diagnostics(a):
    out, cache = [], {}
    for row, seed, model in selected_models(a.models):
        s = row["system"]
        if s not in cache:
            train, test = data.load(s, "train"), data.load(s, "test")
            cache[s] = (train.pairs(), test.pairs(), test.x, metrics.state_scale(train.pairs()[0]))
        (Xtr, Ytr), (Xte, Yte), x, sigma = cache[s]
        h = SYSTEMS[s].horizon or x.shape[1] - 1
        roll = {p: koopman.rollout(model, x[:, 0], h, p) for p in koopman.PROTOCOLS}
        ablated = diagnostics.without_lower_block(model)
        abl = {p: koopman.rollout(ablated, x[:, 0], h, p) for p in koopman.PROTOCOLS}
        out.append(dict(
            {k: row[k] for k in ("system", "dictionary", "protocol", "config")}, seed=seed,
            one_step=diagnostics.one_step_error(model, Xte, Yte, sigma),
            closure=diagnostics.centred_closure(model, Xte, Yte),
            closure_train=diagnostics.centred_closure(model, Xtr, Ytr),
            **diagnostics.redundancy(model, Xtr),
            **{f"err_{p}": metrics.normalized_rmse(r, x, sigma, h) for p, r in roll.items()},
            gap=metrics.normalized_rmse(roll["matrix_power"], roll["reprojection"], sigma),
            ablation_reprojection_maxdiff=float(np.nanmax(np.abs(abl["reprojection"] - roll["reprojection"]))),
            ablation_mp_factor=metrics.rmse(abl["matrix_power"], x, h) / metrics.rmse(roll["matrix_power"], x, h)))
    d = pd.DataFrame(out)
    d.to_csv(a.out / "diagnostics.csv", index=False)

    rows = []
    for p in koopman.PROTOCOLS:
        s = d[(d.protocol == p) & np.isfinite(d[f"err_{p}"])]
        for x, y in (("one_step", f"err_{p}"), ("closure", f"err_{p}"), ("one_step", "closure"), ("closure", "gap")):
            ok = s[np.isfinite(s[x]) & np.isfinite(s[y])]
            within = ok.groupby("system")[[x, y]].rank(pct=True)
            rows.append(dict(protocol=p, x=x, y=y, rho=spearmanr(ok[x], ok[y])[0],
                             rho_within_systems=spearmanr(within[x], within[y])[0], n=len(ok)))
    sp = pd.DataFrame(rows)
    sp.to_csv(a.out / "spearman.csv", index=False)
    print(sp.round(2).to_string(index=False))
    u = d.drop_duplicates(["system", "config", "seed"])
    print(f"ablation over {len(u)} models: reprojection max |change| {u.ablation_reprojection_maxdiff.max():.1g}, "
          f"matrix-power error x{u.ablation_mp_factor.median():.1f} (median), min x{u.ablation_mp_factor.min():.2f}")


def cmd_limitmap(a, n_grid=81, horizon=100.0):
    dt, steps = 0.25, int(horizon / 0.25)
    g = np.linspace(-2, 2, n_grid)
    grid = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
    eq = metrics.duffing_equilibria(systems.DW["alpha"])
    true = metrics.duffing_limit(ode(systems.duffing(**systems.DW), grid, dt, steps), eq)
    rows = []
    for row, seed, model in selected_models(a.models, "duffing_dw"):
        for p in koopman.PROTOCOLS:
            with np.errstate(all="ignore"):
                lim = metrics.duffing_limit(koopman.rollout(model, grid, steps, p), eq)
            rows.append(dict(dictionary=row["dictionary"], selected_for=row["protocol"], seed=seed, protocol=p,
                             pct_neither=100 * np.mean(lim < 0), pct_correct=100 * np.mean((lim == true) & (lim >= 0))))
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "limitmap.csv", index=False)
    own = d[d.selected_for == d.protocol].groupby(["protocol", "dictionary"])[["pct_neither", "pct_correct"]].mean()
    print(own.round(1).to_string())


def cmd_vdp(a, steps=50):
    test = data.load("vdp", "test", window=False).x
    truth = ode(systems.van_der_pol(systems.VDP_MU), test[:, 0], 0.25, steps)
    print(f"ODE vs test data: max |diff| {np.abs(truth[:, :test.shape[1]] - test).max():.1g}")
    period = vdp_floquet(systems.VDP_MU)[0]
    rows = []
    for row, seed, model in selected_models(a.models, "vdp"):
        lam = cycle_eigenvalue(np.linalg.eigvals(model.K.numpy()), 2 * np.pi / period * 0.25)
        rows.append(dict(dictionary=row["dictionary"], protocol=row["protocol"], seed=seed, eig_modulus=abs(lam),
                         eig_dist=abs(lam - np.exp(2j * np.pi / period * 0.25)),
                         **{f"settled50_{p}": metrics.settled_vdp(koopman.rollout(model, test[:, 0], steps, p), truth)
                            for p in koopman.PROTOCOLS}))
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "vdp.csv", index=False)
    print(d.groupby(["protocol", "dictionary"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


def lorenz_jacobian(x, sigma=10.0, rho=28.0, beta=8 / 3):
    return np.array([[-sigma, sigma, 0], [rho - x[2], -1, -x[0]], [x[1], x[0], -beta]])


def rossler_jacobian(x, a=0.2, c=5.7):
    return np.array([[0, -1, -1], [1, a, 0], [x[2], 0, x[0] - c]])


def thomas_jacobian(x, b=systems.THOMAS_B):
    return np.array([[-b, np.cos(x[1]), 0], [0, -b, np.cos(x[2])], [np.cos(x[0]), 0, -b]])


# vector field, Jacobian, box of initial conditions, warm-up and averaging time (time units)
CHAOS = {"lorenz": (systems.lorenz63(10.0, 28.0, 8 / 3), lorenz_jacobian, [(-20, 20), (-20, 20), (0, 50)], 100, 2000),
         "rossler": (systems.rossler(**systems.ROSSLER), rossler_jacobian, [(-15, 15), (-15, 15), (0, 30)], 500, 20000),
         "thomas": (systems.thomas(systems.THOMAS_B), thomas_jacobian, [(-2, 4)] * 3, 1000, 40000)}


def lyapunov(name, seed):
    """Benettin: one tangent vector integrated with the flow, renormalized every time unit after a warm-up."""
    f, J, box, warmup, T = CHAOS[name]
    rng = np.random.default_rng(seed)
    x0 = [rng.uniform(lo, hi) for lo, hi in box]
    x = solve_ivp(f, (0, warmup), x0, method="DOP853", rtol=1e-10, atol=1e-12).y[:, -1]
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)

    def tangent(t, y):
        return np.concatenate([f(t, y[:3]), J(y[:3]) @ y[3:]])

    total = 0.0
    for _ in range(T):
        y = solve_ivp(tangent, (0, 1.0), np.concatenate([x, v]), method="DOP853", rtol=1e-10, atol=1e-12).y[:, -1]
        x, v = y[:3], y[3:]
        total += np.log(np.linalg.norm(v))
        v /= np.linalg.norm(v)
    return total / T


def cmd_lyapunov(a, n_starts=6):
    from multiprocessing import Pool
    jobs = [(name, seed) for name in CHAOS for seed in range(n_starts)]
    with Pool(a.workers) as pool:
        lyap = pool.starmap(lyapunov, jobs)
    d = pd.DataFrame([dict(system=name, seed=seed, lyap_max=value) for (name, seed), value in zip(jobs, lyap)])
    d.to_csv(a.out / "lyapunov.csv", index=False)
    print(d.groupby("system").lyap_max.median().round(4).to_string())   # median: a Thomas start may land on a cycle


def cmd_vpt(a):
    lyap = pd.read_csv(a.out / "lyapunov.csv").groupby("system").lyap_max.median()
    rows = []
    for name in ("lorenz", "rossler", "thomas", "ks"):
        sigma = metrics.state_scale(data.load(name, "train").pairs()[0])
        x = data.load(name, "test", window=False).x
        for row, seed, model in selected_models(a.models, name):
            steps, censored = metrics.valid_prediction_time(
                koopman.rollout(model, x[:, 0], x.shape[1] - 1, row["protocol"]), x, sigma)
            t = steps.mean() * SYSTEMS[name].dt
            rows.append(dict(system=name, dictionary=row["dictionary"], protocol=row["protocol"], seed=seed,
                             vpt_steps=steps.mean(), vpt_time=t, vpt_lyapunov=t * lyap.get(name, np.nan),
                             frac_censored=censored.mean()))
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "vpt.csv", index=False)
    print(d.groupby(["system", "protocol", "dictionary"]).mean(numeric_only=True).drop(columns="seed").round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("commands", nargs="*", default=["diagnostics", "limitmap", "vdp", "lyapunov", "vpt"])
    ap.add_argument("--models", default="models/final")
    ap.add_argument("--out", default="results/final")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out = Path(a.out) / "analyses"
    a.out.mkdir(parents=True, exist_ok=True)
    for c in a.commands:
        print(f"== {c}")
        globals()[f"cmd_{c}"](a)
