"""ResDMD spectral diagnostics of the selected models (paper App. C, Tables VI-VII, Figs. 9-13, Sec. V E).

For every model, on the test pairs of the training window: the eigenpairs of K, their residuals and the verified
fractions. For the planar systems also E_j on a 100 x 100 grid of initial conditions, the distance of the nearest
eigenvalue of K to each principal Koopman eigenvalue, and the same for the Jacobian of the reprojected surrogate at
its fixed point. Needs results/<out>/analyses/diagnostics.csv from scripts/analyses.py.

    python scripts/spectral.py [--models models/final] [--out results/final]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr

from kind import data, koopman, runs, spectral, systems
from kind.diagnostics import lift
from kind.systems import SYSTEMS

TAU = 0.05
TAUS = np.round(np.logspace(-2, 0, 41), 6)          # threshold study (Fig. 13); TAUS[14] = 0.050119
DT_PLANAR = 0.25
KEYS = ["system", "dictionary", "protocol", "config", "seed"]


def grid(system):
    """Uniform 100 x 100 grid over the initial-condition domain: the box [-2, 2]^2, or the annulus 0.2 <= r <= 3.5."""
    if system == "vdp":
        g = np.linspace(-3.5, 3.5, 100)
        G = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
        return G[(np.hypot(*G.T) >= 0.2) & (np.hypot(*G.T) <= 3.5)]
    g = np.linspace(-2, 2, 100)
    return np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)


def flow_map(f, X):
    return np.stack([solve_ivp(f, (0, DT_PLANAR), x, method="DOP853", rtol=1e-10, atol=1e-12).y[:, -1] for x in X])


def planar_references():
    """Grid and its image under the flow map; principal eigenvalues nu* (continuous time) to compare K with;
    for the Duffing oscillators also the stable equilibria, where the Jacobian of F_hat is compared with e^{nu* dt}."""
    period, floquet = spectral.vdp_floquet(systems.VDP_MU)
    refs = {"vdp": dict(f=systems.van_der_pol(systems.VDP_MU), targets={"i_omega0": 2j * np.pi / period,
                                                                      "floquet": complex(floquet)})}
    for name, p in (("duffing_sw", systems.SW), ("duffing_dw", systems.DW)):
        nu, x_eq = spectral.duffing_principal(**p)
        refs[name] = dict(f=systems.duffing(**p), targets={"nu_star": nu}, nu_star=nu,
                          equilibria=[np.array([x, 0.0]) for x in ([x_eq, -x_eq] if x_eq else [0.0])])
    for name, r in refs.items():
        r["grid"] = grid(name)
        r["image"] = flow_map(r.pop("f"), r["grid"])
    return refs


def eigenpair_diagnostics(model, PX, PY, n_blocks=5):
    """Per non-constant eigenpair: lambda, residual on the test pairs, its standard error over contiguous blocks,
    and its weight; per model: verified fractions, spectral radius, cond of the eigenvector matrix."""
    eig = spectral.eigenpairs(model.K.numpy(), PX, model.n)
    res = spectral.residuals(PX, PY, eig["lam"], eig["Xi"])
    blocks = np.array_split(np.arange(len(PX)), n_blocks)
    se = np.std([spectral.residuals(PX[b], PY[b], eig["lam"], eig["Xi"]) for b in blocks], axis=0, ddof=1)
    se /= np.sqrt(n_blocks)
    keep = np.arange(len(res)) != eig["constant"]
    pairs = pd.DataFrame(dict(lam=eig["lam"], res=res, se=se, w=eig["w"]))[keep]
    out = dict(cond_V=eig["cond_V"], rho_K=float(np.abs(eig["lam"][keep]).max()))
    for tau in (0.05, 0.1, 0.2):
        out[f"verified_{tau:g}"], out[f"weighted_{tau:g}"] = spectral.verified_fractions(eig, res, tau)
    return eig, res, pairs, out


def principal(model, eig, res, ref, dt):
    """|lambda - e^{nu* dt}| for the nearest non-constant eigenvalue of K (and its residual), and for the nearest
    eigenvalue of D F_hat at the fixed point of F_hat near each stable equilibrium (the worse one)."""
    out = {}
    for target, nu in ref["targets"].items():
        dist = np.abs(eig["lam"] - np.exp(nu * dt))
        dist[eig["constant"]] = np.inf
        j = int(np.argmin(dist))
        out.update({f"K_{target}_dlam": dist[j], f"K_{target}_res": res[j]})
    if "equilibria" in ref:
        jac = [np.linalg.eigvals(spectral.surrogate_fixed_point(model, x_star)[1]) for x_star in ref["equilibria"]]
        out["jacobian_dlam"] = max(np.min(np.abs(mu - np.exp(ref["nu_star"] * dt))) for mu in jac)
    return out


def spearman_within(x, y, groups):
    """Spearman correlation with the ranks taken within each system."""
    rx, ry = (pd.Series(v).groupby(groups).rank(pct=True) for v in (x, y))
    return spearmanr(rx, ry)[0]


def bootstrap_within(x, y, groups, n=1000, seed=0):
    """95% interval of spearman_within, resampling the models within each system."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rho = []
    for _ in range(n):
        i = np.concatenate([rng.choice(m, len(m)) for m in members])
        rho.append(spearman_within(x[i], y[i], groups[i]))
    return np.nanpercentile(rho, [2.5, 97.5])


def tau_study(models, eig_rows, diag):
    """Within-system Spearman of the verified fraction against the protocol's normalized test error, over the
    thresholds TAUS; scale 'dt' uses tau dt / 0.25, a fixed residual per unit time."""
    rows = []
    for p in koopman.PROTOCOLS:
        m = models[models.protocol == p].merge(diag[KEYS + [f"err_{p}"]], on=KEYS)
        m = m[np.isfinite(m[f"err_{p}"])]
        e = eig_rows.merge(m[KEYS + [f"err_{p}"]], on=KEYS)
        groups = m.system.values
        for scale in ("abs", "dt"):
            factor = e.system.map(lambda s, scale=scale: SYSTEMS[s].dt / DT_PLANAR if scale == "dt" else 1.0)
            for k, tau in enumerate(TAUS):
                verified = (e.res < tau * factor).groupby([e[c] for c in KEYS]).mean()
                verified = verified.reindex(pd.MultiIndex.from_frame(m[KEYS])).values
                lo, hi = bootstrap_within(verified, m[f"err_{p}"].values, groups) if k == 14 else (np.nan, np.nan)
                rows.append(dict(protocol=p, scale=scale, tau=tau, lo=lo, hi=hi,
                                 rho_within=spearman_within(verified, m[f"err_{p}"].values, groups)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models/final")
    ap.add_argument("--out", default="results/final")
    a = ap.parse_args()
    out = Path(a.out) / "analyses"
    refs = planar_references()
    rows, eig_rows = [], []
    for row in runs.selected().to_dict("records"):
        s = row["system"]
        X, Y = data.load(s, "test").pairs()
        for seed, model in enumerate(runs.load_models(a.models, row)):
            key = dict(system=s, dictionary=row["dictionary"], protocol=row["protocol"], config=row["config"], seed=seed)
            eig, res, pairs, r = eigenpair_diagnostics(model, lift(model, X), lift(model, Y))
            if s in refs:
                r.update(principal(model, eig, res, refs[s], SYSTEMS[s].dt))
                E = spectral.residuals(lift(model, refs[s]["grid"]), lift(model, refs[s]["image"]), eig["lam"], eig["Xi"])
                pairs["E_grid"] = E[pairs.index]
            rows.append({**key, **r})
            eig_rows.append(pairs.assign(**key))
    models, eig_rows = pd.DataFrame(rows), pd.concat(eig_rows, ignore_index=True)
    models.to_csv(out / "spectral.csv", index=False)
    eig_rows.assign(lam_re=np.real(eig_rows.lam), lam_im=np.imag(eig_rows.lam)).drop(columns="lam").to_csv(
        out / "spectral_eig.csv", index=False)

    summary = models.groupby(["system", "protocol", "dictionary"], sort=False).median(numeric_only=True)
    summary.drop(columns="seed").to_csv(out / "spectral_summary.csv")
    print(summary[[f"verified_{TAU:g}", f"weighted_{TAU:g}"]].mul(100).round(0).unstack("dictionary").to_string())

    tau = tau_study(models, eig_rows, pd.read_csv(out / "diagnostics.csv"))
    tau.to_csv(out / "spectral_tau.csv", index=False)
    print(tau[tau.tau == TAUS[14]].round(2).to_string(index=False))

    targets = [c[:-len("_dlam")] for c in models.columns if c.startswith("K_") and c.endswith("_dlam")]
    bound = pd.concat([models[[f"{t}_dlam", f"{t}_res"]].set_axis(["dlam", "res"], axis=1) for t in targets]).dropna()
    print(f"|lambda - lambda*| <= residual for {100 * np.mean(bound.dlam <= bound.res):.0f}% of {len(bound)} "
          f"principal eigenpairs (median ratio {np.median(bound.dlam / bound.res):.2f})")
    print(summary.filter(like="dlam").dropna(how="all").round(3).to_string())
