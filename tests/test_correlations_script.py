"""The save step of scripts/correlations.py (EXP-kind-019): it failed with a NameError on the first DTU job."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("correlations", Path(__file__).parents[1] / "scripts/correlations.py")
corr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corr)


def test_save_truth_flattens_the_per_radius_dicts(tmp_path):
    T = dict(C=np.ones((3, 3)), ens={}, W=0, x0=0, test=0,
             mp_ens_mean={r: np.full(3, r) for r in corr.RADII}, mp_ens_std={r: np.zeros(3) for r in corr.RADII})
    corr.save_truth(tmp_path / "truth.npz", T)
    z = np.load(tmp_path / "truth.npz")
    assert sorted(z.files) == sorted(["C"] + [f"{k}_{r}" for k in ("mp_ens_mean", "mp_ens_std") for r in corr.RADII])
    assert np.all(z["mp_ens_mean_0.05"] == 0.05)


def test_matrix_power_correlation_equals_its_rollout_estimate_for_a_learned_dictionary():
    import torch
    from kind import dictionaries, koopman, metrics
    torch.manual_seed(0)
    d = dictionaries.MLP(3, n_features=8, depth=2, width=16)          # parameters require grad, as when loaded
    x0 = np.random.default_rng(0).normal(size=(200, 3))
    with torch.no_grad():
        Z = d(koopman.as_tensor(x0))
    K = torch.linalg.lstsq(Z, Z.roll(1, 0)).solution.T * 0.9
    model = koopman.KoopmanModel(d, K, 3)
    mu = x0.mean(axis=0)
    C = metrics.lagged_corr(koopman.matrix_power(model, x0, 5), x0, mu)
    assert np.allclose(corr.mp_corr(model, x0, mu, 5), C[5])


def test_rossler_blobs_stay_in_the_basin():
    from kind import data, metrics
    x = data.load("rossler", "test", window=False).x.reshape(-1, 3)
    X = data.load("rossler", "train").pairs()[0]
    hot = x[x[:, 0] > 5.7]                                              # x > c: z < 0 runs away there
    centre = hot[np.argsort(hot[:, 2])[:3]]                             # lowest z on that side
    e0 = corr.blob("rossler", centre, max(corr.RADII) * metrics.state_scale(X), np.random.default_rng(0))
    tr = corr.flow(corr.SETUP["rossler"]["f"], e0.reshape(-1, 3), 0.05, 600)
    assert np.isfinite(tr).all() and np.abs(tr).max() < 100


def test_model_forwards_are_chunked():
    """MixFunn forwards on 5000+ rows (and the 51k training states) hit the 16 GB limit on DTU (LSF 30390089)."""
    import torch
    from kind import dictionaries, koopman
    sizes = []

    torch.manual_seed(0)
    d = dictionaries.MLP(3, n_features=4, depth=1, width=8)
    d.register_forward_hook(lambda mod, inp, out: sizes.append(len(inp[0])))
    model = koopman.KoopmanModel(d, torch.eye(8, dtype=torch.float64) * 0.9, 3)
    x = np.random.default_rng(0).normal(size=(5000, 3))
    corr.mp_corr(model, x, x.mean(axis=0), 3)
    corr.mp_ensemble(model, x.reshape(50, 100, 3), x, 3)
    corr.roll(model, x, 3, "reprojection")
    assert max(sizes) <= 2000


def test_plot_runs_on_fake_results(tmp_path, monkeypatch):
    """The plot stage end to end on fake Lorenz results (the spectra panel once crashed: a walrus in a
    comprehension rebound the frequency axis)."""
    from kind import runs
    monkeypatch.setattr(corr, "OUT", tmp_path)
    monkeypatch.setitem(corr.SETUP, "lorenz", dict(corr.SETUP["lorenz"], L=20, sel=2, nperseg=16))
    for k in ("rossler", "thomas"):
        monkeypatch.delitem(corr.SETUP, k)
    rng, L = np.random.default_rng(0), 20
    C = np.cos(np.arange(L + 1)[:, None] / 3.0) * np.ones(3) + 0.1
    curve = lambda: rng.uniform(0.01, 1, L + 1)
    radii = {f"{k}_{r}": curve() for k in ("mp_ens_mean", "mp_ens_std") for r in corr.RADII}
    (tmp_path / "lorenz").mkdir()
    np.savez(tmp_path / "lorenz" / "truth.npz", dt=0.05, C=C, noise=curve(), mp_path=curve(), mp_corr=curve(),
             spec=np.ones((L + 1, 3)) / (L + 1), psd=np.ones((9, 3)) / 9, **radii)
    for r in runs.selected().query("system == 'lorenz'").itertuples():
        for s in range(r.n_seeds):
            m = {f"{p}_{k}": curve() for p in ("matrix_power", "reprojection") for k in
                 ["path", "corr"] + [f"ens_{q}_{x}" for q in ("mean", "std") for x in corr.RADII]}
            m.update({f"{p}_C": C for p in ("matrix_power", "reprojection")}, free_psd=np.ones((9, 3)) / 9)
            np.savez(tmp_path / "lorenz" / f"{r.config}_s{s}.npz", **m)
    corr.plot()
    assert (tmp_path / "EXP-kind-019-spectra.png").exists() and (tmp_path / "summary.csv").exists()
    assert (tmp_path / "paper" / "weak_vs_strong.pdf").exists() and (tmp_path / "paper" / "spectra_weak.pdf").exists()


def test_paper_table_is_the_ratio_to_the_mean_predictor_by_column(tmp_path, monkeypatch):
    """Table S (weak_ratios.tex): each cell is err / mean_predictor of the named row, in the paper's format."""
    import pandas as pd
    monkeypatch.setattr(corr, "OUT", tmp_path)
    rows = [dict(system=s, dictionary=d, protocol=p, quantity=q, window=w, err=0.5, lo=0, hi=1,
                 mean_predictor=2.0, noise=0.1 if q == "corr" else float("nan"))
            for s in corr.SETUP for d in corr.DICTS for p in corr.NAMES
            for q, w in corr.TABLE_COLS]
    df = pd.DataFrame(rows)
    pick = (df.system == "rossler") & (df.dictionary == "MixFunn") & (df.protocol == "reprojection") \
        & (df.quantity == "corr") & (df.window == "long")
    df.loc[pick, "err"] = 0.000624
    df = df[~((df.system == "thomas") & (df.dictionary == "Hermite") & (df.protocol == "reprojection"))]  # no selection
    df.sample(frac=1, random_state=0).to_csv(tmp_path / "summary.csv", index=False)   # row order must not matter
    for s in corr.SETUP:                                               # spectral TV per model run, both protocols
        (tmp_path / s).mkdir()
        pd.DataFrame([dict(dictionary=d, seed=k, selected_for=f'["{p}"]', matrix_power_spec_tv=0.1 * (k + 1),
                           reprojection_spec_tv=0.01 * (k + 1))
                      for d in corr.DICTS for p in corr.NAMES for k in range(3)
                      if not (s == "thomas" and d == "Hermite" and p == "reprojection")]
                     ).to_csv(tmp_path / s / "models.csv", index=False)
    corr.table()
    tex = (tmp_path / "paper" / "weak_ratios.tex").read_text()
    rossler = next(b for b in tex.split("\\addlinespace") if 'R\\"ossler' in b)
    line = next(l for l in rossler.splitlines() if "MixFunn" in l)
    cells = [c.strip(" $\\") for c in line.split("&")][2:]
    assert cells == ["0.250"] * 5 + ["0.000312", "0.250", "0.250", "0.200", "0.0200"]   # spectrum: mean over seeds
    assert tex.count("0.0500") == 6                                    # sampling-noise row: corr mid, long x 3 systems
    thomas = next(b for b in tex.split("\\addlinespace") if "Thomas" in b)
    hermite = [c.strip(" $\\") for c in next(l for l in thomas.splitlines() if "Hermite" in l).split("&")][2:]
    assert hermite[1::2] == ["--"] * 5 and hermite[0::2] == ["0.250"] * 4 + ["0.200"]

