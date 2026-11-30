"""EXP-kind-019 (review task E2): weak statistics of the selected chaotic models under both protocols.

Pathwise error, autocorrelation C(k) = <f(x_k) f(x_0)> - <f>^2 of each state component and ensemble mean and
spread, against the lag, for every selected model of Lorenz-63, Rossler and Thomas under matrix power and
reprojection; plus the free-running reprojected surrogate (power spectrum, autocovariance, mean and spread).
Truth: the test trajectories (correlations, spectra) and the ODE (ensembles, blobs around test points).

    python scripts/correlations.py run lorenz          # writes results/exp019/<system>/
    python scripts/correlations.py plot                # figures from results/exp019/ (+ paper PDFs in paper/)
    python scripts/correlations.py table               # paper/weak_ratios.tex from summary.csv
"""
import json
import os
from decimal import Decimal
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from scipy.signal import welch

from kind import data, koopman, metrics, runs, systems

OUT = Path("results/exp019")
# lags (steps), spacing of the starting points along each test trajectory, free-run length (steps), Lyapunov
# exponent (EXP-kind-006), selection horizon (steps), Welch segment
SETUP = {"lorenz": dict(L=200, every=5, free=4000, lam=0.904, sel=22, nperseg=256,
                        f=systems.lorenz63(**systems.LORENZ)),
         "rossler": dict(L=600, every=15, free=12000, lam=0.0716, sel=50, nperseg=1024,
                         f=systems.rossler(**systems.ROSSLER)),
         "thomas": dict(L=1000, every=25, free=20000, lam=0.0061, sel=50, nperseg=1024,
                        f=systems.thomas(systems.THOMAS_B))}
RADII = (0.01, 0.05, 0.2)               # RMS distance of the blob members from the centre, in units of sigma
N_CENTERS, N_MEMBERS = 30, 100


def flow(f, x0, dt, L):
    """True states [B, L + 1, n] from x0 [B, n]: all members as one vectorized ODE, tight tolerance."""
    B, n = x0.shape
    rhs = lambda t, y: np.concatenate(f(t, y.reshape(n, B)))
    sol = solve_ivp(rhs, (0.0, L * dt), x0.T.ravel(), t_eval=np.arange(L + 1) * dt, rtol=1e-9, atol=1e-9)
    assert sol.success, sol.message
    return sol.y.reshape(n, B, L + 1).transpose(1, 2, 0)


def blob(name, centres, radius, rng):
    """N_MEMBERS Gaussian members around each centre [C, n], RMS distance `radius`. Rossler: z is reflected at 0,
    since members with z < 0 and x > c leave the basin and blow up (the attractor has z > 0)."""
    e = centres[:, None] + rng.normal(size=(len(centres), N_MEMBERS, centres.shape[1])) * radius / np.sqrt(centres.shape[1])
    if name == "rossler":
        e[..., 2] = np.abs(e[..., 2])
    return e


def err(a, b, sigma, axis=0):
    """RMS over `axis` of ||a - b|| / sigma, per lag ([..., L + 1, n] arrays)."""
    return np.sqrt(np.nanmean(np.sum((a - b) ** 2, axis=-1), axis=axis)) / sigma


def corr_err(C, Ct):
    """RMS over components of (C_hat(k) - C(k)) / C(0)."""
    return np.sqrt(np.mean(((C - Ct) / Ct[0]) ** 2, axis=-1))


def psd(x, nperseg):
    """Welch spectrum averaged over trajectories x [B, T, n], normalized to sum 1 per component."""
    S = welch(x, nperseg=nperseg, axis=1)[1].mean(axis=0)
    return S / S.sum(axis=0)


def truth(name):
    s, sys_ = SETUP[name], systems.SYSTEMS[name]
    test = data.load(name, "test", window=False)
    X = data.load(name, "train").pairs()[0]
    L, x, dt = s["L"], test.x, test.dt
    starts = range(0, x.shape[1] - L, s["every"])
    W = np.concatenate([x[:, i:i + L + 1] for i in starts])            # start-major: row = start * n_test + traj
    x0, mu0 = W[:, 0], W[:, 0].mean(axis=0)
    C = metrics.lagged_corr(W, x0, mu0)
    half = np.tile(np.arange(len(x)) < len(x) // 2, len(starts))      # split by trajectory
    Ca, Cb = (metrics.lagged_corr(W[h], x0[h], mu0) for h in (half, ~half))
    m, sigma = X.mean(axis=0), metrics.state_scale(X)
    rng = np.random.default_rng(0)
    centres = x[:N_CENTERS, 0]
    ens = {}
    for r in RADII:
        e0 = blob(name, centres, r * sigma, rng)
        tr = flow(s["f"], e0.reshape(-1, 3), dt, L).reshape(N_CENTERS, N_MEMBERS, L + 1, 3)
        ens[r] = (e0, tr.mean(axis=1), tr.std(axis=1))
    # mp_* entries here are the mean predictor (no-skill baseline), not matrix power
    T = dict(W=W, x0=x0, mu0=mu0, C=C, m=m, sigma=sigma, dt=dt, ens=ens, test=x,
             noise=corr_err(Ca, Cb) / 2,                                # ~ std of the full-sample estimate
             mp_path=err(m, W, sigma), mp_corr=corr_err(np.zeros_like(C), C),
             spread=X.std(axis=0), psd=psd(x, s["nperseg"]), acov=metrics.time_autocov(x, L),
             climate=np.stack([x.reshape(-1, 3).mean(axis=0), x.reshape(-1, 3).std(axis=0)]))
    T["spec"] = metrics.corr_spectrum(C)
    T["mp_ens_mean"] = {r: err(m, ens[r][1], sigma) for r in RADII}
    T["mp_ens_std"] = {r: err(T["spread"], ens[r][2], sigma) for r in RADII}
    return T


CHUNK = 2000            # rows per model forward: MixFunn on 5000+ rows exceeded 16 GB (LSF 30390089)


def chunks(x):
    return np.array_split(x, -(-len(x) // CHUNK))


@torch.no_grad()
def lift(model, x):
    return np.concatenate([model.lift(koopman.as_tensor(c)).numpy() for c in chunks(x)])


def roll(model, x0, L, protocol):
    return np.concatenate([koopman.rollout(model, c, L, protocol) for c in chunks(x0)])


@torch.no_grad()
def mp_ensemble(model, e0, X, L):
    """Matrix-power ensemble mean and spread: average the lifted members, propagate with K, read out x and x^2
    (x^2 projected onto the dictionary by least squares on the training states)."""
    Psi = lift(model, X)
    b2 = np.linalg.lstsq(Psi, X ** 2, rcond=None)[0]
    z = lift(model, e0.reshape(-1, 3)).reshape(*e0.shape[:2], -1).mean(axis=1)
    KT, means, secs = model.K.numpy().T, [], []
    for _ in range(L + 1):
        means.append(z[:, :3]), secs.append(z @ b2)
        z = z @ KT
    mean, sec = np.stack(means, 1), np.stack(secs, 1)
    return mean, np.sqrt(np.clip(sec - mean ** 2, 0, None))


def mp_corr(model, x0, mu0, k):
    """Matrix-power C(k) without rollouts: B K^k (Psi_0^T X_0 / M) - mu0^2 (diagonal)."""
    Z0 = lift(model, x0)
    A = np.linalg.matrix_power(model.K.numpy(), k) @ (Z0.T @ x0 / len(x0))
    return np.diag(A[:x0.shape[1]]) - mu0 ** 2


def evaluate(model, name, T, X):
    """Every statistic of one model under both protocols."""
    s, L = SETUP[name], SETUP[name]["L"]
    W, x0, sigma, out = T["W"], T["x0"], T["sigma"], {}
    for p in koopman.PROTOCOLS:
        pred = roll(model, x0, L, p)
        ok = np.isfinite(pred).all(axis=(1, 2))
        C = metrics.lagged_corr(pred[ok], x0[ok], T["mu0"])
        if p == "matrix_power":                 # same C as c^T K^k G c; differs only by roundoff (cond(G) up to 1e17)
            out["identity_dev"] = float(np.max(np.abs(mp_corr(model, x0, T["mu0"], 10) - C[10]) / C[0]))
            assert out["identity_dev"] < 1e-2, out["identity_dev"]
        r = dict(bad=int((~ok).sum()), path=err(pred[ok], W[ok], sigma), C=C, corr=corr_err(C, T["C"]),
                 spec=metrics.tv_distance(metrics.corr_spectrum(C), T["spec"]))
        for rad in RADII:
            e0, tmean, tstd = T["ens"][rad]
            if p == "matrix_power":
                emean, estd = mp_ensemble(model, e0, X, L)
            else:
                pe = roll(model, e0.reshape(-1, 3), L, p).reshape(*e0.shape[:2], L + 1, 3)
                with np.errstate(all="ignore"):
                    pe[~np.isfinite(pe).all(axis=(2, 3))] = np.nan
                    emean, estd = np.nanmean(pe, axis=1), np.nanstd(pe, axis=1)
            r[f"ens_mean_{rad}"], r[f"ens_std_{rad}"] = err(emean, tmean, sigma), err(estd, tstd, sigma)
        out[p] = r
    free = koopman.reprojection(model, T["test"][:, 0], s["free"])[:, s["free"] // 4:]
    okf = np.isfinite(free).all(axis=(1, 2)) & (np.abs(free - T["m"]).max(axis=(1, 2)) < 10 * sigma)
    f = free[okf]
    out["free"] = dict(bad=int((~okf).sum()), psd=psd(f, s["nperseg"]) if len(f) else None,
                       acov=metrics.time_autocov(f, L) if len(f) else None,
                       climate=np.stack([f.reshape(-1, 3).mean(axis=0), f.reshape(-1, 3).std(axis=0)])
                       if len(f) else None)
    if len(f):
        out["free"]["psd_tv"] = metrics.tv_distance(out["free"]["psd"], T["psd"])
    return out


def save_truth(path, T):
    """The truth arrays the figures need (not the big ones); the per-radius dicts flattened to key_radius."""
    np.savez(path, **{k: v for k, v in T.items() if k not in ("ens", "W", "x0", "test", "mp_ens_mean", "mp_ens_std")},
             **{f"{k}_{r}": T[k][r] for k in ("mp_ens_mean", "mp_ens_std") for r in RADII})


def run(name):
    torch.set_num_threads(int(os.environ.get("LSB_DJOB_NUMPROC", 4)))
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    T = truth(name)
    save_truth(d / "truth.npz", T)
    print(f"{name}: truth done, {len(T['x0'])} starting points, sigma {T['sigma']:.3g}", flush=True)
    X = data.load(name, "train").pairs()[0]
    sel = runs.selected().query("system == @name")
    rows = []
    for row, seed in runs.jobs(sel):
        tag = f"{row['config']}_s{seed}"
        try:
            model = koopman.load(runs.model_path("models/final", name, row["config"], seed))[0]
            res = evaluate(model, name, T, X)
        except Exception as e:                  # LSN-019: record and keep going
            print(f"FAILED {tag}: {e!r}", flush=True)
            rows.append(dict(system=name, dictionary=row["dictionary"], config=row["config"], seed=seed,
                             failed=repr(e)))
            continue
        dev = res.pop("identity_dev")
        flat = {f"{p}_{k}": v for p, r in res.items() for k, v in r.items() if v is not None}
        np.savez(d / f"{tag}.npz", **flat)
        lam = np.abs(np.linalg.eigvals(model.K.numpy())).max()
        selected_for = sel[sel.config == row["config"]].protocol.tolist()
        rows.append(dict(system=name, dictionary=row["dictionary"], config=row["config"], seed=seed,
                         selected_for=json.dumps(selected_for), max_abs_eig=lam, mp_identity_dev=dev, failed="",
                         **{f"{p}_bad": res[p]["bad"] for p in res},
                         **{f"{p}_spec_tv": res[p]["spec"] for p in koopman.PROTOCOLS},
                         free_psd_tv=res["free"].get("psd_tv", np.nan)))
        pd.DataFrame(rows).to_csv(d / "models.csv", index=False)
        print(f"{tag}: done (MP bad {res['matrix_power']['bad']}, RP bad {res['reprojection']['bad']}, "
              f"free bad {res['free']['bad']}, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB)",
              flush=True)


# ---------------------------------------------------------------------------- figures and summary

DICTS = ("Gaussian", "TPS", "Hermite", "MLP", "MixFunn")
MARKERS = dict(zip(DICTS, "osD^v"))
NAMES = {"matrix_power": "matrix power", "reprojection": "reprojection"}
TITLES = {"lorenz": "Lorenz-63", "rossler": "Rössler", "thomas": "Thomas"}
TABLE_COLS = [("path", "mid"), ("corr", "mid"), ("corr", "long"), ("ens_mean_0.2", "mid")]


def curves(name, key):
    """{(dictionary, protocol): mean over seeds of `protocol_key`} for each protocol's own selection."""
    d, sel, out = OUT / name, runs.selected().query("system == @name"), {}
    for r in sel.itertuples():
        seeds = [np.load(d / f"{r.config}_s{s}.npz") for s in range(r.n_seeds) if (d / f"{r.config}_s{s}.npz").exists()]
        k = f"{r.protocol}_{key}"
        if seeds and k in seeds[0]:
            out[(r.dictionary, r.protocol)] = np.mean([z[k] for z in seeds], axis=0)
    return out


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = dict(zip(DICTS, plt.cm.viridis(np.linspace(0, 0.9, len(DICTS)))))
    style = lambda dic, p: dict(color=colours[dic], marker=MARKERS[dic], markevery=0.1, ms=4, lw=1.2,
                                ls="-" if p == "matrix_power" else "--", label=f"{dic}, {NAMES[p]}")
    names = [n for n in SETUP if (OUT / n / "truth.npz").exists()]
    T = {n: np.load(OUT / n / "truth.npz") for n in names}
    t = lambda n: np.arange(SETUP[n]["L"] + 1) * float(T[n]["dt"])

    def marks(ax, n):
        ax.axvline(SETUP[n]["sel"] * float(T[n]["dt"]), color="0.6", ls=":", lw=1)
        if 1 / SETUP[n]["lam"] <= t(n)[-1]:
            ax.axvline(1 / SETUP[n]["lam"], color="0.6", ls="-.", lw=1)

    def grid(cols, title_of, fill, fname, ylog=True, pdf=None):
        fig, axs = plt.subplots(len(names), len(cols), figsize=(4.2 * len(cols), 3.0 * len(names)), squeeze=False)
        for i, n in enumerate(names):
            for j, c in enumerate(cols):
                ax = axs[i, j]
                ax.set_title(f"{TITLES[n]}: {title_of(c)}", fontsize=9)
                fill(ax, n, c)
                marks(ax, n)
                if ylog:
                    ax.set_yscale("log")
                ax.set_xlabel("lag (time units)")
        legend(fig, axs)
        fig.savefig(OUT / fname, dpi=130)
        if pdf:
            save_pdf(fig, pdf)
        plt.close(fig)

    def errs(ax, n, key, ref):
        sm = (lambda y: y) if key == "path" else lambda y: smooth(y, SETUP[n]["L"] // 25)
        for (dic, p), y in curves(n, key).items():
            ax.plot(t(n), sm(y), **style(dic, p))
        ax.plot(t(n), sm(ref), color="k", ls=":", lw=2, label="mean predictor")

    def fill_main(ax, n, c):
        if c == "path":
            errs(ax, n, "path", T[n]["mp_path"])
        elif c == "corr":
            errs(ax, n, "corr", T[n]["mp_corr"])
            ax.plot(t(n), smooth(T[n]["noise"], SETUP[n]["L"] // 25), color="0.5", lw=1.5,
                    label="sampling noise of the truth")
        else:
            errs(ax, n, "ens_mean_0.05", T[n]["mp_ens_mean_0.05"])

    grid(["path", "corr", "ens"], {"path": "pathwise error", "corr": "autocorrelation error",
                                   "ens": "ensemble-mean error (blob 0.05σ)"}.get, fill_main,
         "EXP-kind-019-weak-vs-strong.png", pdf="weak_vs_strong.pdf")
    for key, lab in (("ens_mean", "ensemble-mean error"), ("ens_std", "ensemble-spread error")):
        grid(list(RADII), lambda r: f"{lab}, blob {r}σ",
             lambda ax, n, r: errs(ax, n, f"{key}_{r}", T[n][f"mp_{key}_{r}"]), f"EXP-kind-019-{key}.png")

    comp = {"lorenz": 2, "rossler": 0, "thomas": 0}        # Lorenz: z keeps oscillating, x decays in ~2 time units

    def fill_C(ax, n, p):
        i, c = comp[n], "xyz"[comp[n]]
        C0 = T[n]["C"][0, i]
        for (dic, q), C in curves(n, "C").items():
            if q == p:
                ax.plot(t(n), C[:, i] / C0, **style(dic, q))
        ax.plot(t(n), T[n]["C"][:, i] / C0, color="k", lw=2, label="truth")
        ax.set_ylabel(f"C_{c}(k) / C_{c}(0)")
        ax.set_title(f"{TITLES[n]}: autocorrelation of {c}, {NAMES[p]}", fontsize=9)
    grid(list(NAMES), lambda p: "", fill_C, "EXP-kind-019-corr-functions.png", ylog=False)

    def fill_spec(ax, n, c):
        nps = SETUP[n]["nperseg"]
        if c == "mp":
            f = np.arange(SETUP[n]["L"] + 1) / (2 * SETUP[n]["L"] * float(T[n]["dt"]))
            for (dic, p), C in curves(n, "C").items():
                if p == "matrix_power":
                    ax.plot(f, metrics.corr_spectrum(C)[:, 0], **style(dic, p))
            ax.plot(f, T[n]["spec"][:, 0], color="k", lw=2, label="truth")
        else:
            f = np.fft.rfftfreq(nps, float(T[n]["dt"]))
            d, sel = OUT / n, runs.selected().query("system == @n and protocol == 'reprojection'")
            for r in sel.itertuples():
                zs = [np.load(fp) for s in range(r.n_seeds) if (fp := d / f"{r.config}_s{s}.npz").exists()]
                S = [z["free_psd"] for z in zs if "free_psd" in z]
                if S:
                    ax.plot(f, np.mean(S, axis=0)[:, 0], **style(r.dictionary, "reprojection"))
            ax.plot(f, T[n]["psd"][:, 0], color="k", lw=2, label="truth")
        ax.set_yscale("log")
        top = (T[n]["spec"] if c == "mp" else T[n]["psd"])[:, 0].max()
        ax.set_ylim(top * 1e-6, top * 3)       # Blackman-Tukey dips below 0 in the far tail
        ax.set_xlim(0, f[-1] / 4)
        ax.set_xlabel("frequency (1 / time unit)")
    fig_cols = ["mp", "free"]
    fig, axs = plt.subplots(len(names), 2, figsize=(9, 3.0 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        for j, c in enumerate(fig_cols):
            fill_spec(axs[i, j], n, c)
            axs[i, j].set_title(f"{TITLES[n]}: spectrum of x, " + ("matrix power (from C(k))" if c == "mp"
                                else "free-running reprojection (Welch)"), fontsize=9)
    legend(fig, axs)
    fig.savefig(OUT / "EXP-kind-019-spectra.png", dpi=130)
    save_pdf(fig, "spectra_weak.pdf")
    plt.close(fig)
    summary(plt, colours, names, T)


def save_pdf(fig, name):
    """Paper copy of a figure, in results/exp019/paper/ (copied to the paper repo's generated/figures/)."""
    (OUT / "paper").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "paper" / name)


def sig(x, n=3):
    """x to n significant digits, positional, trailing zeros kept: the paper's format (make_paper_tables.sig)."""
    return format(Decimal(f"{x:#.{n}g}".rstrip(".")), "f")


def table():
    """Table weak_ratios.tex from summary.csv: error / mean predictor of each protocol's selection under its own
    protocol (mean over seeds), MP and RP per column of TABLE_COLS; the total-variation distance of the forecast
    power spectrum to the truth (models.csv; not a ratio: the mean predictor has no spectrum); and per system the
    sampling noise of the true autocorrelation over the mean predictor."""
    df = pd.read_csv(OUT / "summary.csv").set_index(["system", "dictionary", "protocol", "quantity", "window"])
    head = ["pathwise, mid", "autocorrelation, mid", "autocorrelation, long", "ensemble mean, mid", "spectrum"]
    ncol = len(head)
    out = ["% generated by scripts/correlations.py table (EXP-kind-019) from results/exp019/summary.csv; do not edit",
           "\\begin{tabular}{ll" + "r" * 2 * ncol + "}", "\\toprule",
           " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in head) + " \\\\",
           "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(ncol)),
           "System & Dictionary & " + " & ".join(["MP", "RP"] * ncol) + " \\\\", "\\midrule"]
    blocks = []
    for n in SETUP:
        lines, m = [], pd.read_csv(OUT / n / "models.csv")
        for i, d in enumerate(DICTS):
            def cell(p, q, w):
                if (n, d, p, q, w) not in df.index:              # no selection (Thomas, Hermite under reprojection)
                    return "--"
                r = df.loc[(n, d, p, q, w)]
                return f"${sig(r['err'] / r['mean_predictor'])}$"
            def spec(p):                                         # total variation of the forecast spectrum, mean over seeds
                v = m[(m.dictionary == d) & m.selected_for.str.contains(p)][f"{p}_spec_tv"]
                return f"${sig(v.mean())}$" if len(v) else "--"
            cells = [cell(p, q, w) for q, w in TABLE_COLS for p in NAMES] + [spec(p) for p in NAMES]
            name = TITLES[n].replace("ö", '\\"o')
            label = f"\\multirow{{{len(DICTS) + 1}}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{label} & {d} & "
                         + " & ".join(cells) + " \\\\")
        noise = []
        for q, w in TABLE_COLS:
            r0 = df.loc[(n, DICTS[0], "matrix_power", q, w)]
            noise.append(f"\\multicolumn{{2}}{{c}}{{${sig(r0['noise'] / r0['mean_predictor'])}$}}" if q == "corr"
                         else "\\multicolumn{2}{c}{--}")
        noise.append("\\multicolumn{2}{c}{--}")
        lines.append(" & sampling noise & " + " & ".join(noise) + " \\\\")
        blocks.append("\n".join(lines))
    out += ["\n\\addlinespace\n".join(blocks), "\\bottomrule", "\\end{tabular}"]
    (OUT / "paper").mkdir(parents=True, exist_ok=True)
    (OUT / "paper" / "weak_ratios.tex").write_text("\n".join(out) + "\n")


def smooth(y, w):
    """Moving RMS over w lags (the oscillating error curves); the first w lags are kept as they are."""
    if w < 2:
        return y
    out = np.sqrt(np.convolve(y ** 2, np.ones(w) / w, mode="same"))
    out[:w] = y[:w]
    return out


def legend(fig, axs):
    seen = {}
    for ax in axs.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))


def summary(plt, colours, names, T):
    """Windowed errors (RMS over the lags of a window) per dictionary and protocol, next to the mean predictor
    and the sampling noise of the truth; written to summary.csv (one row per system, dictionary, protocol,
    quantity and window; mean and min/max over seeds). Windows: mid = [2 x selection horizon, L/2), where
    matrix-power pathwise skill is gone; long = [L/2, L]."""
    quantities = ["path", "corr"] + [f"ens_{q}_{r}" for q in ("mean", "std") for r in RADII]
    rows = []
    for n in names:
        L, h = SETUP[n]["L"], SETUP[n]["sel"]
        windows = {"mid": slice(2 * h, L // 2), "long": slice(L // 2, None)}
        sel = runs.selected().query("system == @n")
        rms = lambda y, w: float(np.sqrt(np.mean(np.asarray(y)[windows[w]] ** 2)))
        for r in sel.itertuples():
            zs = [np.load(fp) for s in range(r.n_seeds) if (fp := OUT / n / f"{r.config}_s{s}.npz").exists()]
            for k in quantities:
                for w in windows:
                    v = [rms(z[f"{r.protocol}_{k}"], w) for z in zs]
                    rows.append(dict(system=n, dictionary=r.dictionary, protocol=r.protocol, quantity=k, window=w,
                                     err=np.mean(v), lo=np.min(v), hi=np.max(v), mean_predictor=rms(T[n][f"mp_{k}"], w),
                                     noise=rms(T[n]["noise"], w) if k == "corr" else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    panels = {("path", "mid"): "pathwise, mid lags", ("corr", "mid"): "autocorrelation, mid lags",
              ("corr", "long"): "autocorrelation, long lags", ("ens_mean_0.2", "mid"): "ensemble mean (0.2σ), mid lags"}
    fig, axs = plt.subplots(len(names), len(panels), figsize=(3.6 * len(panels), 2.8 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        for j, (k, w) in enumerate(panels):
            ax, g = axs[i, j], df[(df.system == n) & (df.quantity == k) & (df.window == w)]
            for xi, dic in enumerate(DICTS):
                for p, dx, face in (("matrix_power", -0.15, None), ("reprojection", 0.15, "none")):
                    row = g[(g.dictionary == dic) & (g.protocol == p)]
                    if len(row):
                        r0 = row.iloc[0]
                        ax.errorbar(xi + dx, r0.err, yerr=[[r0.err - r0.lo], [r0.hi - r0.err]],
                                    marker=MARKERS[dic], color=colours[dic], mfc=face or colours[dic], ls="none",
                                    ms=6, label=f"{NAMES[p]} ({'filled' if face is None else 'open'})" if dic == "MixFunn" else None)
            ax.axhline(g.mean_predictor.iloc[0], color="k", ls=":", lw=2, label="mean predictor")
            if k == "corr":
                ax.axhline(g.noise.iloc[0], color="0.5", lw=1.5, label="sampling noise of the truth")
            ax.set_xticks(range(len(DICTS)), DICTS, fontsize=7)
            ax.set_yscale("log")
            ax.set_title(f"{TITLES[n]}: {panels[k, w]}", fontsize=9)
    legend(fig, axs)
    fig.savefig(OUT / "EXP-kind-019-long-lag.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2])
    elif cmd == "plot":
        plot()
    elif cmd == "table":
        table()
    else:
        raise SystemExit(f"unknown command {cmd}")
