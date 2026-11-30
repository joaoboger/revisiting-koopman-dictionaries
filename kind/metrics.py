"""Prediction metrics (paper Sec. IV G). Rollouts are arrays [n_traj, n_steps + 1, n] with the initial state
first, so step 0 (zero error) is part of every pooled error, as in the paper's tables."""
import numpy as np

# ---------------------------------------------------------------------------- errors


def rmse(pred, true, horizon=None):
    """RMSE pooled over trajectories, steps 0..horizon and components; inf if any prediction is not finite
    (the selection metric and Table IV)."""
    if horizon is not None:
        pred, true = pred[:, :horizon + 1], true[:, :horizon + 1]
    if not np.isfinite(pred).all():
        return np.inf
    with np.errstate(over="ignore"):
        return float(np.sqrt(np.mean((pred - true) ** 2)))


def diverged(pred, true):
    """Trajectories with a non-finite prediction or an overflowing squared error."""
    with np.errstate(over="ignore", invalid="ignore"):
        se = ((pred - true) ** 2).reshape(len(pred), -1).sum(axis=1)
    return ~np.isfinite(pred.reshape(len(pred), -1)).all(axis=1) | ~np.isfinite(se)


def concordance_index(true, pred):
    """C-index per component over all pairs of points with different true values: the fraction whose
    predicted order agrees (a predicted tie counts 1/2, as in the original code: added on top), then the mean
    over components."""
    scores = []
    for t, p in zip(true.T, pred.T):
        concordant = permissible = 0.0
        for i in range(len(t) - 1):
            dt, dp = t[i + 1:] - t[i], p[i + 1:] - p[i]
            ok = dt != 0
            permissible += ok.sum()
            concordant += np.sum((dt[ok] > 0) == (dp[ok] > 0)) + 0.5 * np.sum(dp[ok] == 0)
        if permissible:
            scores.append(concordant / permissible)
    return float(np.mean(scores)) if scores else np.nan


def generalization_metrics(pred, true):
    """RMSE, MAE (pooled over the trajectories that stay finite) and C-index, for the generalization
    tables; diverging trajectories are counted separately."""
    bad = diverged(pred, true)
    p, t = pred[~bad], true[~bad]
    flat_p, flat_t = p.reshape(-1, p.shape[-1]), t.reshape(-1, t.shape[-1])
    if len(flat_t) > 12000:
        keep = np.linspace(0, len(flat_t) - 1, 12000, dtype=int)
        flat_p, flat_t = flat_p[keep], flat_t[keep]
    return dict(rmse=float(np.sqrt(np.mean((p - t) ** 2))), mae=float(np.mean(np.abs(p - t))),
                c_index=concordance_index(flat_t, flat_p), n_diverged=int(bad.sum()))


def state_scale(X):
    """sigma with sigma^2 = mean ||x - x_mean||^2 over the training states (paper Eq. 30)."""
    return float(np.sqrt(np.mean(np.sum((X - X.mean(axis=0)) ** 2, axis=1))))


def normalized_rmse(pred, true, sigma, horizon=None):
    """RMS over trajectories and steps of e_k = ||x_hat_k - x_k|| / sigma."""
    return rmse(pred, true, horizon) * np.sqrt(true.shape[-1]) / sigma


def valid_prediction_time(pred, true, sigma, threshold=0.5):
    """Per trajectory, the first step with e_k > threshold; trajectories that stay valid get the last step
    and are reported as censored."""
    with np.errstate(all="ignore"):
        e = np.linalg.norm(pred - true, axis=-1) / sigma
    exceeded = ~(e <= threshold)                    # a non-finite error counts as exceeded
    censored = ~exceeded.any(axis=1)
    steps = np.where(censored, true.shape[1] - 1, np.argmax(exceeded, axis=1))
    return steps, censored


def no_skill(X_train, true, horizon=None):
    """RMSE of the mean predictor (x_hat_k = mean training state) and of persistence (x_hat_k = x_0)."""
    mean = np.broadcast_to(X_train.mean(axis=0), true.shape)
    persistence = np.broadcast_to(true[:, :1], true.shape)
    return dict(mean_predictor=rmse(mean, true, horizon), persistence=rmse(persistence, true, horizon))


# ---------------------------------------------------------------------------- settled fraction


TAIL = 0.10             # the last 10% of the steps


def tail(traj):
    return traj[:, -max(1, round(TAIL * traj.shape[1])):]


def duffing_equilibria(alpha, beta=1.0):
    """Stable equilibria x* (v = 0): 0 for the single well, +-1 for the double well."""
    return [0.0] if alpha > 0 else [-np.sqrt(-alpha / beta), np.sqrt(-alpha / beta)]


def duffing_limit(traj, equilibria, tol=0.3):
    """Index of the stable equilibrium the tail mean lies at (|x - x*| <= tol and |v| <= tol), or -1."""
    end = tail(traj)
    with np.errstate(all="ignore"):
        x, v = end[..., 0].mean(axis=1), end[..., 1].mean(axis=1)
    d = np.abs(x[:, None] - np.array(equilibria)[None, :])
    nearest = d.argmin(axis=1)
    ok = np.isfinite(end).all(axis=(1, 2)) & (np.abs(v) <= tol) & (d.min(axis=1) <= tol)
    return np.where(ok, nearest, -1)


def settled_duffing(pred, true, equilibria):
    """% of trajectories whose prediction settles at the same stable equilibrium as the truth."""
    p, t = duffing_limit(pred, equilibria), duffing_limit(true, equilibria)
    return 100.0 * float(np.mean((p == t) & (t >= 0)))


def limit_cycle(true, n_bins=48):
    """Radius r0(theta) of the limit cycle from the tails of the true trajectories (median per angle bin,
    periodic interpolation), and the median radius."""
    pts = tail(true).reshape(-1, 2)
    r, th = np.hypot(*pts.T), np.arctan2(pts[:, 1], pts[:, 0])
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    b = np.clip(np.digitize(th, edges) - 1, 0, n_bins - 1)
    r0 = np.array([np.median(r[b == k]) if np.any(b == k) else np.nan for k in range(n_bins)])
    ok = np.isfinite(r0)
    r0[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), r0[ok], period=n_bins)
    th_ext, r0_ext = np.concatenate([centres - 2 * np.pi, centres, centres + 2 * np.pi]), np.tile(r0, 3)
    return lambda theta: np.interp(theta, th_ext, r0_ext), float(np.median(r))


def settled_vdp(pred, true, rel_tol=0.1):
    """% of predicted trajectories whose tail lies on the limit cycle: mean |r - r0(theta)| below 10% of the
    median limit-cycle radius."""
    r0, r_ref = limit_cycle(true)
    end = tail(pred)
    with np.errstate(all="ignore"):
        dev = np.abs(np.hypot(end[..., 0], end[..., 1]) - r0(np.arctan2(end[..., 1], end[..., 0]))).mean(axis=1)
    on_cycle = np.isfinite(end).all(axis=(1, 2)) & (dev <= rel_tol * r_ref)
    return 100.0 * float(np.mean(on_cycle))


# ---------------------------------------------------------------------------- weak statistics (EXP-kind-019)


def lagged_corr(pred, x0, mean):
    """C(k) = <f(x_k) f(x_0)> - <f>^2 for every state component f, averaged over the starting points x0 [B, n],
    from predictions pred [B, L + 1, n]; mean = <f> under the sampling measure. For matrix power this is
    B K^k G c (the correlation form of Colbrook's DMD-Multiverse, Lorenz_mpEDMD_example.m)."""
    return np.einsum("bkn,bn->kn", pred, x0) / len(x0) - mean ** 2


def corr_spectrum(C):
    """Power spectrum from a correlation function C [L + 1, n] (Blackman-Tukey, Hann lag window), normalized to
    sum 1 per component; frequencies are rfft bins of 2L samples."""
    L = len(C) - 1
    w = 0.5 * (1 + np.cos(np.pi * np.arange(L + 1) / (L + 1)))[:, None]
    c = C * w
    S = np.fft.rfft(np.concatenate([c, c[-1:0:-1]]), axis=0).real
    return S / S.sum(axis=0)


def time_autocov(x, L):
    """Time-averaged autocovariance of trajectories x [B, T, n] up to lag L, averaged over trajectories."""
    x = x - x.mean(axis=(0, 1))
    T = x.shape[1]
    f = np.fft.rfft(x, 2 * T, axis=1)
    ac = np.fft.irfft(f * f.conj(), axis=1)[:, :L + 1] / (T - np.arange(L + 1))[None, :, None]
    return ac.mean(axis=0)


def tv_distance(p, q):
    """Total-variation distance between normalized spectra [n_freq, n], mean over components."""
    return float(np.mean(0.5 * np.abs(p - q).sum(axis=0)))
