# Revisiting Machine Learning for Koopman Operator Methods

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24783787.svg)](https://doi.org/10.5281/zenodo.24783787)

Code for *Revisiting Machine Learning for Koopman Operator Methods* (Böger, Bohn Lassen, Zagli, Driscoll, Pereira).
It fits fixed (Hermite, thin-plate spline, Gaussian, POD) and learned (MLP, MixFunn) Koopman dictionaries on seven
systems and evaluates every model under the two prediction protocols of the paper: matrix power, `B K^k ψ̄(x0)`, and
coordinate reprojection, the iteration of `F̂(x) = B K ψ̄(x)`.

## Key results

<p align="center">
  <img src="docs/figures/protocols.png" width="100%" alt="Matrix power vs. coordinate reprojection protocols and rows of K">
</p>

*Two prediction protocols from the same fitted dictionary and Koopman matrix `K`: (a) matrix power advances linearly in lifted space; (b) coordinate reprojection iterates a nonlinear state-space surrogate `F̂ = B K ψ̄` and discards the nonlinear-observable rows of `K` (c).*

<p align="center">
  <img src="docs/figures/ratio.png" width="62%" alt="Best fixed RMSE divided by learned RMSE across seven systems">
</p>

*Best fixed-dictionary RMSE divided by learned-dictionary RMSE across all seven systems (above 1 favors learned): under matrix power (a), fixed and learned dictionaries perform within a factor of two with no family consistently dominant; under reprojection (b), learned dictionaries lead strongly on the planar systems, Thomas, and KS, while degree-two Hermite matches them on Lorenz-63 and Rössler.*

<p align="center">
  <img src="docs/figures/limitmap.png" width="100%" alt="Double-well Duffing basins under matrix power and coordinate reprojection">
</p>

*Long-horizon double-well Duffing basins (`t = 100`): matrix-power rollouts leave most initial conditions outside either well (59–96%), whereas coordinate reprojection recovers 95.6–99.9% of the true basins across all five dictionary families.*

<p align="center">
  <img src="docs/figures/attractors.png" width="62%" alt="Chaotic attractor trajectories and normalized prediction error">
</p>

*Chaotic attractors (Lorenz-63, Rössler, Thomas): matrix-power trajectories collapse toward the mean predictor, while reprojection tracks the attractor; degree-two Hermite matches or beats MixFunn on Lorenz-63 and Rössler, whereas MixFunn leads on Thomas.*

## Setup

```bash
uv sync                      # Python 3.10, pinned versions (pyproject.toml)
uv run pytest                # checks of the algebra of Sec. III, about 5 s
```

Data and trained models are in the release assets `data.zip` (119 MB) and `models.zip` (39 MB) on [GitHub Releases](https://github.com/joaoboger/revisiting-koopman-dictionaries/releases/tag/v1.1) and [Zenodo](https://doi.org/10.5281/zenodo.24783787); unzip both in the
repository root. They contain the trajectories of the paper and its trained models (the 166 selected models and the
279 models of the generalization study), converted to this code's format.
`scripts/generate_data.py` regenerates the data instead (see the note on chaotic systems below).

## Reproducing the paper

With the released models every script below runs on a laptop CPU and reproduces the paper's numbers; the outputs are
committed in `results/final/` (and `results/exp019/` for Sec. S4).

| Paper | Command | Output | Time |
|---|---|---|---|
| Tables I–II, Fig. 2, Sec. V A | `uv run python scripts/evaluate.py` | `table_main.csv`, `ratios.csv`, `no_skill.csv` | 10 s |
| Figs. 3 & 10, Sec. V B, App. E Tables VI–VII | `uv run python scripts/analyses.py diagnostics` | `analyses/diagnostics.csv`, `spearman.csv` | 1 min |
| Figs. 4–6, Van der Pol, Tables I–II (VPT) | `uv run python scripts/analyses.py limitmap vdp lyapunov vpt` | `analyses/limitmap.csv`, `vdp.csv`, `vpt.csv` | 20 min |
| Fig. 7, App. C Table IV, Sec. V E, Figs. S1–S2 | `uv run python scripts/spectral.py` | `analyses/spectral*.csv` | 30 s |
| Table III, Sec. V D, Sec. S2 Tables S5–S12 | `uv run python scripts/generalization.py evaluate` | `generalization/*.csv` | 4 min |
| Sec. S4, Fig. S3, Table S13 | `uv run python scripts/correlations.py run <system>`, then `plot` and `table` | `results/exp019/` (`summary.csv`, `paper/`) | 35 min |
| Selection, App. D, Sec. S1 Tables S1–S3 | `uv run python scripts/search.py select` | `results/search/selected_from_runs.csv` | 10 s |

To retrain instead of using the released models:

| | Command | Time |
|---|---|---|
| selected configurations | `uv run python scripts/train.py --device cuda` then `evaluate.py --models models/retrained --out results/retrained` | fixed: minutes; learned: 72 trainings of 5-90 min on a GPU |
| generalization | `uv run python scripts/generalization.py train --device cuda` | 279 trainings |
| MixFunn ablation, App. E | `uv run python scripts/ablation.py train --device cuda`, then `evaluate` | 60 trainings of 300 epochs |
| hyperparameter search | `uv run python scripts/search.py fixed <system>`, `search.py learned <system> MLP` | days of GPU time |

## Structure

```
kind/
  systems.py       vector fields, Kuramoto-Sivashinsky (ETDRK4), initial conditions, dataset settings (Table V)
  data.py          generation, trajectory-level splits, training window, snapshot pairs, holdout regions (Table S4)
  dictionaries.py  psi_bar(x) = [x, 1, psi(x)] for every dictionary family (Sec. IV A)
  koopman.py       ridge estimate of K (Eq. 27), the surrogate F_hat (Eq. 14), both protocols (Eqs. 10, 15)
  train.py         fitting: closed form for fixed dictionaries, joint training for learned ones (Eq. 6)
  metrics.py       pooled RMSE, normalized error (Eq. 29), VPT, settled fraction, lagged correlations and spectra
  diagnostics.py   one-step state error, centred closure residual (Eq. 25), effective rank, cond(G), ablation of K
  spectral.py      eigenpairs of K, ResDMD residuals (App. C), principal eigenvalues, Jacobian of F_hat (Eq. 26)
  selection.py     eligibility and validation-only selection (Sec. IV D)
  runs.py          the selected configurations and their model files
configs/selected.csv          the configuration selected for every system, dictionary and protocol
results/search/validation_runs.csv   validation results of every configuration of the search
scripts/                      one script per part of the paper (table above)
tests/                        numerical checks of Sec. III, dictionary sizes, spectral matching and weak statistics
```

## Conventions

- Lifted states follow the paper: `ψ̄(x) = [x, 1, ψ_2(x), ..., ψ_d(x)]`, `ψ̄(F(x)) ≈ K ψ̄(x)`, `B = [I_n 0]`.
  Batches are rows, so code writes `Z @ K.T`, and `K[:n]` are the state rows used by reprojection.
- `K = argmin ||Ψ_Y − K Ψ_X||² + λ||K||²` with `λ = γ_rel tr(G)/N`, `G = Ψ_X Ψ_Xᵀ/M`, solved by Cholesky; every
  row is an independent ridge regression.
- Training window: the snapshot pairs whose source time lies in `[0, 2.5]` (Thomas `[0, 5]`, KS the whole
  trajectory). A windowed trajectory therefore has 11 pairs and 12 states on the planar systems and 51 pairs on the
  attractors. Validation and test errors are computed on the same window, over 22 steps for Lorenz-63.
- RMSE is pooled over trajectories, steps (step 0 included) and components; a non-finite rollout gives `inf`. In
  the generalization tables, diverging trajectories are excluded from RMSE, MAE and C-index and counted separately.
- Data splits are at the trajectory level (sklearn `train_test_split`, test first, then validation).

## Implementation details that matter for the numbers

- **Learned dictionaries.** Each outer epoch re-solves `K` by ridge on all training pairs, then makes two Adam passes
  over shuffled mini-batches of 512 with `K` fixed, on the mean squared error over all `N` lifted coordinates. The
  learning rate is halved after 20 epochs without improvement of the one-step validation RMSE of the state; training
  stops after 100 such epochs or at 1000. The restored model is the dictionary of the best epoch with the `K` it was
  trained against, i.e. `K` solved at the start of that epoch, one update behind the dictionary. Adam uses
  betas (0.9, 0.999) for the MLP and (0.9, 0.9) for MixFunn.
- **MLP** is residual, as in EDMD with dictionary learning: `h_0 = W x`, `h_{l+1} = h_l + σ(W_l h_l + b_l)`,
  `ψ = W_out h + b`.
- **MixFunn** has one layer. For each feature, first-order neurons apply the bank to affine pre-activations; with
  second-order neurons, two more sets of neurons with inputs `[x_i, x_i x_j (i<j)]` give `g_r` and `g'_s`, and the
  products `g_r g'_s` (`r ≤ s`) join the candidates. A softmax gate (temperature 0.5) mixes the candidates. Functions
  outside the bank are masked: their gate is zero, also in every product that contains them.
- **Stability for selection.** Matrix power: `max|λ(K)| ≤ 1.02` for every seed. Reprojection: rollouts from every
  validation initial condition, over the whole trajectory, stay finite and within three half-widths of the centre of
  the bounding box of the training states.
- **Search.** The MLP default of Li et al. was run with an absolute ridge `λ = 0.1` (`K = (Ψᵀ Ψ + 0.1 I)⁻¹ Ψᵀ Ψ_Y`)
  and is listed as `d3w100_tanh_lr0.0001_legacyK0.1` in `validation_runs.csv`; `search.py` uses `γ_rel = 0.1`.
  It was never selected.

## Reproducibility

The released models reproduce the paper's test errors to 3e-7 (relative) and the derived numbers, except the
Lyapunov exponents (below), which differ in the last digit.
Refitting the fixed dictionaries gives the same k-means centres and the same `K` to 1e-7, except for Gaussian
dictionaries selected with `γ_rel ≤ 1e-12`, whose Gram matrices have condition numbers up to 1e17: their `K` agrees
to a few digits across machines. Training a learned dictionary from the same seed is deterministic on one machine
but not across machines or library builds: rounding differences change the optimization trajectory within a few
epochs, so a retrained model is a new sample. For the double-well MixFunn selected for reprojection, the paper's
three seeds have test RMSE 1.03e-3, 1.06e-3 and 1.38e-3; retraining them with this code on a laptop CPU gave 3.1e-3,
1.02e-3 and 6.7e-4, and the original code gave 8.5e-4 for seed 0 on the same laptop.

`generate_data.py` reproduces the planar and Kuramoto-Sivashinsky trajectories to 1e-11. The chaotic attractors
are integrated through a warm-up of 20-400 time units first, so rounding differences grow and the regenerated
trajectories differ from the released ones (the Lorenz-63 data use β = 2.6666666666667). The Lyapunov exponents
(Benettin method, 6 initial conditions, median) vary in the third digit across machines for the same reason.
