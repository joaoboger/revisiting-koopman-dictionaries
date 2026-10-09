"""Fitting a dictionary and its Koopman matrix (paper Sec. IV A-C, "Training")."""
import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from kind import dictionaries
from kind.koopman import KoopmanModel, as_tensor, ridge_koopman

LEARNED = ("mlp", "mixfunn")


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def fit(spec, X, Y, Xval, Yval, gamma_rel, seed, **training):
    """Build the dictionary of `spec` and fit it to the snapshot pairs (X, Y) [M, n] (numpy)."""
    seed_everything(seed)
    dictionary = dictionaries.build(spec, X.shape[1])
    if spec["kind"] in LEARNED:
        return train_learned(dictionary, X, Y, Xval, Yval, gamma_rel, **training)
    dictionary.fit(X)
    with torch.no_grad():
        K = ridge_koopman(dictionary(as_tensor(X)), dictionary(as_tensor(Y)), gamma_rel)
    return KoopmanModel(dictionary, K, X.shape[1]), {}


def train_learned(dictionary, X, Y, Xval, Yval, gamma_rel, lr, betas=(0.9, 0.999), epochs=1000, patience=100,
                  passes_per_K=2, batch_size=512, device="cpu"):
    """Joint training of a learned dictionary and K on the closure loss ||psi_bar(Y) - K psi_bar(X)||^2
    (paper Eq. 6), as in EDMD with dictionary learning:

      every outer epoch: K <- ridge solution for the current dictionary (Eq. 27, on all training pairs);
                         then `passes_per_K` passes of Adam over shuffled mini-batches with K fixed,
                         on the mean squared error over all N lifted coordinates;
                         one-step validation error of the state, RMSE of B K psi_bar(x) against y.
    The learning rate is halved after 20 epochs without improvement of the validation error, training stops
    after `patience` epochs without improvement, and the dictionary of the best epoch is restored together
    with the K it was trained and validated with (solved at the start of that epoch)."""
    n = X.shape[1]
    dictionary.to(device)
    X, Y, Xval, Yval = (as_tensor(a).to(device) for a in (X, Y, Xval, Yval))
    model = KoopmanModel(dictionary, torch.zeros(1), n).to(device)
    optimizer = torch.optim.Adam(dictionary.parameters(), lr=lr, betas=tuple(betas))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)
    loader = DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=True)

    best = dict(val=np.inf, epoch=-1, state=None)
    history = []
    for epoch in range(epochs):
        with torch.no_grad():
            model.K = ridge_koopman(dictionary(X), dictionary(Y), gamma_rel)
        dictionary.train()
        for _ in range(passes_per_K):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = torch.mean((dictionary(yb) - model.one_step(xb)) ** 2)
                loss.backward()
                optimizer.step()
        dictionary.eval()
        with torch.no_grad():
            val = float(torch.sqrt(torch.mean((model.surrogate(Xval) - Yval) ** 2)))
        scheduler.step(val)
        history.append(dict(epoch=epoch, loss=float(loss), val_one_step_rmse=val, lr=optimizer.param_groups[0]["lr"]))
        if val < best["val"]:
            best = dict(val=val, epoch=epoch, state=copy.deepcopy(model.state_dict()))
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"])
    return model.cpu(), dict(best_epoch=best["epoch"], best_val_one_step_rmse=best["val"], epochs_run=epoch + 1,
                             history=history)
