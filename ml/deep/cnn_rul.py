"""1D-CNN RUL regressor on 30-cycle sensor windows (optional benchmark; needs torch).

Same protocol as the tree models: target is RUL capped at 125, selection uses
engine-wise validation (20 training engines held out for early stopping), and the
official test engines are used once, for the final number at each engine's last
cycle. Short histories are left-padded by repeating the first reading.

Run:  python -m ml.deep.cnn_rul          (needs: pip install -r requirements-deep.txt)
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.data.cmapss import DEFAULT_DIR, RUL_CAP, SENSORS, download, load_test, load_train
from ml.deep.windows import SEED, WINDOW, make_windows, nasa_score, prepare  # noqa: F401 (re-exported)

RESULTS_PATH = Path("evaluation/results/deep_rul.json")
MODEL_PATH = Path("models/cnn_rul.pt")


class CNN(nn.Module):
    def __init__(self, n_sensors: int = len(SENSORS), window: int = WINDOW):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_sensors, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Flatten(),  # keep the time axis: where in the window the change happens matters
            nn.Linear(128 * window, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1),
        )

    def forward(self, x):  # x: (batch, window, sensors)
        return self.net(x.transpose(1, 2)).squeeze(-1)


def _predict(model, X, mean, std) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy((X - mean) / std)).numpy()
    return np.clip(out, 0, RUL_CAP)


def train(df_train, epochs: int = 120, patience: int = 15, val_engines: int = 20, batch: int = 256, seed: int = SEED):
    torch.manual_seed(seed)
    X_tr, y_tr, X_va, y_va, mean, std, n_val = prepare(df_train, val_engines, seed)

    model, loss_fn = CNN(), nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    Xt, yt = torch.from_numpy((X_tr - mean) / std), torch.from_numpy(y_tr)
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        val_rmse = float(np.sqrt(np.mean((_predict(model, X_va, mean, std) - y_va) ** 2)))
        sched.step(val_rmse)
        if val_rmse < best:
            best, best_state, stale = val_rmse, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, mean, std, {"val_rmse": best, "epochs_run": epoch + 1, "val_engines": n_val}


def main():
    data_dir = download(DEFAULT_DIR)
    model, mean, std, info = train(load_train(data_dir))
    X, y, _ = make_windows(load_test(data_dir), last_only=True)
    pred = _predict(model, X, mean, std)
    result = {"model": "1D-CNN (30-cycle windows)", "protocol": "FD001 official test engines, last cycle, capped RUL",
              "rmse": float(np.sqrt(np.mean((pred - y) ** 2))), "mae": float(np.mean(np.abs(pred - y))),
              "nasa_score": nasa_score(y, pred), **info}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, MODEL_PATH)
    RESULTS_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
