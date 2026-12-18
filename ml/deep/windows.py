"""Data side of the 1D-CNN benchmark, shared by the PyTorch and Keras models:
sensor windows, the engine-wise validation split, and the NASA score. No
deep-learning framework is imported here."""
import numpy as np

from ml.data.cmapss import SENSORS

WINDOW = 30
SEED = 42


def nasa_score(y_true, y_pred) -> float:
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def make_windows(df, window: int = WINDOW, last_only: bool = False):
    """(n, window, n_sensors) float32 windows ending at each cycle (or only each
    engine's last cycle), the capped-RUL labels, and each window's engine id."""
    X, y, ids = [], [], []
    for engine_id, g in df.groupby("engine_id"):
        values = g.sort_values("cycle")[SENSORS].to_numpy(dtype=np.float32)
        labels = g.sort_values("cycle")["rul_capped"].to_numpy(dtype=np.float32)
        padded = np.vstack([np.repeat(values[:1], window - 1, axis=0), values])
        ends = [len(values) - 1] if last_only else range(len(values))
        for i in ends:
            X.append(padded[i:i + window])
            y.append(labels[i])
            ids.append(engine_id)
    return np.stack(X), np.asarray(y, dtype=np.float32), np.asarray(ids)


def prepare(df_train, val_engines: int = 20, seed: int = SEED):
    """Engine-wise split into training and validation engines, their windows, and
    normalisation statistics from the training windows only. Shared by the PyTorch
    and Keras models, so both see exactly the same data for a given seed."""
    rng = np.random.default_rng(seed)
    engines = df_train["engine_id"].unique()
    val_ids = set(rng.choice(engines, size=min(val_engines, max(1, len(engines) // 5)), replace=False))
    tr, va = df_train[~df_train["engine_id"].isin(val_ids)], df_train[df_train["engine_id"].isin(val_ids)]
    X_tr, y_tr, _ = make_windows(tr)
    X_va, y_va, _ = make_windows(va)
    mean, std = X_tr.mean(axis=(0, 1)), X_tr.std(axis=(0, 1)) + 1e-6
    return X_tr, y_tr, X_va, y_va, mean, std, len(val_ids)
