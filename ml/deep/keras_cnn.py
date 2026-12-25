"""The same 1D-CNN as ml/deep/cnn_rul.py, built in Keras with the TensorFlow backend.

Same layers, same 30-cycle windows, same validation engines and normalisation for a
given seed (both use ml.deep.windows.prepare), same optimiser settings, learning-rate
schedule and early stopping on validation RMSE. Two differences are framework
defaults and are left as they are: weight initialisation, and weight decay, which
Keras applies to the weights directly (decoupled, like AdamW) while PyTorch's Adam
adds it to the gradient.

Keras is channels-last, so the (batch, window, sensors) windows go in unchanged.

Compare both frameworks:  python -m ml.deep.compare   (needs requirements-deep.txt)
"""
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np

from ml.data.cmapss import RUL_CAP, SENSORS
from ml.deep.windows import SEED, WINDOW, prepare


def build_model(n_sensors: int = len(SENSORS), window: int = WINDOW) -> keras.Model:
    return keras.Sequential([
        keras.Input(shape=(window, n_sensors)),
        keras.layers.Conv1D(64, 5, padding="same", activation="relu"),
        keras.layers.Conv1D(64, 5, padding="same", activation="relu"),
        keras.layers.Conv1D(128, 3, padding="same", activation="relu"),
        keras.layers.Flatten(),  # keep the time axis, as in the PyTorch model
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1),
    ])


def predict(model: keras.Model, X, mean, std) -> np.ndarray:
    out = model.predict((X - mean) / std, batch_size=1024, verbose=0).ravel()
    return np.clip(out, 0, RUL_CAP)


class ValidationRMSE(keras.callbacks.Callback):
    """Adds `val_rmse` (on clipped predictions, as in the PyTorch loop) to the epoch
    logs, so the callbacks after it can monitor it."""

    def __init__(self, X, y, mean, std):
        super().__init__()
        self.X, self.y, self.mean, self.std = X, y, mean, std

    def on_epoch_end(self, epoch, logs=None):
        logs["val_rmse"] = float(np.sqrt(np.mean((predict(self.model, self.X, self.mean, self.std) - self.y) ** 2)))


def train(df_train, epochs: int = 120, patience: int = 15, val_engines: int = 20, batch: int = 256, seed: int = SEED,
          build=None):
    """`build` swaps in another Keras model (ml/deep/keras_lstm.py) with everything else unchanged."""
    keras.utils.set_random_seed(seed)
    X_tr, y_tr, X_va, y_va, mean, std, n_val = prepare(df_train, val_engines, seed)

    model = (build or build_model)()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3, weight_decay=1e-4), loss="mse")
    history = model.fit(
        (X_tr - mean) / std, y_tr, batch_size=batch, epochs=epochs, shuffle=True, verbose=0,
        callbacks=[
            ValidationRMSE(X_va, y_va, mean, std),  # must come first
            keras.callbacks.ReduceLROnPlateau(monitor="val_rmse", mode="min", factor=0.5, patience=4),
            keras.callbacks.EarlyStopping(monitor="val_rmse", mode="min", patience=patience, restore_best_weights=True),
        ],
    )
    val_rmse = history.history["val_rmse"]
    return model, mean, std, {"val_rmse": float(min(val_rmse)), "epochs_run": len(val_rmse), "val_engines": n_val}
