"""A Keras LSTM for the same RUL task as the 1D-CNN (ml/deep/keras_cnn.py).

Only the model changes: the same 30-cycle windows, validation engines and
normalisation per seed (ml.deep.windows.prepare), and the same optimiser,
learning-rate schedule and early stopping (keras_cnn.train). Two stacked LSTM
layers read the window cycle by cycle; the last hidden state goes through the same
dense head as the CNN (64 units, dropout 0.3, one output).

Train 5 seeds next to the CNNs:  python -m ml.deep.compare --only "Keras LSTM"
"""
from functools import partial

import keras

from ml.data.cmapss import SENSORS
from ml.deep import keras_cnn
from ml.deep.windows import WINDOW

predict = keras_cnn.predict


def build_model(n_sensors: int = len(SENSORS), window: int = WINDOW) -> keras.Model:
    return keras.Sequential([
        keras.Input(shape=(window, n_sensors)),
        keras.layers.LSTM(64, return_sequences=True),
        keras.layers.LSTM(64),  # last hidden state only
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1),
    ])


train = partial(keras_cnn.train, build=build_model)
