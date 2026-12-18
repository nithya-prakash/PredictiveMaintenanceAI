import numpy as np
import pytest

pytest.importorskip("tensorflow")  # optional benchmark: skipped when TensorFlow isn't installed

from ml.data.cmapss import SENSORS, load_test, load_train  # noqa: E402
from ml.deep.keras_cnn import build_model, predict, train  # noqa: E402
from ml.deep.windows import WINDOW, make_windows, prepare  # noqa: E402


def test_model_output_shape():
    out = build_model()(np.zeros((4, WINDOW, len(SENSORS)), dtype=np.float32))
    assert tuple(out.shape) == (4, 1)


def test_same_number_of_parameters_as_the_pytorch_model():
    pytest.importorskip("torch")
    from ml.deep.cnn_rul import CNN

    torch_params = sum(p.numel() for p in CNN().parameters())
    assert build_model().count_params() == torch_params


def test_split_depends_only_on_the_seed(fixture_dir):
    df = load_train(fixture_dir)
    a, b = prepare(df, seed=3), prepare(df, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a[:6], b[:6]))


def test_training_runs_and_stays_within_the_rul_range(fixture_dir):
    model, mean, std, info = train(load_train(fixture_dir), epochs=2, patience=2)
    X, _, _ = make_windows(load_test(fixture_dir), last_only=True)
    pred = predict(model, X, mean, std)
    assert info["epochs_run"] >= 1 and np.isfinite(info["val_rmse"])
    assert pred.min() >= 0 and pred.max() <= 125
