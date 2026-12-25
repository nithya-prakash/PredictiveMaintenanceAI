"""The comparison's results file: training one model must not drop the others' results."""
import pytest

from ml.deep.compare import MODELS, SEEDS, merge_results


def entry(rmse: float) -> dict:
    return {"parameters": 1, "summary": {"rmse": {"mean": rmse, "std": 0.1}}, "runs": []}


def test_one_model_is_added_and_the_others_are_kept():
    existing = {"seeds": list(SEEDS), "frameworks": {"PyTorch": entry(14.69), "Keras (TensorFlow)": entry(14.55)}}
    merged = merge_results(existing, {"Keras LSTM": entry(16.0)})
    assert list(merged["frameworks"]) == ["PyTorch", "Keras (TensorFlow)", "Keras LSTM"]
    assert merged["frameworks"]["PyTorch"] == entry(14.69)


def test_a_rerun_replaces_only_that_model():
    existing = {"seeds": list(SEEDS), "frameworks": {"PyTorch": entry(14.69), "Keras LSTM": entry(16.0)}}
    merged = merge_results(existing, {"Keras LSTM": entry(15.0)})
    assert merged["frameworks"]["Keras LSTM"] == entry(15.0) and merged["frameworks"]["PyTorch"] == entry(14.69)


def test_results_from_other_seeds_are_not_mixed_in():
    with pytest.raises(ValueError, match="other seeds"):
        merge_results({"seeds": [0, 1], "frameworks": {"PyTorch": entry(14.0)}}, {"Keras LSTM": entry(16.0)})


def test_every_model_can_be_chosen():
    assert list(MODELS) == ["PyTorch", "Keras (TensorFlow)", "Keras LSTM"]
