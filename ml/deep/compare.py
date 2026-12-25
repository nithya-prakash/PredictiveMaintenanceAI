"""Trains the same 1D-CNN in PyTorch and in Keras (TensorFlow backend), and a Keras
LSTM, with 5 seeds each on FD001 and scores every run once on the official test engines.

For a given seed every model gets the same validation engines and normalisation
(ml.deep.windows.prepare). Several seeds are needed because a single run moves by
1-2 RMSE (see docs/details.md), so one run per model could not tell them apart.
Training runs on the CPU.

Run:  python -m ml.deep.compare                      (needs: pip install -r requirements-deep.txt)
      python -m ml.deep.compare --only "Keras LSTM"   (one model; the others' results in the file are kept)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ml.data.cmapss import DEFAULT_DIR, download, load_test, load_train
from ml.deep.windows import make_windows, nasa_score

SEEDS = range(5)
RESULTS_PATH = Path("evaluation/results/deep_rul_frameworks.json")
PROTOCOL = "FD001 official test engines, last cycle, RUL capped at 125; same validation engines per seed"


def _pytorch():
    from ml.deep import cnn_rul
    return cnn_rul.train, cnn_rul._predict, lambda m: sum(p.numel() for p in m.parameters())


def _keras_cnn():
    from ml.deep import keras_cnn
    return keras_cnn.train, keras_cnn.predict, lambda m: m.count_params()


def _keras_lstm():
    from ml.deep import keras_lstm
    return keras_lstm.train, keras_lstm.predict, lambda m: m.count_params()


# Imported only when trained, so one model can run without the other framework installed.
MODELS = {"PyTorch": _pytorch, "Keras (TensorFlow)": _keras_cnn, "Keras LSTM": _keras_lstm}


def _scores(y, pred) -> dict:
    return {"rmse": float(np.sqrt(np.mean((pred - y) ** 2))), "mae": float(np.mean(np.abs(pred - y))),
            "nasa_score": nasa_score(y, pred)}


def _summary(runs: list[dict]) -> dict:
    keys = ["rmse", "mae", "nasa_score", "val_rmse", "epochs_run", "train_seconds"]
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))} for k in keys}


def merge_results(existing: dict | None, new: dict[str, dict]) -> dict:
    """Adds or replaces the models in `new`; every other model already in the file is kept as it was."""
    result = {"protocol": PROTOCOL, "seeds": list(SEEDS), "frameworks": {}}
    if existing:
        if existing.get("seeds") != list(SEEDS):
            raise ValueError("the results file used other seeds; rerun all models")
        result["frameworks"].update(existing.get("frameworks", {}))
    result["frameworks"].update(new)
    return result


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Train and score the RUL models over 5 seeds.")
    parser.add_argument("--only", action="append", choices=list(MODELS), help="train only this model (repeatable)")
    args = parser.parse_args(argv)
    names = args.only or list(MODELS)

    data_dir = download(DEFAULT_DIR)
    df_train = load_train(data_dir)
    X, y, _ = make_windows(load_test(data_dir), last_only=True)
    new = {}
    for name in names:
        train, predict, count = MODELS[name]()
        runs = []
        for seed in SEEDS:
            start = time.perf_counter()
            model, mean, std, info = train(df_train, seed=seed)
            seconds = time.perf_counter() - start
            runs.append({"seed": seed, **_scores(y, predict(model, X, mean, std)), **info, "train_seconds": round(seconds, 1)})
            print(name, runs[-1], flush=True)
        new[name] = {"parameters": int(count(model)), "summary": _summary(runs), "runs": runs}
    existing = json.loads(RESULTS_PATH.read_text()) if args.only and RESULTS_PATH.exists() else None
    result = merge_results(existing, new)
    RESULTS_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v["summary"]["rmse"] for k, v in result["frameworks"].items()}, indent=2))


if __name__ == "__main__":
    main()
