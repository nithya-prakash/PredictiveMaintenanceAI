"""Trains the same 1D-CNN in PyTorch and in Keras (TensorFlow backend) with 5 seeds
each on FD001 and scores every run once on the official test engines.

For a given seed both frameworks get the same validation engines and normalisation
(ml.deep.windows.prepare). Several seeds are needed because a single run moves by
1-2 RMSE (see docs/details.md), so one run per framework could not tell them apart.
Training runs on the CPU in both frameworks.

Run:  python -m ml.deep.compare          (needs: pip install -r requirements-deep.txt)
"""
import json
import time
from pathlib import Path

import numpy as np

from ml.data.cmapss import DEFAULT_DIR, download, load_test, load_train
from ml.deep import keras_cnn
from ml.deep import cnn_rul
from ml.deep.windows import make_windows, nasa_score

SEEDS = range(5)
RESULTS_PATH = Path("evaluation/results/deep_rul_frameworks.json")


def _scores(y, pred) -> dict:
    return {"rmse": float(np.sqrt(np.mean((pred - y) ** 2))), "mae": float(np.mean(np.abs(pred - y))),
            "nasa_score": nasa_score(y, pred)}


def _summary(runs: list[dict]) -> dict:
    keys = ["rmse", "mae", "nasa_score", "val_rmse", "epochs_run", "train_seconds"]
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))} for k in keys}


def main():
    data_dir = download(DEFAULT_DIR)
    df_train = load_train(data_dir)
    X, y, _ = make_windows(load_test(data_dir), last_only=True)
    frameworks = {
        "PyTorch": (cnn_rul.train, cnn_rul._predict, lambda m: sum(p.numel() for p in m.parameters())),
        "Keras (TensorFlow)": (keras_cnn.train, keras_cnn.predict, lambda m: m.count_params()),
    }
    result = {"protocol": "FD001 official test engines, last cycle, RUL capped at 125; same validation engines per seed",
              "seeds": list(SEEDS), "frameworks": {}}
    for name, (train, predict, count) in frameworks.items():
        runs = []
        for seed in SEEDS:
            start = time.perf_counter()
            model, mean, std, info = train(df_train, seed=seed)
            seconds = time.perf_counter() - start
            runs.append({"seed": seed, **_scores(y, predict(model, X, mean, std)), **info, "train_seconds": round(seconds, 1)})
            print(name, runs[-1], flush=True)
        result["frameworks"][name] = {"parameters": int(count(model)), "summary": _summary(runs), "runs": runs}
    RESULTS_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v["summary"]["rmse"] for k, v in result["frameworks"].items()}, indent=2))


if __name__ == "__main__":
    main()
