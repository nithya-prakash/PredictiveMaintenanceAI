"""
Confidence intervals and paired tests for the final FD001 test results.

The 100 test engines are the unit of resampling. RUL metrics use the official
protocol (one prediction per engine, at its last cycle). The failure classifier is
scored on every test cycle, so its bootstrap resamples whole engines (cluster
bootstrap): cycles of one engine are not independent.

- RMSE, MAE and NASA score per RUL model: 95% percentile bootstrap interval.
- Selected model vs each other model: RMSE difference with a paired bootstrap
  interval, and a two-sided randomization test (swap the two models' predictions
  per engine at random).
- Interval coverage at the last cycle: 95% Wilson interval.
- Failure classifier: PR-AUC and ROC-AUC with a 95% cluster-bootstrap interval.

Run:  python -m evaluation.stats   (after training; writes evaluation/results/stats.json)
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.run_all import RESULTS, rebuild
from ml.data.cmapss import DEFAULT_DIR, download, load_test, load_train
from ml.features.preprocessing import FEATURE_COLS, build_features
from ml.training.train import BUNDLE_PATH

RESAMPLES = 10_000
CLUSTER_RESAMPLES = 2_000
SEED = 0


def rmse(err):
    return float(np.sqrt(np.mean(err ** 2, axis=-1)))


def nasa(err):
    return float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1), axis=-1))


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [centre - half, centre + half]


def rul_predictions(bundle, report, train, test):
    last = test.groupby("engine_id").tail(1)
    X_tr, X_last = train[FEATURE_COLS], test.loc[last.index, FEATURE_COLS]
    preds = {}
    for name, info in report["rul"]["candidates"].items():
        if name == bundle["rul"]["algorithm"]:
            model = bundle["rul"]["model"]
        else:
            model = rebuild(name, info["params"], "rul").fit(X_tr, train["rul_capped"])
        preds[name] = model.predict(X_last)
    preds["Mean baseline"] = np.full(len(last), train["rul_capped"].mean())
    return last["rul_capped"].to_numpy(), preds


def main():
    data_dir = download(DEFAULT_DIR)
    bundle = joblib.load(BUNDLE_PATH)
    report = json.loads(Path("models/training_report.json").read_text())
    train = build_features(load_train(data_dir))
    test = build_features(load_test(data_dir))
    rng = np.random.default_rng(SEED)

    y, preds = rul_predictions(bundle, report, train, test)
    n = len(y)
    idx = rng.integers(0, n, size=(RESAMPLES, n))
    selected = bundle["rul"]["algorithm"]
    out = {"test_engines": n, "resamples": RESAMPLES, "seed": SEED, "rul": {}, "rul_pairs": []}
    for name, p in preds.items():
        err = p - y
        boot = err[idx]
        out["rul"][name] = {
            "rmse": {"value": rmse(err), "ci95": ci(np.sqrt(np.mean(boot ** 2, axis=1)))},
            "mae": {"value": float(np.mean(np.abs(err))), "ci95": ci(np.mean(np.abs(boot), axis=1))},
            "nasa_score": {"value": nasa(err), "ci95": ci(np.sum(np.where(boot < 0, np.exp(-boot / 13) - 1, np.exp(boot / 10) - 1), axis=1))},
        }

    err_sel = preds[selected] - y
    for name, p in preds.items():
        if name == selected:
            continue
        err_other = p - y
        diff = rmse(err_sel) - rmse(err_other)
        boot = np.sqrt(np.mean(err_sel[idx] ** 2, axis=1)) - np.sqrt(np.mean(err_other[idx] ** 2, axis=1))
        swap = rng.random((RESAMPLES, n)) < 0.5
        a = np.where(swap, err_other, err_sel)
        b = np.where(swap, err_sel, err_other)
        perm = np.sqrt(np.mean(a ** 2, axis=1)) - np.sqrt(np.mean(b ** 2, axis=1))
        p_value = (np.sum(np.abs(perm) >= abs(diff) - 1e-12) + 1) / (RESAMPLES + 1)
        out["rul_pairs"].append({"a": selected, "b": name, "rmse_diff": diff, "ci95": ci(boot), "p_value": float(p_value)})

    iv = bundle["rul"].get("interval")
    if iv:
        hw, cap = iv["halfwidth"], bundle["rul"]["cap"]
        lo, hi = np.clip(preds[selected] - hw, 0, cap), np.clip(preds[selected] + hw, 0, cap)
        k = int(np.sum((y >= lo) & (y <= hi)))
        out["interval_coverage_last_cycle"] = {"nominal": 1 - iv["alpha"], "covered": k, "engines": n,
                                               "value": k / n, "ci95_wilson": wilson(k, n)}

    model = bundle["failure"]["model"]
    proba = model.predict_proba(test[FEATURE_COLS])[:, 1]
    label = test["failure_imminent"].to_numpy()
    engines = test["engine_id"].to_numpy()
    groups = [np.flatnonzero(engines == e) for e in np.unique(engines)]
    pr, roc = [], []
    for _ in range(CLUSTER_RESAMPLES):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        if label[rows].min() == label[rows].max():
            continue
        pr.append(average_precision_score(label[rows], proba[rows]))
        roc.append(roc_auc_score(label[rows], proba[rows]))
    out["failure"] = {"model": bundle["failure"]["algorithm"], "cluster_resamples": len(pr),
                      "pr_auc": {"value": float(average_precision_score(label, proba)), "ci95": ci(pr)},
                      "roc_auc": {"value": float(roc_auc_score(label, proba)), "ci95": ci(roc)}}

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "stats.json").write_text(json.dumps(out, indent=2))
    for name, m in out["rul"].items():
        print(f"{name:32s} RMSE {m['rmse']['value']:6.2f} [{m['rmse']['ci95'][0]:.2f}, {m['rmse']['ci95'][1]:.2f}]")
    for pr_ in out["rul_pairs"]:
        print(f"{pr_['a']} - {pr_['b']}: {pr_['rmse_diff']:+.2f} [{pr_['ci95'][0]:+.2f}, {pr_['ci95'][1]:+.2f}] p={pr_['p_value']:.4f}")
    if "interval_coverage_last_cycle" in out:
        c = out["interval_coverage_last_cycle"]
        print(f"coverage {c['covered']}/{c['engines']} [{c['ci95_wilson'][0]:.3f}, {c['ci95_wilson'][1]:.3f}]")
    f = out["failure"]
    print(f"failure PR-AUC {f['pr_auc']['value']:.3f} {f['pr_auc']['ci95']}  ROC-AUC {f['roc_auc']['value']:.3f} {f['roc_auc']['ci95']}")


if __name__ == "__main__":
    main()
