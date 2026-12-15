"""Grouped validation and independent model selection for each CSI method."""
from __future__ import annotations

import csv
import importlib.metadata
import platform
from pathlib import Path

import numpy as np

from .core import digest, read_json, write_json

NUMERIC = ("speed_kmh", "rms_delay_ns_mean", "rms_delay_ns_max", "freq_corr", "time_corr",
           "condition_db", "minimum_gain_db", "power_variation")
CATEGORICAL = ("channel", "scenario", "modulation")


def records(root):
    return [read_json(p) for p in sorted((Path(root)/"results").glob("*.json"))]


def matrix(rows):
    return np.array([[r[k] for k in CATEGORICAL] + [r["features"][k] if k in r["features"] else r[k]
                                                  for k in NUMERIC] for r in rows], dtype=object)


def train(root, cfg, force=False):
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    import joblib

    outputs = {}
    for estimator in cfg["estimators"]:
        rows = [r for r in records(root) if r["status"] == "measured" and r["estimator"] == estimator]
        dest = Path(root)/"models"/estimator
        previous = read_json(dest/"metrics.json") if (dest/"metrics.json").exists() else None
        signature = digest([(r["id"], r["wp_snr_db"], r["channel_sha256"]) for r in rows])
        if len(rows) < cfg["train_min_samples"]:
            outputs[estimator] = dict(status="waiting", samples=len(rows), required=cfg["train_min_samples"])
            continue
        if previous and (previous["signature"] == signature or (not force and len(rows)-previous["samples"] < cfg["train_every"])):
            outputs[estimator] = previous
            continue
        # Fixed group assignment across incremental runs and all CSI/MCS variants.
        test = np.array([int(digest([cfg["seed"], r["channel_id"], "holdout"])[:8], 16) % 5 == 0 for r in rows])
        groups = np.array([r["channel_id"] for r in rows])
        if len(set(groups[~test])) < 4 or len(set(groups[test])) < 2:
            outputs[estimator] = dict(status="waiting_for_groups", samples=len(rows))
            continue
        x, y = matrix(rows), np.array([r["wp_snr_db"] for r in rows])
        ncat = len(CATEGORICAL)
        prep = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(range(ncat))),
            ("numeric", StandardScaler(), list(range(ncat, ncat+len(NUMERIC))))])
        candidates = {
            "mean_baseline": DummyRegressor(),
            "ridge_alpha_1": Ridge(alpha=1), "ridge_alpha_10": Ridge(alpha=10),
            "extra_trees_depth_4": ExtraTreesRegressor(n_estimators=128, max_depth=4, min_samples_leaf=2, random_state=cfg["seed"], n_jobs=1),
            "extra_trees_depth_10": ExtraTreesRegressor(n_estimators=128, max_depth=10, min_samples_leaf=2, random_state=cfg["seed"], n_jobs=1),
        }
        cv = GroupKFold(n_splits=min(5, len(set(groups[~test]))))
        scores = {}
        for name, model in candidates.items():
            pipeline = make_pipeline(clone(prep), model)
            folds = -cross_val_score(pipeline, x[~test], y[~test], groups=groups[~test], cv=cv,
                                     scoring="neg_mean_absolute_error", error_score="raise")
            scores[name] = dict(mae_db=float(folds.mean()), std_db=float(folds.std()))
        winner = min(scores, key=lambda k: scores[k]["mae_db"])
        fitted = make_pipeline(clone(prep), clone(candidates[winner])).fit(x[~test], y[~test])
        pred = fitted.predict(x[test])
        metrics = dict(status="trained", signature=signature, samples=len(rows), selected_model=winner,
                       config_sha256=digest(cfg), training_python=platform.python_version(),
                       library_versions={name: importlib.metadata.version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")},
                       cv=scores, train_groups=len(set(groups[~test])), test_groups=len(set(groups[test])),
                       test_mae_db=float(mean_absolute_error(y[test], pred)),
                       test_rmse_db=float(np.sqrt(mean_squared_error(y[test], pred))),
                       test_r2=float(r2_score(y[test], pred)) if len(y[test]) > 1 and np.var(y[test]) > 0 else None,
                       training_ids=[r["id"] for r, t in zip(rows, test) if not t],
                       holdout_ids=[r["id"] for r, t in zip(rows, test) if t],
                       features=list(CATEGORICAL+NUMERIC),
                       note="Exploratory incremental holdout; no universal or causal claim. Censored/uncertain rows excluded.")
        dest.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, dest/"model.joblib.tmp")
        (dest/"model.joblib.tmp").replace(dest/"model.joblib")
        with open(dest/"holdout_predictions.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "channel_id", "actual_wp_db", "predicted_wp_db"])
            writer.writerows((r["id"], r["channel_id"], r["wp_snr_db"], float(p)) for r, p in zip(np.array(rows, dtype=object)[test], pred))
        names = fitted[0].get_feature_names_out().tolist()
        model = fitted[-1]
        if hasattr(model, "coef_"):
            metrics["standardized_coefficients"] = dict(zip(names, model.coef_.tolist()))
            metrics["intercept"] = float(model.intercept_)
        elif hasattr(model, "feature_importances_"):
            metrics["impurity_importances"] = dict(zip(names, model.feature_importances_.tolist()))
        write_json(dest/"metrics.json", metrics)
        outputs[estimator] = metrics
    write_json(Path(root)/"model_status.json", outputs)
    return outputs
