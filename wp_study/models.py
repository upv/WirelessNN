"""Grouped validation and independent model selection for each CSI method.

Regression of the measured working point (``wp_snr_db``) on channel and link
descriptors, fitted separately for every CSI estimator. Only rows with status
``measured`` are used; censored, uncertain and nonmonotone searches are left
out because their WP is not a label.

Inputs per row: the one-hot categorical columns :data:`CATEGORICAL` and the
standardised numeric columns :data:`NUMERIC` (channel features from
``physics.features``, plus the row's speed).

Procedure (:func:`train`):

1. Fixed holdout: a channel group is a test group if
   int(SHA-256([seed, channel_id, "holdout"])[:8], 16) mod 5 == 0 (about 20 %).
   The split depends only on the channel ID, so it stays the same as the study
   grows and is the same for every estimator and modulation of a channel.
2. Candidates (mean baseline, Ridge α = 1, 10, ExtraTrees depth 4, 10) are
   scored by GroupKFold cross-validation on the training groups, with
   min(5, training groups) folds and the channel ID as the group. All
   modulations of one channel stay in the same fold, so the CV error measures
   generalisation to unseen channels. Score: mean absolute error in dB.
3. The candidate with the lowest mean CV MAE is refitted on all training rows
   and evaluated once on the holdout (MAE, RMSE, R²).

Retraining is incremental: a model is refitted only when the set of qualified
rows changed and at least ``train_every`` new rows arrived (or ``force``).
Repeated looks at the same holdout make the holdout numbers exploratory.
"""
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
    """All finished results, sorted by file name (row ID)."""
    return [read_json(p) for p in sorted((Path(root)/"results").glob("*.json"))]


def matrix(rows):
    """Design matrix [N, len(CATEGORICAL) + len(NUMERIC)] (object dtype), N = rows.

    Numeric columns are read from the row's channel features, falling back to
    the row itself (speed_kmh is a plan parameter, not a channel feature).
    """
    return np.array([[r[k] for k in CATEGORICAL] + [r["features"][k] if k in r["features"] else r[k]
                                                  for k in NUMERIC] for r in rows], dtype=object)


def train(root, cfg, force=False):
    """Select, fit and save one WP model per CSI estimator; returns the status dict.

    Writes ``models/<estimator>/{model.joblib, metrics.json,
    holdout_predictions.csv}`` for trained estimators and
    ``model_status.json`` for all of them. Status per estimator:
    ``waiting`` (fewer than train_min_samples qualified rows),
    ``waiting_for_groups`` (fewer than 4 training or 2 test channel groups),
    or ``trained`` (the metrics dict). An unchanged or not yet sufficiently
    grown sample reuses the previous metrics.
    """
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
        # The signature identifies the exact training sample (IDs, labels, channels).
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
        # Shared preprocessing: one-hot categories (unseen ones map to all
        # zeros) and zero-mean/unit-variance numeric features, fitted inside
        # each CV fold through the pipeline.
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
        # Grouped CV on the training channels: MAE (dB) mean and spread over folds.
        cv = GroupKFold(n_splits=min(5, len(set(groups[~test]))))
        scores = {}
        for name, model in candidates.items():
            pipeline = make_pipeline(clone(prep), model)
            folds = -cross_val_score(pipeline, x[~test], y[~test], groups=groups[~test], cv=cv,
                                     scoring="neg_mean_absolute_error", error_score="raise")
            scores[name] = dict(mae_db=float(folds.mean()), std_db=float(folds.std()))
        # Refit the winner on all training rows and evaluate it once on the holdout.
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
        # Interpretation aids: Ridge coefficients on the standardised features
        # (dB per standard deviation / per category) or tree impurity importances.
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
