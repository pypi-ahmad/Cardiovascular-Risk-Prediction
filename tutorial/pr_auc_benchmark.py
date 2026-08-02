"""Leakage-safe PR-AUC benchmark for the cardiovascular-risk dataset.

The untouched test set is used once, after model selection, calibration, and
threshold selection on training-only folds.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
DATA_URL = "https://raw.githubusercontent.com/Navjotkhatri/CARDIOVASCULAR-RISK-PREDICTION/main/data_cardiovascular_risk.csv"
DATA_SHA256 = "7c945071a9ba398d2e55c695186a78f32646e5fa17128e28944946d35783bc9f"
HERE = Path(__file__).parent
DATA_PATH = HERE / "data_cardiovascular_risk.csv"
RESULT_PATH = HERE / "benchmark_results.json"


def load_data():
    if not DATA_PATH.exists():
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"Unexpected dataset checksum: {digest}")
    frame = pd.read_csv(DATA_PATH)
    if frame.shape != (3390, 17):
        raise ValueError(f"Unexpected dataset shape: {frame.shape}")
    X = frame.drop(columns=["id", "TenYearCHD"]).copy()
    y = frame["TenYearCHD"].astype(int)
    categorical = ["sex", "is_smoking", "education"]
    for column in categorical:
        X[column] = X[column].astype("string").fillna("__MISSING__").astype(str)
    return X, y, categorical


def sklearn_preprocessor(X, categorical):
    numeric = [column for column in X.columns if column not in categorical]
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ]
    )


def f2_threshold(y_true, probabilities):
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [fbeta_score(y_true, probabilities >= threshold, beta=2, zero_division=0) for threshold in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def intervals(y_true, probabilities, rng, rounds=1000):
    values = []
    y_array = np.asarray(y_true)
    p_array = np.asarray(probabilities)
    for _ in range(rounds):
        index = rng.integers(0, len(y_array), len(y_array))
        if y_array[index].min() == y_array[index].max():
            continue
        values.append((average_precision_score(y_array[index], p_array[index]), roc_auc_score(y_array[index], p_array[index])))
    return {
        "pr_auc_ci95": [float(value) for value in np.quantile([item[0] for item in values], [0.025, 0.975])],
        "roc_auc_ci95": [float(value) for value in np.quantile([item[1] for item in values], [0.025, 0.975])],
    }


def evaluate(name, calibrated, X_train, y_train, X_test, y_test, cv, rng):
    # Out-of-fold calibrated probabilities choose the operating threshold without test leakage.
    oof = cross_val_predict(calibrated, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    threshold = f2_threshold(y_train, oof)
    calibrated.fit(X_train, y_train)
    probabilities = calibrated.predict_proba(X_test)[:, 1]
    default_pred = probabilities >= 0.5
    tuned_pred = probabilities >= threshold
    result = {
        "model": name,
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier": float(brier_score_loss(y_test, probabilities)),
        "threshold": threshold,
        "precision_at_0_5": float(precision_score(y_test, default_pred, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_test, default_pred, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_test, default_pred, zero_division=0)),
        "precision_at_f2": float(precision_score(y_test, tuned_pred, zero_division=0)),
        "recall_at_f2": float(recall_score(y_test, tuned_pred, zero_division=0)),
        "f2_at_f2": float(fbeta_score(y_test, tuned_pred, beta=2, zero_division=0)),
    }
    result.update(intervals(y_test, probabilities, rng))
    return result


def tabfm_ensemble_result(X_train, y_train, X_test, y_test, categorical, rng):
    """Evaluate Google's documented ensemble preset on the untouched test split."""
    try:
        import torch
        from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch
    except ImportError as error:
        return None, f"unavailable: {error}"
    if not torch.cuda.is_available():
        return None, "unavailable: CUDA is required for the local TabFM ensemble path"
    train = X_train.copy()
    test = X_test.copy()
    for column in train.columns:
        if column not in categorical:
            median = train[column].median()
            train[column] = train[column].fillna(median)
            test[column] = test[column].fillna(median)
    try:
        model = tabfm_v1_0_0_pytorch.load(model_type="classification", device="cuda", dtype=torch.bfloat16, use_cache=False)
        estimator = TabFMClassifier.ensemble(
            model,
            random_state=SEED,
            max_num_rows=100,
            enable_nnls=False,
            batch_size=1,
            maybe_quantize_kv_cache=True,
            keep_cache_on_device=False,
        )
        context, calibration, y_context, y_calibration = train_test_split(train, y_train, test_size=0.15, stratify=y_train, random_state=SEED)
        estimator.fit(context, y_context.to_numpy())
        threshold = f2_threshold(y_calibration, estimator.predict_proba(calibration)[:, 1])
        estimator.fit(train, y_train.to_numpy())
        probabilities = estimator.predict_proba(test)[:, 1]
        default_pred = probabilities >= 0.5
        tuned_pred = probabilities >= threshold
        result = {
            "model": "TabFM Ensemble (CUDA)",
            "cv_pr_auc": None,
            "pr_auc": float(average_precision_score(y_test, probabilities)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "brier": float(brier_score_loss(y_test, probabilities)),
            "threshold": threshold,
            "precision_at_0_5": float(precision_score(y_test, default_pred, zero_division=0)),
            "recall_at_0_5": float(recall_score(y_test, default_pred, zero_division=0)),
            "f1_at_0_5": float(f1_score(y_test, default_pred, zero_division=0)),
            "precision_at_f2": float(precision_score(y_test, tuned_pred, zero_division=0)),
            "recall_at_f2": float(recall_score(y_test, tuned_pred, zero_division=0)),
            "f2_at_f2": float(fbeta_score(y_test, tuned_pred, beta=2, zero_division=0)),
            "best_params": {"preset": "TabFMClassifier.ensemble", "n_estimators": 32, "max_num_rows": 100, "enable_nnls": False},
        }
        result.update(intervals(y_test, probabilities, rng))
        return result, "completed: TabFMClassifier.ensemble on CUDA"
    except (MemoryError, OSError, RuntimeError, ValueError) as error:
        return None, f"unavailable: {type(error).__name__}: {error}"


def early_stopped_estimator(name, estimator, X_train, y_train):
    """Choose tree count on a train-only validation split, then refit later."""
    if name not in {"XGBoost", "CatBoost"}:
        return estimator
    X_fit, X_stop, y_fit, y_stop = train_test_split(X_train, y_train, test_size=0.15, stratify=y_train, random_state=SEED)
    prep = clone(estimator.named_steps["prep"])
    model = clone(estimator.named_steps["model"])
    X_fit_encoded = prep.fit_transform(X_fit, y_fit)
    X_stop_encoded = prep.transform(X_stop)
    model.set_params(early_stopping_rounds=75)
    model.fit(X_fit_encoded, y_fit, eval_set=[(X_stop_encoded, y_stop)], verbose=False)
    best_iteration = getattr(model, "best_iteration", None)
    if callable(best_iteration):
        best_iteration = best_iteration()
    if best_iteration is None or best_iteration < 0:
        return estimator
    final = clone(estimator)
    final.set_params(model__n_estimators=int(best_iteration) + 1)
    return final


def main():
    X, y, categorical = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    positive_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    prep = sklearn_preprocessor(X_train, categorical)

    searches = {
        "Logistic Regression": GridSearchCV(
            Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=5000, solver="liblinear", random_state=SEED))]),
            {"model__C": [0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]},
            scoring="average_precision", cv=cv, n_jobs=1,
        ),
        "Random Forest": RandomizedSearchCV(
            Pipeline([("prep", prep), ("model", RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=1))]),
            {"model__n_estimators": [400, 700], "model__max_depth": [None, 4, 8, 12], "model__min_samples_leaf": [1, 3, 5, 10], "model__max_features": ["sqrt", 0.5]},
            n_iter=12, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=1,
        ),
        "XGBoost": RandomizedSearchCV(
            Pipeline([("prep", prep), ("model", XGBClassifier(n_estimators=600, learning_rate=0.03, scale_pos_weight=positive_weight, eval_metric="aucpr", tree_method="hist", random_state=SEED, n_jobs=1))]),
            {"model__max_depth": [2, 3, 4, 5], "model__min_child_weight": [1, 3, 6], "model__subsample": [0.65, 0.8, 1.0], "model__colsample_bytree": [0.65, 0.8, 1.0], "model__reg_alpha": [0, 0.01, 0.1], "model__reg_lambda": [1, 3, 10]},
            n_iter=16, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=1,
        ),
        "CatBoost": RandomizedSearchCV(
            Pipeline([("prep", prep), ("model", CatBoostClassifier(iterations=600, learning_rate=0.03, scale_pos_weight=positive_weight, eval_metric="PRAUC", random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=1))]),
            {"model__depth": [4, 5, 6, 7], "model__l2_leaf_reg": [1, 3, 7, 12], "model__random_strength": [0.2, 0.5, 1.0], "model__bagging_temperature": [0, 0.5, 1.0]},
            n_iter=16, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=1,
        ),
    }

    results = []
    rng = np.random.default_rng(SEED)
    for name, search in searches.items():
        search.fit(X_train, y_train)
        selected = early_stopped_estimator(name, search.best_estimator_, X_train, y_train)
        calibrated = CalibratedClassifierCV(selected, method="sigmoid", cv=cv, n_jobs=1)
        result = evaluate(name, calibrated, X_train, y_train, X_test, y_test, cv, rng)
        result["cv_pr_auc"] = float(search.best_score_)
        result["best_params"] = search.best_params_
        results.append(result)
        print(name, f"CV PR-AUC={search.best_score_:.4f}", f"test PR-AUC={result['pr_auc']:.4f}")

    tabfm_result, tabfm_status = tabfm_ensemble_result(X_train, y_train, X_test, y_test, categorical, rng)
    if tabfm_result is not None:
        results.append(tabfm_result)
        print("TabFM Ensemble (CUDA)", f"test PR-AUC={tabfm_result['pr_auc']:.4f}")
    results.sort(key=lambda item: (item["pr_auc"], item["recall_at_f2"]), reverse=True)
    payload = {
        "primary_metric": "PR-AUC",
        "test_rows": int(len(y_test)),
        "results": results,
        "tabfm_status": tabfm_status,
    }
    RESULT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(pd.DataFrame(results)[["model", "cv_pr_auc", "pr_auc", "roc_auc", "recall_at_f2", "f2_at_f2", "threshold"]].to_string(index=False))


if __name__ == "__main__":
    main()
