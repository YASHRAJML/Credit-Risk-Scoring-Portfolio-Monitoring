from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False


def build_pipelines(preprocessor) -> Dict[str, Pipeline]:
    """Return a dict of model name -> full pipeline with preprocessing.

    Models: Logistic Regression (with class_weight balanced), RandomForest, XGBoost (if available).
    """
    models: Dict[str, Any] = {
        "LogisticRegression": LogisticRegression(max_iter=200, class_weight="balanced", n_jobs=None),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=None, n_jobs=-1, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
        )

    pipelines: Dict[str, Pipeline] = {}
    for name, model in models.items():
        pipelines[name] = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )
    return pipelines


def evaluate_models(
    pipelines: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> Dict[str, Dict[str, Any]]:
    """Fit each pipeline and compute evaluation metrics and predictions.

    Returns a dict mapping model name to metrics and predictions.
    """
    results: Dict[str, Dict[str, Any]] = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        proba_test = pipe.predict_proba(X_test)[:, 1]
        preds_test = (proba_test >= threshold).astype(int)

        roc_auc = roc_auc_score(y_test, proba_test)
        pr_auc = average_precision_score(y_test, proba_test)
        cm = confusion_matrix(y_test, preds_test)
        report = classification_report(y_test, preds_test, zero_division=0, output_dict=False)

        results[name] = {
            "pipeline": pipe,
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "confusion_matrix": cm,
            "classification_report": report,
            "y_proba_test": proba_test,
            "y_pred_test": preds_test,
        }
    return results


def select_best_model_by_auc(results: Dict[str, Dict[str, Any]]) -> Tuple[str, Pipeline]:
    """Pick the model with the highest ROC-AUC."""
    best_name = None
    best_auc = -np.inf
    for name, res in results.items():
        if res["roc_auc"] > best_auc:
            best_auc = res["roc_auc"]
            best_name = name
    assert best_name is not None
    return best_name, results[best_name]["pipeline"] 