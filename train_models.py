"""
train_models.py
Trains multiple ML classifiers, performs cross-validation, and saves best model.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
import time
import logging

logger = logging.getLogger(__name__)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def get_model_configs(n_classes: int = 10) -> dict:
    """Returns dictionary of model name → sklearn estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=500, solver="lbfgs", C=1.0, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12,
            min_samples_split=4, n_jobs=-1, random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=150, max_depth=6,
            learning_rate=0.1,
            eval_metric="mlogloss", random_state=42,
            verbosity=0, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=150, max_depth=8,
            learning_rate=0.1, num_leaves=63,
            random_state=42, verbose=-1, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=5,
            learning_rate=0.1, random_state=42
        ),
    }


def train_all_models(
    X_train, y_train, X_val, y_val,
    n_classes: int = 10, cv_folds: int = 5, progress_cb=None
) -> dict:
    """
    Trains all models, runs cross-validation, returns results dict.
    progress_cb: optional callable(model_name, step, total) for UI updates.
    """
    configs = get_model_configs(n_classes)
    results = {}
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    total = len(configs)

    for i, (name, model) in enumerate(configs.items()):
        logger.info(f"Training {name}...")
        if progress_cb:
            progress_cb(name, i, total)

        start = time.time()
        try:
            model.fit(X_train, y_train)
            train_time = round(time.time() - start, 2)

            val_pred = model.predict(X_val)
            val_acc = round(accuracy_score(y_val, val_pred), 4)

            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=cv, scoring="accuracy", n_jobs=-1
            )
            cv_mean = round(float(cv_scores.mean()), 4)
            cv_std = round(float(cv_scores.std()), 4)

            # Feature importance
            feat_imp = {}
            if hasattr(model, "feature_importances_"):
                feat_imp = model.feature_importances_
            elif hasattr(model, "coef_"):
                feat_imp = np.abs(model.coef_).mean(axis=0)

            results[name] = {
                "model": model,
                "val_accuracy": val_acc,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
                "train_time_s": train_time,
                "feature_importances": feat_imp,
                "cv_scores": cv_scores.tolist(),
            }
            logger.info(f"  {name}: val_acc={val_acc:.4f}, cv={cv_mean:.4f}±{cv_std:.4f}")

        except Exception as e:
            logger.error(f"Failed to train {name}: {e}")
            results[name] = {"error": str(e)}

    if progress_cb:
        progress_cb("Complete", total, total)
    return results


def pick_best_model(results: dict) -> tuple:
    """Returns (best_name, best_model) based on CV mean accuracy."""
    valid = {k: v for k, v in results.items() if "cv_mean" in v}
    if not valid:
        raise ValueError("No valid models trained.")
    best_name = max(valid, key=lambda k: valid[k]["cv_mean"])
    return best_name, valid[best_name]["model"]


def save_model(model, name: str) -> str:
    safe_name = name.replace(" ", "_").lower()
    path = os.path.join(MODEL_DIR, f"{safe_name}.pkl")
    joblib.dump(model, path)
    logger.info(f"Saved model: {path}")
    return path


def load_model(name: str):
    safe_name = name.replace(" ", "_").lower()
    path = os.path.join(MODEL_DIR, f"{safe_name}.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None


def build_comparison_df(results: dict) -> pd.DataFrame:
    """Creates a summary DataFrame of all model results for display."""
    rows = []
    for name, res in results.items():
        if "error" in res:
            rows.append({"Model": name, "Val Accuracy": "Error",
                         "CV Mean": "—", "CV Std": "—", "Train Time (s)": "—"})
        else:
            rows.append({
                "Model": name,
                "Val Accuracy": f"{res['val_accuracy']*100:.2f}%",
                "CV Mean": f"{res['cv_mean']*100:.2f}%",
                "CV Std": f"±{res['cv_std']*100:.2f}%",
                "Train Time (s)": res["train_time_s"],
            })
    return pd.DataFrame(rows)
