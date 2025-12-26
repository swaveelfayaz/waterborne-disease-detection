import logging

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .config import MODELS_DIR, RANDOM_STATE
from .features import make_splits

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["float64", "int64"]).columns.tolist()
    # treat disease_risk as target-like (we will not use it now), and Potability is target, so drop if present
    numeric_cols = [c for c in numeric_cols if c not in ["Potability"]]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    logger.info(f"Numeric cols: {numeric_cols}")
    logger.info(f"Categorical cols: {categorical_cols}")

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


def evaluate_model(name, model, X_val, y_val, is_prob=True):
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    logger.info(f"{name} - Accuracy: {acc:.4f}, F1: {f1:.4f}")

    if is_prob:
        y_proba = model.predict_proba(X_val)[:, 1]
        try:
            roc = roc_auc_score(y_val, y_proba)
            logger.info(f"{name} - ROC-AUC: {roc:.4f}")
        except Exception:
            logger.info(f"{name} - ROC-AUC could not be computed")

    logger.info(f"{name} classification report:\n{classification_report(y_val, y_pred)}")


def train_models():
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits()

    preprocessor = get_preprocessor(X_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Logistic Regression
    lr_clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )

    logger.info("Training Logistic Regression...")
    lr_clf.fit(X_train, y_train)
    evaluate_model("LogisticRegression", lr_clf, X_val, y_val)
    joblib.dump(lr_clf, MODELS_DIR / "safe_unsafe_logreg.pkl")

    # 2) Random Forest with RandomizedSearchCV
    rf_base = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(random_state=RANDOM_STATE)),
        ]
    )

    rf_param_dist = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }

    logger.info("Training RandomForest with RandomizedSearchCV...")
    rf_search = RandomizedSearchCV(
        rf_base,
        param_distributions=rf_param_dist,
        n_iter=10,
        scoring="f1",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    rf_search.fit(X_train, y_train)
    logger.info(f"Best RF params: {rf_search.best_params_}")
    best_rf = rf_search.best_estimator_
    evaluate_model("RandomForest", best_rf, X_val, y_val)
    joblib.dump(best_rf, MODELS_DIR / "safe_unsafe_rf.pkl")

    # 3) XGBoost
    xgb_clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=RANDOM_STATE,
                    objective="binary:logistic",
                    eval_metric="logloss",
                ),
            ),
        ]
    )

    logger.info("Training XGBoost...")
    xgb_clf.fit(X_train, y_train)
    evaluate_model("XGBoost", xgb_clf, X_val, y_val)
    joblib.dump(xgb_clf, MODELS_DIR / "safe_unsafe_xgb.pkl")

    logger.info("All models trained and saved to models/ directory.")


if __name__ == "__main__":
    train_models()
