from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURES_WITH_ARTIST = [
    "duration_ms",
    "explicit",
    "album_type",
    "album_total_tracks",
    "release_year",
    "release_month",
    "track_age_days",
    "artists_count",
    "playlist_track_count",
    "playlist_position",
    "playlist_count",
    "primary_genre",
    "artist_popularity",
    "artist_followers",
]

FEATURES_WITHOUT_ARTIST = [
    feature
    for feature in FEATURES_WITH_ARTIST
    if feature not in {"artist_popularity", "artist_followers"}
]


def make_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric_features = [
        column
        for column in feature_columns
        if column
        not in {
            "explicit",
            "album_type",
            "primary_genre",
        }
    ]
    categorical_features = [column for column in feature_columns if column not in numeric_features]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_features),
            ("categorical", categorical_pipe, categorical_features),
        ]
    )


def _split(df: pd.DataFrame, y: pd.Series, stratify: bool = False):
    stratify_values = y if stratify and y.value_counts().min() >= 2 else None
    return train_test_split(df, y, test_size=0.25, random_state=42, stratify=stratify_values)


def _classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def _regression_metrics(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": rmse,
        "r2": r2_score(y_true, y_pred),
    }


def _feature_importance(pipeline: Pipeline, limit: int = 25) -> list[dict]:
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return []
    preprocessor = pipeline.named_steps["preprocess"]
    names = preprocessor.get_feature_names_out()
    pairs = sorted(zip(names, model.feature_importances_), key=lambda item: item[1], reverse=True)
    return [{"feature": name, "importance": float(value)} for name, value in pairs[:limit]]


def train_all_models(df: pd.DataFrame, models_dir: Path, reports_dir: Path) -> dict:
    missing = [feature for feature in FEATURES_WITH_ARTIST if feature not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas para entrenar: {', '.join(missing)}")
    if len(df) < 12:
        raise ValueError("Se requieren al menos 12 canciones para entrenar y evaluar modelos.")

    df = df.dropna(subset=["track_popularity", "popularity_class"]).copy()
    labels = sorted(df["popularity_class"].dropna().unique().tolist())
    if len(labels) < 2:
        raise ValueError("La variable popularity_class necesita al menos dos clases para clasificación.")

    metrics: dict = {"classification": {}, "regression": {}, "feature_importance": {}}
    variants = {
        "with_artist_features": FEATURES_WITH_ARTIST,
        "without_artist_features": FEATURES_WITHOUT_ARTIST,
    }

    for variant_name, feature_columns in variants.items():
        X = df[feature_columns].copy()

        y_class = df["popularity_class"].astype(str)
        X_train, X_test, y_train, y_test = _split(X, y_class, stratify=True)
        classifiers = {
            "logistic": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "random_forest": RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                min_samples_leaf=2,
            ),
        }
        for model_name, estimator in classifiers.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocess", make_preprocessor(feature_columns)),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            key = f"{variant_name}_{model_name}"
            metrics["classification"][key] = _classification_metrics(y_test, predictions, labels)
            joblib.dump(pipeline, models_dir / f"classification_{key}.joblib")
            if model_name == "random_forest":
                metrics["feature_importance"][f"classification_{variant_name}"] = _feature_importance(pipeline)

        y_reg = df["track_popularity"].astype(float)
        X_train, X_test, y_train, y_test = _split(X, y_reg)
        regressors = {
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                min_samples_leaf=2,
            ),
        }
        for model_name, estimator in regressors.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocess", make_preprocessor(feature_columns)),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            predictions = np.clip(pipeline.predict(X_test), 0, 100)
            key = f"{variant_name}_{model_name}"
            metrics["regression"][key] = _regression_metrics(y_test, predictions)
            joblib.dump(pipeline, models_dir / f"regression_{key}.joblib")
            if model_name == "random_forest":
                metrics["feature_importance"][f"regression_{variant_name}"] = _feature_importance(pipeline)

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics
