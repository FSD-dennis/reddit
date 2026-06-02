from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


FEATURE_COLUMNS = [
    "daily_sentiment",
    "sentiment_std",
    "post_count",
    "has_posts",
    "mean_reddit_score",
    "sentiment_x_volume",
]


def split_chronological(dataset: pd.DataFrame, train_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(dataset) < 6:
        raise ValueError("Need at least 6 aligned daily rows to train and test the model.")

    split_index = int(len(dataset) * train_ratio)
    split_index = max(1, min(split_index, len(dataset) - 1))
    ordered = dataset.sort_values("date").reset_index(drop=True)
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def _safe_corr(left: pd.Series | np.ndarray, right: pd.Series | np.ndarray) -> float | None:
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if len(left_array) < 2:
        return None
    if np.isclose(left_array.std(), 0.0) or np.isclose(right_array.std(), 0.0):
        return None
    return float(np.corrcoef(left_array, right_array)[0, 1])


def _evaluate_split(frame: pd.DataFrame) -> dict[str, Any]:
    actual = frame["target_next_day_return"].to_numpy(dtype=float)
    predicted = frame["prediction"].to_numpy(dtype=float)
    baseline = frame["baseline_prediction"].to_numpy(dtype=float)
    directional_accuracy = float((np.sign(actual) == np.sign(predicted)).mean())
    baseline_directional_accuracy = float((np.sign(actual) == np.sign(baseline)).mean())

    return {
        "rows": int(len(frame)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(frame) > 1 else None,
        "directional_accuracy": directional_accuracy,
        "baseline_mae": float(mean_absolute_error(actual, baseline)),
        "baseline_rmse": float(np.sqrt(mean_squared_error(actual, baseline))),
        "baseline_directional_accuracy": baseline_directional_accuracy,
        "pearson_prediction_vs_actual": _safe_corr(actual, predicted),
        "pearson_sentiment_vs_actual": _safe_corr(frame["daily_sentiment"], actual),
    }


def train_and_evaluate(dataset: pd.DataFrame, train_ratio: float) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    train_frame, test_frame = split_chronological(dataset, train_ratio=train_ratio)
    baseline_prediction = float(train_frame["target_next_day_return"].mean())

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )
    model.fit(train_frame[FEATURE_COLUMNS], train_frame["target_next_day_return"])

    train_predictions = train_frame.copy()
    test_predictions = test_frame.copy()
    train_predictions["prediction"] = model.predict(train_predictions[FEATURE_COLUMNS])
    test_predictions["prediction"] = model.predict(test_predictions[FEATURE_COLUMNS])
    train_predictions["baseline_prediction"] = baseline_prediction
    test_predictions["baseline_prediction"] = baseline_prediction

    metrics: dict[str, Any] = {
        "train": _evaluate_split(train_predictions),
        "test": _evaluate_split(test_predictions),
        "overall_sentiment_target_correlation": _safe_corr(
            dataset["daily_sentiment"], dataset["target_next_day_return"]
        ),
    }

    regressor = model.named_steps["regressor"]
    model_summary = {
        "feature_columns": FEATURE_COLUMNS,
        "intercept": float(regressor.intercept_),
        "coefficients": {
            feature_name: float(coefficient)
            for feature_name, coefficient in zip(FEATURE_COLUMNS, regressor.coef_, strict=True)
        },
        "baseline_prediction": baseline_prediction,
    }
    return model, train_predictions, test_predictions, metrics, model_summary