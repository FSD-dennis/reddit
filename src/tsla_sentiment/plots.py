from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def save_time_series_plot(dataset: pd.DataFrame, output_path: Path) -> None:
    figure, sentiment_axis = plt.subplots(figsize=(12, 6))
    returns_axis = sentiment_axis.twinx()

    sentiment_axis.plot(dataset["date"], dataset["daily_sentiment"], color="#0a9396", linewidth=2)
    returns_axis.plot(dataset["date"], dataset["target_next_day_return"], color="#bb3e03", alpha=0.7)

    sentiment_axis.set_title("Daily Reddit Sentiment vs Next-Trading-Day TSLA Return")
    sentiment_axis.set_xlabel("Date")
    sentiment_axis.set_ylabel("Daily Sentiment", color="#0a9396")
    returns_axis.set_ylabel("Next-Day Return", color="#bb3e03")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_scatter_plot(test_predictions: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(
        test_predictions["daily_sentiment"],
        test_predictions["target_next_day_return"],
        color="#005f73",
        alpha=0.8,
        label="Test observations",
    )

    if len(test_predictions) >= 2:
        coefficients = np.polyfit(
            test_predictions["daily_sentiment"].to_numpy(dtype=float),
            test_predictions["target_next_day_return"].to_numpy(dtype=float),
            deg=1,
        )
        x_values = np.linspace(
            float(test_predictions["daily_sentiment"].min()),
            float(test_predictions["daily_sentiment"].max()),
            100,
        )
        y_values = coefficients[0] * x_values + coefficients[1]
        axis.plot(x_values, y_values, color="#9b2226", linewidth=2, label="Trend")

    axis.set_title("Test Split: Sentiment vs Next-Day Return")
    axis.set_xlabel("Daily Sentiment")
    axis.set_ylabel("Next-Day Return")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_strategy_plot(test_predictions: pd.DataFrame, output_path: Path) -> None:
    frame = test_predictions.copy()
    frame["strategy_return"] = np.where(frame["prediction"] >= 0.0, 1.0, -1.0) * frame["target_next_day_return"]
    frame["cumulative_strategy"] = (1.0 + frame["strategy_return"]).cumprod() - 1.0
    frame["cumulative_buy_hold"] = (1.0 + frame["target_next_day_return"]).cumprod() - 1.0

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(frame["date"], frame["cumulative_strategy"], color="#ca6702", linewidth=2, label="Sentiment strategy")
    axis.plot(frame["date"], frame["cumulative_buy_hold"], color="#0a9396", linewidth=2, label="Buy and hold")
    axis.set_title("Test Split Cumulative Returns")
    axis.set_xlabel("Date")
    axis.set_ylabel("Cumulative Return")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)