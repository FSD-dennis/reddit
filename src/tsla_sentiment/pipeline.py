from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import PROJECT_ROOT, RunConfig
from .data_sources import (
    RedditPublicArchiveClient,
    StooqMarketDataClient,
    load_market_prices_from_csv,
    load_reddit_posts_from_jsonl,
)
from .features import build_daily_sentiment_features, build_model_dataset, prepare_market_data
from .modeling import train_and_evaluate
from .plots import save_scatter_plot, save_strategy_plot, save_time_series_plot
from .sentiment import build_sentiment_scorer
from .utils import ensure_directory, seed_everything, write_json


def _relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _load_demo_inputs(config: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    reddit_posts = load_reddit_posts_from_jsonl(config.sample_reddit_path)
    market_prices = load_market_prices_from_csv(config.sample_market_path)
    return reddit_posts, market_prices, config.demo_start_date, config.demo_end_date


def _load_full_inputs(config: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    start_date = date.fromisoformat(config.start_date)
    end_date = date.fromisoformat(config.end_date)

    reddit_client = RedditPublicArchiveClient(
        timeout_seconds=config.request_timeout_seconds,
        page_size=config.page_size,
    )
    market_client = StooqMarketDataClient(timeout_seconds=config.request_timeout_seconds)

    reddit_posts = reddit_client.fetch_posts(
        query=config.query,
        start_date=start_date,
        end_date=end_date,
        cache_dir=config.sample_reddit_path.parent,
        use_cache_only=config.use_cache_only,
        refresh_cache=config.refresh_cache,
    )
    market_prices = market_client.load_prices(
        start_date=start_date,
        end_date=end_date,
        cache_path=config.market_cache_path,
        use_cache_only=config.use_cache_only,
        refresh_cache=config.refresh_cache,
    )
    return reddit_posts, market_prices, config.start_date, config.end_date


def run_pipeline(config: RunConfig, mode: str) -> dict[str, Any]:
    config.ensure_directories()
    seed_everything(config.random_seed)

    run_dir = ensure_directory(config.run_output_dir(mode))
    if mode == "demo":
        reddit_posts, market_prices, start_date, end_date = _load_demo_inputs(config)
    elif mode == "full":
        reddit_posts, market_prices, start_date, end_date = _load_full_inputs(config)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    scorer = build_sentiment_scorer(config.sentiment_backend)
    daily_sentiment, scored_posts = build_daily_sentiment_features(
        reddit_posts=reddit_posts,
        scorer=scorer,
        start_date=start_date,
        end_date=end_date,
    )
    market_data = prepare_market_data(market_prices)
    model_dataset = build_model_dataset(daily_sentiment, market_data)

    model, train_predictions, test_predictions, metrics, model_summary = train_and_evaluate(
        model_dataset,
        train_ratio=config.train_ratio,
    )

    scored_posts_path = run_dir / "reddit_posts_scored.csv"
    daily_features_path = run_dir / "daily_sentiment_features.csv"
    market_data_path = run_dir / "tsla_market_data.csv"
    model_dataset_path = run_dir / "model_dataset.csv"
    train_predictions_path = run_dir / "train_predictions.csv"
    test_predictions_path = run_dir / "test_predictions.csv"
    metrics_path = run_dir / "metrics.json"
    model_summary_path = run_dir / "model_summary.json"
    model_path = run_dir / "ridge_model.joblib"

    scored_posts.to_csv(scored_posts_path, index=False)
    daily_sentiment.to_csv(daily_features_path, index=False)
    market_data.to_csv(market_data_path, index=False)
    model_dataset.to_csv(model_dataset_path, index=False)
    train_predictions.to_csv(train_predictions_path, index=False)
    test_predictions.to_csv(test_predictions_path, index=False)
    write_json(metrics_path, metrics)
    write_json(model_summary_path, model_summary)
    joblib.dump(model, model_path)

    save_time_series_plot(model_dataset, run_dir / "sentiment_vs_returns.png")
    save_scatter_plot(test_predictions, run_dir / "test_scatter.png")
    save_strategy_plot(test_predictions, run_dir / "strategy_returns.png")

    summary = {
        "mode": mode,
        "seed": config.random_seed,
        "query": config.query,
        "date_range": {"start": start_date, "end": end_date},
        "rows": {
            "reddit_posts": int(len(reddit_posts)),
            "daily_rows": int(len(daily_sentiment)),
            "aligned_rows": int(len(model_dataset)),
            "train": int(len(train_predictions)),
            "test": int(len(test_predictions)),
        },
        "output_dir": _relative_path(run_dir),
        "highlights": {
            "overall_sentiment_target_correlation": metrics["overall_sentiment_target_correlation"],
            "test_mae": metrics["test"]["mae"],
            "test_rmse": metrics["test"]["rmse"],
            "test_directional_accuracy": metrics["test"]["directional_accuracy"],
            "test_baseline_mae": metrics["test"]["baseline_mae"],
        },
    }
    write_json(run_dir / "run_summary.json", summary)
    return summary