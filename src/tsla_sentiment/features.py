from __future__ import annotations

import numpy as np
import pandas as pd


def _series_or_empty(frame: pd.DataFrame, column_name: str, default: str = "") -> pd.Series:
    if column_name not in frame.columns:
        return pd.Series(default, index=frame.index, dtype="object")
    return frame[column_name]


def _resolve_created_at(frame: pd.DataFrame) -> pd.Series:
    created_utc_source = frame["created_utc"] if "created_utc" in frame.columns else pd.Series(index=frame.index, dtype="float64")
    created_utc = pd.to_datetime(pd.to_numeric(created_utc_source, errors="coerce"), unit="s", utc=True, errors="coerce")

    if "created_at" not in frame.columns:
        return created_utc.dt.tz_convert(None)

    created_at = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    return created_utc.fillna(created_at).dt.tz_convert(None)


def build_daily_sentiment_features(
    reddit_posts: pd.DataFrame,
    scorer,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    calendar = pd.DataFrame({"date": pd.date_range(start=start_date, end=end_date, freq="D")})
    if reddit_posts.empty:
        empty_daily = calendar.assign(
            daily_sentiment=0.0,
            sentiment_std=0.0,
            post_count=0,
            mean_reddit_score=0.0,
            has_posts=0,
            sentiment_x_volume=0.0,
        )
        return empty_daily, reddit_posts.copy()

    scored = reddit_posts.copy()
    titles = _series_or_empty(scored, "title").fillna("").astype(str)
    bodies = _series_or_empty(scored, "selftext").fillna("").astype(str)
    scored["text"] = (titles + " " + bodies).str.replace(r"\s+", " ", regex=True).str.strip()
    scored["created_at_dt"] = _resolve_created_at(scored)
    scored = scored.dropna(subset=["created_at_dt"]).copy()
    scored["date"] = scored["created_at_dt"].dt.normalize()
    scored["sentiment_score"] = scored["text"].map(scorer.score)
    scored["score"] = pd.to_numeric(_series_or_empty(scored, "score", default="0"), errors="coerce").fillna(0.0)

    daily = (
        scored.groupby("date", as_index=False)
        .agg(
            daily_sentiment=("sentiment_score", "mean"),
            sentiment_std=("sentiment_score", "std"),
            post_count=("text", "size"),
            mean_reddit_score=("score", "mean"),
        )
    )
    daily = calendar.merge(daily, on="date", how="left")
    daily["daily_sentiment"] = daily["daily_sentiment"].fillna(0.0)
    daily["sentiment_std"] = daily["sentiment_std"].fillna(0.0)
    daily["post_count"] = daily["post_count"].fillna(0).astype(int)
    daily["mean_reddit_score"] = daily["mean_reddit_score"].fillna(0.0)
    daily["has_posts"] = (daily["post_count"] > 0).astype(int)
    daily["sentiment_x_volume"] = daily["daily_sentiment"] * np.log1p(daily["post_count"])
    return daily, scored


def prepare_market_data(market_prices: pd.DataFrame) -> pd.DataFrame:
    prepared = market_prices.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce").dt.normalize()
    prepared = prepared.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    prepared["return_1d"] = prepared["close"].pct_change()
    return prepared


def build_model_dataset(daily_sentiment: pd.DataFrame, market_data: pd.DataFrame) -> pd.DataFrame:
    sentiment_frame = daily_sentiment.copy().sort_values("date").reset_index(drop=True)
    market_frame = market_data.copy().sort_values("date").reset_index(drop=True)

    targets = market_frame[["date", "return_1d"]].rename(
        columns={"date": "target_market_date", "return_1d": "target_next_day_return"}
    )
    sentiment_frame["target_lookup_date"] = sentiment_frame["date"] + pd.Timedelta(days=1)

    merged = pd.merge_asof(
        sentiment_frame,
        targets,
        left_on="target_lookup_date",
        right_on="target_market_date",
        direction="forward",
    )
    merged = merged.dropna(subset=["target_next_day_return"]).copy()
    merged["target_next_day_return"] = pd.to_numeric(merged["target_next_day_return"], errors="coerce")
    merged = merged.dropna(subset=["target_next_day_return"]).reset_index(drop=True)

    aggregated_rows: list[dict] = []
    for target_market_date, group in merged.groupby("target_market_date", sort=True):
        post_counts = pd.to_numeric(group["post_count"], errors="coerce").fillna(0.0)
        total_posts = int(post_counts.sum())

        if total_posts > 0:
            weighted_sentiment = float(np.average(group["daily_sentiment"], weights=post_counts))
            weighted_sentiment_std = float(np.average(group["sentiment_std"], weights=post_counts))
            weighted_reddit_score = float(np.average(group["mean_reddit_score"], weights=post_counts))
        else:
            weighted_sentiment = 0.0
            weighted_sentiment_std = 0.0
            weighted_reddit_score = 0.0

        aggregated_rows.append(
            {
                "date": group["date"].max(),
                "signal_window_start": group["date"].min(),
                "signal_window_end": group["date"].max(),
                "target_market_date": target_market_date,
                "daily_sentiment": weighted_sentiment,
                "sentiment_std": weighted_sentiment_std,
                "post_count": total_posts,
                "mean_reddit_score": weighted_reddit_score,
                "has_posts": int(total_posts > 0),
                "sentiment_x_volume": weighted_sentiment * np.log1p(total_posts),
                "calendar_days_in_window": int(len(group)),
                "target_next_day_return": float(group["target_next_day_return"].iloc[0]),
            }
        )

    return pd.DataFrame.from_records(aggregated_rows).sort_values("date").reset_index(drop=True)