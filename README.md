# Reddit Sentiment vs Tesla Returns

## Setup

This project targets Python 3.12 and uses `pathlib.Path` everywhere so the code stays rooted inside the project folder without hardcoding any user-specific directories.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Small Cached Demo First

Start with the bundled cache-only smoke test before downloading anything:

```bash
python -m tsla_sentiment --mode demo
```

The demo uses a tiny synthetic cache under `data/cache/` so you can confirm the full pipeline runs end-to-end with minimal time and network cost.

## Full Run

Once the demo works, run the real collection workflow. The pipeline always prefers cached files first and only fetches missing data when needed.

```bash
python -m tsla_sentiment \
  --mode full \
  --start-date 2020-01-01 \
  --end-date 2025-12-31
```

Useful flags:

- `--use-cache-only`: fail instead of downloading missing cache slices.
- `--refresh-cache`: ignore cached slices and fetch fresh data.
- `--train-ratio 0.8`: keep the split strictly chronological.
- `--query TSLA`: change the Reddit search term if needed.

## Data Sources

- Reddit submissions: PullPush public Reddit archive API.
- Tesla prices: Stooq daily end-of-day CSV.
- Sentiment model: VADER pretrained sentiment analyzer.

The Reddit API is public but availability can change. The cache-first workflow is designed to keep reruns cheap and reproducible.

## Outputs

Each run writes artifacts into `outputs/<run-name>/`:

- `reddit_posts_scored.csv`
- `daily_sentiment_features.csv`
- `tsla_market_data.csv`
- `model_dataset.csv`
- `train_predictions.csv`
- `test_predictions.csv`
- `metrics.json`
- `model_summary.json`
- `ridge_model.joblib`
- plot PNGs

## Project Layout

```text
reddit/
├── README.md
├── pyproject.toml
├── requirements.txt
├── data/
│   └── cache/
│       ├── reddit_posts_sample.jsonl
│       └── tsla_prices_sample.csv
└── src/
    └── tsla_sentiment/
        ├── __init__.py
        ├── __main__.py
        ├── cli.py
        ├── config.py
        ├── data_sources.py
        ├── features.py
        ├── modeling.py
        ├── pipeline.py
        ├── plots.py
        ├── sentiment.py
        └── utils.py
```

## Module Guide

- `config.py`: central configuration, path handling, and run directories.
- `data_sources.py`: cache-aware Reddit and TSLA market data loading.
- `sentiment.py`: pretrained sentiment scorer abstraction.
- `features.py`: daily sentiment aggregation, missing-value handling, and next-trading-day target alignment.
- `modeling.py`: strict chronological split, Ridge model training, and evaluation.
- `plots.py`: saved charts for time series, scatter, and strategy-style cumulative returns.
- `pipeline.py`: end-to-end orchestration.
- `cli.py`: command line entrypoint.

## Method Notes

- No time-series leakage: targets are aligned to the next available trading-day return and the split is chronological.
- Weekend and market-holiday Reddit days are collapsed into the next target trading session so each return is evaluated exactly once.
- Missing values: missing daily Reddit activity is filled with neutral sentiment (`0.0`) and zero post count.
- Reproducibility: the run seed is fixed and stored in the output summary.
- Demo-first workflow: start with the bundled cache, then switch to real collection.