from __future__ import annotations

import argparse
import json

from .config import RunConfig
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect Reddit TSLA posts, score daily sentiment, and evaluate next-day Tesla return predictiveness.",
    )
    parser.add_argument("--mode", choices=["demo", "full"], default="demo")
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--query", default="TSLA")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--use-cache-only", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--sentiment-backend", default="vader")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = RunConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        query=args.query,
        train_ratio=args.train_ratio,
        random_seed=args.random_seed,
        use_cache_only=args.use_cache_only,
        refresh_cache=args.refresh_cache,
        sentiment_backend=args.sentiment_backend,
    )
    summary = run_pipeline(config=config, mode=args.mode)

    print("Run completed.")
    print(f"Mode: {summary['mode']}")
    print(f"Outputs: {summary['output_dir']}")
    print(json.dumps(summary["highlights"], indent=2, sort_keys=True))
    return 0