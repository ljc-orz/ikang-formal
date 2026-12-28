#!/usr/bin/env python3
"""Inspect normalized regression targets in a raw laboratory Parquet file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = (
    "uid",
    "id",
    "itemresult",
    "normallowvalue",
    "normalhighvalue",
)
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize the exact normalized regression target used by training, "
            "including interval widths and extreme target rows."
        )
    )
    parser.add_argument("parquet", type=Path, help="raw.parquet input path")
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="number of largest absolute normalized targets to print (default: 20)",
    )
    return parser.parse_args()


def print_distribution(name: str, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    print(f"\n{name} (n={len(values):,})")
    if not len(values):
        print("  no finite values")
        return
    quantiles = np.quantile(values, QUANTILES)
    print(
        "  "
        + "  ".join(
            f"p{quantile * 100:g}={value:.6g}"
            for quantile, value in zip(QUANTILES, quantiles)
        )
    )
    print(f"  mean={values.mean():.6g}  std={values.std(ddof=1) if len(values) > 1 else 0.0:.6g}")


def inspect(path: Path, top_n: int) -> None:
    if top_n < 0:
        raise ValueError("--top-n must be non-negative")
    frame = pd.read_parquet(path, columns=list(REQUIRED_COLUMNS))
    numeric = frame[["itemresult", "normallowvalue", "normalhighvalue"]].apply(
        pd.to_numeric, errors="coerce"
    )
    result, low, high = (
        numeric[column].to_numpy(dtype=np.float64, na_value=np.nan)
        for column in ("itemresult", "normallowvalue", "normalhighvalue")
    )

    finite_result = np.isfinite(result)
    finite_bounds = np.isfinite(low) & np.isfinite(high)
    valid_interval = finite_bounds & (low < high)
    initially_valid = finite_result & (result >= 0) & valid_interval

    # Match src.labels.make_regression_targets, including its float32 cast and
    # removal of targets that overflow or become non-finite after that cast.
    targets = np.full(len(frame), np.nan, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        targets[initially_valid] = (
            (result[initially_valid] - low[initially_valid])
            / (high[initially_valid] - low[initially_valid])
        )
    targets[~np.isfinite(targets)] = np.nan
    valid = np.isfinite(targets)

    print(f"File: {path.resolve()}")
    print(f"Rows: {len(frame):,}")
    print(f"Valid regression targets: {int(valid.sum()):,} ({valid.mean():.2%})")
    print(f"Non-finite itemresult: {int((~finite_result).sum()):,}")
    print(f"Negative itemresult: {int((finite_result & (result < 0)).sum()):,}")
    print(f"Non-finite lower/upper bound: {int((~finite_bounds).sum()):,}")
    print(f"Finite bounds with lower >= upper: {int((finite_bounds & (low >= high)).sum()):,}")
    print(f"Invalid after float32 target conversion: {int((initially_valid & ~valid).sum()):,}")

    print_distribution("Normal interval width (upper - lower), valid targets", (high - low)[valid])
    print_distribution("Normalized target y=(itemresult-lower)/(upper-lower)", targets[valid])
    absolute_target = np.abs(targets[valid].astype(np.float64))
    print("\nAbsolute normalized target tail")
    for threshold in (1, 2, 5, 10, 100):
        count = int((absolute_target > threshold).sum())
        print(f"  |y| > {threshold:g}: {count:,} ({count / len(absolute_target):.2%})")

    if top_n and valid.any():
        positions = np.flatnonzero(valid)
        order = np.argsort(-np.abs(targets[valid].astype(np.float64)))[:top_n]
        selected = positions[order]
        extremes = pd.DataFrame(
            {
                "uid": frame.iloc[selected]["uid"].astype("string").to_numpy(),
                "id": frame.iloc[selected]["id"].astype("string").to_numpy(),
                "itemresult": result[selected],
                "normallowvalue": low[selected],
                "normalhighvalue": high[selected],
                "interval_width": high[selected] - low[selected],
                "normalized_target": targets[selected],
            }
        )
        print(f"\nLargest |normalized target| rows (top {len(extremes)})")
        print(extremes.to_string(index=False, float_format=lambda value: f"{value:.6g}"))


def main() -> int:
    args = parse_args()
    inspect(args.parquet.expanduser().resolve(strict=True), args.top_n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
