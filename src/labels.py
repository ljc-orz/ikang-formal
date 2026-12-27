"""Shared three-class labels from per-indicator laboratory Parquets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


CLASS_NAMES = ("normal", "low", "high")
VALUE_COLUMNS = ["itemresult", "normallowvalue", "normalhighvalue"]


def classification_mode(config: Mapping[str, Any]) -> str:
    mode = str(config["data"].get("classification_mode", "binary"))
    if mode not in ("binary", "three-class", "regression"):
        raise ValueError(f"unknown classification mode: {mode!r}")
    return mode


def make_three_class_labels(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    result, low, high = frame[VALUE_COLUMNS].to_numpy(
        dtype=np.float64, na_value=np.nan
    ).T
    finite_bounds = np.isfinite(low) & np.isfinite(high)
    invalid_range = finite_bounds & (low >= high)
    comparable = finite_bounds & (low < high) & np.isfinite(result)
    labels = np.full(len(frame), -1, dtype=np.int8)
    labels[invalid_range | comparable] = 0
    labels[comparable & (result < low)] = 1
    labels[comparable & (result > high)] = 2
    return labels, invalid_range


class ThreeClassLabelSource:
    """Load once per indicator and look up labels by (uid, id) in either backend."""

    regression = False
    missing_value = -1

    def __init__(
        self, directory: str | Path | None, target: str,
        *, parquet: str | Path | None = None,
    ) -> None:
        if parquet is not None:
            path = Path(parquet).expanduser()
        elif directory is not None:
            path = Path(directory).expanduser() / f"{target}.parquet"
        else:
            raise ValueError("provide an extra Parquet file or directory")
        self.path = path.resolve(strict=True)
        frame = pd.read_parquet(self.path, columns=["uid", "id", *VALUE_COLUMNS])
        keys = frame[["uid", "id"]].astype("string")
        if keys.isna().any().any() or keys.duplicated().any():
            raise ValueError(f"{self.path}: (uid,id) must be non-null and unique")
        labels = self.make_targets(frame)
        self.labels = dict(zip(keys.itertuples(index=False, name=None), labels.tolist()))

    def make_targets(self, frame: pd.DataFrame) -> np.ndarray:
        return make_three_class_labels(frame)[0]

    def is_valid(self, value: float) -> bool:
        return value >= 0

    def lookup(self, metadata: Mapping[str, Any]) -> int | float:
        return self.labels.get((str(metadata.get("uid")), str(metadata.get("id"))), self.missing_value)


def make_regression_targets(frame: pd.DataFrame) -> np.ndarray:
    result, low, high = frame[VALUE_COLUMNS].to_numpy(dtype=np.float64, na_value=np.nan).T
    valid = np.isfinite(result) & (result >= 0) & np.isfinite(low) & np.isfinite(high) & (low < high)
    targets = np.full(len(frame), np.nan, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        targets[valid] = (result[valid] - low[valid]) / (high[valid] - low[valid])
    targets[~np.isfinite(targets)] = np.nan
    return targets


class RegressionLabelSource(ThreeClassLabelSource):
    """Validity is decided from raw values; normalized negative targets are valid."""

    regression = True
    missing_value = float("nan")

    def make_targets(self, frame: pd.DataFrame) -> np.ndarray:
        return make_regression_targets(frame)

    def is_valid(self, value: float) -> bool:
        return bool(np.isfinite(value))


def build_label_source(config: Mapping[str, Any], target: str) -> ThreeClassLabelSource | None:
    if classification_mode(config) == "binary":
        return None
    directory = config["data"].get("extra_parquet_dir")
    parquet = config["data"].get("extra_parquet")
    if not directory and not parquet:
        raise ValueError("extra-label modes require --extra-parquet-dir or --extra-parquet (or corresponding data config fields)")
    source_type = RegressionLabelSource if classification_mode(config) == "regression" else ThreeClassLabelSource
    return source_type(directory, target, parquet=parquet)
