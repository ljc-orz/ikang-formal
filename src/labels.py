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
    if mode not in ("binary", "three-class"):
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

    def __init__(self, directory: str | Path, target: str) -> None:
        self.path = (Path(directory).expanduser() / f"{target}.parquet").resolve(strict=True)
        frame = pd.read_parquet(self.path, columns=["uid", "id", *VALUE_COLUMNS])
        keys = frame[["uid", "id"]].astype("string")
        if keys.isna().any().any() or keys.duplicated().any():
            raise ValueError(f"{self.path}: (uid,id) must be non-null and unique")
        labels, _ = make_three_class_labels(frame)
        self.labels = dict(zip(keys.itertuples(index=False, name=None), labels.tolist()))

    def lookup(self, metadata: Mapping[str, Any]) -> int:
        return self.labels.get((str(metadata.get("uid")), str(metadata.get("id"))), -1)


def build_label_source(config: Mapping[str, Any], target: str) -> ThreeClassLabelSource | None:
    if classification_mode(config) == "binary":
        return None
    directory = config["data"].get("extra_parquet_dir")
    if not directory:
        raise ValueError("three-class mode requires --extra-parquet-dir or data.extra_parquet_dir")
    return ThreeClassLabelSource(directory, target)
