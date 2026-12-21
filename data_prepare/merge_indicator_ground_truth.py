#!/usr/bin/env python3
"""Merge per-indicator heatmap result files into patient-level label matrices."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESNET_DIR = REPO_ROOT / "heatmap-real" / "10-10-resnet-heatmap"
DEFAULT_RETFOUND_DIR = REPO_ROOT / "heatmap-real" / "10-10-retfound-heatmap"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "gt_data"
DEFAULT_DIAGNOSIS_DIR = (
    REPO_ROOT
    / "heatmap-reports"
    / "fit"
    / "resnet50_dali_balanced"
    / "diagnosis"
)

INDICATORS = (
    "result_alt",
    "result_bmi",
    "result_fbg",
    "result_hb",
    "result_hba1c",
    "result_hct",
    "result_hdl_c",
    "result_rbc",
    "result_scr",
    "result_tg",
    "result_wbc",
    "result_ldl_c",
    "result_plt",
    "result_tc",
    "result_ua",
    "result_urea",
)

SPLIT_PATTERNS = {
    "internal_validation": "*internal.pt",
    "external_validation": "*external.pt",
}

DIAGNOSIS_FILES = {
    "internal_validation": "calibration_predictions.pt",
    "external_validation": "test_predictions.pt",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resnet-dir", type=Path, default=DEFAULT_RESNET_DIR)
    parser.add_argument("--retfound-dir", type=Path, default=DEFAULT_RETFOUND_DIR)
    parser.add_argument("--diagnosis-dir", type=Path, default=DEFAULT_DIAGNOSIS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def load_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a dictionary in {path}")
    return payload


def discover_split_files(directory: Path, split: str) -> dict[str, Path]:
    root = directory.expanduser().resolve(strict=True)
    paths: dict[str, Path] = {}
    for path in sorted(root.glob(SPLIT_PATTERNS[split])):
        payload = load_payload(path)
        if payload.get("split") != split:
            raise ValueError(
                f"split mismatch in {path}: expected {split!r}, "
                f"got {payload.get('split')!r}"
            )
        target = payload.get("target")
        if not isinstance(target, str):
            raise ValueError(f"missing target in {path}")
        if target in paths:
            raise ValueError(f"duplicate target {target!r}: {paths[target]} and {path}")
        paths[target] = path

    missing = [target for target in INDICATORS if target not in paths]
    extra = sorted(set(paths) - set(INDICATORS))
    if missing or extra:
        raise ValueError(
            f"indicator files under {root} do not match the expected set; "
            f"missing={missing}, extra={extra}"
        )
    return paths


def require_vector(
    payload: dict[str, Any], key: str, path: Path, dtype: torch.dtype
) -> torch.Tensor:
    value = payload.get(key)
    if not isinstance(value, torch.Tensor) or value.ndim != 1:
        raise ValueError(f"{path}: {key} must be a one-dimensional tensor")
    if value.dtype != dtype:
        raise ValueError(f"{path}: {key} must have dtype {dtype}, got {value.dtype}")
    return value.cpu()


def merge_split(source_dir: Path, split: str) -> dict[str, Any]:
    paths = discover_split_files(source_dir, split)
    reference_rows: torch.Tensor | None = None
    reference_age: torch.Tensor | None = None
    reference_sex: torch.Tensor | None = None
    label_columns: list[torch.Tensor] = []
    source_files: dict[str, str] = {}
    source_parquets: dict[str, str | None] = {}

    for target in INDICATORS:
        path = paths[target]
        payload = load_payload(path)
        source_rows = require_vector(payload, "source_row", path, torch.int64)
        labels = require_vector(payload, "labels", path, torch.int8)
        age = require_vector(payload, "age", path, torch.int16)
        sex = require_vector(payload, "sex", path, torch.uint8)
        expected_shape = source_rows.shape
        if labels.shape != expected_shape or age.shape != expected_shape or sex.shape != expected_shape:
            raise ValueError(f"{path}: patient-level tensors have inconsistent lengths")
        if source_rows.numel() != torch.unique(source_rows).numel():
            raise ValueError(f"{path}: source_row contains duplicates")
        if not bool(torch.isin(labels, torch.tensor([0, 1], dtype=torch.int8)).all()):
            raise ValueError(f"{path}: labels must contain only 0 and 1")
        if not bool(torch.isin(sex, torch.tensor([0, 1], dtype=torch.uint8)).all()):
            raise ValueError(f"{path}: sex must contain only 0 and 1")

        if reference_rows is None:
            reference_rows = source_rows.clone()
            reference_age = age.clone()
            reference_sex = sex.clone()
        else:
            if not torch.equal(source_rows, reference_rows):
                raise ValueError(f"{path}: source_row differs between indicators")
            if not torch.equal(age, reference_age):
                raise ValueError(f"{path}: age differs between indicators")
            if not torch.equal(sex, reference_sex):
                raise ValueError(f"{path}: sex differs between indicators")

        label_columns.append(labels)
        source_files[target] = str(path)
        source_parquet = payload.get("source_parquet")
        source_parquets[target] = (
            str(source_parquet) if source_parquet is not None else None
        )

    assert reference_rows is not None
    assert reference_age is not None
    assert reference_sex is not None
    labels = torch.stack(label_columns, dim=1).contiguous()
    return {
        "format": "patient-indicator-ground-truth-v1",
        "split": split,
        "source_row": reference_rows,
        "labels": labels,
        "indicators": INDICATORS,
        "indicator_to_index": {
            indicator: index for index, indicator in enumerate(INDICATORS)
        },
        "age": reference_age,
        "sex": reference_sex,
        "label_encoding": {0: "normal", 1: "abnormal"},
        "sex_encoding": "0/1 copied verbatim; semantic mapping is not assumed",
        "source_files": source_files,
        "source_parquet_by_indicator": source_parquets,
    }


def verify_against_reference(
    merged: dict[str, Any], reference_dir: Path, split: str
) -> None:
    reference = merge_split(reference_dir, split)
    for key in ("source_row", "labels", "age", "sex"):
        if not torch.equal(merged[key], reference[key]):
            raise ValueError(
                f"ResNet and RETFound ground truth differ for {split}: field {key!r}"
            )


def add_overall_health_label(
    merged: dict[str, Any], diagnosis_dir: Path, split: str
) -> None:
    path = (
        diagnosis_dir.expanduser().resolve(strict=True) / DIAGNOSIS_FILES[split]
    ).resolve(strict=True)
    payload = load_payload(path)
    if payload.get("split") != split:
        raise ValueError(
            f"split mismatch in {path}: expected {split!r}, "
            f"got {payload.get('split')!r}"
        )
    source_rows = require_vector(payload, "source_row", path, torch.int64)
    labels = require_vector(payload, "labels", path, torch.int64)
    valid_labels = require_vector(payload, "valid_label", path, torch.bool)
    if not torch.equal(source_rows, merged["source_row"]):
        raise ValueError(f"{path}: source_row differs from the indicator label matrix")
    if labels.shape != source_rows.shape or valid_labels.shape != source_rows.shape:
        raise ValueError(f"{path}: patient-level tensors have inconsistent lengths")
    if not bool(valid_labels.all()):
        raise ValueError(f"{path}: some patients do not have a valid overall label")
    if not bool(torch.isin(labels, torch.tensor([0, 1], dtype=torch.int64)).all()):
        raise ValueError(f"{path}: labels must contain only 0 and 1")

    derived = (merged["labels"] == 1).any(dim=1).to(dtype=torch.int64)
    if not torch.equal(labels, derived):
        mismatch_count = int((labels != derived).sum())
        raise ValueError(
            f"{path}: overall labels disagree with the 16 indicator labels for "
            f"{mismatch_count} patients"
        )

    merged["overall_health_label"] = labels.to(dtype=torch.int8)
    merged["overall_valid_label"] = valid_labels
    merged["overall_label_encoding"] = {
        0: "healthy (all 16 indicator labels are 0)",
        1: "abnormal (at least one indicator label is 1)",
    }
    merged["overall_label_source_file"] = str(path)


def run(args: argparse.Namespace) -> tuple[Path, ...]:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for split in SPLIT_PATTERNS:
        merged = merge_split(args.resnet_dir, split)
        verify_against_reference(merged, args.retfound_dir, split)
        add_overall_health_label(merged, args.diagnosis_dir, split)
        destination = output_dir / f"{split}.pt"
        torch.save(merged, destination)
        outputs.append(destination)
        print(
            f"saved {destination}: patients={len(merged['source_row'])}, "
            f"labels={tuple(merged['labels'].shape)}, "
            f"dtype={merged['labels'].dtype}"
        )
    return tuple(outputs)


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
