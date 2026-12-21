#!/usr/bin/env python3
"""Evaluate normalized regression predictions over inference seeds and paired eyes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.infer.reduce_predictions import discover_layout, parse_seed_selection  # noqa: E402
from scripts.infer.evaluate_indicator_predictions import write_csv  # noqa: E402
from scripts.infer.evaluate_three_class_predictions import summarize_seed_metrics  # noqa: E402
from src.training import regression_metrics  # noqa: E402
from src.utils import json_safe  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Root containing indicator subdirectories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "internal_validation", "external_validation"))
    parser.add_argument("--indicators", nargs="+")
    parser.add_argument("--seeds", nargs="+", help="Seeds or 'seq FIRST LAST'")
    parser.add_argument("--eye", choices=("left", "right", "mean"), default="mean")
    args = parser.parse_args(argv)
    try:
        args.seeds = parse_seed_selection(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def run(args: argparse.Namespace) -> Path:
    layout = discover_layout(args.input_dir.expanduser(), indicators=args.indicators, split=args.split, seeds=args.seeds)
    rows, seed_rows = [], []
    for indicator in layout.indicators:
        reference_rows = reference_labels = reference_metadata = None
        predictions, individual = [], []
        for seed in layout.seeds:
            path = layout.files[indicator][seed]
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload.get("classification_mode") != "regression":
                raise ValueError(f"{path}: expected regression inference")
            if payload.get("seed") != seed or payload.get("split") != layout.split:
                raise ValueError(f"{path}: filename/metadata mismatch")
            source_rows, labels, values = payload["source_row"], payload["labels"], payload["predictions"]
            valid = payload["valid_label"]
            if source_rows.ndim != 1 or source_rows.dtype != torch.int64 or source_rows.unique().numel() != len(source_rows):
                raise ValueError(f"{path}: invalid source_row")
            if values.shape != (len(source_rows), 2) or labels.shape != source_rows.shape or valid.shape != labels.shape:
                raise ValueError(f"{path}: incompatible prediction/label shapes")
            if valid.dtype != torch.bool or not torch.equal(valid, torch.isfinite(labels)) or not torch.isfinite(values).all():
                raise ValueError(f"{path}: inconsistent validity mask or non-finite predictions")
            order = source_rows.argsort()
            sorted_rows, sorted_labels = source_rows[order], labels[order]
            metadata = tuple(payload.get(key) for key in ("target", "checkpoint", "transform", "label_source_parquet", "target_normalization"))
            if reference_rows is None:
                reference_rows, reference_labels, reference_metadata = sorted_rows, sorted_labels, metadata
            elif not torch.equal(reference_rows, sorted_rows) or not np.array_equal(reference_labels.numpy(), sorted_labels.numpy(), equal_nan=True) or metadata != reference_metadata:
                raise ValueError(f"{path}: patients, targets or metadata changed between seeds")
            eye_order = tuple(payload["eye_order"])
            if len(eye_order) != 2 or set(eye_order) != {"left", "right"}:
                raise ValueError(f"{path}: invalid eye_order")
            selected = values[order].float()
            selected = selected.mean(dim=1) if args.eye == "mean" else selected[:, eye_order.index(args.eye)]
            predictions.append(selected.numpy())
            mask = torch.isfinite(sorted_labels)
            metrics = regression_metrics(sorted_labels[mask].numpy(), selected[mask].numpy())
            individual.append({"indicator": indicator, "split": layout.split, "seed": seed, **metrics})
        valid = torch.isfinite(reference_labels).numpy()
        mean_predictions = np.mean(predictions, axis=0)
        metrics = regression_metrics(reference_labels.numpy()[valid], mean_predictions[valid])
        rows.append({
            "indicator": indicator, "target": reference_metadata[0], "split": layout.split,
            "patients": len(reference_rows), "labeled_patients": int(valid.sum()),
            "seed_count": len(layout.seeds), "eye": args.eye, "checkpoint": reference_metadata[1],
            **metrics, **summarize_seed_metrics(individual, ("mae", "rmse", "r2")),
        })
        seed_rows.extend(individual)
        print(f"{indicator}: labeled={int(valid.sum())}/{len(valid)} MAE={metrics['mae']:.6f} RMSE={metrics['rmse']:.6f} R2={metrics['r2']:.6f}", flush=True)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "regression_metrics.csv", rows)
    write_csv(output / "regression_seed_metrics.csv", seed_rows)
    summary = {
        "classification_mode": "regression", "split": layout.split, "seeds": layout.seeds,
        "eye": args.eye, "normalization": "(itemresult - normallowvalue) / (normalhighvalue - normallowvalue)",
        "aggregation": "arithmetic mean of normalized predictions across selected eyes and seeds",
        "confidence_interval": "95% Student t CI across seeds on fixed valid patients; sample std ddof=1",
        "undefined_metrics": "NaN in CSV and null in JSON; R2 undefined for fewer than two or constant targets",
        "metrics": rows, "seed_metrics": seed_rows,
    }
    (output / "regression_metrics.json").write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
