#!/usr/bin/env python3
"""Evaluate seeded three-class inference files, including classes absent in a split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import t as student_t

REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.infer.reduce_predictions import discover_layout, parse_seed_selection  # noqa: E402
from scripts.infer.evaluate_indicator_predictions import write_csv  # noqa: E402
from src.labels import CLASS_NAMES  # noqa: E402
from src.training import multiclass_metrics  # noqa: E402
from src.utils import json_safe  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Root containing indicator subdirectories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "internal_validation", "external_validation"))
    parser.add_argument("--indicators", nargs="+")
    parser.add_argument("--seeds", nargs="+", help="Seed list or 'seq FIRST LAST'")
    parser.add_argument("--eye", choices=("left", "right", "mean"), default="mean")
    args = parser.parse_args(argv)
    try:
        args.seeds = parse_seed_selection(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def summarize_seed_metrics(rows: Sequence[dict[str, Any]], names: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in names:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        all_finite = bool(np.isfinite(values).all())
        mean = float(values.mean()) if all_finite else float("nan")
        std = float(values.std(ddof=1)) if all_finite and len(values) >= 2 else float("nan")
        margin = float(student_t.ppf(0.975, len(values) - 1)) * std / np.sqrt(len(values)) if len(values) >= 2 else float("nan")
        result.update({
            f"{name}_mean": mean, f"{name}_std": std,
            f"{name}_ci_low": mean - margin, f"{name}_ci_high": mean + margin,
        })
    return result


def run(args: argparse.Namespace) -> Path:
    layout = discover_layout(args.input_dir.expanduser(), indicators=args.indicators, split=args.split, seeds=args.seeds)
    rows, seed_rows = [], []
    for indicator in layout.indicators:
        reference_rows = reference_labels = None
        reference_metadata = None
        seed_probabilities = []
        current_seed_rows = []
        for seed in layout.seeds:
            path = layout.files[indicator][seed]
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload.get("classification_mode") != "three-class" or tuple(payload.get("class_names", ())) != CLASS_NAMES:
                raise ValueError(f"{path}: expected three-class inference with class order {CLASS_NAMES}")
            if payload.get("seed") != seed or payload.get("split") != layout.split:
                raise ValueError(f"{path}: filename and metadata differ")
            source_rows, labels, logits = payload["source_row"], payload["labels"], payload["logits"]
            if source_rows.ndim != 1 or source_rows.dtype != torch.int64 or source_rows.unique().numel() != source_rows.numel():
                raise ValueError(f"{path}: invalid or duplicate source_row")
            if logits.shape != (len(source_rows), 2, 3) or labels.shape != source_rows.shape:
                raise ValueError(f"{path}: expected logits [patients,2,3] and labels [patients]")
            if not torch.isin(labels, torch.tensor([-1, 0, 1, 2])).all() or not torch.isfinite(logits).all():
                raise ValueError(f"{path}: invalid labels or non-finite logits")
            order = source_rows.argsort()
            sorted_rows, sorted_labels = source_rows[order], labels[order]
            metadata = tuple(payload.get(key) for key in ("target", "checkpoint", "transform", "label_source_parquet"))
            if reference_rows is None:
                reference_rows, reference_labels = sorted_rows, sorted_labels
                reference_metadata = metadata
            elif not torch.equal(reference_rows, sorted_rows) or not torch.equal(reference_labels, sorted_labels) or metadata != reference_metadata:
                raise ValueError(f"{path}: patients, labels or model metadata changed between seeds")
            eye_order = tuple(payload["eye_order"])
            if len(eye_order) != 2 or set(eye_order) != {"left", "right"}:
                raise ValueError(f"{path}: invalid eye_order")
            probabilities = logits[order].float().softmax(dim=-1)
            probabilities = probabilities.mean(dim=1) if args.eye == "mean" else probabilities[:, eye_order.index(args.eye)]
            seed_probabilities.append(probabilities.numpy())
            valid = sorted_labels >= 0
            metrics = multiclass_metrics(sorted_labels[valid].numpy(), probabilities[valid].numpy())
            current_seed_rows.append({"indicator": indicator, "split": layout.split, "seed": seed, **metrics})
        valid = reference_labels >= 0
        ensemble = np.mean(seed_probabilities, axis=0)
        metrics = multiclass_metrics(reference_labels[valid].numpy(), ensemble[valid.numpy()])
        summary_names = [name for name in metrics if not name.startswith("cm_") and not name.endswith("_support")]
        row = {
            "indicator": indicator, "target": reference_metadata[0], "split": layout.split,
            "patients": len(reference_rows), "labeled_patients": int(valid.sum()),
            "seed_count": len(layout.seeds), "eye": args.eye,
            "checkpoint": reference_metadata[1], "transform": reference_metadata[2],
            "label_source_parquet": reference_metadata[3],
            **metrics, **summarize_seed_metrics(current_seed_rows, summary_names),
        }
        rows.append(row)
        seed_rows.extend(current_seed_rows)
        print(f"{indicator}: labeled={int(valid.sum())} ensemble macro AUROC={metrics['macro_auroc']:.6f}", flush=True)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "three_class_metrics.csv", rows)
    write_csv(output / "three_class_seed_metrics.csv", seed_rows)
    summary = {
        "classification_mode": "three-class", "class_names": CLASS_NAMES,
        "split": layout.split, "eye": args.eye, "seeds": layout.seeds,
        "probability_aggregation": "mean softmax probability across selected eyes and seeds",
        "confidence_interval": "95% Student t CI across seeds on fixed patients; sample std ddof=1",
        "undefined_metrics": "NaN in CSV and null in JSON; full macro AUROC/AUPRC undefined if any class AUC is undefined",
        "metrics": rows, "seed_metrics": seed_rows,
    }
    (output / "three_class_metrics.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
