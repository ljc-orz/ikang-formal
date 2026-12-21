#!/usr/bin/env python3
"""Evaluate tr/iv/ev indicator AUROC stored in main and extra roots.

Example (run from the project root)::

    python dates/1123/evaluate_indicators.py \
        --main-root /dir/resnet50/no_usex \
        --extra-root /dir/resnet50_extra/no_usex \
        --output-dir /dir/metrics/resnet50_no_usex \
        --seeds seq 2026 2075

Each root contains dali_balanced_tr, dali_balanced_iv and dali_balanced_ev,
with one indicator subdirectory (alt, ldl_c, etc.) per split directory.
Labels are loaded from the recorded source Parquet, optionally overridden
separately for the main and extra indicator groups.

Outputs: indicator_auroc.csv (Mean, sample Std, 95% t CI, ensemble AUROC),
indicator_seed_auroc.csv (per seed), and indicator_auroc.json (all results).
The t interval describes variation across inference seeds on fixed patients;
it is not a patient-bootstrap confidence interval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score


REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.infer.evaluate_indicator_predictions import (  # noqa: E402
    IndicatorPredictions,
    load_indicator_predictions,
    load_labels,
    write_csv,
)
from scripts.infer.reduce_predictions import (  # noqa: E402
    InputLayout,
    discover_layout,
    parse_seed_selection,
)


SPLITS = {
    "tr": "train",
    "iv": "internal_validation",
    "ev": "external_validation",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-root", type=Path, required=True,
        help="Root containing dali_balanced_tr/iv/ev for the original indicators",
    )
    parser.add_argument(
        "--extra-root", type=Path,
        help="Root containing dali_balanced_tr/iv/ev for the extra indicators",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split-prefix", default="dali_balanced",
        help="Split directory prefix: <prefix>_tr, <prefix>_iv, <prefix>_ev",
    )
    parser.add_argument(
        "--seeds", nargs="+",
        help="Seeds or 'seq FIRST LAST'; default: use all seeds, requiring matching sets",
    )
    parser.add_argument(
        "--eye", choices=("left", "right", "mean"), default="mean",
        help="Default: average left/right sigmoid probabilities within each seed",
    )
    parser.add_argument(
        "--main-parquet", type=Path,
        help="Override the recorded source Parquet for all main-group splits",
    )
    parser.add_argument(
        "--extra-parquet", type=Path,
        help="Override the recorded source Parquet for all extra-group splits",
    )
    args = parser.parse_args(argv)
    try:
        args.seeds = parse_seed_selection(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    if args.seeds is not None and len(args.seeds) < 2:
        parser.error("at least two seeds are required for the 95% t confidence interval")
    if args.extra_parquet is not None and args.extra_root is None:
        parser.error("--extra-parquet requires --extra-root")
    return args


def discover_groups(
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, InputLayout]], tuple[int, ...]]:
    roots = {"main": args.main_root}
    if args.extra_root is not None:
        roots["extra"] = args.extra_root
    groups: dict[str, dict[str, InputLayout]] = {}
    selected_seeds = args.seeds
    indicator_owners: dict[str, str] = {}
    for group, root in roots.items():
        root = root.expanduser()
        # Discover each split independently so unmatched indicators are reported.
        layouts = {
            alias: discover_layout(
                root / f"{args.split_prefix}_{alias}",
                indicators=None,
                split=split,
                seeds=args.seeds,
            )
            for alias, split in SPLITS.items()
        }
        reference = layouts["iv"]
        if selected_seeds is None:
            selected_seeds = reference.seeds
        for alias, layout in layouts.items():
            if layout.indicators != reference.indicators:
                raise ValueError(
                    f"{group}/{alias}: indicator set differs from iv: "
                    f"{layout.indicators} vs {reference.indicators}"
                )
            if layout.seeds != selected_seeds:
                raise ValueError(
                    f"{group}/{alias}: seed set differs: "
                    f"{layout.seeds} vs {selected_seeds}; finish missing jobs "
                    "or explicitly select --seeds"
                )
        for indicator in reference.indicators:
            if indicator in indicator_owners:
                raise ValueError(
                    f"duplicate indicator {indicator!r} in "
                    f"{indicator_owners[indicator]} and {group} roots"
                )
            indicator_owners[indicator] = group
        groups[group] = layouts
    if selected_seeds is None or len(selected_seeds) < 2:
        raise ValueError("at least two seeds are required for the 95% t confidence interval")
    return groups, tuple(selected_seeds)


def evaluate_auroc(
    data: IndicatorPredictions, labels: np.ndarray, *, group: str, alias: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    valid = np.isin(labels, (0, 1))
    valid_labels = labels[valid].astype(np.int64)
    if len(np.unique(valid_labels)) != 2:
        raise ValueError(f"{group}/{data.indicator}/{alias}: AUROC requires both classes")
    scores = np.asarray(
        [roc_auc_score(valid_labels, values[valid]) for values in data.seed_probabilities],
        dtype=np.float64,
    )
    mean = float(scores.mean())
    std = float(scores.std(ddof=1))
    margin = float(student_t.ppf(0.975, len(scores) - 1)) * std / np.sqrt(len(scores))
    common = {
        "group": group,
        "split_alias": alias,
        "split": data.split,
        "indicator": data.indicator,
        "target": data.target,
        "patients": len(labels),
        "labeled_patients": int(valid.sum()),
        "negative_patients": int((valid_labels == 0).sum()),
        "positive_patients": int((valid_labels == 1).sum()),
        "eye": data.eye,
        "transform": data.transform,
        "checkpoint": data.checkpoint,
    }
    row = {
        **common,
        "seed_count": len(data.seeds),
        "auroc_mean": mean,
        "auroc_std": std,
        "auroc_ci_low": mean - margin,
        "auroc_ci_high": mean + margin,
        "ensemble_auroc": float(roc_auc_score(valid_labels, data.probabilities[valid])),
    }
    seed_rows = [
        {**common, "seed": int(seed), "auroc": float(score)}
        for seed, score in zip(data.seeds, scores)
    ]
    return row, seed_rows


def run(args: argparse.Namespace) -> Path:
    groups, seeds = discover_groups(args)
    rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}
    indicator_names: list[str] = []
    total = sum(len(layouts["iv"].indicators) for layouts in groups.values())

    for group, layouts in groups.items():
        override = getattr(args, f"{group}_parquet")
        if override is not None:
            override = override.expanduser()
        inputs[group] = {
            "split_directories": {
                alias: str(next(iter(layout.files.values()))[seeds[0]].parent.parent)
                for alias, layout in layouts.items()
            },
            "parquet_override": str(override.resolve()) if override is not None else None,
            "source_parquets": {},
        }
        for indicator in layouts["iv"].indicators:
            indicator_names.append(indicator)
            print(
                f"[{len(indicator_names)}/{total}] {group}/{indicator}: "
                f"{len(seeds)} seeds, tr/iv/ev",
                flush=True,
            )
            # Keep only one indicator's three splits in memory at a time.
            datasets = {
                alias: load_indicator_predictions(layout, indicator, args.eye)
                for alias, layout in layouts.items()
            }
            reference = datasets["iv"]
            for alias, data in datasets.items():
                for field in ("target", "checkpoint", "transform"):
                    if getattr(data, field) != getattr(reference, field):
                        raise ValueError(
                            f"{group}/{indicator}/{alias}: {field} differs from iv"
                        )
            labels = {
                alias: load_labels([data], override)[indicator]
                for alias, data in datasets.items()
            }
            inputs[group]["source_parquets"][indicator] = {}
            for alias, data in datasets.items():
                row, individual = evaluate_auroc(
                    data, labels[alias], group=group, alias=alias
                )
                rows.append(row)
                seed_rows.extend(individual)
                inputs[group]["source_parquets"][indicator][alias] = (
                    str(override.resolve()) if override is not None else data.source_parquet
                )

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "indicator_auroc.csv", rows)
    write_csv(output / "indicator_seed_auroc.csv", seed_rows)
    summary = {
        "inputs": inputs,
        "splits": SPLITS,
        "indicators": indicator_names,
        "seeds": list(seeds),
        "eye": args.eye,
        "probability_aggregation": "mean sigmoid probability across selected eyes and seeds",
        "confidence_interval": {
            "level": 0.95,
            "method": "two-sided Student t interval over per-seed metric values",
            "degrees_of_freedom": len(seeds) - 1,
            "formula": "mean +/- t(0.975, n-1) * sample_std(ddof=1) / sqrt(n)",
            "patient_cohort": "fixed; this interval measures seed variation, not patient sampling",
        },
        "auroc": rows,
        "seed_auroc": seed_rows,
    }
    (output / "indicator_auroc.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("\nsplit  indicator     AUROC Mean +/- Std [95% t CI]     ensemble AUROC")
    for row in rows:
        print(
            f"{row['split_alias']:<6} {row['indicator']:<12} "
            f"{row['auroc_mean']:.4f} +/- {row['auroc_std']:.4f} "
            f"[{row['auroc_ci_low']:.4f}, {row['auroc_ci_high']:.4f}]  "
            f"{row['ensemble_auroc']:.4f}"
        )
    print(f"Saved metrics to {output}", flush=True)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
