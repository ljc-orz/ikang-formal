#!/usr/bin/env python3
"""Plot real observations around binary reference-range label boundaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_continuous_values import INDICATORS, REPO, WORKSPACE, geometry

NORMAL = "#3569a4"
ABNORMAL = "#d35b4e"


def boundary_examples(frame, output, rng):
    """Use the most frequent valid reference tuple for each demonstration."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 8.3), constrained_layout=True)
    pairs = []
    for axis, name in zip(axes.flat, ("fbg", "hba1c", "bmi", "wbc")):
        columns = [f"normallowvalue_{name}", f"normalhighvalue_{name}", f"itemindexresultunit_{name}"]
        subset = frame.loc[frame[columns[1]] > frame[columns[0]]]
        low, high, unit = subset.groupby(columns, dropna=False).size().idxmax()
        subset = subset.loc[subset[columns[0]].eq(low) & subset[columns[1]].eq(high) & subset[columns[2]].eq(unit)]
        value = pd.to_numeric(subset[f"itemresult_{name}"])
        labels = subset[f"result_{name}"].to_numpy()
        expected = ((value < low) | (value > high)).to_numpy(dtype=int)
        if not np.array_equal(labels, expected):
            raise ValueError(f"Stored {name} labels disagree with range rule")
        normal = subset.loc[value.between(low, high)]
        abnormal = subset.loc[value > high]
        if normal.empty or abnormal.empty:
            raise ValueError(f"{name}: upper boundary needs observations on both sides")
        left = normal.loc[normal[f"itemresult_{name}"].idxmax()]
        right = abnormal.loc[abnormal[f"itemresult_{name}"].idxmin()]
        near_normal, near_abnormal = float(left[f"itemresult_{name}"]), float(right[f"itemresult_{name}"])
        gap = near_abnormal - near_normal
        half_window = max(0.05 * (high - low), 1.4 * max(high - near_normal, near_abnormal - high))
        near = value.between(high - half_window, high + half_window).to_numpy()
        x, y = value.to_numpy()[near], labels[near]
        # The display cap and vertical jitter affect rendering only, never counts.
        display = rng.choice(len(x), min(600, len(x)), replace=False)
        for label, color, text in ((0, NORMAL, "Observed normal"), (1, ABNORMAL, "Observed abnormal")):
            selected = display[y[display] == label]
            axis.scatter(x[selected], y[selected] + rng.uniform(-0.045, 0.045, len(selected)),
                         s=17, alpha=0.5, color=color, edgecolors="none", label=text)
        rule_x = [high - half_window, high, high, high + half_window]
        axis.plot(rule_x, [0, 0, 1, 1], linestyle="--", color="#555555", lw=1.2, label="Binary label rule")
        axis.axvline(high, color="#777777", lw=0.9, alpha=0.5)
        axis.scatter([near_normal, near_abnormal], [0, 1], s=95,
                     c=[NORMAL, ABNORMAL], edgecolors="black", zorder=5)
        axis.annotate(f"{near_normal:g}: label 0", (near_normal, 0), xytext=(0, 22),
                      textcoords="offset points", ha="center", fontsize=9)
        axis.annotate(f"{near_abnormal:g}: label 1", (near_abnormal, 1), xytext=(0, -28),
                      textcoords="offset points", ha="center", fontsize=9)
        axis.set(title=f"{name.upper()} | reference [{low:g}, {high:g}] | n={len(subset):,}",
                 xlabel=f"Measured value ({unit})", ylabel="Stored binary label",
                 yticks=[0, 1], yticklabels=["0: normal", "1: abnormal"],
                 xlim=(high - half_window, high + half_window), ylim=(-0.24, 1.24))
        axis.text(0.02, 0.57, f"Nearest cross-boundary gap = {gap:.6g}\n"
                  f"{100 * gap / (high - low):.3g}% of reference width\n"
                  f"Shown window: {near.sum():,} patients", transform=axis.transAxes, fontsize=9)
        axis.grid(alpha=0.13)
        pairs.append({
            "indicator": name, "low": float(low), "high": float(high), "unit": str(unit),
            "patients_with_this_range": len(subset), "patients_in_window": int(near.sum()),
            "displayed_patients": len(display), "normal_source_row": int(left.source_row),
            "abnormal_source_row": int(right.source_row), "normal_value": near_normal,
            "abnormal_value": near_abnormal, "normal_label": 0, "abnormal_label": 1,
            "value_gap": gap, "gap_fraction_of_reference_width": gap / (high - low),
        })
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle("Nearby measured values can have opposite binary labels\n"
                    "Real patients; same reference interval within each panel", fontsize=14)
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"boundary_label_examples.{suffix}", dpi=220)
    plt.close(figure)
    pd.DataFrame(pairs).to_csv(output / "boundary_example_pairs.csv", index=False, encoding="utf-8-sig")
    return pairs


def normalized_overview(frame, output):
    g = geometry(frame)
    figure, axes = plt.subplots(4, 4, figsize=(15, 11.7), constrained_layout=True)
    rows = []
    bins = np.linspace(-0.1, 0.1, 41)
    for j, (axis, name) in enumerate(zip(axes.flat, INDICATORS)):
        valid = g["valid"][:, j]
        z = g["position"][valid, j]
        # Negative inside, positive outside; both interval endpoints map to zero.
        distance = np.round(np.maximum(-z, z - 1), 12)
        label = frame[f"result_{name}"].to_numpy()[valid]
        if not np.array_equal(label, (distance > 0).astype(int)):
            raise ValueError(f"{name}: normalized boundary and stored label differ")
        denominator = len(distance)
        for sign, color, text in ((0, NORMAL, "Normal"), (1, ABNORMAL, "Abnormal")):
            points = distance[label == sign]
            side_bins = bins[bins <= 0] if sign == 0 else bins[bins >= 0]
            axis.hist(points, bins=side_bins, weights=np.full(len(points), 100 / denominator),
                      color=color, alpha=0.85, label=text)
        count_near_normal = int(((distance >= -0.05) & (distance <= 0)).sum())
        count_near_abnormal = int(((distance > 0) & (distance <= 0.05)).sum())
        abnormal_count = int((label == 1).sum())
        fraction = count_near_abnormal / abnormal_count if abnormal_count else np.nan
        axis.axvline(0, color="#555555", linestyle="--", lw=1)
        axis.set(title=f"{name.upper()} | valid n={denominator:,}", xlim=(-0.1, 0.1),
                 xticks=[-0.1, 0, 0.1], ylabel="% of all valid patients / bin")
        axis.text(0.03, 0.96, f"Outside within 0.05 width:\n{count_near_abnormal:,} / {abnormal_count:,} abnormal\n({100 * fraction:.1f}%)",
                  va="top", transform=axis.transAxes, fontsize=8,
                  bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        axis.grid(axis="y", alpha=0.12)
        rows.append({
            "indicator": name, "valid_patients": denominator,
            "normal_within_005_of_boundary": count_near_normal,
            "abnormal_within_005_of_boundary": count_near_abnormal,
            "abnormal_patients": abnormal_count,
            "fraction_abnormal_within_005": fraction,
        })
    figure.suptitle("Real observations near reference boundaries (all 16 indicators)\n"
                    "Negative: inside range; positive: outside range; width-normalized distance", fontsize=14)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False,
                  title="Signed distance to nearest boundary / reference interval width")
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"boundary_distance_overview.{suffix}", dpi=220)
    plt.close(figure)
    pd.DataFrame(rows).to_csv(output / "boundary_neighborhood_counts.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-parquet", type=str, default=str(REPO / "gt_data/physiology_values_and_ranges/physiology_values_and_ranges.parquet"))
    parser.add_argument("--output-dir", type=str, default=str(WORKSPACE / "continuous_diagnostics"))
    parser.add_argument("--split", choices=("train", "internal_validation", "external_validation"), default="external_validation")
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(args.raw_parquet)
    frame = frame.loc[frame.split.eq(args.split)].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No records for split {args.split}")
    pairs = boundary_examples(frame, output, np.random.default_rng(args.seed))
    normalized_overview(frame, output)
    (output / "boundary_plot_methods.json").write_text(json.dumps({
        "source": str(Path(args.raw_parquet).resolve()), "split": args.split,
        "seed": args.seed, "patients": len(frame),
        "example_selection": "most frequent positive-width reference interval and unit for each indicator; nearest observed normal/above-upper pair",
        "display": "vertical jitter and at most 600 patients per example panel; summaries use all patients",
        "normalized_distance": "max(-z,z-1), z=(value-low)/(high-low); negative inside, positive outside; finite positive-width ranges only",
        "histogram_denominator": "all valid patients for that indicator, including patients outside the plotted window",
        "binning_precision": "normalized distance rounded to 12 decimal places before binning; exactly-on-boundary normal values kept on inside histogram",
        "interpretation": "Shows label discontinuity, not label error, biological equivalence, or clinical severity. Examples are different patients, not matched pairs.",
        "training": "none; no prediction files or fitted models used", "examples": pairs,
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(pd.DataFrame(pairs)[["indicator", "normal_value", "abnormal_value", "value_gap"]].to_string(index=False))
    print(f"Saved boundary visualizations to {output.resolve()}")


if __name__ == "__main__":
    main()
