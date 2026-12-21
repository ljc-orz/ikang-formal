#!/usr/bin/env python3
"""Training-free analysis of real laboratory values and patient-specific ranges."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO / "dates/1123-reduced/workspace"
sys.path.insert(0, str(WORKSPACE))
from build_results import INDICATORS, MODELS, SPLITS, load_pt  # noqa: E402
from diagnose_bottlenecks import load_case, performance  # noqa: E402


def geometry(frame):
    value, low, high = [
        np.column_stack([
            pd.to_numeric(frame[f"{prefix}_{name}"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            for name in INDICATORS
        ])
        for prefix in ("itemresult", "normallowvalue", "normalhighvalue")
    ]
    finite = np.isfinite(value) & np.isfinite(low) & np.isfinite(high)
    valid = finite & (high > low)
    position = np.full_like(value, np.nan)
    position[valid] = (value[valid] - low[valid]) / (high[valid] - low[valid])
    # Decimal laboratory values can put an exact 0.05 just above the cutoff in
    # binary floating point. Stabilize width-based bins without changing labels.
    deviation = np.round(np.maximum(np.maximum(-position, position - 1), 0), 12)
    direction = np.full(value.shape, -1, dtype=np.int8)
    direction[valid] = 0
    direction[valid & (value < low)] = 1
    direction[valid & (value > high)] = 2
    return {
        "value": value, "low": low, "high": high, "valid": valid,
        "position": position, "deviation": deviation, "direction": direction,
        "zero_width": finite & (high == low), "reversed_range": finite & (high < low),
        "nonfinite": ~finite,
    }


def quality_tables(raw, g):
    rows, bad_rows, ranges, summaries = [], [], [], []
    for split, group in raw.groupby("split", sort=False):
        index = group.index.to_numpy()
        for j, name in enumerate(INDICATORS):
            row = {
                "split": split, "indicator": name, "patients": len(index),
                "positive_width": int(g["valid"][index, j].sum()),
                "zero_width": int(g["zero_width"][index, j].sum()),
                "reversed_range": int(g["reversed_range"][index, j].sum()),
                "nonfinite": int(g["nonfinite"][index, j].sum()),
                "low_abnormal": int((g["direction"][index, j] == 1).sum()),
                "high_abnormal": int((g["direction"][index, j] == 2).sum()),
            }
            positive = g["valid"][index, j] & (g["direction"][index, j] > 0)
            row["valid_abnormal"] = int(positive.sum())
            for limit in (0.05, 0.1, 0.2, 0.5):
                count = int((positive & (g["deviation"][index, j] <= limit)).sum())
                row[f"abnormal_within_{limit}"] = count
                row[f"fraction_abnormal_within_{limit}"] = count / int(positive.sum()) if positive.any() else np.nan
            rows.append(row)
    for j, name in enumerate(INDICATORS):
        invalid = ~g["valid"][:, j]
        for index in np.flatnonzero(invalid):
            row = raw.iloc[index]
            reason = "zero_width" if g["zero_width"][index, j] else "reversed_range" if g["reversed_range"][index, j] else "nonfinite"
            bad_rows.append({
                "source_row": int(row.source_row), "split": row.split, "hospid": row.hospid,
                "indicator": name, "reason": reason,
                "value": g["value"][index, j], "low": g["low"][index, j], "high": g["high"][index, j],
                "unit": row[f"itemindexresultunit_{name}"], "stored_label": int(row[f"result_{name}"]),
            })
        counts = raw.groupby([
            "split", "hospid", f"normallowvalue_{name}", f"normalhighvalue_{name}", f"itemindexresultunit_{name}",
        ], dropna=False).size().reset_index(name="patients")
        counts.columns = ["split", "hospid", "low", "high", "unit", "patients"]
        counts.insert(0, "indicator", name)
        ranges.extend(counts.to_dict("records"))
    for split, group in raw.groupby("split", sort=False):
        index = group.index.to_numpy()
        all_valid = g["valid"][index].all(axis=1)
        known_abnormal = (g["direction"][index] > 0).any(axis=1)
        unknown = ~all_valid & ~known_abnormal
        summaries.append({
            "split": split, "patients": len(index),
            "patients_with_any_bad_range": int((~all_valid).sum()),
            "positive_width_on_all16": int(all_valid.sum()),
            "confirmed_abnormal_from_valid_ranges": int(known_abnormal.sum()),
            "confirmed_all_normal": int((all_valid & ~known_abnormal).sum()),
            "unknown_without_reliable_positive": int(unknown.sum()),
            "unknown_originally_abnormal": int((unknown & group[[f"result_{n}" for n in INDICATORS]].eq(1).any(axis=1).to_numpy()).sum()),
        })
    return rows, bad_rows, ranges, summaries


def masks_for_indicator(direction, deviation, valid):
    positive = valid & (direction > 0)
    return {
        "all_valid_abnormal": positive,
        "low_only": valid & (direction == 1), "high_only": valid & (direction == 2),
        "near_0_to_005": positive & (deviation <= 0.05),
        "005_to_02": positive & (deviation > 0.05) & (deviation <= 0.2),
        "02_to_05": positive & (deviation > 0.2) & (deviation <= 0.5),
        "over_05": positive & (deviation > 0.5),
        "over_01": positive & (deviation > 0.1), "over_02": positive & (deviation > 0.2),
    }


def compare_scores(positive, negative, score):
    selected = positive | negative
    return {
        "positive_patients": int(positive.sum()), "normal_controls": int(negative.sum()),
        **performance(positive[selected].astype(int), score[selected]),
    }


def predict_observations(raw, g, output):
    result = {name: [] for name in (
        "indicator_strata", "sole_abnormal_strata", "health_severity",
        "range_quality_sensitivity", "continuous_correlations",
    )}
    checked = []
    raw_index = pd.Index(raw.source_row)
    for alias, (split, filename, _, _) in SPLITS.items():
        gt = load_pt(REPO / "gt_data" / f"{split}.pt")
        indices = raw_index.get_indexer(gt["source_row"].numpy())
        if (indices < 0).any():
            raise ValueError(f"continuous data do not cover {split}")
        selected_raw = raw.iloc[indices]
        if not selected_raw.split.eq(split).all():
            raise ValueError("source_row split differs between raw data and predictions")
        labels = gt["labels"].numpy()
        stored = selected_raw[[f"result_{n}" for n in INDICATORS]].to_numpy()
        if not np.array_equal(stored, labels):
            raise ValueError("downloaded raw data labels differ from gt_data")
        arrays = {key: value[indices] for key, value in g.items()}
        valid = arrays["valid"]
        if not np.array_equal((arrays["direction"][valid] > 0).astype(int), labels[valid]):
            raise ValueError("labels disagree with valid continuous reference ranges")
        all_valid = valid.all(axis=1)
        known_positive = (arrays["direction"] > 0).any(axis=1)
        unknown = ~all_valid & ~known_positive
        normal = (labels.sum(axis=1) == 0) & all_valid
        full_truth = (labels.sum(axis=1) > 0).astype(int)
        count = labels.sum(axis=1)
        deviation = arrays["deviation"]
        max_deviation = np.max(np.where(valid, deviation, 0), axis=1)
        checked.append({"split": split, "patients": len(indices), "labels_match_gt": True,
                        "all_valid": int(all_valid.sum()), "unknown": int(unknown.sum())})
        for model in MODELS:
            for condition in ("with_sex", "without_sex"):
                directory = (
                    REPO / "heatmap-reports/fit" / (model + "_dali_balanced") if condition == "with_sex"
                    else WORKSPACE.parent / "health_pipeline_output" / model
                )
                data = load_case(directory, split, filename, gt)
                probability = data["probability"].mean(axis=0)
                overall = data["abnormal_probability"]
                print(f"Continuous-value diagnostics: {model}/{condition}/{alias}", flush=True)
                common = {"model": model, "condition": condition, "split": alias}
                for j, name in enumerate(INDICATORS):
                    negative = valid[:, j] & (arrays["direction"][:, j] == 0)
                    masks = masks_for_indicator(arrays["direction"][:, j], deviation[:, j], valid[:, j])
                    for band, positive in masks.items():
                        result["indicator_strata"].append({
                            **common, "indicator": name, "band": band,
                            **compare_scores(positive, negative, probability[:, j]),
                        })
                        sole = positive & (count == 1)
                        if band in ("all_valid_abnormal", "low_only", "high_only", "near_0_to_005", "over_01", "over_02", "over_05"):
                            own = compare_scores(sole, normal, probability[:, j])
                            health = compare_scores(sole, normal, overall)
                            result["sole_abnormal_strata"].append({
                                **common, "indicator": name, "band": band,
                                "positive_patients": own["positive_patients"], "normal_controls": own["normal_controls"],
                                "own_indicator_auroc": own["auroc"], "overall_health_auroc": health["auroc"],
                                "sensitivity_at_existing_threshold": float((overall[sole] >= data["threshold"]).mean()) if sole.any() else np.nan,
                            })
                    mask = valid[:, j]
                    absolute = probability[mask, j]
                    result["continuous_correlations"].append({
                        **common, "indicator": name, "patients": int(mask.sum()),
                        "spearman_score_vs_normalized_value": float(spearmanr(absolute, arrays["position"][mask, j]).statistic),
                        "spearman_score_vs_exceedance": float(spearmanr(absolute, deviation[mask, j]).statistic),
                    })
                severe_groups = {
                    "all_abnormal_fully_valid": all_valid & known_positive,
                    "near_only_max_005": all_valid & known_positive & (max_deviation <= 0.05),
                    "max_over_005": all_valid & (max_deviation > 0.05),
                    "max_over_01": all_valid & (max_deviation > 0.1),
                    "max_over_02": all_valid & (max_deviation > 0.2),
                    "max_over_05": all_valid & (max_deviation > 0.5),
                    "max_over_1": all_valid & (max_deviation > 1),
                }
                for band, positive in severe_groups.items():
                    result["health_severity"].append({
                        **common, "band": band, **compare_scores(positive, normal, overall),
                        "sensitivity_at_existing_threshold": float((overall[positive] >= data["threshold"]).mean()) if positive.any() else np.nan,
                    })
                for subset_name, subset in (
                    ("original_all", np.ones(len(full_truth), bool)),
                    ("exclude_any_nonpositive_width", all_valid),
                    ("exclude_only_unknown_label", ~unknown),
                ):
                    result["range_quality_sensitivity"].append({
                        **common, "selection": subset_name, "patients": int(subset.sum()),
                        "abnormal_patients": int(full_truth[subset].sum()),
                        **performance(full_truth[subset], overall[subset]),
                    })
                for subset_name, positive in (
                    ("unknown_reference_but_old_positive", unknown & (full_truth == 1)),
                    ("zero_width_bmi", arrays["zero_width"][:, 1] & (full_truth == 1)),
                ):
                    result["range_quality_sensitivity"].append({
                        **common, "selection": subset_name,
                        "patients": int((positive | normal).sum()), "abnormal_patients": int(positive.sum()),
                        **performance(full_truth[positive | normal], overall[positive | normal]),
                    })
                del data
    for name, rows in result.items():
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    return checked


def plot_results(output):
    metrics = pd.read_csv(output / "indicator_strata.csv")
    selected = ["bmi", "fbg", "hb", "hba1c", "hct", "hdl_c", "rbc", "wbc", "ldl_c", "plt", "ua", "urea"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
    for axis, model in zip(axes, MODELS):
        d = metrics[(metrics.model == model) & (metrics.condition == "without_sex") & (metrics.split == "ev")].set_index(["indicator", "band"])
        for band, color, label in (("low_only", "#3569a4", "Below reference"), ("high_only", "#d35b4e", "Above reference")):
            values = d.loc[[(name, band) for name in selected]]
            plotted = values.auroc.where(values.positive_patients >= 10)
            axis.plot(plotted.to_numpy(), np.arange(len(selected)), "o", label=label, color=color)
        axis.set(yticks=range(len(selected)), yticklabels=[name.upper() for name in selected], xlim=(0.2, 1), title=MODELS[model], xlabel="Indicator AUROC vs valid in-range controls")
        axis.axvline(0.5, color="#999", linestyle="--", lw=1)
        axis.invert_yaxis()
        axis.grid(alpha=0.15)
        axis.legend(frameon=False)
    figure.savefig(output / "low_vs_high_auroc.png", dpi=220)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    bands = ["all_valid_abnormal", "over_01", "over_02", "over_05"]
    x = np.arange(len(bands))
    for axis, model in zip(axes, MODELS):
        d = metrics[(metrics.model == model) & (metrics.condition == "without_sex") & (metrics.split == "ev")].set_index(["indicator", "band"])
        for name in ("bmi", "fbg", "hb", "hba1c", "hdl_c", "wbc"):
            values = d.loc[[(name, band) for band in bands]]
            axis.plot(x, values.auroc.where(values.positive_patients >= 10).to_numpy(), marker="o", label=name.upper())
        axis.set(xticks=x, xticklabels=["All abnormal", ">0.1 width", ">0.2 width", ">0.5 width"], title=MODELS[model], ylabel="Indicator AUROC vs same in-range controls", ylim=(0.35, 1))
        axis.grid(alpha=0.15)
        axis.legend(frameon=False, ncol=2, fontsize=9)
    figure.savefig(output / "exceedance_strata_auroc.png", dpi=220)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-parquet", type=Path, default=REPO / "gt_data/physiology_values_and_ranges/physiology_values_and_ranges.parquet")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "continuous_diagnostics")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(args.raw_parquet).reset_index(drop=True)
    if raw.source_row.duplicated().any():
        raise ValueError("source_row is not unique")
    g = geometry(raw)
    stored_labels = raw[[f"result_{name}" for name in INDICATORS]].to_numpy()
    closed_interval_checkable = ~g["nonfinite"] & ~g["reversed_range"]
    recalculated = (g["value"] < g["low"]) | (g["value"] > g["high"])
    mismatch_count = int((closed_interval_checkable & (stored_labels != recalculated.astype(int))).sum())
    if mismatch_count:
        raise ValueError(f"{mismatch_count} stored labels disagree with current continuous data")
    quality, invalid, ranges, summary = quality_tables(raw, g)
    for name, rows in (("range_quality", quality), ("invalid_range_records", invalid), ("reference_ranges_by_hospital", ranges), ("patient_range_quality", summary)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    checked = predict_observations(raw, g, output)
    plot_results(output)
    dates = []
    base_date = pd.to_datetime(raw.regdate_wide, errors="coerce")
    for name in INDICATORS[11:]:
        date = pd.to_datetime(raw[f"regdate_{name}"], errors="coerce")
        comparable = base_date.notna() & date.notna()
        difference = (date[comparable] - base_date[comparable]).dt.days
        dates.append({"indicator": name, "comparable": int(comparable.sum()), "different_dates": int(difference.ne(0).sum()), "max_absolute_days": int(difference.abs().max()) if len(difference) else None})
    (output / "methods.json").write_text(json.dumps({
        "training": "none; only frozen predictions and real values examined",
        "raw_source": str(args.raw_parquet.resolve()), "raw_rows": len(raw),
        "closed_interval_labels_checked": int(closed_interval_checkable.sum()),
        "old_label_mismatches": mismatch_count,
        "zero_width_cells": int(g["zero_width"].sum()),
        "reversed_range_cells": int(g["reversed_range"].sum()),
        "patients_with_any_nonpositive_width": int((~g["valid"].all(axis=1)).sum()),
        "units": {name: raw[f"itemindexresultunit_{name}"].dropna().astype(str).value_counts().to_dict() for name in INDICATORS},
        "patient_alignment": checked,
        "normalized_value": "z=(value-low)/(high-low), valid only for finite high>low",
        "exceedance": "max(-z,z-1,0); units are fractions of that patient's reference interval width, not clinical severity",
        "near_boundary_definition": "0 < exceedance <= 0.05; other cutoffs are exploratory mathematical fractions, not clinical cutoffs",
        "binning_precision": "normalized exceedance rounded to 12 decimal places before comparisons; original values, range boundaries and labels unchanged",
        "subgroup_design": "abnormal subgroup vs fixed in-range controls; borderline positives are excluded, never relabeled healthy",
        "unreliable_ranges": "zero or negative width excluded from distance normalization, never repaired or replaced",
        "unknown_health_rule": "if no reliable abnormality but some invalid range exists, health status is unknown, not normal",
        "source_date_comparison": dates,
        "note": "source regdate is not verified blood draw or imaging time; pooled correlations and AUCs do not control demographics or hospital",
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Saved continuous-value diagnostics to {output}", flush=True)


if __name__ == "__main__":
    main()
