#!/usr/bin/env python3
"""Training-free label, subgroup, aggregation, frozen-head and TTA diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from build_results import HERE, INDICATORS, MODELS, REPO, SPLITS, align_rows, load_pt


def performance(labels, score):
    if len(np.unique(labels)) < 2:
        return {"auroc": np.nan, "auprc": np.nan}
    return {"auroc": float(roc_auc_score(labels, score)), "auprc": float(average_precision_score(labels, score))}


def ecdf(reference, values):
    return np.column_stack([
        np.searchsorted(np.sort(reference[:, j]), values[:, j], side="right") / (len(reference) + 1)
        for j in range(reference.shape[1])
    ])


def inspect_pt_files(output):
    records = []
    for path in sorted(REPO.rglob("*.pt")):
        if ".deps" in path.parts:
            continue
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        records.append({
            "path": str(path.relative_to(REPO)),
            "fields": {
                key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                if isinstance(value, torch.Tensor) else type(value).__name__
                for key, value in data.items()
            } if isinstance(data, dict) else {"payload_type": type(data).__name__},
        })
        del data
    (output / "pt_field_inventory.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    return len(records)


def label_observations(gt):
    contribution, composition, targets, cooccurrence = [], [], [], []
    bmi = INDICATORS.index("bmi")
    for alias, data in gt.items():
        y = data["labels"].numpy()
        count = y.sum(axis=1)
        for k in range(17):
            composition.append({"split": alias, "abnormal_count": k, "patients": int((count == k).sum()), "fraction": float((count == k).mean())})
        for j, name in enumerate(INDICATORS):
            sole = (count == 1) & (y[:, j] == 1)
            contribution.append({
                "split": alias, "indicator": name, "positives": int(y[:, j].sum()),
                "prevalence": float(y[:, j].mean()), "sole_abnormal_patients": int(sole.sum()),
                "sole_fraction_of_all_abnormal": float(sole.sum() / (count > 0).sum()),
                "fraction_of_all_abnormal_with_this_label": float(y[:, j].sum() / (count > 0).sum()),
            })
            for other, other_name in enumerate(INDICATORS):
                cooccurrence.append({
                    "split": alias, "indicator": name, "other": other_name,
                    "both_abnormal": int(((y[:, j] == 1) & (y[:, other] == 1)).sum()),
                })
        for name, columns in (
            ("all16", np.arange(16)),
            ("original11", np.arange(11)),
            ("without_bmi", np.array([j for j in range(16) if j != bmi])),
            ("glycemic_fbg_hba1c", np.array([2, 4])),
        ):
            positive = y[:, columns].any(axis=1)
            targets.append({
                "split": alias, "target": name, "patients": len(y),
                "abnormal_patients": int(positive.sum()), "prevalence": float(positive.mean()),
                "all16_positive_becoming_normal": int(((count > 0) & ~positive).sum()),
            })
    return contribution, composition, targets, cooccurrence


def load_case(directory, split, filename, gt):
    diagnostic = load_pt(directory / "diagnosis" / filename)
    aggregate = load_pt(directory / "aggregated" / f"{split}.pt")
    if tuple(aggregate["indicators"]) != INDICATORS or tuple(diagnostic["indicators"]) != INDICATORS:
        raise ValueError("indicator order differs")
    index = align_rows(gt["source_row"], aggregate["source_row"], str(directory / split))
    diag_index = align_rows(gt["source_row"], diagnostic["source_row"], str(directory / filename))
    if not torch.equal(diagnostic["labels"][diag_index].to(torch.int8), gt["overall_health_label"]):
        raise ValueError("health labels differ from ground truth")
    means = aggregate["X"][:, index].numpy()
    difference = aggregate["left_right_abs_difference"][:, index].numpy()
    probability = (expit(means + difference / 2) + expit(means - difference / 2)) / 2
    arrays = {
        key: value[diag_index].numpy()
        for key, value in diagnostic.items()
        if isinstance(value, torch.Tensor) and key not in ("seeds", "source_row")
    }
    if not np.allclose(means.mean(axis=0), arrays["mean_logits"], atol=1e-6, rtol=0):
        raise ValueError("mean logits do not match diagnosis")
    return {
        **arrays, "probability": probability,
        "threshold": float(diagnostic["decision_threshold"]),
        "seeds": aggregate["seeds"].numpy(),
    }


def frozen_feature_ablations(model_state, data, truth, common):
    x = np.concatenate([
        data["mean_logits"], np.log(data["tta_standard_deviation"] + 1e-6),
        data["health_distance"][:, None], data["outside_fraction"][:, None],
        data["mean_eye_difference"],
    ], axis=1)
    names = list(model_state["feature_names"])
    z = (x - model_state["feature_mean"].numpy()) / model_state["feature_scale"].numpy()
    weight = model_state["classifier_weight"].numpy()
    full_score = z @ weight + model_state["classifier_bias"]
    if not np.allclose(expit(full_score), data["abnormal_probability"], atol=2e-6, rtol=0):
        raise ValueError("frozen head does not reconstruct the saved diagnostic score")
    rows = []
    base = roc_auc_score(truth, full_score)
    for block in ("mean_logit", "log_tta_std", "health_distance", "outside_fraction", "mean_abs_eye_difference"):
        selected = np.array([name.split(":")[0] == block for name in names])
        score = full_score - z[:, selected] @ weight[selected]
        rows.append({
            **common, "removed_feature_block": block, "original_auroc": float(base),
            **performance(truth, score), "delta_auroc": float(roc_auc_score(truth, score) - base),
            "intervention": "set standardized block to zero (its training mean); all fitted parameters unchanged",
        })
    return rows


def subgroup_observations(gt, data, common):
    y = gt["labels"].numpy()
    count = y.sum(axis=1)
    truth = (count > 0).astype(int)
    healthy = count == 0
    score = data["abnormal_probability"]
    predicted = score >= data["threshold"]
    bmi = y[:, 1] == 1
    groups = {
        "exactly1": count == 1, "exactly2": count == 2, "exactly3": count == 3,
        "at_least4": count >= 4, "only_bmi": (count == 1) & bmi,
        "abnormal_without_bmi": (count > 0) & ~bmi,
        "bmi_and_others": bmi & (count >= 2),
    }
    rows = []
    for name, positive in groups.items():
        selected = healthy | positive
        rows.append({
            **common, "subgroup": name, "positive_patients": int(positive.sum()),
            "healthy_controls": int(healthy.sum()),
            "sensitivity_at_existing_threshold": float(predicted[positive].mean()) if positive.any() else np.nan,
            **performance(truth[selected], score[selected]),
        })
    single = []
    probability = data["probability"].mean(axis=0)
    for j, name in enumerate(INDICATORS):
        positive = (count == 1) & (y[:, j] == 1)
        selected = healthy | positive
        single.append({
            **common, "indicator": name, "sole_abnormal_patients": int(positive.sum()),
            "healthy_controls": int(healthy.sum()),
            "overall_score_auroc": performance(truth[selected], score[selected])["auroc"],
            "own_indicator_score_auroc": performance(truth[selected], probability[selected, j])["auroc"],
            "sensitivity_at_existing_threshold": float(predicted[positive].mean()) if positive.any() else np.nan,
        })
    return rows, single


def uncertainty_observations(gt, data, common):
    truth = gt["overall_health_label"].numpy()
    probability = data["abnormal_probability"]
    error = ((probability >= data["threshold"]) != truth).astype(float)
    rows = []
    for name, uncertainty in (
        ("tta_instability", data["tta_instability"]),
        ("decision_margin", -np.abs(probability - data["threshold"])),
    ):
        order = np.argsort(uncertainty, kind="stable")
        for coverage in (1.0, 0.9, 0.8, 0.7, 0.5):
            selected = order[:int(np.ceil(coverage * len(order))) ]
            rows.append({
                **common, "uncertainty": name, "coverage": coverage,
                "patients_retained": len(selected), "error_rate": float(error[selected].mean()),
                "positive_fraction_retained": float(truth[selected].mean()),
                "spearman_uncertainty_vs_error": float(spearmanr(uncertainty, error).statistic),
                **performance(truth[selected], probability[selected]),
            })
    return rows


def fixed_fusion_scores(data, reference):
    probability = data["probability"].mean(axis=0)
    reference_probability = reference["probability"].mean(axis=0)
    ranked = ecdf(reference_probability, probability)
    return {
        "existing_health_head": data["abnormal_probability"],
        "healthy_distance_only": data["health_distance"],
        "max_probability": probability.max(axis=1),
        "mean_probability": probability.mean(axis=1),
        "noisy_or_log_score": -np.log1p(-np.minimum(probability, 1 - 1e-7)).sum(axis=1),
        "max_ecdf_rank": ranked.max(axis=1),
        "mean_ecdf_rank": ranked.mean(axis=1),
        "max_probability_original11": probability[:, :11].max(axis=1),
        "max_probability_extra5": probability[:, 11:].max(axis=1),
    }


def tta_observations(gt, datasets, model, condition, repeats):
    rows = []
    for alias, data in datasets.items():
        probability = data["probability"]
        labels = gt[alias]["labels"].numpy()
        truth = gt[alias]["overall_health_label"].numpy()
        rng = np.random.default_rng(20261123)
        for k in (1, 2, 5, 10, 20, 50):
            if k > len(probability):
                continue
            metrics = []
            subsets = 1 if k == len(probability) else repeats
            for _ in range(subsets):
                selected = np.arange(len(probability)) if subsets == 1 else rng.choice(len(probability), size=k, replace=False)
                values = probability[selected].mean(axis=0)
                scores = [roc_auc_score(labels[:, j], values[:, j]) for j in range(16)]
                metrics.append((float(np.mean(scores)), float(roc_auc_score(truth, values.max(axis=1)))))
            metrics = np.array(metrics)
            rows.append({
                "model": model, "condition": condition, "split": alias,
                "seed_count": k, "subsets": subsets,
                "macro_indicator_auroc_mean": float(metrics[:, 0].mean()),
                "macro_indicator_auroc_std": float(metrics[:, 0].std(ddof=1)) if subsets > 1 else 0.0,
                "max_fusion_health_auroc_mean": float(metrics[:, 1].mean()),
                "max_fusion_health_auroc_std": float(metrics[:, 1].std(ddof=1)) if subsets > 1 else 0.0,
            })
    return rows


def plot_results(output):
    composition = pd.read_csv(output / "abnormal_count_distribution.csv")
    contribution = pd.read_csv(output / "label_contributions.csv")
    group = pd.read_csv(output / "health_subgroups.csv")
    tta = pd.read_csv(output / "tta_sample_budgets.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for alias, label, color in (("iv", "Internal", "#3569a4"), ("ev", "External", "#d35b4e")):
        values = composition[composition.split == alias]
        axes[0].plot(values.abnormal_count, values.fraction, marker="o", label=label, color=color)
    axes[0].set(xlabel="Number of abnormal indicators", ylabel="Patient fraction", xticks=range(0, 13, 2))
    axes[0].legend(frameon=False)
    values = contribution[contribution.split == "ev"].sort_values("sole_abnormal_patients")
    axes[1].barh(values.indicator.str.upper(), values.sole_abnormal_patients, color="#3569a4")
    axes[1].set(xlabel="External patients with this as the only abnormal indicator")
    figure.savefig(output / "label_bottlenecks.png", dpi=220)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for model, color in (("resnet50", "#3569a4"), ("retfound", "#d35b4e")):
        values = group[(group.model == model) & (group.condition == "without_sex") & (group.split == "ev")].set_index("subgroup")
        categories = ["exactly1", "exactly2", "exactly3", "at_least4"]
        axes[0].plot([1, 2, 3, 4], values.loc[categories, "auroc"], marker="o", color=color, label=MODELS[model])
        values = tta[(tta.model == model) & (tta.condition == "without_sex") & (tta.split == "ev")]
        axes[1].errorbar(values.seed_count, values.macro_indicator_auroc_mean, yerr=values.macro_indicator_auroc_std, marker="o", color=color, label=MODELS[model])
    axes[0].set(xlabel="Abnormal indicators (4 means >=4)", ylabel="AUROC vs all-normal controls", xticks=[1, 2, 3, 4], ylim=(0.45, 1))
    axes[1].set(xlabel="TTA samples averaged", ylabel="Macro indicator AUROC")
    for axis in axes:
        axis.legend(frameon=False)
        axis.grid(alpha=0.15)
    figure.savefig(output / "subgroups_and_tta.png", dpi=220)
    plt.close(figure)
    single = pd.read_csv(output / "sole_abnormal_detection.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    selected_indicators = ["bmi", "hdl_c", "hb", "rbc", "ldl_c", "tc", "tg", "ua"]
    for axis, model in zip(axes, MODELS):
        values = single[(single.model == model) & (single.condition == "without_sex") & (single.split == "ev")].set_index("indicator").loc[selected_indicators]
        y = np.arange(len(values))
        axis.barh(y - 0.16, values.own_indicator_score_auroc, height=0.3, label="Own indicator score", color="#3569a4")
        axis.barh(y + 0.16, values.overall_score_auroc, height=0.3, label="Overall health score", color="#d35b4e")
        axis.axvline(0.5, color="#777", linestyle="--", linewidth=1)
        axis.set(yticks=y, yticklabels=[f"{name.upper()} (n={int(values.loc[name, 'sole_abnormal_patients'])})" for name in selected_indicators], xlim=(0, 1), xlabel="AUROC: isolated abnormality vs all-normal", title=MODELS[model])
        axis.invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    figure.savefig(output / "isolated_indicator_detection.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tta-subsets", type=int, default=10)
    args = parser.parse_args()
    if args.tta_subsets < 2:
        parser.error("--tta-subsets must be at least 2")
    output = HERE / "bottleneck_diagnostics"
    output.mkdir(exist_ok=True)
    print("Inspecting available .pt fields without fitting any model", flush=True)
    file_count = inspect_pt_files(output)
    gt = {alias: load_pt(REPO / "gt_data" / f"{values[0]}.pt") for alias, values in SPLITS.items()}
    contribution, composition, targets, cooccurrence = label_observations(gt)
    tables = {
        "label_contributions": contribution, "abnormal_count_distribution": composition,
        "target_definition_sensitivity": targets, "label_cooccurrence": cooccurrence,
        "health_subgroups": [], "sole_abnormal_detection": [], "fixed_aggregation": [],
        "frozen_head_ablation": [], "uncertainty_risk_coverage": [], "tta_sample_budgets": [],
    }
    bmi_column = INDICATORS.index("bmi")
    for model in MODELS:
        for condition in ("with_sex", "without_sex"):
            directory = (
                REPO / "heatmap-reports/fit" / (model + "_dali_balanced") if condition == "with_sex"
                else HERE.parent / "health_pipeline_output" / model
            )
            state = load_pt(directory / "diagnosis/health_diagnosis_model.pt")
            data = {
                alias: load_case(directory, split, filename, gt[alias])
                for alias, (split, filename, _, _) in SPLITS.items()
            }
            for alias, current in data.items():
                print(f"Training-free diagnostics: {model}/{condition}/{alias}", flush=True)
                common = {"model": model, "condition": condition, "split": alias}
                truth = gt[alias]["overall_health_label"].numpy()
                labels = gt[alias]["labels"].numpy()
                groups, single = subgroup_observations(gt[alias], current, common)
                tables["health_subgroups"].extend(groups)
                tables["sole_abnormal_detection"].extend(single)
                tables["uncertainty_risk_coverage"].extend(uncertainty_observations(gt[alias], current, common))
                tables["frozen_head_ablation"].extend(frozen_feature_ablations(state, current, truth, common))
                scores = fixed_fusion_scores(current, data["iv"])
                scores["age_only"] = gt[alias]["age"].numpy().astype(float)
                for target, columns in (
                    ("all16", np.arange(16)), ("original11", np.arange(11)),
                    ("without_bmi", np.array([j for j in range(16) if j != bmi_column])),
                    ("glycemic_fbg_hba1c", np.array([2, 4])),
                ):
                    target_y = labels[:, columns].any(axis=1).astype(int)
                    # Keep definitions explicit: alternate endpoints are not the
                    # same task as the original all16 health diagnosis.
                    endpoint_scores = {
                        "existing_health_head": scores["existing_health_head"],
                        "max_probability_for_target": current["probability"].mean(axis=0)[:, columns].max(axis=1),
                    } if target != "all16" else scores
                    for name, score in endpoint_scores.items():
                        tables["fixed_aggregation"].append({
                            **common, "target": target, "aggregation": name,
                            "patients": len(target_y), "prevalence": float(target_y.mean()),
                            **performance(target_y, score),
                        })
            tables["tta_sample_budgets"].extend(tta_observations(gt, data, model, condition, args.tta_subsets))
            del data
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    plot_results(output)
    (output / "methods.json").write_text(json.dumps({
        "training": "none; no new model, PCA, covariance or calibration model fitted",
        "pt_files_inspected": file_count,
        "tta_subsets_per_budget": args.tta_subsets,
        "tta_subset_seed": 20261123,
        "frozen_head": "ablate standardized features to their stored training mean, leaving coefficients and threshold unchanged",
        "ecdf": "unlabeled per-indicator empirical CDF from internal validation; no labels used to choose scales",
        "scope": "exploratory fixed-prediction diagnostics; no held-out rule selection or prospective performance claim",
        "alternate_targets": "descriptive endpoint changes, not improvements on the original all16 endpoint",
        "continuous_values": "field inventory recorded; prediction logits are not true laboratory values",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved training-free diagnostics to {output}", flush=True)


if __name__ == "__main__":
    main()
