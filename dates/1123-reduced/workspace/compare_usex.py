#!/usr/bin/env python3
"""Compare sex-input experiments on matched patients and quantify sex information."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_results import HERE, INDICATORS, MODELS, REPO, SPLITS, align_rows, load_pt


def paired_bootstrap(labels, with_sex, without_sex, *, repeats, seed):
    rng = np.random.default_rng(seed)
    negative, positive = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    differences = {name: [] for name in ("auroc", "auprc")}
    functions = {"auroc": roc_auc_score, "auprc": average_precision_score}
    for _ in range(repeats):
        selected = np.concatenate((
            rng.choice(negative, size=len(negative), replace=True),
            rng.choice(positive, size=len(positive), replace=True),
        ))
        target = labels[selected]
        for name, function in functions.items():
            differences[name].append(float(
                function(target, without_sex[selected]) - function(target, with_sex[selected])
            ))
    return {
        name: {
            "with_sex": float(function(labels, with_sex)),
            "without_sex": float(function(labels, without_sex)),
            "delta": float(function(labels, without_sex) - function(labels, with_sex)),
            "delta_ci_low": float(np.quantile(differences[name], 0.025)),
            "delta_ci_high": float(np.quantile(differences[name], 0.975)),
        }
        for name, function in functions.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    destination = HERE / "comparison"
    destination.mkdir(exist_ok=True)
    root = HERE.parent
    gt = {
        alias: load_pt(REPO / "gt_data" / f"{values[0]}.pt")
        for alias, values in SPLITS.items()
    }
    diagnosis = {}
    indicators = []
    for model in MODELS:
        diagnosis[model] = {condition: {} for condition in ("with_sex", "without_sex")}
        current = pd.read_csv(root / "indicators_auroc_results" / model / "indicator_auroc.csv").set_index(["indicator", "split_alias"])
        for alias, (split, prediction, _, _) in SPLITS.items():
            old_root = REPO / "heatmap-reports/fit" / (model + "_dali_balanced")
            new_root = root / "health_pipeline_output" / model
            for condition, directory in (("with_sex", old_root), ("without_sex", new_root)):
                payload = load_pt(directory / "diagnosis" / prediction)
                index = align_rows(gt[alias]["source_row"], payload["source_row"], f"{model}/{condition}/{alias}")
                if not torch.equal(payload["labels"][index].to(torch.int8), gt[alias]["overall_health_label"]):
                    raise ValueError(f"health labels differ: {model}/{condition}/{alias}")
                if tuple(payload["indicators"]) != INDICATORS:
                    raise ValueError("indicator order differs")
                diagnosis[model][condition][alias] = {
                    "features": payload["mean_logits"][index].numpy(),
                    "probability": payload["abnormal_probability"][index].numpy(),
                    "health": payload["labels"][index].numpy(),
                    "threshold": float(payload["decision_threshold"]),
                    "seeds": payload["seeds"].numpy(),
                }
            old = diagnosis[model]["with_sex"][alias]
            new = diagnosis[model]["without_sex"][alias]
            if not np.array_equal(old["seeds"], new["seeds"]):
                raise ValueError("conditions have different seed sets")
            aggregate = load_pt(old_root / "aggregated" / f"{split}.pt")
            index = align_rows(gt[alias]["source_row"], aggregate["source_row"], f"old indicators {model}/{alias}")
            mean = aggregate["X"][:, index]
            difference = aggregate["left_right_abs_difference"][:, index]
            # Sigmoid(left/right) mean is symmetric: the mean and absolute
            # difference recover both probabilities without needing eye order.
            probability = ((torch.sigmoid(mean + difference / 2) + torch.sigmoid(mean - difference / 2)) / 2).numpy()
            if not np.allclose(mean.mean(dim=0).numpy(), old["features"], atol=1e-6, rtol=0):
                raise ValueError("old indicator aggregates differ from diagnosis mean logits")
            for j, name in enumerate(INDICATORS):
                labels = gt[alias]["labels"][:, j].numpy()
                values = np.array([roc_auc_score(labels, p[:, j]) for p in probability])
                old_mean, old_std = float(values.mean()), float(values.std(ddof=1))
                margin = student_t.ppf(0.975, len(values) - 1) * old_std / np.sqrt(len(values))
                row = current.loc[(name, alias)]
                old_ensemble = float(roc_auc_score(labels, probability[:, :, j].mean(axis=0)))
                indicators.append({
                    "model": model, "split": alias, "indicator": name,
                    "with_sex_ensemble": old_ensemble,
                    "without_sex_ensemble": float(row.ensemble_auroc),
                    "delta_ensemble": float(row.ensemble_auroc - old_ensemble),
                    "with_sex_seed_mean": old_mean, "with_sex_seed_std": old_std,
                    "with_sex_seed_ci_low": old_mean - margin, "with_sex_seed_ci_high": old_mean + margin,
                    "without_sex_seed_mean": float(row.auroc_mean), "without_sex_seed_std": float(row.auroc_std),
                    "delta_seed_mean": float(row.auroc_mean - old_mean),
                    "std_ratio_without_over_with": float(row.auroc_std / old_std),
                })
            del aggregate, mean, difference, probability
    frame = pd.DataFrame(indicators)
    frame.to_csv(destination / "indicator_comparison.csv", index=False, encoding="utf-8-sig")

    health = []
    for model_index, model in enumerate(MODELS):
        for split_index, alias in enumerate(SPLITS):
            print(f"Paired patient bootstrap: {model}/{alias}, n={args.bootstrap}", flush=True)
            old = diagnosis[model]["with_sex"][alias]
            new = diagnosis[model]["without_sex"][alias]
            result = paired_bootstrap(
                old["health"], old["probability"], new["probability"],
                repeats=args.bootstrap, seed=args.seed + model_index * 10 + split_index,
            )
            for metric, values in result.items():
                health.append({"model": model, "split": alias, "metric": metric, **values})
    pd.DataFrame(health).to_csv(destination / "health_paired_bootstrap.csv", index=False, encoding="utf-8-sig")

    probe_rows = []
    for model in MODELS:
        for condition in ("with_sex", "without_sex"):
            data = diagnosis[model][condition]
            for kind in ("logits16", "pca3"):
                stages = [StandardScaler()]
                if kind == "pca3":
                    stages.append(PCA(n_components=3, svd_solver="full"))
                stages.append(LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=args.seed))
                probe = make_pipeline(*stages)
                probe.fit(data["iv"]["features"], gt["iv"]["sex"].numpy())
                score = probe.predict_proba(data["ev"]["features"])[:, 1]
                for group in ("all", "healthy", "abnormal"):
                    mask = np.ones(len(score), dtype=bool) if group == "all" else data["ev"]["health"] == (0 if group == "healthy" else 1)
                    probe_rows.append({
                        "model": model, "condition": condition, "features": kind,
                        "external_group": group, "patients": int(mask.sum()),
                        "sex_auroc": float(roc_auc_score(gt["ev"]["sex"].numpy()[mask], score[mask])),
                    })
    pd.DataFrame(probe_rows).to_csv(destination / "sex_information_probe.csv", index=False, encoding="utf-8-sig")

    associations = []
    for alias in SPLITS:
        sex = gt[alias]["sex"].numpy()
        for j, name in enumerate(INDICATORS):
            labels = gt[alias]["labels"][:, j].numpy()
            associations.append({
                "split": alias, "indicator": name,
                "prevalence_sex0": float(labels[sex == 0].mean()),
                "prevalence_sex1": float(labels[sex == 1].mean()),
                "sex0_patients": int((sex == 0).sum()), "sex1_patients": int((sex == 1).sum()),
            })
    pd.DataFrame(associations).to_csv(destination / "sex_label_associations.csv", index=False, encoding="utf-8-sig")

    summary = frame.groupby(["model", "split"]).agg(
        macro_with_sex=("with_sex_ensemble", "mean"),
        macro_without_sex=("without_sex_ensemble", "mean"),
        macro_delta=("delta_ensemble", "mean"),
        drops_over_001=("delta_ensemble", lambda v: int((v < -0.01).sum())),
        stable_within_001=("delta_ensemble", lambda v: int((v.abs() <= 0.01).sum())),
        gains_over_001=("delta_ensemble", lambda v: int((v > 0.01).sum())),
        median_seed_std_ratio=("std_ratio_without_over_with", "median"),
    ).reset_index()
    summary.to_csv(destination / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(pd.DataFrame(health).to_string(index=False))
    print(pd.DataFrame(probe_rows).query("external_group=='all'").to_string(index=False))
    (destination / "methods.json").write_text(json.dumps({
        "delta_definition": "without sex minus with sex",
        "old_indicator_probabilities": "recovered from per-seed mean logit and absolute eye difference, then averaged over eyes/seeds",
        "health_bootstrap": {"n": args.bootstrap, "seed": args.seed, "method": "class-stratified paired patient percentile bootstrap"},
        "sex_probe": "Fit StandardScaler, optional PCA3, and balanced logistic regression on internal validation; evaluate on external validation. Sex1 is positive. Each condition/model has its own fitted pipeline.",
        "pca_probe": "PCA of per-patient seed-mean logits, fitted on iv after feature standardization, for consistent information comparison; differs from downloaded visualization PCA",
        "single_indicator_delta_ci": "not calculated",
        "scope": "one fitted checkpoint per model/condition; bootstrap does not measure retraining variation",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
