#!/usr/bin/env python3
"""Export downloaded 1123 indicator tables, health figures and offline PCA HTML."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from copy import copy
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE / ".deps"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.font_manager import FontProperties
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from scipy.stats import t as student_t
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

MODELS = {"resnet50": "ResNet50", "retfound": "RETFound"}
SPLITS = {
    "iv": ("internal_validation", "calibration_predictions.pt", "内部验证集", "Internal validation"),
    "ev": ("external_validation", "test_predictions.pt", "外部验证集", "External validation"),
}
INDICATORS = (
    "alt", "bmi", "fbg", "hb", "hba1c", "hct", "hdl_c", "rbc",
    "scr", "tg", "wbc", "ldl_c", "plt", "tc", "ua", "urea",
)
COLORS = {"resnet50": "#3569a4", "retfound": "#d35b4e"}
CN_FONT = "/usr/share/fonts/truetype/arphic-gbsn00lp/gbsn00lp.ttf"


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_pt(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def align_rows(reference: torch.Tensor, rows: torch.Tensor, context: str) -> np.ndarray:
    if len(torch.unique(rows)) != len(rows) or len(torch.unique(reference)) != len(reference):
        raise ValueError(f"duplicate source_row: {context}")
    index = pd.Index(rows.numpy()).get_indexer(reference.numpy())
    if len(rows) != len(reference) or (index < 0).any():
        raise ValueError(f"patient sets differ: {context}")
    return index


def format_mean_ci(row: pd.Series) -> str:
    return f"{row.auroc_mean:.4f} [{row.auroc_ci_low:.4f}, {row.auroc_ci_high:.4f}]"


def export_indicators(root: Path, output: Path) -> dict[str, Any]:
    frames = []
    seed_frames = []
    for model in MODELS:
        directory = root / "indicators_auroc_results" / model
        frame = pd.read_csv(directory / "indicator_auroc.csv")
        individual = pd.read_csv(directory / "indicator_seed_auroc.csv")
        if frame.duplicated(["indicator", "split_alias"]).any():
            raise ValueError(f"duplicate indicator summary rows in {directory}")
        if set(zip(frame.indicator, frame.split_alias)) != {
            (name, alias) for name in INDICATORS for alias in ("tr", "iv", "ev")
        }:
            raise ValueError(f"expected 16 indicators and tr/iv/ev in {directory}")
        if individual.duplicated(["indicator", "split_alias", "seed"]).any():
            raise ValueError(f"duplicate per-seed result in {directory}")
        for _, row in frame.iterrows():
            values = individual.loc[
                (individual.indicator == row.indicator) & (individual.split_alias == row.split_alias),
                "auroc",
            ].to_numpy()
            if len(values) != int(row.seed_count) or len(values) < 2:
                raise ValueError(f"seed count mismatch: {model}/{row.indicator}/{row.split_alias}")
            mean, std = values.mean(), values.std(ddof=1)
            margin = student_t.ppf(0.975, len(values) - 1) * std / np.sqrt(len(values))
            if not np.allclose(
                [mean, std, mean - margin, mean + margin],
                [row.auroc_mean, row.auroc_std, row.auroc_ci_low, row.auroc_ci_high],
                rtol=0, atol=1e-12,
            ):
                raise ValueError(f"seed statistics disagree: {model}/{row.indicator}/{row.split_alias}")
        frame.insert(0, "model", model)
        individual.insert(0, "model", model)
        frames.append(frame)
        seed_frames.append(individual)
    data = pd.concat(frames, ignore_index=True)
    indexed = data.set_index(["model", "indicator", "split_alias"])
    data.to_csv(output / "tables/indicator_statistics.csv", index=False, encoding="utf-8-sig")

    workbook = load_workbook(root / "表一.xlsx")
    validation = workbook["验证集 AUROC"]
    training = workbook["训练集 AUROC"]
    validation["A2"] = "指标 / AUROC Mean [95% t CI]"
    training["A1"] = "指标 / AUROC Mean [95% t CI]"
    for offset, indicator in enumerate(INDICATORS):
        for column, (model, alias) in enumerate(
            (("resnet50", "iv"), ("resnet50", "ev"), ("retfound", "iv"), ("retfound", "ev")), 2
        ):
            validation.cell(offset + 4, column, format_mean_ci(indexed.loc[(model, indicator, alias)]))
        for column, model in enumerate(MODELS, 2):
            training.cell(offset + 2, column, format_mean_ci(indexed.loc[(model, indicator, "tr")]))
    for row in (19, 20):
        training.cell(row, 1).value = None
    validation["A21"] = "注：点估计和95% CI均基于逐seed AUROC；CI为均值的t区间。"
    validation.merge_cells("A21:E21")
    training["A19"] = "注：点估计和95% CI均基于逐seed AUROC；CI为均值的t区间。"
    training.merge_cells("A19:C19")
    for worksheet, first_row, is_validation in ((validation, 4, True), (training, 2, False)):
        worksheet.freeze_panes = "B4" if is_validation else "B2"
        worksheet.column_dimensions["A"].width = 38
        for column in "BCDE" if is_validation else "BC":
            worksheet.column_dimensions[column].width = 32
        for row in worksheet.iter_rows():
            for cell in row:
                if cell.value is not None:
                    cell.alignment = Alignment(horizontal="center" if cell.column > 1 else "left", vertical="center", wrap_text=True)
        for row in range(first_row, first_row + 16):
            worksheet.row_dimensions[row].height = 29
        worksheet.sheet_view.showGridLines = False
        worksheet.sheet_properties.pageSetUpPr.fitToPage = True
        worksheet.page_setup.orientation = "landscape"
        worksheet.page_setup.paperSize = worksheet.PAPERSIZE_A4
        worksheet.page_setup.fitToWidth = 1
        worksheet.page_setup.fitToHeight = 1

    for source, title, aliases in (
        (validation, "验证集 Mean±Std", ("iv", "ev")),
        (training, "训练集 Mean±Std", ("tr",)),
        (validation, "验证集 Ensemble", ("iv", "ev")),
        (training, "训练集 Ensemble", ("tr",)),
    ):
        sheet = workbook.copy_worksheet(source)
        sheet.title = title
        val = len(aliases) == 2
        sheet["A2" if val else "A1"] = "指标 / AUROC Mean ± Std" if "Std" in title else "指标 / Ensemble AUROC"
        for offset, indicator in enumerate(INDICATORS):
            column = 2
            for model in MODELS:
                for alias in aliases:
                    row = indexed.loc[(model, indicator, alias)]
                    value = f"{row.auroc_mean:.4f} ± {row.auroc_std:.4f}" if "Std" in title else f"{row.ensemble_auroc:.4f}"
                    sheet.cell(offset + (4 if val else 2), column, value)
                    column += 1
        sheet["A21" if val else "A19"] = (
            "注：Std为逐seed AUROC的样本标准差（ddof=1）。" if "Std" in title
            else "注：先对各seed的患者预测概率取平均，再计算AUROC；此表不附seed均值CI。"
        )
    raw = workbook.create_sheet("原始统计")
    raw.append(data.columns.tolist())
    for row in data.itertuples(index=False, name=None):
        raw.append(row)
    raw.freeze_panes = "A2"
    raw.auto_filter.ref = raw.dimensions
    workbook.save(output / "tables/单指标性能.xlsx")
    return {"summary_rows_verified": len(data), "per_seed_rows": sum(len(frame) for frame in seed_frames), "indicators": list(INDICATORS)}


def load_validation(root: Path, gt_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    datasets: dict[str, Any] = {}
    checks: dict[str, Any] = {}
    bases: dict[str, dict[str, torch.Tensor]] = {}
    for alias, (split, diagnosis_name, _, _) in SPLITS.items():
        gt = load_pt(gt_dir / f"{split}.pt")
        if gt["split"] != split or tuple(gt["indicators"]) != tuple("result_" + name for name in INDICATORS):
            raise ValueError(f"ground truth schema differs for {split}")
        if not torch.equal((gt["labels"] == 1).any(dim=1).to(torch.int8), gt["overall_health_label"]):
            raise ValueError(f"ground truth overall labels disagree for {split}")
        datasets[alias] = {"ground_truth": gt, "models": {}}
        for model in MODELS:
            directory = root / "health_pipeline_output" / model
            diagnosis = load_pt(directory / "diagnosis" / diagnosis_name)
            aggregate = load_pt(directory / "aggregated" / f"{split}.pt")
            if tuple(diagnosis["indicators"]) != INDICATORS or tuple(aggregate["indicators"]) != INDICATORS:
                raise ValueError(f"indicator order differs for {model}/{split}")
            if diagnosis["split"] != split or aggregate["split"] != split:
                raise ValueError(f"split differs for {model}/{split}")
            order = align_rows(gt["source_row"], diagnosis["source_row"], f"{model}/{split}/diagnosis")
            agg_order = align_rows(gt["source_row"], aggregate["source_row"], f"{model}/{split}/aggregate")
            labels = diagnosis["labels"][order]
            valid = diagnosis["valid_label"][order]
            if not torch.equal(labels.to(torch.int8), gt["overall_health_label"]) or not bool(valid.all()):
                raise ValueError(f"diagnosis labels disagree with GT for {model}/{split}")
            if not torch.equal(diagnosis["seeds"], aggregate["seeds"]):
                raise ValueError(f"inference seeds disagree for {model}/{split}")
            mean_logits = aggregate["X"].mean(dim=0)[agg_order]
            mean_error = float((mean_logits - diagnosis["mean_logits"][order]).abs().max())
            if mean_error > 1e-6:
                raise ValueError(f"mean logits disagree: {model}/{split}, max error {mean_error}")
            reducer = aggregate["reducer"]
            if reducer["components"].shape != (3, 16):
                raise ValueError(f"expected shared 3-D PCA for {model}/{split}")
            if model in bases:
                for key in ("components", "feature_mean", "explained_variance_ratio"):
                    if not torch.equal(reducer[key], bases[model][key]):
                        raise ValueError(f"iv/ev PCA bases differ for {model}")
            else:
                bases[model] = reducer
            coordinates = aggregate["X_prime"].mean(dim=0)[agg_order]
            projected = (mean_logits - reducer["feature_mean"]) @ reducer["components"].T
            pca_error = float((coordinates - projected).abs().max())
            if pca_error > 2e-5:
                raise ValueError(f"saved PCA coordinates disagree for {model}/{split}: {pca_error}")
            probability = diagnosis["abnormal_probability"][order].numpy()
            if not np.isfinite(probability).all() or not np.isfinite(coordinates.numpy()).all():
                raise ValueError(f"non-finite values in {model}/{split}")
            saved_metrics = json.loads((directory / "diagnosis/metrics.json").read_text())
            datasets[alias]["models"][model] = {
                "labels": labels.numpy(), "probability": probability,
                "threshold": float(diagnosis["decision_threshold"]),
                "coordinates": coordinates.numpy(),
                "explained_variance_ratio": reducer["explained_variance_ratio"].tolist(),
                "saved_metrics": saved_metrics["calibration" if alias == "iv" else "test"],
            }
            checks[f"{model}/{alias}"] = {
                "patients": len(labels), "seeds": len(diagnosis["seeds"]),
                "max_mean_logits_error": mean_error, "max_pca_projection_error": pca_error,
                "gt_health_labels_match": True,
                "pca_source": "mean over seeds of saved aggregated X_prime",
                "pca_fit_scope": reducer["fit_scope"],
                "pca_training_reference": reducer["reference_file"],
            }
            del aggregate, diagnosis
    return datasets, checks


def export_health(datasets: dict[str, Any], output: Path) -> list[dict[str, Any]]:
    rows = []
    for model, display in MODELS.items():
        for alias, (_, _, chinese, _) in SPLITS.items():
            data = datasets[alias]["models"][model]
            labels, probability, threshold = data["labels"], data["probability"], data["threshold"]
            tn, fp, fn, tp = confusion_matrix(labels, probability >= threshold, labels=[0, 1]).ravel()
            row = {
                "model": model, "split": alias, "dataset": chinese,
                "patients": len(labels), "healthy_patients": int((labels == 0).sum()),
                "abnormal_patients": int((labels == 1).sum()),
                "auroc": float(roc_auc_score(labels, probability)),
                "auprc": float(average_precision_score(labels, probability)),
                "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
                "threshold": threshold,
            }
            for key in ("auroc", "auprc", "sensitivity", "specificity", "threshold"):
                if not np.isclose(row[key], data["saved_metrics"][key], rtol=0, atol=1e-10):
                    raise ValueError(f"health metric differs from metrics.json: {model}/{alias}/{key}")
            rows.append(row)
    write_csv(output / "tables/overall_health_metrics.csv", rows)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "整体健康性能"
    sheet.merge_cells("A1:A2")
    sheet.merge_cells("B1:C1")
    sheet.merge_cells("D1:E1")
    sheet["B1"], sheet["D1"] = "ResNet50", "RETFound"
    for col, alias in ((2, "iv"), (3, "ev"), (4, "iv"), (5, "ev")):
        sheet.cell(2, col, SPLITS[alias][2])
    for row_index, metric in ((3, "auroc"), (4, "auprc")):
        sheet.cell(row_index, 1, metric.upper())
        for col, result in enumerate(rows, 2):
            sheet.cell(row_index, col, result[metric]).number_format = "0.0000"
    border = Border(*( [Side(style="thin", color="222222")] * 4 ))
    for row in sheet.iter_rows(min_row=1, max_row=4, max_col=5):
        for cell in row:
            cell.font = Font(name="Microsoft YaHei", size=13, bold=cell.row <= 2 or cell.column == 1)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = copy(border)
    for name in "ABCDE":
        sheet.column_dimensions[name].width = 22
    for index in range(1, 5):
        sheet.row_dimensions[index].height = 30
    sheet.sheet_view.showGridLines = False
    sheet["A6"] = "注：AUPRC沿用项目口径，按average precision（AP）计算；异常=阳性。"
    sheet.merge_cells("A6:E6")
    sheet["A7"] = "本表由患者级整体健康评分计算；并非16个单指标AUROC的平均。"
    sheet.merge_cells("A7:E7")
    detail = workbook.create_sheet("详细统计")
    detail.append(list(rows[0]))
    for row in rows:
        detail.append(list(row.values()))
    workbook.save(output / "tables/整体健康性能.xlsx")
    draw_health_table(rows, output / "figures/overall_health_table.png")
    draw_curves(datasets, rows, output / "figures")
    return rows


def draw_health_table(rows: list[dict[str, Any]], path: Path) -> None:
    font = FontProperties(fname=CN_FONT) if Path(CN_FONT).is_file() else FontProperties()
    figure, axis = plt.subplots(figsize=(12, 2.1))
    axis.set(xlim=(0, 5), ylim=(0, 4))
    axis.axis("off")
    for y in (0, 1, 2, 4):
        axis.plot([0, 5], [y, y], color="black", lw=0.8)
    axis.plot([1, 5], [3, 3], color="black", lw=0.8)
    for x in (0, 1, 3, 5):
        axis.plot([x, x], [0, 4], color="black", lw=0.8)
    for x in (2, 4):
        axis.plot([x, x], [0, 3], color="black", lw=0.8)
    for x, title in ((2, "ResNet50"), (4, "RETFound")):
        axis.text(x, 3.5, title, ha="center", va="center", weight="bold", fontsize=15)
    for x, alias in ((1.5, "iv"), (2.5, "ev"), (3.5, "iv"), (4.5, "ev")):
        axis.text(x, 2.5, SPLITS[alias][2], ha="center", va="center", fontproperties=font, fontsize=15)
    for y, metric in ((1.5, "auroc"), (0.5, "auprc")):
        axis.text(0.5, y, metric.upper(), ha="center", va="center", weight="bold", fontsize=14)
        for index, row in enumerate(rows):
            axis.text(index + 1.5, y, f"{row[metric]:.4f}", ha="center", va="center", fontsize=14)
    figure.tight_layout(pad=0.2)
    figure.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_curves(datasets: dict[str, Any], rows: list[dict[str, Any]], directory: Path) -> None:
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    values = {(row["model"], row["split"]): row for row in rows}
    for kind in ("roc", "prc"):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
        for axis, (alias, (_, _, _, title)) in zip(axes, SPLITS.items()):
            for model, display in MODELS.items():
                data = datasets[alias]["models"][model]
                labels, probability = data["labels"], data["probability"]
                if kind == "roc":
                    x, y, _ = roc_curve(labels, probability)
                    label = f"{display} (AUROC = {values[model, alias]['auroc']:.4f})"
                else:
                    y, x, _ = precision_recall_curve(labels, probability)
                    label = f"{display} (AP = {values[model, alias]['auprc']:.4f})"
                axis.plot(x, y, lw=2.2, color=COLORS[model], label=label)
            if kind == "roc":
                axis.plot([0, 1], [0, 1], "--", color="#a0a0a0", lw=1, label="Chance")
                axis.set(xlabel="False positive rate", ylabel="True positive rate")
            else:
                prevalence = float(labels.mean())
                axis.axhline(prevalence, linestyle="--", color="#a0a0a0", lw=1, label=f"Prevalence = {prevalence:.3f}")
                axis.set(xlabel="Recall", ylabel="Precision")
            axis.set(title=title, xlim=(0, 1), ylim=(0, 1.015))
            axis.grid(alpha=0.15)
            axis.legend(loc="lower right" if kind == "roc" else "lower left", frameon=False)
        for suffix in ("png", "pdf"):
            figure.savefig(directory / f"health_{kind}.{suffix}", dpi=240, facecolor="white")
        plt.close(figure)


def export_pca(datasets: dict[str, Any], output: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {"splits": {}, "indicators": ["result_" + name for name in INDICATORS]}
    # Shared display range for iv/ev within each model; keep all original points.
    scales = {
        model: max(float(np.abs(np.concatenate([
            datasets[alias]["models"][model]["coordinates"] for alias in SPLITS
        ])).max()) * 1.1, 1.0)
        for model in MODELS
    }
    for alias, (_, _, chinese, english) in SPLITS.items():
        gt = datasets[alias]["ground_truth"]
        models = []
        for model, display in MODELS.items():
            data = datasets[alias]["models"][model]
            order = np.argsort(data["labels"], kind="stable")[::-1].copy()
            models.append({
                "name": model, "display_name": display,
                "coordinates": np.round(data["coordinates"][order], 6).tolist(),
                "health_labels": data["labels"][order].tolist(),
                "indicator_labels": gt["labels"][order].T.tolist(),
                "sex": gt["sex"][order].tolist(),
                "age": gt["age"][order].tolist(),
                "source_rows": gt["source_row"][order].tolist(),
                "explained_variance_ratio": data["explained_variance_ratio"],
                "display_scale": scales[model],
            })
        payload["splits"][alias] = {"title": chinese, "english_title": english, "models": models}
    assets = HERE / "assets"
    template = (assets / "pca.html").read_text(encoding="utf-8")
    document = template.replace("__CSS__", (assets / "pca.css").read_text(encoding="utf-8"))
    javascript = (assets / "pca_renderer.js").read_text(encoding="utf-8") + "\n" + (assets / "pca.js").read_text(encoding="utf-8")
    document = document.replace("__JS__", javascript)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    document = document.replace("__DATA__", encoded)
    (output / "pca/pca_validation_standalone.html").write_text(document, encoding="utf-8")
    for alias in SPLITS:
        for model in MODELS:
            np.savez_compressed(
                output / f"pca/{model}_{alias}_coordinates.npz",
                coordinates=datasets[alias]["models"][model]["coordinates"],
                source_row=datasets[alias]["ground_truth"]["source_row"].numpy(),
            )
    return {model: datasets["iv"]["models"][model]["explained_variance_ratio"] for model in MODELS}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=HERE.parent)
    parser.add_argument("--gt-dir", type=Path, default=REPO / "gt_data")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    root, output = args.results_root.resolve(), args.output_dir.resolve()
    for name in ("tables", "figures", "pca"):
        (output / name).mkdir(parents=True, exist_ok=True)
    print("[1/4] Verify per-seed AUROC and export indicator workbook", flush=True)
    indicator_check = export_indicators(root, output)
    print("[2/4] Align diagnosis, aggregated PCA and ground-truth patients", flush=True)
    datasets, checks = load_validation(root, args.gt_dir.resolve())
    print("[3/4] Export health workbook and ROC/PR curves", flush=True)
    health = export_health(datasets, output)
    print("[4/4] Export offline interactive PCA HTML", flush=True)
    pca = export_pca(datasets, output)
    dump_json(output / "validation_summary.json", {
        "indicator_validation": indicator_check, "patient_and_pca_validation": checks,
        "health_metrics": health, "pca_explained_variance_ratio": pca,
        "indicator_ci": "Student t interval of per-seed AUROC mean; ensemble shown separately",
        "health_auprc": "average_precision_score, matching original metrics.json",
        "training_aggregate_required": False,
    })
    print(json.dumps(health, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
