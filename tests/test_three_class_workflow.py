from __future__ import annotations

import csv
import io
import json
import math
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

import infer
import train
from scripts.infer.evaluate_three_class_predictions import parse_args as parse_evaluation_args
from scripts.infer.evaluate_three_class_predictions import run as run_evaluation
from src.config import load_config
from src.data import BalancedClassLoader, FundusWebDataset, PairedFundusWebDataset, count_target_values
from src.data.dali_webdataset import DaliFundusLoader
from src.labels import ThreeClassLabelSource
from src.model import FundusClassifier
from src.model.backbones import BuiltBackbone
from src.training import evaluate_paired_eyes, multiclass_metrics


def make_fixture(root: Path) -> tuple[Path, Path]:
    data, extra = root / "webdataset", root / "extra"
    data.mkdir()
    extra.mkdir()
    columns = ["uid", "id", "itemresult", "normallowvalue", "normalhighvalue"]
    sources = []
    manifest = {
        "format": "paired-fundus-webdataset-v1",
        "source": {"parquet": str(root / "original.parquet"), "rows": 21},
        "components": {
            "left.jpg": "JPEG", "right.jpg": "JPEG",
            "labels.npy": {"columns": ["result_alt"]}, "meta.json": {},
        },
        "splits": {}, "shards": [],
    }
    for split_index, split in enumerate(("train", "internal_validation", "external_validation")):
        path = data / f"{split}.tar"
        with tarfile.open(path, "w") as archive:
            for index, value in enumerate((1.5, 0.0, 3.0, 2.0, 0.5, 2.5, np.nan)):
                row = split_index * 7 + index
                metadata = {
                    "uid": f"uid-{row}", "id": f"id-{row}", "split": split,
                    "source_row": row, "examage": 40 + index, "usex": "MAN" if index % 2 else "WOMAN",
                }
                image = io.BytesIO()
                Image.fromarray(np.full((40, 40, 3), 20 + row * 7, dtype=np.uint8)).save(image, format="JPEG")
                old_labels = io.BytesIO()
                np.save(old_labels, np.array([-1], dtype=np.int8), allow_pickle=False)
                components = {
                    "meta.json": json.dumps(metadata).encode(),
                    "left.jpg": image.getvalue(), "right.jpg": image.getvalue(),
                    "labels.npy": old_labels.getvalue(),
                }
                for suffix, encoded in components.items():
                    info = tarfile.TarInfo(f"{row:08d}.{suffix}")
                    info.size = len(encoded)
                    archive.addfile(info, io.BytesIO(encoded))
                sources.append((metadata["uid"], metadata["id"], value, 1.0, 2.0))
        manifest["splits"][split] = 7
        manifest["shards"].append({"tar": path.name, "split": split})
    (data / "dataset.json").write_text(json.dumps(manifest))
    pd.DataFrame(sources, columns=columns).iloc[::-1].to_parquet(extra / "result_alt.parquet", index=False)
    return data, extra


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 8, 1)

    def forward(self, images):
        return self.projection(images).mean(dim=(-2, -1))


def tiny_backbone(_config):
    return BuiltBackbone(TinyBackbone(), 8)


class ThreeClassWorkflowTests(unittest.TestCase):
    def test_new_labels_override_old_missing_labels_in_both_backends(self):
        with TemporaryDirectory() as directory:
            data, extra = make_fixture(Path(directory))
            source = ThreeClassLabelSource(extra, "result_alt")
            counts = count_target_values(data, "train", "result_alt", source)
            self.assertEqual(counts, {-1: 1, 0: 2, 1: 2, 2: 2})
            self.assertEqual(count_target_values(data, "train", "result_alt"), {-1: 7, 0: 0, 1: 0})
            paired = PairedFundusWebDataset(data, "train", "result_alt", skip_missing_target=True, label_source=source)
            self.assertEqual([sample[-2] for sample in paired], [0, 1, 2, 0, 1, 2])
            eyes = FundusWebDataset(data, "train", "result_alt", skip_missing_target=True, label_source=source)
            self.assertEqual([sample[-1] for sample in eyes], [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2])
            all_pairs = list(PairedFundusWebDataset(data, "train", "result_alt", label_source=source))
            self.assertEqual(all_pairs[-1][-2], -1)

            # Exercise DALI's real metadata/label filtering without requiring a GPU.
            metadata = [
                {"uid": f"uid-{i}", "id": f"id-{i}", "source_row": i, "examage": 40, "usex": "MAN"}
                for i in range(7)
            ]
            encoded = [json.dumps(row).encode() for row in metadata]
            dense = torch.zeros(7, max(map(len, encoded)), dtype=torch.uint8)
            for i, value in enumerate(encoded):
                dense[i, :len(value)] = torch.tensor(list(value), dtype=torch.uint8)
            dali = object.__new__(DaliFundusLoader)
            dali.label_source, dali.target_index = source, 0
            dali.skip_missing_target, dali.mode, dali.identity = True, "pairs", "source_row"
            dali.iterator = [[{
                "left": torch.zeros(7, 3, 4, 4), "right": torch.zeros(7, 3, 4, 4),
                "labels": torch.full((7, 1), -1), "metadata": dense,
            }]]
            batch = next(iter(dali))
            self.assertEqual(batch[-2].tolist(), [0, 1, 2, 0, 1, 2])
            self.assertEqual(batch[-1], list(range(6)))

    def test_balanced_batches_with_three_classes_and_rotating_remainders(self):
        labels = torch.tensor([0] * 14 + [1] * 4 + [2] * 2)
        source = [(labels[:, None].float(), labels + 40, labels % 2, labels)]
        loader = BalancedClassLoader(source, batch_size=8, class_counts={-1: 2, 0: 7, 1: 2, 2: 1}, seed=2026, num_classes=3)
        for _ in range(3):
            batches = list(loader)
            self.assertEqual(len(batches), len(loader))
            self.assertEqual(torch.bincount(torch.cat([batch[-1] for batch in batches])).tolist(), [8, 8, 8])
            for batch in batches:
                counts = torch.bincount(batch[-1], minlength=3)
                self.assertLessEqual(int(counts.max() - counts.min()), 1)

    def test_three_output_head_and_checkpoint_reconstruction(self):
        for kind in ("convnext", "resnet50", "retfound_dinov2"):
            with self.subTest(backbone=kind), patch("src.model.fundus_classifier.build_backbone", side_effect=tiny_backbone):
                model = FundusClassifier(backbone_type=kind, pretrained=False, num_classes=3).eval()
                self.assertEqual(model(torch.zeros(2, 3, 8, 8), torch.ones(2), torch.zeros(2)).shape, (2, 3))
                config = load_config()
                config["model"]["backbone"] = kind
                config["data"]["classification_mode"] = "three-class"
                rebuilt = infer.build_model({"config": config, "model_state": model.state_dict()}, torch.device("cpu"))
                self.assertEqual(rebuilt.classifier[-1].out_features, 3)

    def test_validation_uses_mean_softmax_and_ce_excludes_missing_labels(self):
        class LogitsModel(nn.Module):
            def forward(self, image, age, sex):
                return image[:, :, 0, 0]
        left = torch.tensor([[4., 0., 0.], [0., 4., 0.], [0., 0., 4.], [5., 0., 0.]])
        right = left.roll(1, dims=1)
        labels = torch.tensor([0, 1, 2, -1])
        batch = (left[:, :, None, None], right[:, :, None, None], torch.ones(4), torch.zeros(4), labels, list(range(4)))
        criterion = nn.CrossEntropyLoss(ignore_index=-1)
        metrics, predictions = evaluate_paired_eyes(LogitsModel(), [batch], criterion, torch.device("cpu"), None)
        np.testing.assert_allclose(predictions["probability"], ((left.softmax(1) + right.softmax(1)) / 2).numpy())
        expected = (criterion(left[:3], labels[:3]) + criterion(right[:3], labels[:3])) / 2
        self.assertAlmostEqual(metrics["loss"], float(expected))
        absent = multiclass_metrics(np.array([0, 1]), np.array([[.8, .1, .1], [.1, .8, .1]]))
        self.assertTrue(math.isnan(absent["class_2_auroc"]))
        self.assertTrue(math.isnan(absent["macro_auroc"]))

    def test_old_binary_checkpoint_and_absent_class_evaluation(self):
        with patch("src.model.fundus_classifier.build_backbone", side_effect=tiny_backbone):
            config = load_config()
            config["data"].pop("classification_mode")
            config["data"].pop("extra_parquet_dir")
            model = FundusClassifier(pretrained=False)
            rebuilt = infer.build_model({"config": config, "model_state": model.state_dict()}, torch.device("cpu"))
            self.assertEqual(rebuilt.classifier[-1].out_features, 1)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions/alt"
            predictions.mkdir(parents=True)
            for seed in (2026, 2027):
                torch.save({
                    "source_row": torch.tensor([2, 0, 1]),
                    "labels": torch.tensor([1, 0, -1], dtype=torch.int8),
                    "logits": torch.tensor([[[0., 3., 0.]] * 2, [[3., 0., 0.]] * 2, [[0., 0., 3.]] * 2]),
                    "classification_mode": "three-class", "class_names": ("normal", "low", "high"),
                    "split": "external_validation", "seed": seed, "target": "result_alt",
                    "checkpoint": "model.pt", "transform": "eval", "label_source_parquet": "result_alt.parquet",
                    "eye_order": ("left", "right"),
                }, predictions / f"result_alt.external_validation.seed-{seed}.pt")
            output = run_evaluation(parse_evaluation_args([
                "--input-dir", str(predictions.parent), "--output-dir", str(root / "metrics"),
            ]))
            result = json.loads((output / "three_class_metrics.json").read_text())
            metrics = result["metrics"][0]
            self.assertIsNone(metrics["macro_auroc"])
            self.assertIsNone(metrics["macro_auroc_mean"])
            self.assertIsNone(metrics["class_2_auroc_ci_low"])
            self.assertEqual(metrics["class_0_auroc"], 1.0)
            self.assertEqual(metrics["class_0_auroc_std"], 0.0)
            self.assertEqual(metrics["class_2_support"], 0.0)

    def test_end_to_end_training_early_stop_infer_and_evaluate(self):
        with TemporaryDirectory() as directory, patch("src.model.fundus_classifier.build_backbone", side_effect=tiny_backbone):
            root = Path(directory)
            data, extra = make_fixture(root)
            original_evaluate = train.evaluate_paired_eyes
            losses = iter((1.0, 0.95, 0.1))
            def controlled_validation(*args, **kwargs):
                metrics, predictions = original_evaluate(*args, **kwargs)
                metrics["loss"] = next(losses)
                return metrics, predictions
            argv = [
                "train.py", "--data-dir", str(data), "--targets", "result_alt",
                "--output-dir", str(root / "training"), "--device", "cpu",
                "--no-pretrained", "--no-usex", "--classification-mode", "three-class",
                "--extra-parquet-dir", str(extra), "--epochs", "3", "--batch-size", "6",
                "--num-workers", "0", "--train-sampling", "balanced",
                "--set", "data.image_size=32", "--set", "training.early_stopping_patience=1",
                "--set", "training.early_stopping_min_delta=0.1",
            ]
            with patch.object(sys, "argv", argv), patch.object(train, "evaluate_paired_eyes", side_effect=controlled_validation):
                self.assertEqual(train.main(), 0)
            checkpoint = root / "training/result_alt/best.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["epoch"], 1)
            self.assertEqual(saved["config"]["checkpoint"]["primary_metric"], "val_loss")
            self.assertEqual(saved["config"]["checkpoint"]["mode"], "min")
            self.assertIsNone(saved["threshold"])
            last = torch.load(root / "training/result_alt/last.pt", weights_only=False)
            self.assertEqual(last["epoch"], 2)  # small improvement below min_delta must not reset patience
            predictions = root / "predictions/alt"
            with patch.object(sys, "argv", [
                "infer.py", "--checkpoint", str(checkpoint), "--data-dir", str(data),
                "--output-dir", str(predictions), "--seeds", "2026", "2027",
                "--device", "cpu", "--transform", "eval", "--no-usex",
            ]):
                self.assertEqual(infer.main(), 0)
            payload = torch.load(predictions / "result_alt.external_validation.seed-2026.pt", weights_only=True)
            self.assertEqual(payload["logits"].shape, (7, 2, 3))
            self.assertEqual(payload["labels"].tolist(), [0, 1, 2, 0, 1, 2, -1])
            output = run_evaluation(parse_evaluation_args([
                "--input-dir", str(predictions.parent), "--output-dir", str(root / "metrics"),
                "--seeds", "seq", "2026", "2027",
            ]))
            with (output / "three_class_metrics.csv").open(newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["labeled_patients"], "6")
            self.assertIn("class_2_auroc", row)
            self.assertIn("macro_auroc_ci_low", row)


if __name__ == "__main__":
    unittest.main()
