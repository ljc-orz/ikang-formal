from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

import train
import infer
from scripts.infer.evaluate_regression_predictions import parse_args, run
from src.labels import RegressionLabelSource, make_regression_targets
from src.data import FundusWebDataset, PairedFundusWebDataset, count_target_values
from src.data.dali_webdataset import DaliFundusLoader
from src.training import evaluate_paired_eyes, regression_metrics
from src.training.regression import (
    inverse_regression_prediction,
    regression_target_transform,
    transform_regression_target,
)
from tests.test_three_class_workflow import make_fixture, tiny_backbone


class RegressionWorkflowTests(unittest.TestCase):
    def test_raw_validity_is_checked_before_normalization(self):
        frame = pd.DataFrame({
            "itemresult": [0, 1, 2, 3, -1, np.nan, np.inf, 5, 1],
            "normallowvalue": [1, 1, 1, 1, 1, 1, 1, 2, np.nan],
            "normalhighvalue": [2, 2, 2, 2, 2, 2, 2, 2, 2],
        })
        values = make_regression_targets(frame)
        np.testing.assert_array_equal(values[:4], [-1, 0, 1, 2])
        self.assertTrue(np.isnan(values[4:]).all())

    def test_both_backends_keep_negative_targets_and_filter_invalid(self):
        with TemporaryDirectory() as directory:
            data, extra = make_fixture(Path(directory))
            source = RegressionLabelSource(extra, "result_alt")
            self.assertEqual(count_target_values(data, "train", "result_alt", source), {-1: 1, 0: 6})
            pairs = list(PairedFundusWebDataset(data, "train", "result_alt", label_source=source, skip_missing_target=True))
            np.testing.assert_allclose([row[-2] for row in pairs], [.5, -1, 2, 1, -.5, 1.5])
            eyes = list(FundusWebDataset(data, "train", "result_alt", label_source=source, skip_missing_target=True))
            self.assertEqual(len(eyes), 12)
            self.assertEqual(eyes[2][-1], -1.0)
            all_pairs = list(PairedFundusWebDataset(data, "train", "result_alt", label_source=source))
            self.assertTrue(np.isnan(all_pairs[-1][-2]))
            encoded = [json.dumps({"uid": f"uid-{i}", "id": f"id-{i}", "source_row": i, "examage": 40, "usex": "MAN"}).encode() for i in range(7)]
            metadata = torch.zeros(7, max(map(len, encoded)), dtype=torch.uint8)
            for i, value in enumerate(encoded):
                metadata[i, :len(value)] = torch.tensor(list(value), dtype=torch.uint8)
            dali = object.__new__(DaliFundusLoader)
            dali.label_source, dali.target_index = source, 0
            dali.skip_missing_target, dali.mode, dali.identity = True, "pairs", "source_row"
            dali.iterator = [[{"left": torch.zeros(7, 3, 4, 4), "right": torch.zeros(7, 3, 4, 4), "labels": torch.full((7,1), -1), "metadata": metadata}]]
            labels = next(iter(dali))[-2]
            self.assertEqual(labels.dtype, torch.float32)
            np.testing.assert_allclose(labels.numpy(), [.5, -1, 2, 1, -.5, 1.5])

    def test_validation_uses_unbounded_outputs_and_excludes_nan(self):
        class Pixel(nn.Module):
            def forward(self, image, age, sex):
                return image[:, 0, 0, 0]
        left, right = torch.tensor([-2., 1., 100.]), torch.tensor([0., 3., -100.])
        target = torch.tensor([-1., 1., float("nan")])
        batch = (left[:,None,None,None], right[:,None,None,None], torch.ones(3), torch.zeros(3), target, [0,1,2])
        criterion = nn.SmoothL1Loss(beta=1.0)
        metrics, predictions = evaluate_paired_eyes(Pixel(), [batch], criterion, torch.device("cpu"), None)
        np.testing.assert_array_equal(predictions["prediction"], [-1., 2., 0.])
        self.assertAlmostEqual(metrics["loss"], float((criterion(left[:2],target[:2])+criterion(right[:2],target[:2]))/2))
        self.assertEqual(metrics["mae"], .5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(.5))
        self.assertEqual(metrics["r2"], .5)
        self.assertTrue(np.isnan(regression_metrics(np.array([1.]), np.array([2.]))["r2"]))

    def test_signed_log1p_round_trip_and_validation_metrics_use_original_scale(self):
        target = torch.tensor([-1.0, 0.5, 32.325])
        transformed = transform_regression_target(target, "signed_log1p")
        torch.testing.assert_close(
            inverse_regression_prediction(transformed, "signed_log1p"), target
        )

        class EncodedPrediction(nn.Module):
            def forward(self, image, age, sex):
                return image[:, 0, 0, 0]

        labels = torch.tensor([-1.0, 0.5, 32.325])
        transformed_labels = transform_regression_target(labels, "signed_log1p")
        left = transformed_labels.clone()
        right = transformed_labels.clone()
        batch = (
            left[:, None, None, None],
            right[:, None, None, None],
            torch.ones(3),
            torch.zeros(3),
            labels,
            [0, 1, 2],
        )
        metrics, predictions = evaluate_paired_eyes(
            EncodedPrediction(),
            [batch],
            nn.SmoothL1Loss(beta=1.0),
            torch.device("cpu"),
            None,
            regression_transform="signed_log1p",
        )
        self.assertAlmostEqual(metrics["mae"], 0.0, places=5)
        self.assertAlmostEqual(metrics["rmse"], 0.0, places=5)
        np.testing.assert_allclose(predictions["prediction"], labels.numpy(), rtol=1e-5)

    def test_regression_loss_selection(self):
        config = {"data": {"classification_mode": "regression"}, "training": {"regression_loss": "mse"}}
        criterion, _ = train.make_criterion(config, {-1: 0, 0: 2}, torch.device("cpu"))
        self.assertIsInstance(criterion, nn.MSELoss)
        config["training"]["regression_loss"] = "smoothl1+signed_log1p"
        criterion, _ = train.make_criterion(config, {-1: 0, 0: 2}, torch.device("cpu"))
        self.assertIsInstance(criterion, nn.SmoothL1Loss)
        self.assertEqual(regression_target_transform("smoothl1+signed_log1p"), "signed_log1p")

    def test_train_checkpoint_infer_and_seed_evaluation(self):
        with TemporaryDirectory() as directory, patch("src.model.fundus_classifier.build_backbone", side_effect=tiny_backbone):
            root = Path(directory)
            data, extra = make_fixture(root)
            frame = pd.read_parquet(extra / "result_alt.parquet")
            frame.loc[frame.itemresult == 2., "normallowvalue"] = 2.
            frame.to_parquet(extra / "result_alt.parquet", index=False)
            with patch.object(sys, "argv", [
                "train.py", "--config", "src/config/resnet50.yaml", "--data-dir", str(data),
                "--targets", "result_alt", "--output-dir", str(root / "training"),
                "--classification-mode", "regression", "--extra-parquet-dir", str(extra),
                "--no-pretrained", "--no-usex", "--epochs", "2", "--batch-size", "4",
                "--num-workers", "0", "--device", "cpu", "--set", "data.image_size=32",
            ]):
                self.assertEqual(train.main(), 0)
            checkpoint = root / "training/result_alt/best.pt"
            saved = torch.load(checkpoint, weights_only=False)
            self.assertEqual(saved["config"]["data"]["train_sampling"], "natural")
            self.assertEqual(saved["classification_mode"], "regression")
            self.assertEqual(saved["config"]["checkpoint"]["primary_metric"], "val_loss")
            self.assertEqual(saved["config"]["checkpoint"]["mode"], "min")
            self.assertEqual(saved["label_counts"], {-1: 2, 0: 5})
            self.assertIsNone(saved["threshold"])
            model = infer.build_model(saved, torch.device("cpu"))
            self.assertEqual(model.classifier[-1].out_features, 1)
            predictions = root / "predictions/alt"
            with patch.object(sys, "argv", [
                "infer.py", "--checkpoint", str(checkpoint), "--data-dir", str(data),
                "--output-dir", str(predictions), "--seeds", "2026", "2027",
                "--device", "cpu", "--transform", "eval",
            ]):
                self.assertEqual(infer.main(), 0)
            payload = torch.load(predictions / "result_alt.external_validation.seed-2026.pt", weights_only=True)
            self.assertEqual(payload["predictions"].shape, (7,2))
            self.assertNotIn("logits", payload)
            self.assertEqual(payload["valid_label"].tolist(), [True,True,True,False,True,True,False])
            self.assertEqual(float(payload["labels"][1]), -1.)
            # Shuffle the second seed to verify source_row alignment including NaN labels.
            path = predictions / "result_alt.external_validation.seed-2027.pt"
            second = torch.load(path, weights_only=True)
            for key in ("source_row", "predictions", "labels", "valid_label"):
                second[key] = second[key].flip(0)
            torch.save(second, path)
            output = run(parse_args(["--input-dir", str(predictions.parent), "--output-dir", str(root / "metrics")]))
            summary = json.loads((output / "regression_metrics.json").read_text())
            row = summary["metrics"][0]
            expected = regression_metrics(payload["labels"][payload["valid_label"]].numpy(), payload["predictions"].mean(1)[payload["valid_label"]].numpy())
            self.assertEqual(row["labeled_patients"], 5)
            for key in ("mae", "rmse", "r2"):
                self.assertAlmostEqual(row[key], expected[key])
                self.assertAlmostEqual(row[f"{key}_std"], 0.)


if __name__ == "__main__":
    unittest.main()
