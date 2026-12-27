from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch

import infer
import train
from src.config import load_config
from src.labels import build_label_source
from tests.test_three_class_workflow import make_fixture, tiny_backbone


class ExtraParquetOptionTests(unittest.TestCase):
    def test_file_and_directory_lookup_in_both_modes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, extra = make_fixture(root)
            file = root / "custom_filename.parquet"
            pd.read_parquet(extra / "result_alt.parquet").to_parquet(file, index=False)
            for mode in ("three-class", "regression"):
                config = load_config()
                config["data"].update(classification_mode=mode, extra_parquet_dir=str(extra))
                from_directory = build_label_source(config, "result_alt")
                config["data"]["extra_parquet"] = str(file)
                from_file = build_label_source(config, "result_alt")
                self.assertEqual(from_file.path, file.resolve())
                for uid in ("uid-0", "uid-1", "uid-2"):
                    metadata = {"uid": uid, "id": uid.replace("uid-", "id-")}
                    self.assertEqual(from_file.lookup(metadata), from_directory.lookup(metadata))

    def test_cli_sources_are_mutually_exclusive(self):
        for module, base in (
            (train, ["--data-dir", "data", "--targets", "result_alt", "--output-dir", "out"]),
            (infer, ["--checkpoint", "model.pt", "--data-dir", "data", "--seeds", "1", "--output-dir", "out"]),
        ):
            with self.subTest(entry=module.__name__), redirect_stderr(io.StringIO()):
                with patch.object(sys, "argv", ["entry.py", *base, "--extra-parquet-dir", "extra", "--extra-parquet", "custom.parquet"]):
                    with self.assertRaises(SystemExit) as raised:
                        module.parse_args()
                self.assertEqual(raised.exception.code, 2)

    def test_checkpoint_reuse_and_inference_override_in_both_directions(self):
        for mode in ("three-class", "regression"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), patch("src.model.fundus_classifier.build_backbone", side_effect=tiny_backbone):
                root = Path(directory)
                data, extra = make_fixture(root)
                file = root / "custom_filename.parquet"
                frame = pd.read_parquet(extra / "result_alt.parquet")
                frame.loc[frame.uid.isin(["uid-0", "uid-7", "uid-14"]), "itemresult"] = 4.0
                frame.to_parquet(file, index=False)
                argv = [
                    "train.py", "--data-dir", str(data), "--targets", "result_alt",
                    "--output-dir", str(root / "training"), "--device", "cpu", "--no-pretrained",
                    "--classification-mode", mode, "--extra-parquet", str(file),
                    "--epochs", "1", "--batch-size", "6", "--num-workers", "0",
                    "--set", "data.image_size=32",
                ]
                with patch.object(sys, "argv", argv):
                    self.assertEqual(train.main(), 0)
                checkpoint = root / "training/result_alt/best.pt"
                saved = torch.load(checkpoint, weights_only=False)
                self.assertEqual(saved["config"]["data"]["extra_parquet"], str(file.resolve()))
                self.assertIsNone(saved["config"]["data"]["extra_parquet_dir"])

                def predict(name, options):
                    output = root / name
                    with patch.object(sys, "argv", [
                        "infer.py", "--checkpoint", str(checkpoint), "--data-dir", str(data),
                        "--output-dir", str(output), "--seeds", "2026", "--device", "cpu",
                        "--transform", "eval", *options,
                    ]):
                        self.assertEqual(infer.main(), 0)
                    return torch.load(output / "result_alt.external_validation.seed-2026.pt", weights_only=True)

                first = predict("reuse_file", [])
                self.assertEqual(first["label_source_parquet"], str(file.resolve()))
                self.assertEqual(float(first["labels"][0]), 2.0 if mode == "three-class" else 3.0)
                moved = root / "moved.parquet"
                file.rename(moved)
                second = predict("override_directory", ["--extra-parquet-dir", str(extra)])
                self.assertEqual(second["label_source_parquet"], str((extra / "result_alt.parquet").resolve()))
                # Simulate a directory-trained checkpoint; a file override must clear the old directory.
                saved["config"]["data"].update(extra_parquet=None, extra_parquet_dir="/unavailable/old_directory")
                torch.save(saved, checkpoint)
                third = predict("override_file", ["--extra-parquet", str(moved)])
                self.assertEqual(third["label_source_parquet"], str(moved.resolve()))


if __name__ == "__main__":
    unittest.main()
