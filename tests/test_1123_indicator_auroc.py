from __future__ import annotations

import csv
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score


SCRIPT = Path(__file__).resolve().parents[1] / "dates/1123/evaluate_indicators.py"
spec = importlib.util.spec_from_file_location("evaluate_1123_indicators", SCRIPT)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def make_fixture(root: Path, seed_count: int = 2) -> list[str]:
    rng = np.random.default_rng(2026)
    arguments = []
    for group, indicator in (("main", "alt"), ("extra", "ldl_c")):
        source = root / f"{group}.parquet"
        # Each Parquet only contains its own group's target.
        pd.DataFrame(
            {f"result_{indicator}": [0, 0, None, 1, 1, 1] * 3}
        ).to_parquet(source)
        group_root = root / group / "no_usex"
        arguments.extend([f"--{group}-root", str(group_root)])
        arguments.extend([f"--{group}-parquet", str(source)])
        for split_index, (alias, split) in enumerate(evaluation.SPLITS.items()):
            directory = group_root / f"dali_balanced_{alias}" / indicator
            directory.mkdir(parents=True)
            for seed in range(2026, 2026 + seed_count):
                order = rng.permutation(6)
                logits = torch.from_numpy(
                    (rng.normal(size=(6, 2)) + np.arange(6)[:, None] * 0.25).astype("float32")
                )
                payload = {
                    "source_row": torch.tensor(split_index * 6 + order, dtype=torch.int64),
                    "logits": logits[order],
                    "eye_order": ("left", "right"),
                    "seed": seed,
                    "target": f"result_{indicator}",
                    "split": split,
                    "transform": "train",
                    "checkpoint": f"/models/{indicator}/best.pt",
                    # Deliberately unavailable: an override must take precedence.
                    "source_parquet": f"/unavailable/{group}.parquet",
                }
                torch.save(payload, directory / f"result_{indicator}.{split}.seed-{seed}.pt")
    return arguments + ["--output-dir", str(root / "metrics")]


class IndicatorAuroc1123Tests(unittest.TestCase):
    def test_combines_roots_and_three_splits_with_50_seed_statistics(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = evaluation.parse_args(make_fixture(root, seed_count=50))
            output = evaluation.run(args)
            with (output / "indicator_auroc.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            with (output / "indicator_seed_auroc.csv").open(newline="") as stream:
                seed_rows = list(csv.DictReader(stream))
            summary = json.loads((output / "indicator_auroc.json").read_text())

            self.assertEqual(len(rows), 6)
            self.assertEqual(len(seed_rows), 300)
            self.assertEqual(summary["indicators"], ["alt", "ldl_c"])
            self.assertEqual(summary["confidence_interval"]["degrees_of_freedom"], 49)
            self.assertEqual({row["split_alias"] for row in rows}, {"tr", "iv", "ev"})
            self.assertNotIn("auprc", rows[0])
            self.assertNotIn("threshold", rows[0])

            labels = np.array([0, 0, 1, 1, 1])
            probabilities = []
            expected_aurocs = []
            for seed in range(2026, 2076):
                path = (
                    root / "extra/no_usex/dali_balanced_ev/ldl_c"
                    / f"result_ldl_c.external_validation.seed-{seed}.pt"
                )
                payload = torch.load(path, weights_only=True)
                order = torch.argsort(payload["source_row"])
                values = payload["logits"][order].sigmoid().mean(dim=1).numpy()
                values = values[[0, 1, 3, 4, 5]]
                probabilities.append(values)
                expected_aurocs.append(roc_auc_score(labels, values))
            mean = np.mean(expected_aurocs)
            std = np.std(expected_aurocs, ddof=1)
            margin = student_t.ppf(0.975, 49) * std / np.sqrt(50)
            row = next(
                row for row in rows
                if row["indicator"] == "ldl_c" and row["split_alias"] == "ev"
            )
            self.assertEqual(int(row["patients"]), 6)
            self.assertEqual(int(row["labeled_patients"]), 5)
            self.assertAlmostEqual(float(row["auroc_mean"]), mean)
            self.assertAlmostEqual(float(row["auroc_std"]), std)
            self.assertAlmostEqual(float(row["auroc_ci_low"]), mean - margin)
            self.assertAlmostEqual(float(row["auroc_ci_high"]), mean + margin)
            self.assertAlmostEqual(
                float(row["ensemble_auroc"]),
                roc_auc_score(labels, np.mean(probabilities, axis=0)),
            )

    def test_missing_seed_is_reported_instead_of_silently_dropped(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = evaluation.parse_args(make_fixture(root))
            path = (
                root / "extra/no_usex/dali_balanced_ev/ldl_c"
                / "result_ldl_c.external_validation.seed-2027.pt"
            )
            path.unlink()
            with self.assertRaisesRegex(ValueError, "extra/ev: seed set differs"):
                evaluation.discover_groups(args)

    def test_indicator_missing_from_split_is_reported(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = evaluation.parse_args(make_fixture(root))
            source = root / "main/no_usex/dali_balanced_iv/alt"
            destination = source.parent / "bmi"
            destination.mkdir()
            for path in source.glob("*.pt"):
                (destination / path.name).write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "indicator set differs"):
                evaluation.discover_groups(args)


if __name__ == "__main__":
    unittest.main()
