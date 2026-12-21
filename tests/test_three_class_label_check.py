from __future__ import annotations

import csv
import io
import json
import tarfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.check_three_class_labels import main, make_three_class_labels


def write_fixture(root: Path) -> tuple[Path, Path]:
    data = root / "webdataset"
    extra = root / "extra"
    data.mkdir()
    extra.mkdir()
    manifest = {"splits": {}, "shards": []}
    records = []
    split_values = {
        "train": [0.0, 1.0, 3.0, 999.0],
        "internal_validation": [0.0, 1.0, 2.0],
        "external_validation": [0.0, 1.5, 3.0],
    }
    for split, values in split_values.items():
        shard = data / f"{split}.tar"
        with tarfile.open(shard, "w") as archive:
            for index, value in enumerate(values):
                uid = f"u-{split}-{index}"
                patient_id = f"id-{split}-{index}"
                metadata = json.dumps({"uid": uid, "id": patient_id}).encode()
                info = tarfile.TarInfo(f"{index:08d}.meta.json")
                info.size = len(metadata)
                archive.addfile(info, io.BytesIO(metadata))
                # All old labels are -1: the new source must determine classes.
                buffer = io.BytesIO()
                np.save(buffer, np.array([-1], dtype=np.int8), allow_pickle=False)
                encoded = buffer.getvalue()
                info = tarfile.TarInfo(f"{index:08d}.labels.npy")
                info.size = len(encoded)
                archive.addfile(info, io.BytesIO(encoded))
                records.append(
                    {
                        "uid": uid, "id": patient_id, "itemresult": value,
                        "normallowvalue": 2.0 if value == 999.0 else 1.0,
                        "normalhighvalue": 2.0,
                    }
                )
        manifest["splits"][split] = len(values)
        manifest["shards"].append({"split": split, "tar": shard.name})
    (data / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    # Parquet order intentionally differs from WebDataset order.
    frame = pd.DataFrame(records).iloc[::-1]
    for target in ("result_alt", "result_ast"):
        frame.to_parquet(extra / f"{target}.parquet", index=False)
    return data, extra


class ThreeClassLabelCheckTests(unittest.TestCase):
    def test_boundaries_invalid_ranges_and_missing_values(self) -> None:
        frame = pd.DataFrame(
            {
                "itemresult": [1, 2, 0, 3, 999, np.nan, np.nan, np.inf, 1],
                "normallowvalue": [1, 1, 1, 1, 2, 3, 1, 1, np.nan],
                "normalhighvalue": [2, 2, 2, 2, 2, 1, 2, 2, 2],
            }
        )
        labels, invalid_ranges = make_three_class_labels(frame)
        np.testing.assert_array_equal(labels, [0, 0, 1, 2, 0, 0, -1, -1, -1])
        np.testing.assert_array_equal(
            invalid_ranges, [False, False, False, False, True, True, False, False, False]
        )

    def test_matches_shuffled_parquet_and_reports_missing_class(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, extra = write_fixture(root)
            output = root / "counts.csv"
            with redirect_stdout(io.StringIO()) as captured:
                code = main(
                    [
                        "--data-dir", str(data), "--extra-parquet-dir", str(extra),
                        "--targets", "alt", "--output-csv", str(output),
                    ]
                )
            with output.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(code, 1)
        self.assertEqual(len(rows), 3)
        by_split = {row["split"]: row for row in rows}
        train = by_split["train"]
        self.assertEqual(train["target"], "result_alt")
        self.assertEqual(train["patients"], "4")
        self.assertEqual(train["normal_count"], "2")
        self.assertEqual(train["low_count"], "1")
        self.assertEqual(train["high_count"], "1")
        self.assertEqual(train["invalid_range_normal_count"], "1")
        self.assertEqual(train["missing_count"], "0")
        self.assertEqual(train["all_classes_present"], "True")
        self.assertEqual(by_split["internal_validation"]["missing_classes"], "2")
        self.assertEqual(by_split["external_validation"]["all_classes_present"], "True")
        self.assertIn("2(偏高)", captured.getvalue())

    def test_discovers_all_parquets_and_returns_success_with_three_classes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, extra = write_fixture(root)
            for path in extra.glob("*.parquet"):
                frame = pd.read_parquet(path)
                # Ensure iv also contains a high sample.
                frame.loc[frame["uid"] == "u-internal_validation-2", "itemresult"] = 3.0
                frame.to_parquet(path, index=False)
            output = root / "counts.csv"
            with redirect_stdout(io.StringIO()):
                code = main(
                    [
                        "--data-dir", str(data), "--extra-parquet-dir", str(extra),
                        "--output-csv", str(output),
                    ]
                )
            with output.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(code, 0)
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["target"] for row in rows}, {"result_alt", "result_ast"})
        self.assertTrue(all(row["all_classes_present"] == "True" for row in rows))

    def test_missing_source_file_returns_input_error(self) -> None:
        with TemporaryDirectory() as directory:
            data, extra = write_fixture(Path(directory))
            with redirect_stderr(io.StringIO()) as captured:
                code = main(
                    [
                        "--data-dir", str(data), "--extra-parquet-dir", str(extra),
                        "--targets", "result_missing",
                    ]
                )
        self.assertEqual(code, 2)
        self.assertIn("result_missing.parquet", captured.getvalue())


if __name__ == "__main__":
    unittest.main()
