from __future__ import annotations

import datetime
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

from export_continuous_values import (
    DEFAULT_EXTRA_ITEMS,
    MAIN_INDICATORS,
    RAW_FIELDS,
    audit_labels,
    parse_args,
    run,
    schema_requirements,
)


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, parameters=None):
        self.connection.queries.append((sql, parameters))
        if sql.startswith("SHOW COLUMNS"):
            self.result = [{"Field": name} for name in self.connection.columns[sql.split(" FROM ")[1]]]
        else:
            if not sql.startswith("SELECT "):
                raise AssertionError(f"Unexpected database write: {sql}")
            keys = set(zip(parameters[::2], parameters[1::2]))
            self.result = [deepcopy(row) for row in reversed(self.connection.records) if (row["uid"], row["id"]) in keys]

    def fetchall(self):
        return self.result


class FakeConnection:
    def __init__(self, args, records):
        self.records = records
        self.columns = {f"`{database}`.`{table}`": expected for database, table, expected in schema_requirements(args)}
        self.queries = []
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


def fixture(root):
    patients = ["u3", "u1", "u2"]
    base = pd.DataFrame({
        "uid": patients, "id": [f"id-{key}" for key in patients],
        "split": ["train", "internal_validation", "external_validation"],
        "image_path_1": [f"{key}-1.jpg" for key in patients],
        "image_path_2": [f"{key}-2.jpg" for key in patients],
        **{f"result_{name}": [0, 0, 0] for name in MAIN_INDICATORS},
    })
    extra = base[["uid", "id", "split", "image_path_1", "image_path_2"]].copy()
    for _, name in DEFAULT_EXTRA_ITEMS:
        extra[f"result_{name}"] = [0, 0, 0]
    base.to_parquet(root / "base.parquet", index=False)
    extra.to_parquet(root / "extra.parquet", index=False)
    args = parse_args([
        "--reference-parquet", str(root / "base.parquet"),
        "--extra-reference-parquet", str(root / "extra.parquet"),
        "--output", str(root / "values.parquet"), "--batch-size", "2",
    ])
    records = []
    for index, key in enumerate(patients):
        row = {
            "uid": key, "id": f"id-{key}", "_db_split": base.iloc[index]["split"],
            "_wide_uid": key, "regdate_wide": datetime.date(2020, 1, index + 1),
        }
        for name in MAIN_INDICATORS:
            values = (1.0 if index == 0 else 3.0, 1.0, 3.0, "原始单位")
            row.update({f"{field}_{name}": value for field, value in zip(RAW_FIELDS, values)})
        row["itemresult_alt"] = 4.0 if key == "u1" else row["itemresult_alt"]
        for _, name in args.items:
            row[f"_extra_uid_{name}"] = key
            row[f"regdate_{name}"] = datetime.date(2020, 1, index + 1)
            row.update({f"{field}_{name}": value for field, value in zip(RAW_FIELDS, (2.0, 1.0, 3.0, "µmol/L"))})
        if key == "u2":
            row["normallowvalue_plt"] = 5.0  # invalid range is retained and flagged
            row["_extra_uid_urea"] = None   # LEFT JOIN must not drop this patient
            row["regdate_urea"] = None
            for field in RAW_FIELDS:
                row[f"{field}_urea"] = None
        records.append(row)
    return args, records


class ContinuousValuesTests(unittest.TestCase):
    def test_full_export_preserves_reference_order_units_labels_and_missing_rows(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args, records = fixture(root)
            connection = FakeConnection(args, records)
            path = run(args, lambda: connection)
            result = pd.read_parquet(path)
            audit = json.loads(path.with_suffix(".audit.json").read_text())
            issues = pd.read_csv(path.with_suffix(".label_issues.csv"))

            self.assertEqual(result.uid.tolist(), ["u3", "u1", "u2"])
            self.assertEqual(result.source_row.tolist(), [0, 1, 2])
            self.assertEqual(result.result_alt.tolist(), [0, 0, 0])
            self.assertEqual(result.recomputed_result_alt.tolist(), [0, 1, 0])
            self.assertEqual(result.itemindexresultunit_ldl_c.tolist(), ["µmol/L"] * 3)
            self.assertFalse(bool(result.loc[2, "raw_record_found_urea"]))
            self.assertTrue(pd.isna(result.loc[2, "recomputed_result_urea"]))
            self.assertTrue(pd.isna(result.loc[2, "recomputed_result_plt"]))
            self.assertEqual(audit["per_indicator"]["alt"]["label_mismatches"], 1)
            self.assertEqual(audit["per_indicator"]["plt"]["reversed_range_rows"], 1)
            self.assertEqual(audit["missing_records"]["raw_record_found_urea"], 1)
            self.assertEqual(set(issues.issue), {"label_mismatch", "low_greater_than_high"})
            self.assertIn(b"continuous_values_provenance", pq.read_metadata(path).metadata)
            self.assertTrue(connection.closed)
            self.assertTrue(all(sql.startswith(("SELECT ", "SHOW COLUMNS")) for sql, _ in connection.queries))
            selects = [(sql, params) for sql, params in connection.queries if sql.startswith("SELECT ")]
            self.assertEqual(len(selects), 2)
            self.assertEqual(selects[0][1], ["u3", "id-u3", "u1", "id-u1"])
            self.assertIn("LEFT JOIN `datas_in_progress`.`lab_item_ldl_c`", selects[0][0])
            self.assertIn("(base.`uid`, base.`id`) IN ((%s, %s), (%s, %s))", selects[0][0])

    def test_extra_reference_order_mismatch_stops_before_database_access(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args, _ = fixture(root)
            extra = pd.read_parquet(args.extra_reference_parquet).iloc[::-1]
            extra.to_parquet(args.extra_reference_parquet, index=False)
            with self.assertRaisesRegex(ValueError, "行序或内容不同"):
                run(args, lambda: self.fail("must not connect to database"))
            self.assertFalse(args.output.exists())

    def test_duplicate_source_records_are_not_arbitrarily_deduplicated(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args, records = fixture(root)
            records.append(deepcopy(records[0]))
            connection = FakeConnection(args, records)
            with self.assertRaisesRegex(ValueError, "唯一患者"):
                run(args, lambda: connection)
            self.assertTrue(connection.closed)
            self.assertFalse(args.output.exists())

    def test_without_extra_reference_does_not_invent_old_labels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args, records = fixture(root)
            args.extra_reference_parquet = None
            connection = FakeConnection(args, records)
            path = run(args, lambda: connection)
            result = pd.read_parquet(path)
            audit = json.loads(path.with_suffix(".audit.json").read_text())
            self.assertNotIn("result_ldl_c", result)
            self.assertIn("recomputed_result_ldl_c", result)
            self.assertFalse(audit["per_indicator"]["ldl_c"]["stored_label_available"])

    def test_existing_output_and_original_reference_are_preserved(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args, _ = fixture(root)
            args.output = args.reference_parquet
            args.overwrite = True
            with self.assertRaisesRegex(ValueError, "不能与原参考Parquet相同"):
                run(args, lambda: self.fail("must not connect"))
            args.output = root / "values.parquet"
            pd.DataFrame({"original": [1]}).to_parquet(args.output)
            args.overwrite = False
            with self.assertRaises(FileExistsError):
                run(args, lambda: self.fail("must not connect"))
            self.assertEqual(pd.read_parquet(args.output).original.tolist(), [1])

    def test_non_numeric_source_value_is_preserved_and_reported(self):
        frame = pd.DataFrame({
            "source_row": [0], "uid": ["u"], "id": ["i"], "split": ["train"],
            "itemresult_alt": ["<5"], "normallowvalue_alt": [1.0],
            "normalhighvalue_alt": [10.0], "itemindexresultunit_alt": ["U/L"],
            "result_alt": [0],
        })
        summary, issues = audit_labels(frame, ["alt"])
        self.assertEqual(frame.itemresult_alt.iloc[0], "<5")
        self.assertEqual(summary["alt"]["nonnumeric_or_nonfinite_rows"], 1)
        self.assertTrue(pd.isna(frame.recomputed_result_alt.iloc[0]))
        self.assertEqual(issues[0]["issue"], "nonnumeric_or_nonfinite")


if __name__ == "__main__":
    unittest.main()
