#!/usr/bin/env python3
"""按原Parquet行序，只读导出16项真实数值、参考范围、单位及标签复核结果。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# 与项目现有导出程序使用同一连接配置；仅连接有读取权限的原始数据库。
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "root",
    "database": "datas",
    "charset": "utf8mb4",
    "unix_socket": "/DaTa/mysql/mysql.sock",
    "autocommit": False,
}
MAIN_INDICATORS = (
    "alt", "bmi", "fbg", "hb", "hba1c", "hct", "hdl_c", "rbc", "scr", "tg", "wbc",
)
DEFAULT_EXTRA_ITEMS = (
    ("lab_item_ldl_c", "ldl_c"), ("lab_item_plt", "plt"),
    ("lab_item_tc", "tc"), ("lab_item_ua", "ua"), ("lab_item_urea", "urea"),
)
RAW_FIELDS = ("itemresult", "normallowvalue", "normalhighvalue", "itemindexresultunit")
ISSUE_FIELDS = (
    "source_row", "uid", "id", "split", "indicator", "issue",
    "stored_label", "recomputed_label", "value", "low", "high", "unit",
)


def identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_]+", value):
        raise ValueError(f"非法数据库、表或指标名称：{value!r}")
    return f"`{value}`"


def item_mapping(value: str) -> tuple[str, str]:
    if value.count("=") != 1:
        raise argparse.ArgumentTypeError("--item 格式为 TABLE=result_INDICATOR")
    table, target = (part.strip() for part in value.split("=", 1))
    try:
        identifier(table)
        if not target.startswith("result_") or target == "result_":
            raise ValueError("输出字段应以 result_ 开头")
        indicator = target[len("result_"):]
        identifier(indicator)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return table, indicator


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-parquet", type=Path, required=True, help="原11项训练Parquet，作为患者清单及source_row基准")
    parser.add_argument("--extra-reference-parquet", type=Path, help="可选：原extra Parquet，用于核对新增指标的旧标签，行序必须一致")
    parser.add_argument("--output", type=Path, required=True, help="新导出的Parquet路径，不覆盖原始参考文件")
    parser.add_argument("--base-database", default="datas")
    parser.add_argument("--base-table", default="result_merged_wide_split_50000")
    parser.add_argument("--wide-table", default="item_merged_wide")
    parser.add_argument("--extra-database", default="datas_in_progress")
    parser.add_argument("--item", action="append", type=item_mapping, metavar="TABLE=result_INDICATOR", help="替换默认的extra表映射；不填则导出ldl_c、plt、tc、ua、urea")
    parser.add_argument("--batch-size", type=int, default=1000, help="每批查询的参考患者数（默认1000）")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的导出结果及复核文件")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size 必须大于0")
    args.items = tuple(args.item) if args.item is not None else DEFAULT_EXTRA_ITEMS
    names = [name for _, name in args.items]
    if len(set(names)) != len(names) or set(names) & set(MAIN_INDICATORS):
        parser.error("extra指标重复或与原11项冲突")
    for value in (args.base_database, args.base_table, args.wide_table, args.extra_database):
        try:
            identifier(value)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def read_reference(args: argparse.Namespace) -> pd.DataFrame:
    frame = pd.read_parquet(args.reference_parquet.expanduser().resolve(strict=True))
    required = {"uid", "id", "split", *(f"result_{name}" for name in MAIN_INDICATORS)}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"参考Parquet缺少列：{missing}；请使用原11项的完整划分Parquet")
    if frame.empty or frame[["uid", "id", "split"]].isna().any().any():
        raise ValueError("参考Parquet为空，或uid/id/split包含空值")
    if frame.duplicated(["uid", "id"]).any():
        raise ValueError("参考Parquet中(uid, id)不唯一，无法无歧义关联原始记录")
    frame = frame.reset_index(drop=True)
    positions = np.arange(len(frame), dtype=np.int64)
    if "source_row" in frame and not np.array_equal(frame["source_row"].to_numpy(), positions):
        raise ValueError("参考Parquet已有的source_row不等于原始行位置，不能作为推理行序基准")
    frame["source_row"] = positions
    if args.extra_reference_parquet is not None:
        extra = pd.read_parquet(args.extra_reference_parquet.expanduser().resolve(strict=True)).reset_index(drop=True)
        if len(extra) != len(frame):
            raise ValueError("两个参考Parquet行数不同")
        for column in ("uid", "id", "split", "image_path_1", "image_path_2"):
            if column in frame and column in extra:
                left, right = frame[column].astype("string"), extra[column].astype("string")
                if not bool((left.eq(right) | (left.isna() & right.isna())).fillna(False).all()):
                    raise ValueError(f"两个参考Parquet的{column}行序或内容不同；不能共用source_row")
            elif column in ("uid", "id", "split"):
                raise ValueError(f"extra参考Parquet缺少{column}")
        for _, name in args.items:
            target = f"result_{name}"
            if target not in extra:
                raise ValueError(f"extra参考Parquet缺少{target}")
            if target in frame and not frame[target].equals(extra[target]):
                raise ValueError(f"两个参考Parquet中的{target}标签不一致")
            frame[target] = extra[target]
    return frame


def schema_requirements(args: argparse.Namespace) -> list[tuple[str, str, set[str]]]:
    return [
        (args.base_database, args.base_table, {"uid", "id", "split"}),
        (args.base_database, args.wide_table, {
            "uid", "id", "regdate", *(f"{field}_{name}" for name in MAIN_INDICATORS for field in RAW_FIELDS),
        }),
        *((args.extra_database, table, {"uid", "id", "regdate", *RAW_FIELDS}) for table, _ in args.items),
    ]


def check_database_columns(connection: Any, args: argparse.Namespace) -> None:
    for database, table, expected in schema_requirements(args):
        with connection.cursor() as cursor:
            cursor.execute(f"SHOW COLUMNS FROM {identifier(database)}.{identifier(table)}")
            actual = {row["Field"] for row in cursor.fetchall()}
        missing = sorted(expected - actual)
        if missing:
            raise ValueError(f"{database}.{table}缺少字段：{missing}")


def build_select_sql(args: argparse.Namespace, patient_count: int) -> str:
    columns = ["base.`uid` AS `uid`", "base.`id` AS `id`", "base.`split` AS `_db_split`"]
    columns += ["wide.`uid` AS `_wide_uid`", "wide.`regdate` AS `regdate_wide`"]
    columns += [f"wide.{identifier(f'{field}_{name}')} AS {identifier(f'{field}_{name}')}" for name in MAIN_INDICATORS for field in RAW_FIELDS]
    joins = [
        f"LEFT JOIN {identifier(args.base_database)}.{identifier(args.wide_table)} AS wide "
        "ON wide.`uid`=base.`uid` AND wide.`id`=base.`id`"
    ]
    for index, (table, name) in enumerate(args.items):
        alias = f"extra_{index}"
        columns += [f"{alias}.`uid` AS {identifier(f'_extra_uid_{name}')}", f"{alias}.`regdate` AS {identifier(f'regdate_{name}')}"]
        columns += [f"{alias}.{identifier(field)} AS {identifier(f'{field}_{name}')}" for field in RAW_FIELDS]
        joins.append(
            f"LEFT JOIN {identifier(args.extra_database)}.{identifier(table)} AS {alias} "
            f"ON {alias}.`uid`=base.`uid` AND {alias}.`id`=base.`id`"
        )
    placeholders = ", ".join(["(%s, %s)"] * patient_count)
    return (
        "SELECT " + ", ".join(columns)
        + f" FROM {identifier(args.base_database)}.{identifier(args.base_table)} AS base "
        + " ".join(joins) + f" WHERE (base.`uid`, base.`id`) IN ({placeholders})"
    )


def fetch_raw_records(connection: Any, frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    all_records = []
    for start in range(0, len(frame), args.batch_size):
        batch = frame.iloc[start:start + args.batch_size]
        parameters = [str(value) for pair in batch[["uid", "id"]].itertuples(index=False, name=None) for value in pair]
        with connection.cursor() as cursor:
            cursor.execute(build_select_sql(args, len(batch)), parameters)
            records = cursor.fetchall()
        raw = pd.DataFrame(records)
        if len(raw) != len(batch) or raw.empty or raw.duplicated(["uid", "id"]).any():
            raise ValueError(
                f"第{start}行起的批次应返回{len(batch)}个唯一患者，实际返回{len(raw)}行；"
                "请检查主表是否缺少患者，或原始指标表是否存在重复(uid,id)"
            )
        expected_keys = set(batch[["uid", "id"]].itertuples(index=False, name=None))
        if set(raw[["uid", "id"]].itertuples(index=False, name=None)) != expected_keys:
            raise ValueError("数据库返回的患者集合与参考Parquet不一致")
        all_records.extend(records)
        print(f"已读取 {min(start + args.batch_size, len(frame)):,}/{len(frame):,} 位患者", flush=True)
    return pd.DataFrame(all_records)


def merge_records(frame: pd.DataFrame, raw: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    conflicts = sorted((set(frame.columns) & set(raw.columns)) - {"uid", "id"})
    if conflicts:
        raise ValueError(f"参考文件已包含即将导出的原始字段：{conflicts}；请使用原始训练Parquet")
    merged = frame.merge(raw, on=["uid", "id"], how="left", validate="one_to_one", sort=False)
    merged = merged.sort_values("source_row", kind="stable").reset_index(drop=True)
    if not np.array_equal(merged["source_row"].to_numpy(), frame["source_row"].to_numpy()):
        raise ValueError("合并后的source_row与原始Parquet不一致")
    if not bool(merged["split"].eq(merged["_db_split"]).all()):
        raise ValueError("数据库主表的split与参考Parquet不一致")
    merged = merged.drop(columns="_db_split")
    merged["raw_record_found_wide"] = merged.pop("_wide_uid").notna()
    for _, name in args.items:
        merged[f"raw_record_found_{name}"] = merged.pop(f"_extra_uid_{name}").notna()
    return merged


def audit_labels(frame: pd.DataFrame, names: Sequence[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summaries = {}
    issues = []
    for name in names:
        keys = [f"{field}_{name}" for field in RAW_FIELDS[:3]]
        numeric = [pd.to_numeric(frame[key], errors="coerce").to_numpy(dtype=float, na_value=np.nan) for key in keys]
        value, low, high = numeric
        finite = np.isfinite(value) & np.isfinite(low) & np.isfinite(high)
        reversed_range = finite & (low > high)
        checkable = finite & ~reversed_range
        recomputed = np.full(len(frame), np.nan)
        recomputed[checkable] = ((value[checkable] < low[checkable]) | (value[checkable] > high[checkable])).astype(int)
        frame[f"recomputed_result_{name}"] = pd.array(recomputed, dtype="Int8")
        target = f"result_{name}"
        stored = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float, na_value=np.nan) if target in frame else np.full(len(frame), np.nan)
        comparable = checkable & np.isin(stored, (0, 1))
        mismatches = comparable & (stored != recomputed)
        nonnumeric = np.zeros(len(frame), dtype=bool)
        for key, values in zip(keys, numeric):
            nonnumeric |= frame[key].notna().to_numpy() & ~np.isfinite(values)
        summaries[name] = {
            "patients": len(frame), "checkable_rows": int(checkable.sum()),
            "missing_value": int(frame[keys[0]].isna().sum()),
            "missing_low": int(frame[keys[1]].isna().sum()),
            "missing_high": int(frame[keys[2]].isna().sum()),
            "nonnumeric_or_nonfinite_rows": int(nonnumeric.sum()),
            "reversed_range_rows": int(reversed_range.sum()),
            "stored_label_available": target in frame,
            "labels_compared": int(comparable.sum()), "label_mismatches": int(mismatches.sum()),
            "units": frame[f"itemindexresultunit_{name}"].dropna().astype(str).value_counts().to_dict(),
        }
        for mask, reason in ((mismatches, "label_mismatch"), (reversed_range, "low_greater_than_high"), (nonnumeric, "nonnumeric_or_nonfinite")):
            for index in np.flatnonzero(mask):
                row = frame.iloc[index]
                issues.append({
                    "source_row": int(row["source_row"]), "uid": row["uid"], "id": row["id"], "split": row["split"],
                    "indicator": name, "issue": reason,
                    "stored_label": None if not np.isfinite(stored[index]) else int(stored[index]),
                    "recomputed_label": None if not np.isfinite(recomputed[index]) else int(recomputed[index]),
                    "value": row[keys[0]], "low": row[keys[1]], "high": row[keys[2]],
                    "unit": row[f"itemindexresultunit_{name}"],
                })
    return summaries, issues


def connect_mysql():
    try:
        import pymysql
        from pymysql.cursors import DictCursor
    except ModuleNotFoundError as exc:
        raise RuntimeError("请在运行环境安装PyMySQL：python -m pip install PyMySQL") from exc
    return pymysql.connect(cursorclass=DictCursor, **DB_CONFIG)


def run(args: argparse.Namespace, connection_factory: Callable[[], Any] = connect_mysql) -> Path:
    output = args.output.expanduser().resolve()
    audit_path = output.with_suffix(".audit.json")
    issues_path = output.with_suffix(".label_issues.csv")
    references = [args.reference_parquet] + ([args.extra_reference_parquet] if args.extra_reference_parquet is not None else [])
    if output in {path.expanduser().resolve() for path in references}:
        raise ValueError("--output不能与原参考Parquet相同，请另存新文件")
    for path in (output, audit_path, issues_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"输出已存在：{path}；如需覆盖已有导出结果，请增加--overwrite")
    reference = read_reference(args)
    connection = connection_factory()
    try:
        check_database_columns(connection, args)
        raw = fetch_raw_records(connection, reference, args)
    finally:
        connection.close()
    frame = merge_records(reference, raw, args)
    names = (*MAIN_INDICATORS, *(name for _, name in args.items))
    summary, issues = audit_labels(frame, names)
    provenance = {
        "reference_parquet": str(args.reference_parquet.expanduser().resolve()),
        "extra_reference_parquet": str(args.extra_reference_parquet.expanduser().resolve()) if args.extra_reference_parquet is not None else None,
        "rows": len(frame), "indicators": list(names),
        "source_row_definition": "zero-based physical row position in the reference Parquet; original order preserved",
        "sources": {
            "base": f"{args.base_database}.{args.base_table}", "wide": f"{args.base_database}.{args.wide_table}",
            "extra": {name: f"{args.extra_database}.{table}" for table, name in args.items},
        },
        "missing_records": {key: int((~frame[key]).sum()) for key in frame if key.startswith("raw_record_found_")},
        "per_indicator": summary,
        "label_rule": "0 if low <= value <= high else 1; missing/nonnumeric/nonfinite/reversed range => uncheckable",
        "dates": "regdate_wide/regdate_<extra indicator> are copied source regdate, not verified lab or imaging timestamps",
        "unit_conversion": "none; original per-record units and ranges preserved",
    }
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"continuous_values_provenance": json.dumps(provenance, ensure_ascii=False).encode("utf-8")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".continuous-values-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        pq.write_table(table, temporary / "values.parquet", compression="zstd", row_group_size=args.batch_size)
        (temporary / "audit.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (temporary / "issues.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ISSUE_FIELDS)
            writer.writeheader()
            writer.writerows(issues)
        for source, destination in (("values.parquet", output), ("audit.json", audit_path), ("issues.csv", issues_path)):
            os.replace(temporary / source, destination)
    print(f"已导出 {len(frame):,} 行，{len(names)}项指标：{output}")
    print(f"复核统计：{audit_path}")
    print(f"需检查记录：{issues_path}（{len(issues)}条问题记录）")
    if any(provenance["missing_records"].values()):
        print(f"注意：部分原始表缺少患者记录，已保留原行及空值：{provenance['missing_records']}")
    for name, stats in summary.items():
        print(f"{name}: 可复核={stats['checkable_rows']}，旧标签可比={stats['labels_compared']}，不一致={stats['label_mismatches']}")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
