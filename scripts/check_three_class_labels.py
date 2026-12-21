#!/usr/bin/env python3
r"""检查 WebDataset 各 split 是否包含正常、偏低、偏高全部三类。

用法（在项目根目录运行）：
  python scripts/check_three_class_labels.py \
    --data-dir /path/to/webdataset \
    --extra-parquet-dir /path/to/indicator_parquets \
    --targets alt ast ggt alb glb \
    --output-csv /path/to/three_class_counts.csv

默认检查额外目录中的所有 result_*.parquet；--targets 支持 alt 或 result_alt。
从 tar 中仅读取 meta.json，通过 (uid,id) 与额外 Parquet 对齐，不读取图像或旧标签。
正常=0、偏低=1、偏高=2、缺失=-1；边界值属于正常。
上下限均有限且下限>=上限时优先判为正常，其余无法判断的记录计为缺失。
退出码：0=所有指标的三个 split 均含全部三类；1=存在缺失类别；2=输入错误。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.labels import make_three_class_labels  # noqa: E402


SPLITS = ("train", "internal_validation", "external_validation")
KEY_COLUMNS = ["uid", "id"]
VALUE_COLUMNS = ["itemresult", "normallowvalue", "normalhighvalue"]
CLASS_NAMES = {0: "正常", 1: "偏低", 2: "偏高"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="含 dataset.json 的 WebDataset 目录")
    parser.add_argument(
        "--extra-parquet-dir", type=Path, required=True,
        help="含 result_{指标}.parquet 的目录，不是单个文件路径",
    )
    parser.add_argument("--targets", nargs="+", help="可选，指定指标，如 alt ast 或 result_alt result_ast")
    parser.add_argument("--output-csv", type=Path, help="可选，将每个指标、每个 split 的统计保存为 CSV")
    return parser.parse_args(argv)


def read_split_patients(root: Path) -> pd.DataFrame:
    manifest = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    records: list[dict[str, str]] = []
    for split in SPLITS:
        if split not in manifest["splits"]:
            raise ValueError(f"dataset.json 缺少 split：{split}")
        split_count = 0
        shards = [item for item in manifest["shards"] if item["split"] == split]
        for shard in shards:
            path = root / shard["tar"]
            # Seek past JPEG members in uncompressed tar without decoding/reading images.
            with tarfile.open(path, "r:") as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".meta.json"):
                        continue
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError(f"无法读取 {path}: {member.name}")
                    with stream:
                        metadata = json.load(stream)
                    if any(metadata.get(key) is None for key in KEY_COLUMNS):
                        raise ValueError(f"{path}: {member.name} 缺少 uid 或 id")
                    records.append(
                        {"uid": str(metadata["uid"]), "id": str(metadata["id"]), "split": split}
                    )
                    split_count += 1
        expected = int(manifest["splits"][split])
        if split_count != expected:
            raise ValueError(f"{split} 的元数据人数为 {split_count}，dataset.json 记录为 {expected}")
        print(f"读取 {split}: {split_count:,} 人", flush=True)
    return pd.DataFrame.from_records(records, columns=[*KEY_COLUMNS, "split"])


def discover_sources(directory: Path, targets: Sequence[str] | None) -> dict[str, Path]:
    if not directory.is_dir():
        raise NotADirectoryError(f"额外 Parquet 来源必须是目录：{directory}")
    if targets is None:
        names = sorted(path.stem for path in directory.glob("result_*.parquet") if path.is_file())
    else:
        names = [target if target.startswith("result_") else f"result_{target}" for target in targets]
    if not names:
        raise ValueError(f"目录中没有 result_*.parquet：{directory}")
    if len(names) != len(set(names)):
        raise ValueError("--targets 不应重复指定同一指标")
    sources = {name: directory / f"{name}.parquet" for name in names}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(f"缺少指标来源：{path}")
    return sources


def count_target(patients: pd.DataFrame, target: str, path: Path) -> list[dict[str, Any]]:
    frame = pd.read_parquet(path, columns=[*KEY_COLUMNS, *VALUE_COLUMNS])
    for key in KEY_COLUMNS:
        frame[key] = frame[key].astype("string")
    # The extra sources are one record per (uid,id); never match by row position.
    aligned = patients.merge(frame, on=KEY_COLUMNS, how="left", sort=False, validate="many_to_one")
    labels, invalid_ranges = make_three_class_labels(aligned)
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        mask = aligned["split"].to_numpy() == split
        selected = labels[mask]
        counts = {label: int((selected == label).sum()) for label in (0, 1, 2)}
        missing_classes = [label for label, count in counts.items() if count == 0]
        rows.append(
            {
                "target": target,
                "split": split,
                "patients": int(mask.sum()),
                "normal_count": counts[0],
                "low_count": counts[1],
                "high_count": counts[2],
                "missing_count": int((selected == -1).sum()),
                "invalid_range_normal_count": int(invalid_ranges[mask].sum()),
                "all_classes_present": not missing_classes,
                "missing_classes": ",".join(str(label) for label in missing_classes),
            }
        )
    return rows


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    root = args.data_dir.expanduser().resolve(strict=True)
    directory = args.extra_parquet_dir.expanduser().resolve(strict=True)
    sources = discover_sources(directory, args.targets)
    patients = read_split_patients(root)
    rows: list[dict[str, Any]] = []
    for index, (target, path) in enumerate(sources.items(), start=1):
        print(f"[{index}/{len(sources)}] 检查 {target}", flush=True)
        rows.extend(count_target(patients, target, path))

    print("\n0=正常，1=偏低，2=偏高；缺失=-1。每名患者计一次，左右眼不重复计数。")
    print("下限>=上限（上下限均有限）判正常；相关人数已包含在正常人数中。\n")
    print(
        f"{'target':<18} {'split':<22} {'total':>7} {'normal(0)':>10} "
        f"{'low(1)':>8} {'high(2)':>8} {'missing':>8} {'L>=U':>7}  result"
    )
    for row in rows:
        status = "PASS" if row["all_classes_present"] else "缺少 " + ", ".join(
            f"{value}({CLASS_NAMES[int(value)]})" for value in row["missing_classes"].split(",")
        )
        print(
            f"{row['target']:<18} {row['split']:<22} {row['patients']:>7,} "
            f"{row['normal_count']:>10,} {row['low_count']:>8,} {row['high_count']:>8,} "
            f"{row['missing_count']:>8,} {row['invalid_range_normal_count']:>7,}  {status}"
        )
    if args.output_csv is not None:
        destination = args.output_csv.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n已保存：{destination}")
    complete = sum(bool(row["all_classes_present"]) for row in rows)
    print(f"\n包含全部三类：{complete}/{len(rows)} 个“指标 × split”组合。")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows = run(args)
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 0 if all(row["all_classes_present"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
