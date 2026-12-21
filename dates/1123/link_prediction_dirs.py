#!/usr/bin/env python3
"""将常规指标和 extra 指标的推理目录合并为一个软链接入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


SPLITS = {
    "tr": "train",
    "iv": "internal_validation",
    "ev": "external_validation",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-root", type=Path, required=True,
        help="常规指标根目录，其下包含 dali_balanced_tr/iv/ev",
    )
    parser.add_argument(
        "--extra-root", type=Path, required=True,
        help="新增指标根目录，其下包含 dali_balanced_tr/iv/ev",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="统一入口根目录，将在其中创建三个 split 目录和指标软链接",
    )
    parser.add_argument(
        "--split-prefix", default="dali_balanced",
        help="输入和输出的 split 目录前缀（默认：dali_balanced）",
    )
    return parser.parse_args(argv)


def plan_links(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    """Resolve sources and report directory conflicts before creating links."""
    output = args.output_dir.expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"输出路径不是目录：{output}")
    links: dict[Path, Path] = {}
    for group, root in (("main", args.main_root), ("extra", args.extra_root)):
        root = root.expanduser().resolve(strict=True)
        reference_names: set[str] | None = None
        for alias, split in SPLITS.items():
            directory_name = f"{args.split_prefix}_{alias}"
            source_dir = root / directory_name
            if not source_dir.is_dir():
                raise FileNotFoundError(f"缺少 {group}/{alias} 目录：{source_dir}")
            indicators = sorted(child for child in source_dir.iterdir() if child.is_dir())
            if not indicators:
                raise ValueError(f"没有指标子目录：{source_dir}")
            names = {child.name for child in indicators}
            if reference_names is None:
                reference_names = names
            elif names != reference_names:
                raise ValueError(
                    f"{group}/{alias} 的指标集合与 tr 不一致："
                    f"缺少={sorted(reference_names - names)}，"
                    f"多出={sorted(names - reference_names)}"
                )
            destination_dir = output / directory_name
            if destination_dir.is_symlink() or (
                destination_dir.exists() and not destination_dir.is_dir()
            ):
                raise FileExistsError(f"输出 split 路径应为普通目录：{destination_dir}")
            for indicator_dir in indicators:
                if not any(indicator_dir.glob(f"*.{split}.seed-*.pt")):
                    raise ValueError(f"没有 {split} 推理文件：{indicator_dir}")
                source = indicator_dir.resolve(strict=True)
                destination = destination_dir / indicator_dir.name
                if destination in links:
                    raise ValueError(
                        f"main 和 extra 中存在同名指标 {indicator_dir.name!r}："
                        f"{links[destination]} 与 {source}"
                    )
                if destination.is_symlink():
                    if destination.resolve() != source:
                        raise FileExistsError(
                            f"已有软链接指向其他位置：{destination} -> "
                            f"{destination.readlink()}"
                        )
                elif destination.exists():
                    raise FileExistsError(f"输出位置已存在文件或目录：{destination}")
                links[destination] = source
    return list(links.items())


def run(args: argparse.Namespace) -> Path:
    links = plan_links(args)
    created = 0
    skipped = 0
    for destination, source in links:
        if destination.is_symlink():
            skipped += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source, target_is_directory=True)
        print(f"{destination} -> {source}")
        created += 1
    output = args.output_dir.expanduser().resolve()
    print(f"完成：新建 {created} 个软链接，跳过 {skipped} 个已有正确链接。")
    print(f"统一目录入口：{output}")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"错误：{exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
