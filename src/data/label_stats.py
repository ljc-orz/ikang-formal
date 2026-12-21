"""Read label counts directly from tar members without decoding images."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from src.labels import ThreeClassLabelSource


def count_target_values(
    webdataset_dir: str | Path, split: str, target: str,
    label_source: ThreeClassLabelSource | None = None,
) -> dict[int, int]:
    root = Path(webdataset_dir).resolve(strict=True)
    manifest = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    columns = manifest["components"]["labels.npy"]["columns"]
    if label_source is None and target not in columns:
        raise ValueError(f"unknown target {target!r}; available targets: {columns}")
    index = columns.index(target) if target in columns else None
    regression = label_source is not None and label_source.regression
    counts = {-1: 0, **{label: 0 for label in range(1 if regression else (3 if label_source is not None else 2))}}
    shards = [item for item in manifest["shards"] if item["split"] == split]
    if not shards:
        raise ValueError(f"manifest has no shards for split {split!r}")

    for shard in shards:
        with tarfile.open(root / shard["tar"], "r:") as archive:
            for member in archive:
                suffix = ".meta.json" if label_source is not None else ".labels.npy"
                if not member.isfile() or not member.name.endswith(suffix):
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    raise RuntimeError(f"cannot read {member.name} in {shard['tar']}")
                with stream:
                    if label_source is not None:
                        value = label_source.lookup(json.load(stream))
                        if regression:
                            value = 0 if label_source.is_valid(value) else -1
                    else:
                        labels = np.load(io.BytesIO(stream.read()), allow_pickle=False)
                        value = int(labels[index])
                if value not in counts:
                    raise ValueError(f"invalid target value {value} in {member.name}")
                counts[value] += 1
    return counts

