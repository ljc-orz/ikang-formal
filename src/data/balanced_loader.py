"""Backend-independent fixed-length balancing for two or three classes."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Iterator

import torch


TrainingBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class BalancedClassLoader:
    """Resample patient classes and emit batches with nearly equal class counts.

    The wrapped torchvision or DALI loader must yield adjacent left/right eyes.
    The majority class is sampled without replacement and the minority class
    with replacement. All classes have the same epoch quota, rounding the total
    patient count up to a multiple of num_classes. Sampling is redrawn each epoch.
    """

    def __init__(
        self,
        loader: Iterable[TrainingBatch],
        *,
        batch_size: int,
        class_counts: dict[int, int],
        seed: int,
        num_classes: int = 2,
    ) -> None:
        if num_classes not in (2, 3):
            raise ValueError("num_classes must be 2 or 3")
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("balanced training requires an even batch size")
        self.classes = tuple(range(num_classes))
        if any(class_counts.get(label, 0) <= 0 for label in self.classes):
            raise ValueError(
                f"balanced training requires every label {self.classes} in the training set"
            )
        self.loader = loader
        self.batch_size = batch_size
        self.class_counts = {label: int(class_counts[label]) for label in self.classes}
        self.patients_per_class = math.ceil(sum(self.class_counts.values()) / num_classes)
        self.eye_count = 2 * num_classes * self.patients_per_class
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        # Two eyes for every selected patient.
        return math.ceil(self.eye_count / self.batch_size)

    @staticmethod
    def _sample_at(batch: TrainingBatch, index: int) -> tuple[torch.Tensor, ...]:
        # DALI owns and reuses output buffers. A selected value may remain in a
        # queue while the source advances, so it needs independent storage.
        return tuple(value[index].clone() for value in batch)

    @staticmethod
    def _collate(
        samples: list[tuple[torch.Tensor, ...]], rng: random.Random
    ) -> TrainingBatch:
        rng.shuffle(samples)
        values = tuple(
            torch.stack([sample[field] for sample in samples])
            for field in range(len(samples[0]))
        )
        return values  # type: ignore[return-value]

    def __iter__(self) -> Iterator[TrainingBatch]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        extra_draws = {
            label: Counter(
                rng.randrange(count)
                for _ in range(max(0, self.patients_per_class - count))
            )
            for label, count in self.class_counts.items()
        }
        observed = dict.fromkeys(self.classes, 0)
        selected = dict.fromkeys(self.classes, 0)
        buffers: dict[int, list[tuple[torch.Tensor, ...]]] = {label: [] for label in self.classes}
        emitted = 0

        def ready_batches():
            nonlocal emitted
            while emitted < self.eye_count:
                size = min(self.batch_size, self.eye_count - emitted)
                # Rotate the remainder when batch_size is not divisible by 3.
                quotas = Counter(self.classes[index % len(self.classes)] for index in range(emitted, emitted + size))
                if any(len(buffers[label]) < quotas[label] for label in self.classes):
                    break
                samples = []
                for label in self.classes:
                    samples.extend(buffers[label][:quotas[label]])
                    del buffers[label][:quotas[label]]
                emitted += size
                yield self._collate(samples, rng)

        for batch in self.loader:
            if len(batch) != 4:
                raise ValueError("balanced training expects four-tensor batches")
            labels = batch[-1]
            if labels.ndim != 1 or labels.numel() % 2:
                raise ValueError(
                    "balanced training expects adjacent left/right label pairs"
                )
            label_values = labels.detach().cpu().tolist()
            for index in range(0, len(label_values), 2):
                label = int(label_values[index])
                if label not in self.classes or int(label_values[index + 1]) != label:
                    raise ValueError(
                        "balanced training expects each adjacent eye pair to share "
                        "a valid class label"
                    )
                position = observed[label]
                if position >= self.class_counts[label]:
                    raise RuntimeError(
                        "training loader produced more samples than its label counts"
                    )
                observed[label] += 1
                count = self.class_counts[label]
                if count <= self.patients_per_class:
                    multiplicity = 1 + extra_draws[label].get(position, 0)
                else:
                    available = count - position
                    wanted = self.patients_per_class - selected[label]
                    multiplicity = int(wanted > 0 and rng.randrange(available) < wanted)
                selected[label] += multiplicity
                if multiplicity == 0:
                    continue
                # Keep one independent copy because DALI reuses its output
                # buffers. Repeated draws can share this cached tensor until
                # torch.stack materializes the output batch.
                pair = (
                    self._sample_at(batch, index),
                    self._sample_at(batch, index + 1),
                )
                for _ in range(multiplicity):
                    buffers[label].extend(pair)

                yield from ready_batches()

        if observed != self.class_counts:
            raise RuntimeError(
                "training loader ended before the configured label counts were observed"
            )
        if any(value != self.patients_per_class for value in selected.values()):
            raise RuntimeError("balanced sampler did not reach its class quotas")
        yield from ready_batches()
        if emitted != self.eye_count or any(buffers.values()):
            raise RuntimeError("balanced sampler did not emit all class quotas")


# Existing binary callers keep their default two-class behavior.
BalancedBinaryLoader = BalancedClassLoader
