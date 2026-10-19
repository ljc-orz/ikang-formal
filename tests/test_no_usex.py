from __future__ import annotations

import unittest
from pathlib import Path

import torch
from torch import nn

from scripts.infer.schedule_infer import parse_args as parse_infer_scheduler
from scripts.schedule_train import Job, build_command
from scripts.schedule_train import parse_args as parse_train_scheduler
from src.training import evaluate_paired_eyes, infer_paired_logits, train_one_epoch


class RecordingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.sexes: list[torch.Tensor] = []

    def forward(self, image, age, sex):
        self.sexes.append(sex.detach().clone())
        return image[:, 0, 0, 0] * self.weight + sex.float()


class NoUsexTests(unittest.TestCase):
    def test_training_validation_and_inference_sex_inputs(self) -> None:
        device = torch.device("cpu")
        images = torch.tensor([-1.0, 1.0]).reshape(2, 1, 1, 1)
        ages = torch.tensor([40, 50])
        sexes = torch.tensor([0, 1])
        labels = torch.tensor([0, 1])
        eye_batch = (images, ages, sexes, labels)
        pair_batch = (images, images, ages, sexes, labels, [0, 1])

        for no_usex in (False, True):
            for phase in ("train", "validation", "infer"):
                with self.subTest(no_usex=no_usex, phase=phase):
                    model = RecordingModel()
                    criterion = nn.BCEWithLogitsLoss()
                    if phase == "train":
                        train_one_epoch(
                            model, [eye_batch], criterion,
                            torch.optim.SGD(model.parameters(), lr=0.01),
                            torch.amp.GradScaler("cuda", enabled=False),
                            device, None, 1, 1.0, no_usex=no_usex,
                        )
                    elif phase == "validation":
                        evaluate_paired_eyes(
                            model, [pair_batch], criterion, device, None,
                            no_usex=no_usex,
                        )
                    else:
                        rows, logits = infer_paired_logits(
                            model, [pair_batch], device, None, no_usex=no_usex,
                        )
                        torch.testing.assert_close(rows, torch.tensor([0, 1]))
                        expected = images[:, 0, 0, 0] + (
                            0 if no_usex else sexes.float()
                        )
                        torch.testing.assert_close(logits, expected[:, None].repeat(1, 2))
                    self.assertEqual(len(model.sexes), 1 if phase == "train" else 2)
                    expected_sexes = torch.zeros_like(sexes) if no_usex else sexes
                    for received in model.sexes:
                        torch.testing.assert_close(received, expected_sexes)
                    # The loader's original metadata remains intact.
                    torch.testing.assert_close(sexes, torch.tensor([0, 1]))

    def test_scheduler_global_and_per_job_flags(self) -> None:
        for parse_args in (parse_train_scheduler, parse_infer_scheduler):
            self.assertFalse(parse_args(["jobs.txt"]).no_usex)
            self.assertTrue(parse_args(["jobs.txt", "--no-usex"]).no_usex)
        for enabled in (False, True):
            for arguments in (("--targets", "result_alt"), ("--no-usex",)):
                job = Job(number=1, arguments=arguments)
                command = build_command(Path("entry.py"), job, 0, no_usex=enabled)
                self.assertEqual(
                    command.count("--no-usex"),
                    int(enabled or "--no-usex" in arguments),
                )
                self.assertEqual(command[-2:], ["--device", "cuda:0"])


if __name__ == "__main__":
    unittest.main()
