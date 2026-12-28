"""Target transforms for regression training."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import torch


Array = TypeVar("Array", np.ndarray, torch.Tensor)
REGRESSION_LOSSES = ("smoothl1", "mse", "smoothl1+signed_log1p")


def regression_target_transform(loss_name: str) -> str:
    if loss_name not in REGRESSION_LOSSES:
        raise ValueError(
            f"unknown regression loss {loss_name!r}; expected one of {REGRESSION_LOSSES}"
        )
    return "signed_log1p" if loss_name == "smoothl1+signed_log1p" else "identity"


def transform_regression_target(values: Array, transform: str) -> Array:
    if transform == "identity":
        return values
    if transform != "signed_log1p":
        raise ValueError(f"unknown regression target transform: {transform!r}")
    if isinstance(values, torch.Tensor):
        return values.sign() * torch.log1p(values.abs())  # type: ignore[return-value]
    array = np.asarray(values)
    return (np.sign(array) * np.log1p(np.abs(array))).astype(  # type: ignore[return-value]
        array.dtype, copy=False
    )


def inverse_regression_prediction(values: Array, transform: str) -> Array:
    if transform == "identity":
        return values
    if transform != "signed_log1p":
        raise ValueError(f"unknown regression target transform: {transform!r}")
    if isinstance(values, torch.Tensor):
        return values.sign() * torch.expm1(values.abs())  # type: ignore[return-value]
    array = np.asarray(values)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sign(array) * np.expm1(np.abs(array))
    return result.astype(array.dtype, copy=False)  # type: ignore[return-value]
