"""Base helpers for parameterized forward-model components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


def as_1d_float_array(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    """Convert an input sequence to a 1D float array."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array-like value.")
    return array


def broadcast_bounds(
    values: float | Sequence[float] | np.ndarray,
    *,
    size: int,
    name: str,
) -> np.ndarray:
    """Broadcast a scalar or validate a per-parameter bounds array."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        return np.full(size, float(array))
    if array.ndim != 1 or array.size != size:
        raise ValueError(f"{name} must be a scalar or a 1D array of size {size}.")
    return array


class ParameterizedComponent(ABC):
    """Common interface for ML-friendly parameterized forward-model components."""

    @abstractmethod
    def get_parameters(self) -> np.ndarray:
        """Return the current parameters as a 1D numpy array."""

    @abstractmethod
    def set_parameters(self, parameters: Sequence[float] | np.ndarray) -> None:
        """Set parameters from a 1D numpy-compatible array."""

    @abstractmethod
    def get_parameter_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return per-parameter lower and upper bounds."""

    @abstractmethod
    def get_parameter_names(self) -> tuple[str, ...]:
        """Return parameter names in the same order as `get_parameters()`."""

    def validate_parameters(self, parameters: Sequence[float] | np.ndarray) -> np.ndarray:
        """Validate parameter values against component bounds."""
        parameter_array = as_1d_float_array(parameters, name="parameters")
        lower_bounds, upper_bounds = self.get_parameter_bounds()
        if parameter_array.size != lower_bounds.size:
            raise ValueError(
                "Parameter vector has incorrect size. "
                f"Expected {lower_bounds.size}, got {parameter_array.size}."
            )
        if np.any(parameter_array < lower_bounds) or np.any(parameter_array > upper_bounds):
            raise ValueError(
                "Parameter vector is outside accepted bounds. "
                f"Lower={lower_bounds}, upper={upper_bounds}, given={parameter_array}"
            )
        return parameter_array

    @property
    def n_parameters(self) -> int:
        """Return the number of trainable parameters."""
        return self.get_parameters().size
