"""Parameterized flux constraints for forward-model simulations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
from typing import Mapping, Sequence
import warnings

import cobra
import numpy as np

from .base import ParameterizedComponent, as_1d_float_array, broadcast_bounds


def iter_exchange_like_reactions(model: cobra.Model) -> tuple[cobra.Reaction, ...]:
    """Return exchange-like reactions, including HMR-style `Ex_*` boundaries."""
    try:
        boundary_logger = logging.getLogger("cobra.medium.boundary_types")
        previous_level = boundary_logger.level
        try:
            boundary_logger.setLevel(max(previous_level, logging.ERROR))
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=(
                        "Could not identify an external compartment by name and choosing one "
                        "with the most boundary reactions.*"
                    ),
                )
                cobra_exchanges = tuple(model.exchanges)
        finally:
            boundary_logger.setLevel(previous_level)
    except (IndexError, KeyError, ValueError):
        # COBRA may fail to infer an external compartment on sparse/hand-built
        # models. Prefix-marked boundary reactions still give us a useful,
        # deterministic fallback for registry/application code.
        cobra_exchanges = ()
    reactions_by_id: dict[str, cobra.Reaction] = {
        reaction.id: reaction for reaction in cobra_exchanges
    }
    for reaction in model.reactions:
        if reaction.boundary and reaction.id.startswith(("EX_", "Ex_")):
            reactions_by_id.setdefault(reaction.id, reaction)
    return tuple(reactions_by_id.values())


class FluxConstraints(ParameterizedComponent, ABC):
    """Base class for components that define reaction bounds."""

    @abstractmethod
    def get_bounds_by_reaction(self) -> dict[str, tuple[float, float]]:
        """Return reaction lower and upper bounds keyed by reaction id."""

    def apply(self, model: cobra.Model) -> None:
        """Apply stored bounds to a COBRA model."""
        for reaction_id, (lower_bound, upper_bound) in self.get_bounds_by_reaction().items():
            reaction = model.reactions.get_by_id(reaction_id)
            reaction.lower_bound = float(lower_bound)
            reaction.upper_bound = float(upper_bound)


@dataclass
class SimpleFluxConstraints(FluxConstraints):
    """Simple flux constraints where lower and upper bounds are explicit parameters."""

    reaction_ids: tuple[str, ...]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    accepted_lower_bounds: np.ndarray
    accepted_upper_bounds: np.ndarray

    def __init__(
        self,
        reaction_ids: Sequence[str],
        lower_bounds: Sequence[float] | np.ndarray,
        upper_bounds: Sequence[float] | np.ndarray,
        *,
        accepted_lower_bounds: float | Sequence[float] | np.ndarray = -np.inf,
        accepted_upper_bounds: float | Sequence[float] | np.ndarray = np.inf,
    ) -> None:
        self.reaction_ids = tuple(reaction_ids)
        if not self.reaction_ids:
            raise ValueError("SimpleFluxConstraints requires at least one reaction.")

        initial_lower_bounds = as_1d_float_array(lower_bounds, name="lower_bounds")
        initial_upper_bounds = as_1d_float_array(upper_bounds, name="upper_bounds")
        if initial_lower_bounds.size != len(self.reaction_ids):
            raise ValueError("lower_bounds must have the same size as reaction_ids.")
        if initial_upper_bounds.size != len(self.reaction_ids):
            raise ValueError("upper_bounds must have the same size as reaction_ids.")

        self.accepted_lower_bounds = broadcast_bounds(
            accepted_lower_bounds,
            size=2 * len(self.reaction_ids),
            name="accepted_lower_bounds",
        )
        self.accepted_upper_bounds = broadcast_bounds(
            accepted_upper_bounds,
            size=2 * len(self.reaction_ids),
            name="accepted_upper_bounds",
        )
        if np.any(self.accepted_lower_bounds > self.accepted_upper_bounds):
            raise ValueError("accepted_lower_bounds must be <= accepted_upper_bounds.")

        self.lower_bounds = np.zeros(len(self.reaction_ids), dtype=float)
        self.upper_bounds = np.zeros(len(self.reaction_ids), dtype=float)
        self.set_parameters(np.concatenate([initial_lower_bounds, initial_upper_bounds]))

    def get_parameters(self) -> np.ndarray:
        return np.concatenate([self.lower_bounds.copy(), self.upper_bounds.copy()])

    def set_parameters(self, parameters: Sequence[float] | np.ndarray) -> None:
        parameter_array = self.validate_parameters(parameters)
        midpoint = len(self.reaction_ids)
        lower_bounds = parameter_array[:midpoint]
        upper_bounds = parameter_array[midpoint:]
        if np.any(lower_bounds > upper_bounds):
            raise ValueError("Each lower bound must be <= the corresponding upper bound.")
        self.lower_bounds = lower_bounds.copy()
        self.upper_bounds = upper_bounds.copy()

    def get_parameter_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.accepted_lower_bounds.copy(), self.accepted_upper_bounds.copy()

    def get_parameter_names(self) -> tuple[str, ...]:
        lower_names = tuple(f"lb:{reaction_id}" for reaction_id in self.reaction_ids)
        upper_names = tuple(f"ub:{reaction_id}" for reaction_id in self.reaction_ids)
        return lower_names + upper_names

    def get_bounds_by_reaction(self) -> dict[str, tuple[float, float]]:
        return {
            reaction_id: (float(lower_bound), float(upper_bound))
            for reaction_id, lower_bound, upper_bound in zip(
                self.reaction_ids,
                self.lower_bounds,
                self.upper_bounds,
                strict=True,
            )
        }

    @classmethod
    def from_bound_map(
        cls,
        bounds_by_reaction: Mapping[str, tuple[float, float]],
        *,
        accepted_lower_bounds: float | Sequence[float] | np.ndarray = -np.inf,
        accepted_upper_bounds: float | Sequence[float] | np.ndarray = np.inf,
    ) -> "SimpleFluxConstraints":
        reaction_ids = tuple(bounds_by_reaction)
        lower_bounds = [bounds_by_reaction[reaction_id][0] for reaction_id in reaction_ids]
        upper_bounds = [bounds_by_reaction[reaction_id][1] for reaction_id in reaction_ids]
        return cls(
            reaction_ids,
            lower_bounds,
            upper_bounds,
            accepted_lower_bounds=accepted_lower_bounds,
            accepted_upper_bounds=accepted_upper_bounds,
        )


@dataclass
class ExchangeFluxConstraints(FluxConstraints):
    """Exchange-specific constraints with all unspecified exchanges closed.

    Uptake reactions parameterize only their lower bound while their upper bound
    is fixed, and secretion reactions parameterize only their upper bound while
    their lower bound is fixed. Bidirectional exchange reactions parameterize
    both bounds; this is useful for media that reopen uptake while keeping
    secretion allowed on the same exchange. Every other exchange reaction in the
    model is set to `(0.0, 0.0)` when this component is applied, so it
    intentionally overrides any exchange bounds previously set by a generic
    `FluxConstraints` component.
    """

    exchange_reaction_ids: tuple[str, ...]
    uptake_reaction_ids: tuple[str, ...]
    secretion_reaction_ids: tuple[str, ...]
    bidirectional_reaction_ids: tuple[str, ...]
    uptake_lower_bounds: np.ndarray
    secretion_upper_bounds: np.ndarray
    bidirectional_lower_bounds: np.ndarray
    bidirectional_upper_bounds: np.ndarray
    uptake_upper_bound: float
    secretion_lower_bound: float
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    accepted_lower_bounds: np.ndarray
    accepted_upper_bounds: np.ndarray

    def __init__(
        self,
        uptake_reaction_ids: Sequence[str] = (),
        uptake_lower_bounds: Sequence[float] | np.ndarray = (),
        secretion_reaction_ids: Sequence[str] = (),
        secretion_upper_bounds: Sequence[float] | np.ndarray = (),
        bidirectional_reaction_ids: Sequence[str] = (),
        bidirectional_lower_bounds: Sequence[float] | np.ndarray = (),
        bidirectional_upper_bounds: Sequence[float] | np.ndarray = (),
        *,
        uptake_upper_bound: float = 0.0,
        secretion_lower_bound: float = 0.0,
        accepted_lower_bounds: float | Sequence[float] | np.ndarray = -np.inf,
        accepted_upper_bounds: float | Sequence[float] | np.ndarray = np.inf,
    ) -> None:
        self.uptake_reaction_ids = tuple(uptake_reaction_ids)
        self.secretion_reaction_ids = tuple(secretion_reaction_ids)
        self.bidirectional_reaction_ids = tuple(bidirectional_reaction_ids)
        self.exchange_reaction_ids = (
            self.uptake_reaction_ids
            + self.secretion_reaction_ids
            + self.bidirectional_reaction_ids
        )
        if not self.exchange_reaction_ids:
            raise ValueError("ExchangeFluxConstraints requires at least one exchange reaction.")
        if len(set(self.exchange_reaction_ids)) != len(self.exchange_reaction_ids):
            raise ValueError(
                "Uptake, secretion, and bidirectional exchange reaction ids must be unique."
            )
        self.uptake_upper_bound = float(uptake_upper_bound)
        self.secretion_lower_bound = float(secretion_lower_bound)

        initial_uptake_lower_bounds = as_1d_float_array(
            uptake_lower_bounds, name="uptake_lower_bounds"
        )
        initial_secretion_upper_bounds = as_1d_float_array(
            secretion_upper_bounds, name="secretion_upper_bounds"
        )
        initial_bidirectional_lower_bounds = as_1d_float_array(
            bidirectional_lower_bounds,
            name="bidirectional_lower_bounds",
        )
        initial_bidirectional_upper_bounds = as_1d_float_array(
            bidirectional_upper_bounds,
            name="bidirectional_upper_bounds",
        )
        if initial_uptake_lower_bounds.size != len(self.uptake_reaction_ids):
            raise ValueError("uptake_lower_bounds must have the same size as uptake_reaction_ids.")
        if initial_secretion_upper_bounds.size != len(self.secretion_reaction_ids):
            raise ValueError(
                "secretion_upper_bounds must have the same size as secretion_reaction_ids."
            )
        if initial_bidirectional_lower_bounds.size != len(self.bidirectional_reaction_ids):
            raise ValueError(
                "bidirectional_lower_bounds must have the same size as "
                "bidirectional_reaction_ids."
            )
        if initial_bidirectional_upper_bounds.size != len(self.bidirectional_reaction_ids):
            raise ValueError(
                "bidirectional_upper_bounds must have the same size as "
                "bidirectional_reaction_ids."
            )

        parameter_count = (
            len(self.uptake_reaction_ids)
            + len(self.secretion_reaction_ids)
            + 2 * len(self.bidirectional_reaction_ids)
        )
        self.accepted_lower_bounds = broadcast_bounds(
            accepted_lower_bounds,
            size=parameter_count,
            name="accepted_lower_bounds",
        )
        self.accepted_upper_bounds = broadcast_bounds(
            accepted_upper_bounds,
            size=parameter_count,
            name="accepted_upper_bounds",
        )
        if np.any(self.accepted_lower_bounds > self.accepted_upper_bounds):
            raise ValueError("accepted_lower_bounds must be <= accepted_upper_bounds.")

        self.uptake_lower_bounds = np.zeros(len(self.uptake_reaction_ids), dtype=float)
        self.secretion_upper_bounds = np.zeros(len(self.secretion_reaction_ids), dtype=float)
        self.bidirectional_lower_bounds = np.zeros(
            len(self.bidirectional_reaction_ids),
            dtype=float,
        )
        self.bidirectional_upper_bounds = np.zeros(
            len(self.bidirectional_reaction_ids),
            dtype=float,
        )
        self.lower_bounds = np.zeros(len(self.exchange_reaction_ids), dtype=float)
        self.upper_bounds = np.zeros(len(self.exchange_reaction_ids), dtype=float)
        self.set_parameters(
            np.concatenate(
                [
                    initial_uptake_lower_bounds,
                    initial_secretion_upper_bounds,
                    initial_bidirectional_lower_bounds,
                    initial_bidirectional_upper_bounds,
                ]
            )
        )

    def get_parameters(self) -> np.ndarray:
        return np.concatenate(
            [
                self.uptake_lower_bounds.copy(),
                self.secretion_upper_bounds.copy(),
                self.bidirectional_lower_bounds.copy(),
                self.bidirectional_upper_bounds.copy(),
            ]
        )

    def set_parameters(self, parameters: Sequence[float] | np.ndarray) -> None:
        parameter_array = self.validate_parameters(parameters)
        uptake_stop = len(self.uptake_reaction_ids)
        secretion_stop = uptake_stop + len(self.secretion_reaction_ids)
        bidirectional_lower_stop = secretion_stop + len(self.bidirectional_reaction_ids)
        uptake_lower_bounds = parameter_array[:uptake_stop]
        secretion_upper_bounds = parameter_array[uptake_stop:secretion_stop]
        bidirectional_lower_bounds = parameter_array[
            secretion_stop:bidirectional_lower_stop
        ]
        bidirectional_upper_bounds = parameter_array[bidirectional_lower_stop:]
        if np.any(uptake_lower_bounds > self.uptake_upper_bound):
            raise ValueError("Each uptake lower bound must be <= the fixed uptake upper bound.")
        if np.any(secretion_upper_bounds < self.secretion_lower_bound):
            raise ValueError(
                "Each secretion upper bound must be >= the fixed secretion lower bound."
            )
        if np.any(bidirectional_lower_bounds > bidirectional_upper_bounds):
            raise ValueError(
                "Each bidirectional exchange lower bound must be <= its upper bound."
            )
        self.uptake_lower_bounds = uptake_lower_bounds.copy()
        self.secretion_upper_bounds = secretion_upper_bounds.copy()
        self.bidirectional_lower_bounds = bidirectional_lower_bounds.copy()
        self.bidirectional_upper_bounds = bidirectional_upper_bounds.copy()
        self.lower_bounds = np.concatenate(
            [
                self.uptake_lower_bounds.copy(),
                np.full(len(self.secretion_reaction_ids), self.secretion_lower_bound),
                self.bidirectional_lower_bounds.copy(),
            ]
        )
        self.upper_bounds = np.concatenate(
            [
                np.full(len(self.uptake_reaction_ids), self.uptake_upper_bound),
                self.secretion_upper_bounds.copy(),
                self.bidirectional_upper_bounds.copy(),
            ]
        )

    def get_parameter_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.accepted_lower_bounds.copy(), self.accepted_upper_bounds.copy()

    def get_parameter_names(self) -> tuple[str, ...]:
        uptake_names = tuple(
            f"exchange_uptake_lb:{reaction_id}" for reaction_id in self.uptake_reaction_ids
        )
        secretion_names = tuple(
            f"exchange_secretion_ub:{reaction_id}" for reaction_id in self.secretion_reaction_ids
        )
        bidirectional_lower_names = tuple(
            f"exchange_bidirectional_lb:{reaction_id}"
            for reaction_id in self.bidirectional_reaction_ids
        )
        bidirectional_upper_names = tuple(
            f"exchange_bidirectional_ub:{reaction_id}"
            for reaction_id in self.bidirectional_reaction_ids
        )
        return (
            uptake_names
            + secretion_names
            + bidirectional_lower_names
            + bidirectional_upper_names
        )

    def get_bounds_by_reaction(self) -> dict[str, tuple[float, float]]:
        return {
            reaction_id: (float(lower_bound), float(upper_bound))
            for reaction_id, lower_bound, upper_bound in zip(
                self.exchange_reaction_ids,
                self.lower_bounds,
                self.upper_bounds,
                strict=True,
            )
        }

    def apply(self, model: cobra.Model) -> None:
        for reaction in iter_exchange_like_reactions(model):
            reaction.lower_bound = 0.0
            reaction.upper_bound = 0.0
        super().apply(model)

    @classmethod
    def from_bound_map(
        cls,
        bounds_by_reaction: Mapping[str, tuple[float, float]],
        *,
        accepted_lower_bounds: float | Sequence[float] | np.ndarray = -np.inf,
        accepted_upper_bounds: float | Sequence[float] | np.ndarray = np.inf,
        bidirectional_exchange_policy: str = "raise",
    ) -> "ExchangeFluxConstraints":
        if bidirectional_exchange_policy not in {
            "raise",
            "uptake",
            "secretion",
            "closed",
            "bidirectional",
        }:
            raise ValueError(
                "bidirectional_exchange_policy must be one of "
                "'raise', 'uptake', 'secretion', 'closed', or 'bidirectional'."
            )
        uptake_reaction_ids: list[str] = []
        uptake_lower_bounds: list[float] = []
        secretion_reaction_ids: list[str] = []
        secretion_upper_bounds: list[float] = []
        bidirectional_reaction_ids: list[str] = []
        bidirectional_lower_bounds: list[float] = []
        bidirectional_upper_bounds: list[float] = []
        for reaction_id, (lower_bound, upper_bound) in bounds_by_reaction.items():
            if lower_bound > upper_bound:
                raise ValueError(
                    f"Lower bound must be <= upper bound for exchange reaction {reaction_id!r}. "
                    f"Received ({lower_bound}, {upper_bound})."
                )
            if lower_bound < 0.0 and upper_bound > 0.0:
                if bidirectional_exchange_policy == "raise":
                    raise ValueError(
                        f"Exchange reaction {reaction_id!r} has both uptake and secretion bounds. "
                        "Use either a negative lower bound with upper bound 0, or lower bound 0 "
                        "with a positive upper bound."
                    )
                if bidirectional_exchange_policy == "uptake":
                    uptake_reaction_ids.append(reaction_id)
                    uptake_lower_bounds.append(lower_bound)
                elif bidirectional_exchange_policy == "secretion":
                    secretion_reaction_ids.append(reaction_id)
                    secretion_upper_bounds.append(upper_bound)
                elif bidirectional_exchange_policy == "bidirectional":
                    bidirectional_reaction_ids.append(reaction_id)
                    bidirectional_lower_bounds.append(lower_bound)
                    bidirectional_upper_bounds.append(upper_bound)
                continue
            if lower_bound < 0.0:
                if upper_bound != 0.0:
                    raise ValueError(
                        f"Uptake exchange reaction {reaction_id!r} must have upper bound 0."
                    )
                uptake_reaction_ids.append(reaction_id)
                uptake_lower_bounds.append(lower_bound)
            elif upper_bound > 0.0:
                if lower_bound != 0.0:
                    raise ValueError(
                        f"Secretion exchange reaction {reaction_id!r} must have lower bound 0."
                    )
                secretion_reaction_ids.append(reaction_id)
                secretion_upper_bounds.append(upper_bound)
            elif lower_bound != 0.0 or upper_bound != 0.0:
                raise ValueError(
                    f"Closed exchange reaction {reaction_id!r} must use bounds (0, 0)."
                )
        return cls(
            uptake_reaction_ids,
            uptake_lower_bounds,
            secretion_reaction_ids,
            secretion_upper_bounds,
            bidirectional_reaction_ids,
            bidirectional_lower_bounds,
            bidirectional_upper_bounds,
            accepted_lower_bounds=accepted_lower_bounds,
            accepted_upper_bounds=accepted_upper_bounds,
        )
