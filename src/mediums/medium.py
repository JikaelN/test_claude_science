"""Medium/environment profile data structures.

Medium profiles describe exchange-reaction availability independently from a
particular forward solve.  They deliberately keep registry metadata such as
``target_gem`` out of the runtime object, mirroring the objective-function
registry: YAML readers validate compatibility, while the in-memory object stays
small and solver-facing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping


@dataclass(frozen=True)
class UptakeConfig:
    """One configured uptake lower bound and optional usage penalty weight."""

    lower_bound: float
    penalty_weight: float = 0.0

    def __post_init__(self) -> None:
        lower_bound = float(self.lower_bound)
        penalty_weight = float(self.penalty_weight)
        if not math.isfinite(lower_bound) or lower_bound > 0.0:
            raise ValueError("uptake lower_bound must be finite and <= 0.")
        if not math.isfinite(penalty_weight) or penalty_weight < 0.0:
            raise ValueError("uptake penalty_weight must be finite and >= 0.")
        object.__setattr__(self, "lower_bound", lower_bound)
        object.__setattr__(self, "penalty_weight", penalty_weight)


@dataclass(frozen=True)
class SecretionConfig:
    """Policy controlling positive exchange bounds when a medium is applied."""

    default_upper_bound: float = 1000.0
    keep_existing_upper_bounds: bool = True

    def __post_init__(self) -> None:
        default_upper_bound = float(self.default_upper_bound)
        if not math.isfinite(default_upper_bound) or default_upper_bound < 0.0:
            raise ValueError("secretion default_upper_bound must be finite and >= 0.")
        object.__setattr__(self, "default_upper_bound", default_upper_bound)
        object.__setattr__(
            self,
            "keep_existing_upper_bounds",
            bool(self.keep_existing_upper_bounds),
        )


@dataclass(frozen=True)
class MediumProfile:
    """Exchange-reaction availability plus normalized optional-uptake penalties.

    ``target_uptakes`` are the medium's intended/core nutrients.
    ``penalized_allowed_uptakes`` are optional fallback nutrients whose *actual
    use* can be discouraged in the forward objective.  Duplicate reactions are
    allowed at construction time so validation can report them as warnings; the
    target/core definition wins when an ID appears in both maps.
    """

    name: str
    description: str
    target_uptakes: Mapping[str, UptakeConfig] = field(default_factory=dict)
    penalized_allowed_uptakes: Mapping[str, UptakeConfig] = field(default_factory=dict)
    close_unlisted_uptakes: bool = True
    secretion_config: SecretionConfig = field(default_factory=SecretionConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("MediumProfile.name must be a non-empty string.")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("MediumProfile.description must be a non-empty string.")
        target_uptakes = _validated_uptake_map(
            self.target_uptakes,
            name="target_uptakes",
        )
        penalized_allowed_uptakes = _validated_uptake_map(
            self.penalized_allowed_uptakes,
            name="penalized_allowed_uptakes",
        )
        if not isinstance(self.secretion_config, SecretionConfig):
            raise TypeError("secretion_config must be a SecretionConfig instance.")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(self, "target_uptakes", target_uptakes)
        object.__setattr__(
            self,
            "penalized_allowed_uptakes",
            penalized_allowed_uptakes,
        )
        object.__setattr__(
            self,
            "close_unlisted_uptakes",
            bool(self.close_unlisted_uptakes),
        )

    @property
    def configured_reaction_ids(self) -> tuple[str, ...]:
        """Return configured uptake IDs in stable precedence order."""
        return tuple(self.target_uptakes) + tuple(
            reaction_id
            for reaction_id in self.penalized_allowed_uptakes
            if reaction_id not in self.target_uptakes
        )

    @property
    def duplicated_uptake_reaction_ids(self) -> tuple[str, ...]:
        """Return IDs listed as both target and penalized optional uptakes."""
        duplicates = set(self.target_uptakes).intersection(self.penalized_allowed_uptakes)
        return tuple(sorted(duplicates))

    def uptake_config_by_reaction(self) -> dict[str, UptakeConfig]:
        """Return effective uptake configs with target/core entries taking priority."""
        uptake_configs = dict(self.target_uptakes)
        for reaction_id, uptake_config in self.penalized_allowed_uptakes.items():
            uptake_configs.setdefault(reaction_id, uptake_config)
        return uptake_configs

    def normalized_penalty_weights(self) -> dict[str, float]:
        """Return nonnegative usage-penalty weights normalized to sum to one.

        Zero-weight uptakes remain zero.  When no positive penalty is configured,
        the returned map is all zeros and no medium penalty term is active.
        """
        raw_weights = {
            reaction_id: float(uptake_config.penalty_weight)
            for reaction_id, uptake_config in self.uptake_config_by_reaction().items()
        }
        positive_total = sum(weight for weight in raw_weights.values() if weight > 0.0)
        if positive_total <= 0.0:
            return {reaction_id: 0.0 for reaction_id in raw_weights}
        return {
            reaction_id: (weight / positive_total if weight > 0.0 else 0.0)
            for reaction_id, weight in raw_weights.items()
        }


def core_medium_profile(medium: MediumProfile) -> MediumProfile:
    """Return the core-medium version with optional penalized uptakes closed.

    Compatibility projections use penalized optional uptakes as an escape cost.
    Reference and synthetic solves should instead describe the unbent model
    behavior, so this helper keeps only target/core uptakes and makes removed
    optional uptakes unlisted, hence closed by the medium application step.
    """
    return MediumProfile(
        name=medium.name,
        description=f"{medium.description} Core uptake only.",
        target_uptakes=medium.target_uptakes,
        penalized_allowed_uptakes={},
        close_unlisted_uptakes=True,
        secretion_config=medium.secretion_config,
    )


@dataclass(frozen=True)
class MediumApplicationResult:
    """Diagnostics returned when a medium is planned/applied to a model."""

    modified_bounds: Mapping[str, tuple[float, float]]
    core_uptake_reactions: tuple[str, ...]
    penalized_uptake_reactions: tuple[str, ...]
    closed_uptake_reactions: tuple[str, ...]
    secretion_allowed_reactions: tuple[str, ...]
    missing_reactions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _validated_uptake_map(
    values: Mapping[str, UptakeConfig],
    *,
    name: str,
) -> dict[str, UptakeConfig]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping keyed by reaction ID.")
    uptake_map: dict[str, UptakeConfig] = {}
    for reaction_id, uptake_config in values.items():
        if not isinstance(reaction_id, str) or not reaction_id.strip():
            raise ValueError(f"{name} reaction IDs must be non-empty strings.")
        if not isinstance(uptake_config, UptakeConfig):
            raise TypeError(f"{name}[{reaction_id!r}] must be an UptakeConfig instance.")
        uptake_map[reaction_id.strip()] = uptake_config
    return uptake_map
