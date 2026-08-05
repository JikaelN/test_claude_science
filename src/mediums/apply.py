"""Apply medium profiles to COBRA models and simulation exchange constraints."""

from __future__ import annotations

from typing import Mapping

import cobra

from forward.constraints import ExchangeFluxConstraints, iter_exchange_like_reactions

from .medium import MediumApplicationResult, MediumProfile


def plan_medium_application(
    model: cobra.Model,
    medium: MediumProfile,
) -> MediumApplicationResult:
    """Compute medium-adjusted exchange bounds without mutating ``model``.

    The plan follows COBRA sign conventions: uptake is negative, secretion is
    positive.  Listed target/optional uptakes receive configured lower bounds;
    unlisted exchange uptakes are closed when requested; secretion stays at the
    current upper bound or is reset to the configured default policy.
    """
    known_reaction_ids = {reaction.id for reaction in model.reactions}
    configured_ids = set(medium.configured_reaction_ids)
    missing_reactions = tuple(sorted(configured_ids.difference(known_reaction_ids)))
    if missing_reactions:
        missing = ", ".join(missing_reactions[:5])
        raise KeyError(f"Medium {medium.name!r} references reactions absent from the GEM: {missing}.")

    exchange_reactions = iter_exchange_like_reactions(model)
    exchange_ids = {reaction.id for reaction in exchange_reactions}
    warnings = list(_medium_warnings(medium, configured_ids=configured_ids, exchange_ids=exchange_ids))
    uptake_configs = medium.uptake_config_by_reaction()
    modified_bounds: dict[str, tuple[float, float]] = {}
    closed_uptakes: list[str] = []
    secretion_allowed: list[str] = []

    for reaction in exchange_reactions:
        reaction_id = reaction.id
        current_lower = float(reaction.lower_bound)
        current_upper = float(reaction.upper_bound)
        configured_uptake = uptake_configs.get(reaction_id)
        if configured_uptake is not None:
            next_lower = float(configured_uptake.lower_bound)
        elif medium.close_unlisted_uptakes:
            next_lower = 0.0
            closed_uptakes.append(reaction_id)
        else:
            next_lower = current_lower

        if medium.secretion_config.keep_existing_upper_bounds:
            next_upper = current_upper
        else:
            next_upper = float(medium.secretion_config.default_upper_bound)
        if next_upper > 0.0:
            secretion_allowed.append(reaction_id)
        if next_lower != current_lower or next_upper != current_upper:
            modified_bounds[reaction_id] = (next_lower, next_upper)

    return MediumApplicationResult(
        modified_bounds=modified_bounds,
        core_uptake_reactions=tuple(medium.target_uptakes),
        penalized_uptake_reactions=tuple(medium.penalized_allowed_uptakes),
        closed_uptake_reactions=tuple(closed_uptakes),
        secretion_allowed_reactions=tuple(secretion_allowed),
        missing_reactions=(),
        warnings=tuple(warnings),
    )


def apply_medium_profile(
    model: cobra.Model,
    medium: MediumProfile,
) -> MediumApplicationResult:
    """Apply a medium plan in place and return its bound-change diagnostics."""
    result = plan_medium_application(model, medium)
    for reaction_id, bounds in result.modified_bounds.items():
        model.reactions.get_by_id(reaction_id).bounds = bounds
    return result


def build_exchange_flux_constraints_from_medium(
    model: cobra.Model,
    medium: MediumProfile,
    *,
    accepted_lower_bounds: float = -float("inf"),
    accepted_upper_bounds: float = float("inf"),
) -> ExchangeFluxConstraints:
    """Build simulation-ready exchange constraints from a medium profile.

    The returned component preserves the medium's bidirectional exchange bounds:
    an uptake may stay open while secretion remains allowed on the same reaction.
    """
    result = plan_medium_application(model, medium)
    final_bounds = _final_exchange_bounds(model, result.modified_bounds)
    return ExchangeFluxConstraints.from_bound_map(
        final_bounds,
        accepted_lower_bounds=accepted_lower_bounds,
        accepted_upper_bounds=accepted_upper_bounds,
        bidirectional_exchange_policy="bidirectional",
    )


def _final_exchange_bounds(
    model: cobra.Model,
    modified_bounds: Mapping[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    final_bounds: dict[str, tuple[float, float]] = {}
    for reaction in iter_exchange_like_reactions(model):
        lower_bound, upper_bound = modified_bounds.get(
            reaction.id,
            (float(reaction.lower_bound), float(reaction.upper_bound)),
        )
        final_bounds[reaction.id] = (float(lower_bound), float(upper_bound))
    return final_bounds


def _medium_warnings(
    medium: MediumProfile,
    *,
    configured_ids: set[str],
    exchange_ids: set[str],
) -> tuple[str, ...]:
    warnings: list[str] = []
    for reaction_id in sorted(configured_ids.difference(exchange_ids)):
        warnings.append(
            f"Configured medium uptake {reaction_id!r} is present in the GEM but is not exchange-like."
        )
    for reaction_id in medium.duplicated_uptake_reaction_ids:
        warnings.append(
            f"Configured medium uptake {reaction_id!r} appears in both target and penalized lists; "
            "the target/core definition takes precedence."
        )
    return tuple(warnings)
