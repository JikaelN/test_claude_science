"""Interpretation helpers for pseudo objective and medium reactions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import cobra
import pandas as pd


DEFAULT_OBJECTIVE_CURRENCY_METABOLITE_IDS = frozenset(
    {
        "MAM01285c",  # ADP
        "MAM01334c",  # AMP
        "MAM01371c",  # ATP
        "MAM02039c",  # H+
        "MAM02040c",  # H2O
        "MAM02552c",  # NAD+
        "MAM02553c",  # NADH
        "MAM02554c",  # NADP+
        "MAM02555c",  # NADPH
        "MAM01597c",  # CoA
        "MAM01803c",  # FADH2
        "MAM01623c",  # CTP
        "MAM03106c",  # UDP
        "MAM03130c",  # UTP
    }
)


@dataclass(frozen=True)
class ReactionProxy:
    """One biological proxy reaction with coefficient preserving flux sign."""

    reaction_id: str
    coefficient: float


@dataclass(frozen=True)
class ExpandedObjective:
    """Expanded artificial objective coefficients plus provenance diagnostics."""

    coefficients_by_reaction: dict[str, float]
    skipped_metabolites: tuple[str, ...]
    expanded_artificial_reactions: tuple[str, ...]


def is_exchange_like_reaction(reaction: cobra.Reaction) -> bool:
    """Return whether a reaction is a boundary/exchange-like model interface."""
    if bool(getattr(reaction, "boundary", False)):
        return True
    reaction_id = str(reaction.id).upper()
    return reaction_id.startswith(("EX_", "EX-", "DM_", "SK_"))


def is_pseudo_reaction(reaction: cobra.Reaction) -> bool:
    """Return whether a reaction should be interpreted through model neighbors."""
    if is_exchange_like_reaction(reaction):
        return True
    subsystem = str(getattr(reaction, "subsystem", "") or "").lower()
    if "objective" in subsystem:
        return True
    reaction_id = str(reaction.id).lower()
    reaction_name = str(getattr(reaction, "name", "") or "").lower()
    if "biomass" in reaction_id or "biomass" in reaction_name:
        return not bool(str(getattr(reaction, "gene_reaction_rule", "")).strip())
    return False


def is_artificial_objective_reaction(reaction: cobra.Reaction) -> bool:
    """Return whether a reaction is an artificial objective/biomass connector."""
    subsystem = str(getattr(reaction, "subsystem", "") or "").lower()
    if "artificial" in subsystem or "objective" in subsystem:
        return True
    reaction_name = str(getattr(reaction, "name", "") or "").lower()
    reaction_id = str(reaction.id).lower()
    return "biomass" in reaction_name or "biomass" in reaction_id


def _producer_candidates(
    metabolite,
    source_reaction_id: str,
    *,
    max_producers_per_metabolite: int,
) -> tuple[cobra.Reaction, ...]:
    producers = tuple(
        sorted(
            (
                reaction
                for reaction in metabolite.reactions
                if reaction.id != source_reaction_id
                and float(reaction.metabolites.get(metabolite, 0.0)) > 0.0
                and not is_exchange_like_reaction(reaction)
            ),
            key=lambda reaction: reaction.id,
        )
    )
    if len(producers) > int(max_producers_per_metabolite):
        return ()
    return producers


def _expand_artificial_reaction(
    reaction: cobra.Reaction,
    *,
    coefficient: float,
    currency_metabolite_ids: frozenset[str],
    max_depth: int,
    max_producers_per_metabolite: int,
    depth: int,
    stack: tuple[str, ...],
    expanded_reactions: set[str],
    skipped_metabolites: set[str],
) -> dict[str, float]:
    if depth >= max_depth or reaction.id in stack:
        return {str(reaction.id): float(coefficient)}
    if not is_artificial_objective_reaction(reaction):
        return {str(reaction.id): float(coefficient)}

    expanded_reactions.add(str(reaction.id))
    coefficients: dict[str, float] = defaultdict(float)
    for metabolite, stoich in reaction.metabolites.items():
        if float(stoich) >= 0.0:
            continue
        metabolite_id = str(metabolite.id)
        if metabolite_id in currency_metabolite_ids:
            skipped_metabolites.add(metabolite_id)
            continue
        producers = _producer_candidates(
            metabolite,
            str(reaction.id),
            max_producers_per_metabolite=max_producers_per_metabolite,
        )
        if not producers:
            skipped_metabolites.add(metabolite_id)
            continue

        share = 1.0 / len(producers)
        for producer in producers:
            producer_stoich = float(producer.metabolites[metabolite])
            if producer_stoich <= 0.0:
                continue
            producer_coefficient = float(coefficient) * (-float(stoich) / producer_stoich) * share
            nested = _expand_artificial_reaction(
                producer,
                coefficient=producer_coefficient,
                currency_metabolite_ids=currency_metabolite_ids,
                max_depth=max_depth,
                max_producers_per_metabolite=max_producers_per_metabolite,
                depth=depth + 1,
                stack=(*stack, str(reaction.id)),
                expanded_reactions=expanded_reactions,
                skipped_metabolites=skipped_metabolites,
            )
            for reaction_id, nested_coefficient in nested.items():
                coefficients[reaction_id] += nested_coefficient

    return dict(coefficients) if coefficients else {str(reaction.id): float(coefficient)}


def expand_artificial_reaction_coefficients(
    model: cobra.Model,
    coefficients_by_reaction: Mapping[str, float],
    *,
    currency_metabolite_ids: Iterable[str] = DEFAULT_OBJECTIVE_CURRENCY_METABOLITE_IDS,
    max_depth: int = 4,
    max_producers_per_metabolite: int = 25,
) -> ExpandedObjective:
    """Recursively replace artificial objective reactions by biological producers.

    The expansion follows consumed non-currency metabolites from artificial
    biomass/objective reactions to the reactions that produce them. Artificial
    producers are expanded recursively until the frontier contains non-artificial
    reactions. When several producers can supply the same metabolite, the
    stoichiometric requirement is split equally across them.
    """
    expanded: dict[str, float] = defaultdict(float)
    skipped_metabolites: set[str] = set()
    expanded_reactions: set[str] = set()
    currency_ids = frozenset(str(metabolite_id) for metabolite_id in currency_metabolite_ids)
    for reaction_id, coefficient in coefficients_by_reaction.items():
        reaction = model.reactions.get_by_id(str(reaction_id))
        nested = _expand_artificial_reaction(
            reaction,
            coefficient=float(coefficient),
            currency_metabolite_ids=currency_ids,
            max_depth=int(max_depth),
            max_producers_per_metabolite=int(max_producers_per_metabolite),
            depth=0,
            stack=(),
            expanded_reactions=expanded_reactions,
            skipped_metabolites=skipped_metabolites,
        )
        for expanded_reaction_id, expanded_coefficient in nested.items():
            expanded[expanded_reaction_id] += expanded_coefficient
    return ExpandedObjective(
        coefficients_by_reaction={
            reaction_id: coefficient
            for reaction_id, coefficient in sorted(expanded.items())
            if coefficient != 0.0
        },
        skipped_metabolites=tuple(sorted(skipped_metabolites)),
        expanded_artificial_reactions=tuple(sorted(expanded_reactions)),
    )


def expand_reaction_to_proxy_reactions(
    model: cobra.Model,
    reaction_id: str,
    *,
    coefficient: float = 1.0,
    connector_max_degree: int = 2,
) -> tuple[ReactionProxy, ...]:
    """Expand one pseudo reaction to immediate non-boundary proxy reactions.

    The expansion follows artificial connector metabolites, such as an exchange
    or biomass sink metabolite that is only used by the pseudo reaction and one
    internal reaction. Coefficients are sign-adjusted so the original objective
    contribution is preserved for the proxy flux under steady state.
    """
    reaction = model.reactions.get_by_id(str(reaction_id))
    if not is_pseudo_reaction(reaction):
        return (ReactionProxy(str(reaction_id), float(coefficient)),)

    proxies: dict[str, float] = defaultdict(float)
    for metabolite, original_stoich in reaction.metabolites.items():
        connected_reactions = [
            other_reaction
            for other_reaction in metabolite.reactions
            if other_reaction.id != reaction.id
        ]
        if len(connected_reactions) > int(connector_max_degree) - 1:
            continue
        for other_reaction in connected_reactions:
            if is_exchange_like_reaction(other_reaction):
                continue
            proxy_stoich = float(other_reaction.metabolites[metabolite])
            if proxy_stoich == 0.0 or float(original_stoich) == 0.0:
                continue
            proxy_weight = float(coefficient) * (-proxy_stoich / float(original_stoich))
            proxies[str(other_reaction.id)] += proxy_weight

    if not proxies:
        return (ReactionProxy(str(reaction_id), float(coefficient)),)
    return tuple(
        ReactionProxy(reaction_id, coefficient)
        for reaction_id, coefficient in sorted(proxies.items())
        if coefficient != 0.0
    )


def expand_reaction_coefficients_to_proxy_reactions(
    model: cobra.Model,
    coefficients_by_reaction: Mapping[str, float],
    *,
    connector_max_degree: int = 2,
) -> dict[str, float]:
    """Expand pseudo-reaction coefficients into biological proxy coefficients."""
    expanded: dict[str, float] = defaultdict(float)
    for reaction_id, coefficient in coefficients_by_reaction.items():
        for proxy in expand_reaction_to_proxy_reactions(
            model,
            str(reaction_id),
            coefficient=float(coefficient),
            connector_max_degree=connector_max_degree,
        ):
            expanded[proxy.reaction_id] += proxy.coefficient
    return {
        reaction_id: coefficient
        for reaction_id, coefficient in expanded.items()
        if coefficient != 0.0
    }


def expand_reaction_table_to_proxy_reactions(
    model: cobra.Model,
    table: pd.DataFrame,
    *,
    fluxes: Mapping[str, float] | pd.Series | None = None,
    projected_flux_column: str = "projected_flux",
    split_columns: Sequence[str] = ("normalized_penalty_weight", "penalty_contribution"),
) -> pd.DataFrame:
    """Return a table indexed by proxy reactions for dashboard interpretation."""
    if table.empty:
        return table
    flux_series = None if fluxes is None else pd.Series(fluxes, dtype=float)
    rows = []
    row_names = []
    for source_reaction_id, row in table.iterrows():
        proxies = expand_reaction_to_proxy_reactions(model, str(source_reaction_id))
        divisor = float(max(1, len(proxies)))
        for proxy in proxies:
            next_row = row.copy()
            next_row["source_reaction_id"] = str(source_reaction_id)
            if (
                flux_series is not None
                and projected_flux_column in next_row.index
                and proxy.reaction_id in flux_series.index
            ):
                next_row[projected_flux_column] = float(flux_series[proxy.reaction_id])
            for column in split_columns:
                if column in next_row.index:
                    next_row[column] = float(next_row[column]) / divisor
            rows.append(next_row)
            row_names.append(proxy.reaction_id)
    if not rows:
        return table
    expanded = pd.DataFrame(rows)
    expanded.index = pd.Index(row_names, name=table.index.name)
    return expanded
