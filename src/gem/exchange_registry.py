"""Exchange/source/sink candidate registry for genome-scale metabolic models.

The registry is intentionally independent from RNA activation.  It only
describes which metabolites could plausibly receive source/sink slack later,
with transparent priority and penalty factors.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import re

import cobra
import pandas as pd


REGISTRY_COLUMNS = [
    "metabolite_id",
    "metabolite_name",
    "compartment",
    "normalized_compartment",
    "formula",
    "charge",
    "candidate_type",
    "priority",
    "source_allowed",
    "sink_allowed",
    "base_penalty_factor",
    "source_penalty_factor",
    "sink_penalty_factor",
    "nutrient_candidate",
    "secretion_candidate",
    "currency_or_cofactor",
    "supply_class",
    "topology_role",
    "source_policy",
    "artificial_or_pool_metabolite",
    "aggregate_or_pool_gateway",
    "downstream_gateway_risk",
    "artificial_gateway_reaction_ids",
    "pool_gateway_reaction_ids",
    "pool_gateway_metabolite_ids",
    "metabolite_group_id",
    "metabolite_group_name",
    "metabolite_group_source",
    "existing_exchange_reaction_ids",
    "transport_reaction_ids",
    "reason",
]


_COMPARTMENT_ALIASES = {
    "e": "extracellular",
    "extracellular": "extracellular",
    "extracellular space": "extracellular",
    "boundary": "boundary",
    "biofluid": "boundary",
    "blood": "boundary",
    "medium": "boundary",
    "lumen": "boundary",
    "c": "cytosol",
    "cytosol": "cytosol",
    "cytoplasm": "cytosol",
    "m": "mitochondria",
    "mitochondria": "mitochondria",
    "mitochondrion": "mitochondria",
    "x": "peroxisome",
    "peroxisome": "peroxisome",
    "l": "lysosome",
    "lysosome": "lysosome",
    "r": "endoplasmic reticulum",
    "er": "endoplasmic reticulum",
    "endoplasmic reticulum": "endoplasmic reticulum",
    "g": "Golgi",
    "golgi": "Golgi",
    "n": "nucleus",
    "nucleus": "nucleus",
}
_EXTRACELLULAR_COMPARTMENTS = {"extracellular", "boundary"}
_BOUNDARY_REACTION_PATTERNS = (
    "EX_",
    "DM_",
    "SK_",
    "SINK",
    "SOURCE",
    "EXCHANGE",
    "UPTAKE",
    "SECRETION",
    "DEMAND",
)
ARTIFICIAL_EXCHANGE_EXCLUDE = "exclude"
ARTIFICIAL_EXCHANGE_PENALIZE = "penalize"
ARTIFICIAL_EXCHANGE_ALLOW = "allow"
ARTIFICIAL_EXCHANGE_POLICIES = frozenset(
    {
        ARTIFICIAL_EXCHANGE_EXCLUDE,
        ARTIFICIAL_EXCHANGE_PENALIZE,
        ARTIFICIAL_EXCHANGE_ALLOW,
    }
)


@dataclass(frozen=True)
class ExchangeCandidateConfig:
    """Configuration for exchange/source/sink candidate identification."""

    priority_penalties: Mapping[str, float] = field(
        default_factory=lambda: {
            "P1": 1.0,
            "P2": 2.0,
            "P3": 5.0,
            "P4": 20.0,
            "P5": 1000.0,
        }
    )
    nutrient_source_modifier: float = 0.5
    secretion_sink_modifier: float = 0.5
    include_internal_emergency: bool = False
    diagnostic_currency_penalty: float = 1000.0
    nutrient_patterns: Sequence[str] = field(default_factory=tuple)
    secretion_patterns: Sequence[str] = field(default_factory=tuple)
    currency_patterns: Sequence[str] = field(default_factory=tuple)
    artificial_patterns: Sequence[str] = field(default_factory=tuple)
    artificial_exchange_policy: str = ARTIFICIAL_EXCHANGE_EXCLUDE
    artificial_penalized_priority: str = "P4"
    artificial_penalty_factor: float = 100.0

    def __post_init__(self) -> None:
        policy = str(self.artificial_exchange_policy).lower()
        if policy not in ARTIFICIAL_EXCHANGE_POLICIES:
            raise ValueError(
                "artificial_exchange_policy must be one of "
                f"{', '.join(sorted(ARTIFICIAL_EXCHANGE_POLICIES))}."
            )
        if float(self.artificial_penalty_factor) < 1.0:
            raise ValueError("artificial_penalty_factor must be >= 1.")


@dataclass
class _CandidateRecord:
    metabolite_id: str
    metabolite_name: str
    compartment: str
    normalized_compartment: str
    formula: str | None
    charge: float | None
    candidate_type: str
    priority: str
    source_allowed: bool
    sink_allowed: bool
    base_penalty_factor: float
    source_penalty_factor: float
    sink_penalty_factor: float
    nutrient_candidate: bool
    secretion_candidate: bool
    currency_or_cofactor: bool
    supply_class: str
    topology_role: str
    source_policy: str
    artificial_or_pool_metabolite: bool
    aggregate_or_pool_gateway: bool
    downstream_gateway_risk: str
    artificial_gateway_reaction_ids: tuple[str, ...]
    pool_gateway_reaction_ids: tuple[str, ...]
    pool_gateway_metabolite_ids: tuple[str, ...]
    metabolite_group_id: str
    metabolite_group_name: str
    metabolite_group_source: str
    existing_exchange_reaction_ids: tuple[str, ...]
    transport_reaction_ids: tuple[str, ...]
    reason: str


def load_model_for_exchange_registry(model_or_path: cobra.Model | str | Path) -> cobra.Model:
    """Return a COBRA model for registry construction."""
    if isinstance(model_or_path, cobra.Model):
        return model_or_path
    # Import lazily: ``forward`` exposes projection helpers that import medium
    # evidence modules, which in turn depend on this registry. Keeping model
    # I/O out of module initialization prevents an import-order cycle.
    from forward.io import load_model

    return load_model(model_or_path)


def build_exchange_metabolite_registry(
    model_or_path: cobra.Model | str | Path,
    *,
    metabolite_table: pd.DataFrame | str | Path | None = None,
    config: ExchangeCandidateConfig | None = None,
) -> pd.DataFrame:
    """Build a source/sink candidate registry from a Human-GEM-like model.

    The output contains one row per candidate metabolite.  P1-P3 rows are the
    default usable candidate set; P5 rows are retained as forbidden diagnostics.
    """
    model = load_model_for_exchange_registry(model_or_path)
    config = config or ExchangeCandidateConfig()
    table_records = _metabolite_table_records(metabolite_table)
    compartment_lookup = _normalized_compartment_lookup(model)
    exchange_map = _existing_exchange_reactions(model)
    transport_map = _transport_supported_extracellular_metabolites(
        model,
        compartment_lookup=compartment_lookup,
    )

    candidates: dict[str, _CandidateRecord] = {}
    for metabolite_id, reaction_ids in exchange_map.items():
        metabolite = model.metabolites.get_by_id(metabolite_id)
        candidates[metabolite_id] = _make_record(
            metabolite,
            table_records=table_records,
            compartment_lookup=compartment_lookup,
            candidate_type="existing_exchange",
            priority="P1",
            source_allowed=True,
            sink_allowed=True,
            base_penalty_factor=_priority_penalty(config, "P1"),
            existing_exchange_reaction_ids=reaction_ids,
            transport_reaction_ids=transport_map.get(metabolite_id, ()),
            reason="Metabolite already has an exchange/boundary reaction in Human-GEM",
        )

    for metabolite_id, reaction_ids in transport_map.items():
        if metabolite_id in candidates:
            continue
        metabolite = model.metabolites.get_by_id(metabolite_id)
        candidates[metabolite_id] = _make_record(
            metabolite,
            table_records=table_records,
            compartment_lookup=compartment_lookup,
            candidate_type="extracellular_transport_supported",
            priority="P2",
            source_allowed=True,
            sink_allowed=True,
            base_penalty_factor=_priority_penalty(config, "P2"),
            existing_exchange_reaction_ids=(),
            transport_reaction_ids=reaction_ids,
            reason="Extracellular metabolite is connected to at least one transport reaction",
        )

    for metabolite in model.metabolites:
        metabolite_id = str(metabolite.id)
        if metabolite_id in candidates:
            continue
        normalized_compartment = compartment_lookup.get(metabolite_id, "")
        if normalized_compartment not in _EXTRACELLULAR_COMPARTMENTS:
            continue
        candidates[metabolite_id] = _make_record(
            metabolite,
            table_records=table_records,
            compartment_lookup=compartment_lookup,
            candidate_type="extracellular_no_exchange",
            priority="P3",
            source_allowed=True,
            sink_allowed=True,
            base_penalty_factor=_priority_penalty(config, "P3"),
            existing_exchange_reaction_ids=(),
            transport_reaction_ids=(),
            reason="Metabolite is extracellular but has no explicit exchange or transport-supported boundary",
        )

    if config.include_internal_emergency:
        for metabolite in model.metabolites:
            metabolite_id = str(metabolite.id)
            if metabolite_id in candidates:
                continue
            candidates[metabolite_id] = _make_record(
                metabolite,
                table_records=table_records,
                compartment_lookup=compartment_lookup,
                candidate_type="internal_emergency_disabled",
                priority="P4",
                source_allowed=False,
                sink_allowed=False,
                base_penalty_factor=_priority_penalty(config, "P4"),
                existing_exchange_reaction_ids=(),
                transport_reaction_ids=(),
                reason="Internal metabolite kept only as a disabled emergency/debug candidate",
            )

    rows = [
        _apply_pool_gateway_flags(
            _apply_biochemical_flags(record, config=config),
            model=model,
            config=config,
        ).__dict__
        for record in candidates.values()
    ]
    if not rows:
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    registry = _annotate_metabolite_groups(pd.DataFrame(rows), model)
    registry = registry.loc[:, REGISTRY_COLUMNS]
    registry = registry.sort_values(
        ["priority", "candidate_type", "metabolite_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    return registry


def export_exchange_metabolite_registry(
    model_or_path: cobra.Model | str | Path,
    output_path: str | Path,
    *,
    metabolite_table: pd.DataFrame | str | Path | None = None,
    config: ExchangeCandidateConfig | None = None,
) -> pd.DataFrame:
    """Build and write the exchange metabolite registry as CSV/TSV."""
    registry = build_exchange_metabolite_registry(
        model_or_path,
        metabolite_table=metabolite_table,
        config=config,
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    separator = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    registry.to_csv(path, sep=separator, index=False)
    return registry


def _metabolite_table_records(
    metabolite_table: pd.DataFrame | str | Path | None,
) -> dict[str, Mapping[str, object]]:
    if metabolite_table is None:
        return {}
    table = (
        pd.read_csv(metabolite_table, sep=None, engine="python")
        if isinstance(metabolite_table, str | Path)
        else metabolite_table.copy()
    )
    if table.empty:
        return {}
    id_column = _first_existing_column(
        table,
        ("metabolite_id", "id", "metabolite", "metabolites", "mets", "met_id"),
    )
    if id_column is None:
        return {}
    records: dict[str, Mapping[str, object]] = {}
    for row in table.to_dict(orient="records"):
        metabolite_id = row.get(id_column)
        if pd.isna(metabolite_id):
            continue
        records[str(metabolite_id)] = row
    return records


def _first_existing_column(table: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    normalized = {str(column).strip().lower(): column for column in table.columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return str(normalized[candidate.lower()])
    return None


def _normalized_compartment_lookup(model: cobra.Model) -> dict[str, str]:
    compartment_names = {
        str(compartment_id): str(name)
        for compartment_id, name in getattr(model, "compartments", {}).items()
    }
    return {
        str(metabolite.id): normalize_compartment_label(
            getattr(metabolite, "compartment", None),
            compartment_names=compartment_names,
        )
        for metabolite in model.metabolites
    }


def normalize_compartment_label(
    compartment: str | None,
    *,
    compartment_names: Mapping[str, str] | None = None,
) -> str:
    """Normalize common GEM compartment IDs/names to stable labels."""
    if compartment is None:
        return ""
    raw = str(compartment).strip()
    name = str((compartment_names or {}).get(raw, "")).strip()
    labels = [raw, name]
    for label in labels:
        normalized = label.lower().replace("[", "").replace("]", "").replace("_", " ")
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if normalized in _COMPARTMENT_ALIASES:
            return _COMPARTMENT_ALIASES[normalized]
    return raw


def _existing_exchange_reactions(model: cobra.Model) -> dict[str, tuple[str, ...]]:
    reaction_ids_by_metabolite: dict[str, list[str]] = {}
    cobra_exchange_ids = set()
    try:
        cobra_exchange_ids = {str(reaction.id) for reaction in model.exchanges}
    except Exception:
        cobra_exchange_ids = set()

    for reaction in model.reactions:
        metabolites = list(reaction.metabolites)
        if len(metabolites) != 1:
            continue
        if str(reaction.id) not in cobra_exchange_ids and not _is_boundary_like_reaction(reaction):
            continue
        metabolite_id = str(metabolites[0].id)
        reaction_ids_by_metabolite.setdefault(metabolite_id, []).append(str(reaction.id))
    return {
        metabolite_id: tuple(sorted(reaction_ids))
        for metabolite_id, reaction_ids in reaction_ids_by_metabolite.items()
    }


def _is_boundary_like_reaction(reaction) -> bool:
    text = f"{reaction.id} {getattr(reaction, 'name', '')}".upper()
    return any(pattern in text for pattern in _BOUNDARY_REACTION_PATTERNS)


def _transport_supported_extracellular_metabolites(
    model: cobra.Model,
    *,
    compartment_lookup: Mapping[str, str],
) -> dict[str, tuple[str, ...]]:
    transport_reactions_by_metabolite: dict[str, list[str]] = {}
    for reaction in model.reactions:
        metabolites = list(reaction.metabolites)
        if len(metabolites) < 2:
            continue
        compartments = {
            compartment_lookup.get(str(metabolite.id), "")
            for metabolite in metabolites
        }
        if len(compartments) < 2:
            continue
        for metabolite in metabolites:
            metabolite_id = str(metabolite.id)
            if compartment_lookup.get(metabolite_id, "") in _EXTRACELLULAR_COMPARTMENTS:
                transport_reactions_by_metabolite.setdefault(metabolite_id, []).append(
                    str(reaction.id)
                )
    return {
        metabolite_id: tuple(sorted(set(reaction_ids)))
        for metabolite_id, reaction_ids in transport_reactions_by_metabolite.items()
    }


def _make_record(
    metabolite,
    *,
    table_records: Mapping[str, Mapping[str, object]],
    compartment_lookup: Mapping[str, str],
    candidate_type: str,
    priority: str,
    source_allowed: bool,
    sink_allowed: bool,
    base_penalty_factor: float,
    existing_exchange_reaction_ids: Sequence[str],
    transport_reaction_ids: Sequence[str],
    reason: str,
) -> _CandidateRecord:
    metabolite_id = str(metabolite.id)
    table_record = table_records.get(metabolite_id, {})
    name = _metadata_value(table_record, ("metabolite_name", "name", "description"))
    formula = _metadata_value(table_record, ("formula", "met_formula", "chemical_formula"))
    charge = _metadata_value(table_record, ("charge", "met_charge"))
    compartment = _metadata_value(table_record, ("compartment", "compartment_id"))
    return _CandidateRecord(
        metabolite_id=metabolite_id,
        metabolite_name=str(name or getattr(metabolite, "name", "") or metabolite_id),
        compartment=str(compartment or getattr(metabolite, "compartment", "") or ""),
        normalized_compartment=compartment_lookup.get(metabolite_id, ""),
        formula=str(formula or getattr(metabolite, "formula", "") or "") or None,
        charge=_as_optional_float(charge if charge not in (None, "") else getattr(metabolite, "charge", None)),
        candidate_type=candidate_type,
        priority=priority,
        source_allowed=bool(source_allowed),
        sink_allowed=bool(sink_allowed),
        base_penalty_factor=float(base_penalty_factor),
        source_penalty_factor=float(base_penalty_factor),
        sink_penalty_factor=float(base_penalty_factor),
        nutrient_candidate=False,
        secretion_candidate=False,
        currency_or_cofactor=False,
        supply_class="ordinary_metabolite",
        topology_role="normal",
        source_policy="allowed" if source_allowed else "forbidden",
        artificial_or_pool_metabolite=False,
        aggregate_or_pool_gateway=False,
        downstream_gateway_risk="none",
        artificial_gateway_reaction_ids=(),
        pool_gateway_reaction_ids=(),
        pool_gateway_metabolite_ids=(),
        metabolite_group_id="default",
        metabolite_group_name="Default / ungrouped",
        metabolite_group_source="none",
        existing_exchange_reaction_ids=tuple(existing_exchange_reaction_ids),
        transport_reaction_ids=tuple(transport_reaction_ids),
        reason=reason,
    )


def _metadata_value(record: Mapping[str, object], candidates: Sequence[str]) -> object | None:
    normalized = {str(key).strip().lower(): value for key, value in record.items()}
    for candidate in candidates:
        value = normalized.get(candidate.lower())
        if value is not None and not pd.isna(value):
            return value
    return None


def _as_optional_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _apply_biochemical_flags(
    record: _CandidateRecord,
    *,
    config: ExchangeCandidateConfig,
) -> _CandidateRecord:
    text = _candidate_text(record)
    nutrient = _matches_any(text, (*_default_nutrient_patterns(), *config.nutrient_patterns))
    secretion = _matches_any(text, (*_default_secretion_patterns(), *config.secretion_patterns))
    currency = _matches_any(text, (*_default_currency_patterns(), *config.currency_patterns))
    environmental_currency = _matches_any(
        text,
        _default_environmental_currency_patterns(),
    )
    generic_formula = _has_generic_formula_placeholder(record.formula)
    artificial = generic_formula or _matches_any(
        text,
        (*_default_artificial_patterns(), *config.artificial_patterns),
    )

    record.nutrient_candidate = nutrient
    record.secretion_candidate = secretion
    record.currency_or_cofactor = currency
    record.supply_class = "ordinary_nutrient" if nutrient else "ordinary_metabolite"
    record.topology_role = "normal"
    record.source_policy = "allowed" if record.source_allowed else "forbidden"
    record.artificial_or_pool_metabolite = artificial

    if artificial:
        policy = str(config.artificial_exchange_policy).lower()
        if policy == ARTIFICIAL_EXCHANGE_EXCLUDE:
            record.candidate_type = "artificial_or_pool_metabolite"
            record.priority = "P5"
            record.source_allowed = False
            record.sink_allowed = False
            record.supply_class = "artificial_pool"
            record.topology_role = "excluded_artificial"
            record.source_policy = "forbidden"
            record.base_penalty_factor = float(config.diagnostic_currency_penalty)
            record.source_penalty_factor = float(config.diagnostic_currency_penalty)
            record.sink_penalty_factor = float(config.diagnostic_currency_penalty)
            record.reason = (
                f"{_artificial_reason_prefix(generic_formula)}; free exchange would "
                "shortcut model structure and can unlock many metabolites "
                "non-biologically"
            )
            return record
        if policy == ARTIFICIAL_EXCHANGE_PENALIZE:
            record.supply_class = "artificial_pool"
            record.topology_role = "excluded_artificial"
            record.source_policy = "penalized"
            record.priority = str(config.artificial_penalized_priority)
            penalty = max(
                float(record.base_penalty_factor),
                float(config.artificial_penalty_factor),
            )
            record.base_penalty_factor = penalty
            record.source_penalty_factor = max(float(record.source_penalty_factor), penalty)
            record.sink_penalty_factor = max(float(record.sink_penalty_factor), penalty)
            record.reason = (
                f"{record.reason}; {_artificial_reason_prefix(generic_formula).lower()} "
                f"kept with strong penalty by policy={policy}"
            )
        else:
            record.supply_class = "artificial_pool"
            record.topology_role = "excluded_artificial"
            record.source_policy = "allowed"
            record.reason = (
                f"{record.reason}; {_artificial_reason_prefix(generic_formula).lower()} "
                f"kept by policy={policy}"
            )

    if currency and environmental_currency:
        record.candidate_type = "environmental_currency"
        record.supply_class = "environmental_currency"
        record.topology_role = "high_degree_environmental"
        record.source_policy = "allowed" if record.source_allowed else "forbidden"
        record.reason = (
            f"{record.reason}; environmental currency must be supplied through "
            "the medium when the GEM cannot produce it"
        )
    elif currency:
        record.candidate_type = "currency_or_cofactor"
        record.priority = "P5"
        record.source_allowed = False
        record.sink_allowed = False
        record.supply_class = "catalytic_carrier"
        record.topology_role = "catalytic_token"
        record.source_policy = "forbidden"
        record.base_penalty_factor = float(config.diagnostic_currency_penalty)
        record.source_penalty_factor = float(config.diagnostic_currency_penalty)
        record.sink_penalty_factor = float(config.diagnostic_currency_penalty)
        record.reason = (
            "Currency/cofactor metabolite; free exchange would create artificial "
            "energy/redox balancing"
        )
        return record

    source_modifier = config.nutrient_source_modifier if nutrient else 1.0
    sink_modifier = config.secretion_sink_modifier if secretion else 1.0
    record.source_penalty_factor = float(record.base_penalty_factor * source_modifier)
    record.sink_penalty_factor = float(record.base_penalty_factor * sink_modifier)
    return record


def _apply_pool_gateway_flags(
    record: _CandidateRecord,
    *,
    model: cobra.Model,
    config: ExchangeCandidateConfig,
) -> _CandidateRecord:
    """Flag aggregate carriers that can release artificial/pool metabolites.

    Direct pool metabolites are handled in ``_apply_biochemical_flags``.  This
    pass catches ordinary-looking exchange metabolites such as chylomicron, HDL,
    and LDL that are biologically real but act as broad gateways into GEM pool
    species.  Under the default policy they are excluded as exchange candidates,
    so downstream individual extracellular metabolites can be opened instead.
    """

    if record.currency_or_cofactor:
        return record
    if record.artificial_or_pool_metabolite and _matches_any(
        _candidate_text(record),
        (*_default_artificial_patterns(), *config.artificial_patterns),
    ):
        return record
    gateway_reactions, gateway_metabolites = _pool_gateway_targets(
        model,
        record.metabolite_id,
    )
    aggregate_carrier = _matches_any(
        _candidate_text(record),
        _default_aggregate_carrier_patterns(),
    )
    if not gateway_reactions and not aggregate_carrier:
        return record

    record.pool_gateway_reaction_ids = tuple(sorted(gateway_reactions))
    record.pool_gateway_metabolite_ids = tuple(sorted(gateway_metabolites))
    record.artificial_gateway_reaction_ids = tuple(sorted(gateway_reactions))
    policy = str(config.artificial_exchange_policy).lower()
    gateway_summary = _pool_gateway_reason_fragment(
        aggregate_carrier=aggregate_carrier,
        reaction_ids=record.pool_gateway_reaction_ids,
        metabolite_ids=record.pool_gateway_metabolite_ids,
    )
    if gateway_reactions and not aggregate_carrier:
        # The extracellular molecule can be biologically legitimate even when a
        # neighboring gene-free model reaction expands it into an aggregate
        # pool. Keep the molecule eligible and remove only that shortcut from
        # structural topology.
        record.downstream_gateway_risk = "high"
        record.reason = (
            f"{record.reason}; {gateway_summary}; the metabolite remains "
            "exchange-eligible while the artificial gateway transition is "
            "excluded from structural propagation"
        )
        return record

    record.aggregate_or_pool_gateway = True
    record.downstream_gateway_risk = "high"
    if policy == ARTIFICIAL_EXCHANGE_EXCLUDE:
        record.candidate_type = "aggregate_or_pool_gateway"
        record.priority = "P5"
        record.source_allowed = False
        record.sink_allowed = False
        record.supply_class = "artificial_pool"
        record.topology_role = "excluded_artificial"
        record.source_policy = "forbidden"
        record.base_penalty_factor = float(config.diagnostic_currency_penalty)
        record.source_penalty_factor = float(config.diagnostic_currency_penalty)
        record.sink_penalty_factor = float(config.diagnostic_currency_penalty)
        record.reason = (
            f"{gateway_summary}; disabled by policy={policy}. Use individual "
            "downstream extracellular metabolite candidates instead."
        )
        return record
    if policy == ARTIFICIAL_EXCHANGE_PENALIZE:
        record.supply_class = "artificial_pool"
        record.topology_role = "excluded_artificial"
        record.source_policy = "penalized"
        record.priority = str(config.artificial_penalized_priority)
        penalty = max(
            float(record.base_penalty_factor),
            float(config.artificial_penalty_factor),
        )
        record.base_penalty_factor = penalty
        record.source_penalty_factor = max(float(record.source_penalty_factor), penalty)
        record.sink_penalty_factor = max(float(record.sink_penalty_factor), penalty)
        record.reason = (
            f"{record.reason}; {gateway_summary}; kept with strong penalty "
            f"by policy={policy}"
        )
        return record
    record.supply_class = "artificial_pool"
    record.topology_role = "excluded_artificial"
    record.source_policy = "allowed"
    record.reason = f"{record.reason}; {gateway_summary}; kept by policy={policy}"
    return record


def _pool_gateway_targets(
    model: cobra.Model,
    metabolite_id: str,
) -> tuple[set[str], set[str]]:
    if metabolite_id not in model.metabolites:
        return set(), set()
    metabolite = model.metabolites.get_by_id(metabolite_id)
    reaction_ids: set[str] = set()
    gateway_metabolite_ids: set[str] = set()
    for reaction in metabolite.reactions:
        if _reaction_has_gene_rule(reaction):
            continue
        if len(reaction.metabolites) < 2:
            continue
        coefficient = float(reaction.metabolites[metabolite])
        produced: list[cobra.Metabolite] = []
        if coefficient < 0.0 and float(reaction.upper_bound) > 1e-12:
            produced = [
                other
                for other, other_coefficient in reaction.metabolites.items()
                if float(other_coefficient) > 0.0
            ]
        elif coefficient > 0.0 and float(reaction.lower_bound) < -1e-12:
            produced = [
                other
                for other, other_coefficient in reaction.metabolites.items()
                if float(other_coefficient) < 0.0
            ]
        for product in produced:
            if str(product.id) == metabolite_id:
                continue
            if _is_pool_like_metabolite(product):
                reaction_ids.add(str(reaction.id))
                gateway_metabolite_ids.add(str(product.id))
    return reaction_ids, gateway_metabolite_ids


def _reaction_has_gene_rule(reaction: cobra.Reaction) -> bool:
    return bool(str(getattr(reaction, "gene_reaction_rule", "") or "").strip())


def _is_pool_like_metabolite(metabolite: cobra.Metabolite) -> bool:
    text = f"{metabolite.id} {getattr(metabolite, 'name', '')}"
    return _has_generic_formula_placeholder(getattr(metabolite, "formula", None)) or _matches_any(
        text,
        _default_artificial_patterns(),
    )


def _has_generic_formula_placeholder(formula: object | None) -> bool:
    if formula is None or pd.isna(formula):
        return False
    text = str(formula).strip()
    if not text:
        return False
    return bool(re.search(r"[RX]", text))


def _artificial_reason_prefix(generic_formula: bool) -> str:
    if generic_formula:
        return "Generic R/X-placeholder metabolite"
    return "Artificial/pool metabolite"


def _pool_gateway_reason_fragment(
    *,
    aggregate_carrier: bool,
    reaction_ids: Sequence[str],
    metabolite_ids: Sequence[str],
) -> str:
    parts = []
    if aggregate_carrier:
        parts.append("aggregate carrier exchange")
    if reaction_ids:
        parts.append(
            "releases pool/artificial metabolites through "
            f"{','.join(reaction_ids)}"
        )
    if metabolite_ids:
        parts.append(f"pool_targets={','.join(metabolite_ids)}")
    return "; ".join(parts) if parts else "aggregate/pool gateway exchange"


def _candidate_text(record: _CandidateRecord) -> str:
    return f"{record.metabolite_id} {record.metabolite_name}".lower()


def _matches_any(text: str, patterns: Iterable[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _priority_penalty(config: ExchangeCandidateConfig, priority: str) -> float:
    return float(config.priority_penalties.get(priority, 1.0))


def _annotate_metabolite_groups(registry: pd.DataFrame, model: cobra.Model) -> pd.DataFrame:
    """Attach lightweight biological group labels used by dynamic trace scoring.

    These groups are intentionally conservative and optional.  The default group
    never receives a structural trace bonus.  Non-default groups capture broad
    metabolite families already encoded in the GEM, including aggregate
    lipoprotein/pool gateways that are real but less specific than ordinary
    exchange metabolites.
    """

    if registry.empty:
        registry = registry.copy()
        registry["metabolite_group_id"] = []
        registry["metabolite_group_name"] = []
        registry["metabolite_group_source"] = []
        return registry
    annotated = registry.copy()
    group_rows: list[tuple[str, str, str]] = []
    for row in annotated.to_dict(orient="records"):
        metabolite_id = str(row.get("metabolite_id", ""))
        group_id, group_name, group_source = _infer_metabolite_group_from_text(
            f"{row.get('metabolite_id', '')} {row.get('metabolite_name', '')}"
        )
        if group_id == "default":
            group_id, group_name, group_source = _infer_metabolite_group_from_neighbors(
                model,
                metabolite_id,
            )
        group_rows.append((group_id, group_name, group_source))
    annotated["metabolite_group_id"] = [group_id for group_id, _name, _source in group_rows]
    annotated["metabolite_group_name"] = [name for _group_id, name, _source in group_rows]
    annotated["metabolite_group_source"] = [
        source for _group_id, _name, source in group_rows
    ]
    return annotated


def _infer_metabolite_group_from_neighbors(
    model: cobra.Model,
    metabolite_id: str,
) -> tuple[str, str, str]:
    if metabolite_id not in model.metabolites:
        return _default_metabolite_group()
    metabolite = model.metabolites.get_by_id(metabolite_id)
    for reaction in sorted(metabolite.reactions, key=lambda item: str(item.id)):
        if len(reaction.metabolites) < 2:
            continue
        reaction_text = " ".join(
            [
                str(reaction.id),
                str(getattr(reaction, "name", "")),
                str(getattr(reaction, "subsystem", "")),
                *[
                    f"{other.id} {getattr(other, 'name', '')}"
                    for other in reaction.metabolites
                ],
            ]
        )
        group_id, group_name, _group_source = _infer_metabolite_group_from_text(
            reaction_text
        )
        if group_id != "default":
            return group_id, group_name, f"neighbor_reaction:{reaction.id}"
        if _matches_any(reaction_text.lower(), _default_artificial_patterns()):
            return (
                "aggregate_pool_gateway",
                "Aggregate pool gateway",
                f"neighbor_reaction:{reaction.id}",
            )
    return _default_metabolite_group()


def _infer_metabolite_group_from_text(text: str) -> tuple[str, str, str]:
    normalized = str(text).lower()
    for group_id, group_name, patterns in _metabolite_group_patterns():
        if _matches_any(normalized, patterns):
            return group_id, group_name, "name_pattern"
    return _default_metabolite_group()


def _default_metabolite_group() -> tuple[str, str, str]:
    return "default", "Default / ungrouped", "none"


def _default_aggregate_carrier_patterns() -> tuple[str, ...]:
    return (
        r"\bchylomicron\b",
        r"\bhdl\b",
        r"\bldl\b",
        r"\bvldl\b",
        r"\blipoprotein\b",
        r"\bremnant\b",
    )


def _metabolite_group_patterns() -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    amino_acids = (
        "alanine",
        "arginine",
        "asparagine",
        "aspartate",
        "cysteine",
        "glutamate",
        "glutamine",
        "glycine",
        "histidine",
        "isoleucine",
        "leucine",
        "lysine",
        "methionine",
        "phenylalanine",
        "proline",
        "serine",
        "threonine",
        "tryptophan",
        "tyrosine",
        "valine",
    )
    return (
        (
            "lipoprotein_lipid_carrier",
            "Lipoprotein / cholesterol-ester carrier",
            (
                r"\bchylomicron\b",
                r"\bhdl\b",
                r"\bldl\b",
                r"\bvldl\b",
                r"\blipoprotein\b",
                r"\bcholesterol[- ]ester\b",
                r"\btag[- ]chylomicron\b",
            ),
        ),
        (
            "folate_one_carbon",
            "Folate / one-carbon cofactors",
            (
                r"\bfolate\b",
                r"\bthf\b",
                r"\btetrahydrofolate\b",
                r"\bmethyl[- ]thf\b",
                r"\bglutamyl[- ]folate\b",
            ),
        ),
        (
            "retinoid_carotenoid",
            "Retinoid / carotenoid",
            (
                r"\bretinol\b",
                r"\bretinoate\b",
                r"\bretinal\b",
                r"\bretinoid\b",
                r"\bcarotene\b",
            ),
        ),
        (
            "carnitine_acylcarnitine",
            "Carnitine / acylcarnitine",
            (r"\bcarnitine\b", r"\bacyl[- ]carnitine\b"),
        ),
        (
            "biopterin_pteridine",
            "Biopterin / pteridine",
            (r"\bbiopterin\b", r"\bpterin\b"),
        ),
        (
            "ascorbate_antioxidant",
            "Ascorbate / antioxidant",
            (r"\bascorbate\b", r"\bvitamin c\b", r"\bdehydroascorbate\b"),
        ),
        (
            "iodine_halide",
            "Iodine / halide",
            (r"\biodide\b", r"\biodine\b"),
        ),
        (
            "fatty_acid_lipid",
            "Fatty acid / lipid",
            (
                r"\bfatty acid\b",
                r"\bpalmitate\b",
                r"\bstearate\b",
                r"\boleate\b",
                r"\blinoleate\b",
                r"\blipid\b",
            ),
        ),
        (
            "bile_acid",
            "Bile acid",
            (r"\bbile\b", r"\bcholate\b", r"\btaurocholate\b", r"\bglycocholate\b"),
        ),
        (
            "amino_acid",
            "Amino acid",
            tuple(rf"\b{name}\b" for name in amino_acids),
        ),
    )


def _default_nutrient_patterns() -> tuple[str, ...]:
    amino_acids = (
        "alanine",
        "arginine",
        "asparagine",
        "aspartate",
        "cysteine",
        "glutamate",
        "glutamine",
        "glycine",
        "histidine",
        "isoleucine",
        "leucine",
        "lysine",
        "methionine",
        "phenylalanine",
        "proline",
        "serine",
        "threonine",
        "tryptophan",
        "tyrosine",
        "valine",
    )
    amino_acid_ids = (
        "ala",
        "arg",
        "asn",
        "asp",
        "cys",
        "glu",
        "gln",
        "gly",
        "his",
        "ile",
        "leu",
        "lys",
        "met",
        "phe",
        "pro",
        "ser",
        "thr",
        "trp",
        "tyr",
        "val",
    )
    return (
        r"\bglucose\b",
        r"\bglc(?:__d)?(?:_|$)",
        r"\bglutamine\b",
        r"\bgln(?:__l)?(?:_|$)",
        r"\boxygen\b",
        r"\bo2(?:_|$)",
        r"\bfatty acid\b",
        r"\bpalmitate\b",
        r"\boleate\b",
        r"\blinoleate\b",
        r"\bvitamin\b",
        r"\bthiamine\b",
        r"\briboflavin\b",
        r"\bniacin\b",
        r"\bfolate\b",
        r"\bbiotin\b",
        r"\bcobalamin\b",
        r"\bnucleoside\b",
        r"\badenine\b",
        r"\bguanine\b",
        r"\bcytidine\b",
        r"\buridine\b",
        r"\bsodium\b",
        r"\bpotassium\b",
        r"\bcalcium\b",
        r"\bmagnesium\b",
        r"\bchloride\b",
        r"\bsulfate\b",
        *(rf"\b{name}\b" for name in amino_acids),
        *(rf"\b{met_id}(?:__l|__d)?(?:_|$)" for met_id in amino_acid_ids),
    )


def _default_secretion_patterns() -> tuple[str, ...]:
    return (
        r"\blactate\b",
        r"\blac(?:__l|__d)?(?:_|$)",
        r"\bpyruvate\b",
        r"\bpyr(?:_|$)",
        r"\balanine\b",
        r"\bala(?:__l|__d)?(?:_|$)",
        r"\bacetate\b",
        r"\bac(?:_|$)",
        r"\bcarbon dioxide\b",
        r"\bco2(?:_|$)",
        r"\bnh4(?:_|$)",
        r"\bammonia\b",
        r"\bammonium\b",
        r"\burea\b",
        r"\bbile\b",
        r"\bketone\b",
        r"\bcreatinine\b",
        r"\burate\b",
        r"\buric acid\b",
    )


def _default_currency_patterns() -> tuple[str, ...]:
    return (
        r"\batp(?:_|$)",
        r"\badp(?:_|$)",
        r"\bamp(?:_|$)",
        r"\bgtp(?:_|$)",
        r"\bgdp(?:_|$)",
        r"\bgmp(?:_|$)",
        r"\bnad(?:_|$)",
        r"\bnadh(?:_|$)",
        r"\bnadp(?:_|$)",
        r"\bnadph(?:_|$)",
        r"\bfad(?:_|$)",
        r"\bfadh2(?:_|$)",
        r"\bcoa(?:_|$)",
        r"\baccoa(?:_|$)",
        r"\bacetyl[- ]coa\b",
        r"\bh(?:_|$)",
        r"\bh2o(?:_|$)",
        r"\bwater\b",
        r"\bphosphate\b",
        r"\bpi(?:_|$)",
        r"\bppi(?:_|$)",
        r"\bpyrophosphate\b",
        r"\bubiquinone\b",
        r"\bubiquinol\b",
        r"\bglutathione\b",
        r"\bgth(?:rd|ox)?(?:_|$)",
    )


def _default_environmental_currency_patterns() -> tuple[str, ...]:
    """Currency-like compounds that remain genuine environmental obligations.

    Inorganic phosphate is high-degree in metabolic graphs, but unlike ATP,
    NAD(H), or CoA it is a normal medium constituent and can be a required net
    uptake. Treating it as an always-available catalytic token hides genuine
    source requirements.
    """

    return (
        r"\binorganic phosphate\b",
        r"\borthophosphate\b",
        r"\bphosphate\b",
        r"\bpi(?:_|$)",
    )


def _default_artificial_patterns() -> tuple[str, ...]:
    """Names treated as unsafe generic exchange candidates.

    These patterns are deliberately conservative and documented in
    ``docs/exchange_filters.md``. They catch metabolite families that often
    carry formula placeholders (R/X) or represent aggregate carriers in
    Human-GEM. Free source/sink exchange on such rows can bypass the intended
    individual-metabolite structure.
    """

    return (
        # Explicit model shortcuts and artificial objective species.
        r"\bpool\b",
        r"\bpseudo\b",
        r"\bpseudometabolite\b",
        r"\bartificial\b",
        r"\bbiomass\b",
        # Generic lipid/glycosphingolipid families. Examples: GM2, GD2,
        # GQ1b, LacCer, VI3NeuAc-nLc6Cer, generic "glycolipid".
        r"\bganglioside\b",
        r"\bglycolipid\b",
        r"\bgloboside\b",
        r"\bgalactosylgloboside\b",
        r"\bceramide(?:sulfate)?\b",
        r"\blaccer\b",
        r"\bnlc\d*cer\b",
        r"\bgb\d*cer\b",
        r"\bgm\d*[a-z]?\b",
        r"\bgd\d*[a-z]?\b",
        r"\bgt\d*[a-z]?\b",
        r"\bgq\d*[a-z]?\b",
        r"\bgp\d*[a-z]?\b",
        r"\bG\d{5}\b",
        # Generic glycans / glycosaminoglycans / proteoglycans. Examples:
        # heparan sulfate proteoglycan, keratan sulfate, core 2 glycans.
        r"\bheparan sulfate\b",
        r"\bkeratan sulfate\b",
        r"\bchondroitin sulfate\b",
        r"\bdermatan sulfate\b",
        r"\bproteoglycan\b",
        r"\bsialyl\b",
        r"\bdisialyl\b",
        r"\bantigen\b",
        r"\bfuc(?:osyl)?\b",
        r"\bneuac\b",
        r"\bcore\s*\d+\b",
        # Protein-conjugate placeholders rather than specific metabolites.
        r"\[protein\]",
        r"\b\w*_prot\b",
        r"\banchored[- ]protein[- ]precursor\b",
        # Process/carrier-state labels. Examples: TAG-extraction, uptake pool,
        # chylomicron/HDL/LDL remnant.
        r"\bextraction\b",
        r"\buptake\b",
        r"\bremnant\b",
    )
