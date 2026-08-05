"""Merge context-ranked evidence and blacklist metadata into exchange registries."""

from __future__ import annotations

import ast
from collections.abc import Mapping
import math
from pathlib import Path

import pandas as pd

from .exchange_evidence import (
    EvidenceRankingContext,
    annotate_static_evidence_with_internal_producibility,
    rank_exchange_evidence,
    rank_exchange_evidence_v2,
)
from .paths import MEDIUMS_ROOT


EVIDENCE_V2_SCORE_METHOD = "evidence_v2"
LEGACY_SCORE_METHOD = "legacy"
CONTEXT_EXCHANGE_EVIDENCE_COLUMNS = (
    "model_metabolite_name",
    "hmdb_id",
    "chebi_id",
    "mapping_method",
    "mapping_confidence",
    "evidence_score_version",
    "source_prior_score",
    "source_priority_label",
    "sink_prior_score",
    "sink_priority_label",
    "source_probability",
    "source_evidence_confidence",
    "source_selection_prior",
    "sink_probability",
    "sink_evidence_confidence",
    "sink_selection_prior",
    "legacy_source_prior_score",
    "legacy_sink_prior_score",
    "source_prior_delta_v2_minus_legacy",
    "sink_prior_delta_v2_minus_legacy",
    "source_extracellular_availability_probability",
    "source_extracellular_availability_status",
    "source_cell_entry_probability",
    "source_cell_entry_status",
    "source_source_role_probability",
    "source_source_role_status",
    "source_model_representation_probability",
    "source_model_representation_status",
    "source_safety_probability",
    "source_safety_status",
    "source_evidence_summary",
    "sink_evidence_summary",
    "context_presence_score",
    "source_transport_score",
    "rank_reason",
    "metabolic_role_class",
    "is_cofactor_or_carrier",
    "is_intracellular_nucleotide",
    "is_vitamin_derived_cofactor",
    "is_importable_vitamin_precursor",
    "is_physiologic_circulating_folate",
    "is_prosthetic_group",
    "is_canonical_currency",
    "metabolic_role_evidence",
    "chebi_mapping_semantic_status",
    "chebi_name_similarity",
    "chebi_role_evidence_usable",
    "chebi_mapping_semantic_reason",
    "physiological_source_class",
    "is_small_peptide",
    "is_bile_acid_or_conjugate",
    "is_lipid_mediator_or_hormone",
    "is_lysophospholipid",
    "is_endogenous_metabolic_conjugate",
    "is_physiologic_electrolyte",
    "is_other_inorganic_ion",
    "is_nutrient_or_vitamin_source",
    "physiological_source_evidence",
    "direct_physiological_source_support",
    "direct_physiological_source_evidence",
    "is_polyglutamyl_folate",
    "is_acylcarnitine",
    "is_complex_lipid_cargo",
    "is_nonphysiological_amino_acid_stereoisomer",
    "source_gateway_risk_class",
    "source_gateway_risk_score",
    "source_gateway_risk_reason",
    "physiological_metabolite_status",
    "source_eligibility",
    "internal_producibility",
    "maximum_production_flux",
    "production_compartment",
    "production_reactions",
    "production_requires_artificial_gateway",
    "production_gene_supported",
    "gem_transport_route_exists",
    "source_gem_transport_route_exists",
    "sink_gem_transport_route_exists",
    "gene_supported_transport",
    "source_gene_supported_transport",
    "sink_gene_supported_transport",
    "passive_transport_plausible",
    "source_passive_transport_plausible",
    "sink_passive_transport_plausible",
    "passive_transport_evidence",
    "source_transport_evidence_class",
    "sink_transport_evidence_class",
    "is_drug_or_xenobiotic",
    "is_chebi_undesired_exogenous",
    "is_chebi_drug",
    "is_chebi_pharmaceutical",
    "is_chebi_xenobiotic",
    "is_chebi_toxin_or_poison",
    "is_chebi_pesticide",
    "is_chebi_pollutant_or_contaminant",
)


def exchange_evidence_static_path(
    gem_key: str,
    *,
    mediums_root: str | Path = MEDIUMS_ROOT,
) -> Path:
    """Return the canonical static evidence path for one GEM key."""

    normalized = str(gem_key or "").strip().lower()
    prefix = normalized.replace("-", "_")
    return (
        Path(mediums_root)
        / normalized
        / "exchange_evidence"
        / f"{prefix}_exchange_evidence_static.tsv"
    )


def exchange_blacklist_path(
    gem_key: str,
    *,
    mediums_root: str | Path = MEDIUMS_ROOT,
) -> Path:
    """Return the canonical user-editable exchange blacklist path."""

    normalized = str(gem_key or "").strip().lower()
    prefix = normalized.replace("-", "_")
    return (
        Path(mediums_root)
        / normalized
        / "exchange_evidence"
        / f"{prefix}_exchange_blacklist.tsv"
    )


def merge_context_exchange_priors(
    registry: pd.DataFrame,
    *,
    gem_key: str,
    organ: str,
    state: str,
    score_method: str = EVIDENCE_V2_SCORE_METHOD,
    static_path: str | Path | None = None,
    model=None,
    medium=None,
    solver: str = "glpk",
    progress_callback=None,
) -> tuple[pd.DataFrame, str]:
    """Merge context-ranked static evidence without rebuilding databases."""

    evidence_path = (
        Path(static_path)
        if static_path is not None
        else exchange_evidence_static_path(gem_key)
    )
    if not evidence_path.exists():
        return (
            registry.copy(),
            f"context prior disabled: static exchange evidence not found at {evidence_path}",
        )
    static = pd.read_csv(evidence_path, sep="\t", low_memory=False)
    static = _overlay_live_registry_annotations(static, registry)
    if model is not None:
        static = annotate_static_evidence_with_internal_producibility(
            model,
            static,
            medium=medium,
            solver=solver,
            progress_callback=progress_callback,
        )
    normalized_method = str(score_method or "").strip().lower()
    ranking_context = EvidenceRankingContext(organ=organ, state=state)
    if normalized_method == LEGACY_SCORE_METHOD:
        ranked = rank_exchange_evidence(static, context=ranking_context)
        ranked["evidence_score_version"] = "legacy_additive"
    else:
        normalized_method = EVIDENCE_V2_SCORE_METHOD
        ranked = rank_exchange_evidence_v2(static, context=ranking_context)

    key_columns = ("exchange_reaction_id", "model_metabolite_id")
    available_columns = [
        *key_columns,
        *(
            column
            for column in CONTEXT_EXCHANGE_EVIDENCE_COLUMNS
            if column in ranked.columns and column not in key_columns
        ),
    ]
    if not set(key_columns).issubset(ranked.columns):
        return (
            registry.copy(),
            f"context prior disabled: static exchange evidence at {evidence_path} lacks merge keys",
        )
    ranked_scores = ranked.loc[:, available_columns].drop_duplicates(
        list(key_columns),
        keep="first",
    )
    enriched = registry.copy()
    stale = (
        set(available_columns) - set(key_columns)
    ).intersection(enriched.columns)
    if stale:
        enriched = enriched.drop(columns=sorted(stale))
    enriched = enriched.drop(columns=["model_metabolite_id"], errors="ignore")
    enriched["exchange_reaction_id"] = enriched.apply(
        registry_exchange_reaction_id,
        axis=1,
    )
    enriched = enriched.merge(
        ranked_scores,
        left_on=["exchange_reaction_id", "metabolite_id"],
        right_on=list(key_columns),
        how="left",
        validate="many_to_one",
    )
    matched = int(enriched.get("source_prior_score", pd.Series(dtype=float)).notna().sum())
    source_scores = pd.to_numeric(
        enriched.get("source_prior_score", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    source_summary = (
        f", source_prior_median={float(source_scores.median()):.3g}, "
        f"source_prior_ge_0.01={int((source_scores >= 0.01).sum())}"
        if not source_scores.empty
        else ""
    )
    enriched = enriched.drop(columns=["model_metabolite_id"], errors="ignore")
    return (
        enriched,
        "context prior loaded: "
        f"path={evidence_path}, method={normalized_method}, organ={organ}, state={state}, "
        f"matched_candidates={matched}/{len(enriched)}{source_summary}",
    )


def _overlay_live_registry_annotations(
    static_evidence: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    """Use current GEM preprocessing without rebuilding HMDB/ChEBI evidence."""

    if static_evidence.empty or registry.empty:
        return static_evidence.copy()
    live = registry.copy()
    live["exchange_reaction_id"] = live.apply(
        registry_exchange_reaction_id,
        axis=1,
    )
    live["model_metabolite_id"] = live["metabolite_id"].astype(str)
    mapping = {
        "source_allowed": "source_allowed_before_evidence",
        "sink_allowed": "sink_allowed_before_evidence",
        "source_penalty_factor": "source_penalty_before_evidence",
        "sink_penalty_factor": "sink_penalty_before_evidence",
        "artificial_or_pool_metabolite": "artificial_or_pool_metabolite",
        "aggregate_or_pool_gateway": "aggregate_or_pool_gateway",
        "currency_or_cofactor": "currency_or_cofactor_registry",
        "supply_class": "supply_class",
        "topology_role": "topology_role",
        "source_policy": "source_policy",
        "downstream_gateway_risk": "downstream_gateway_risk",
        "artificial_gateway_reaction_ids": "artificial_gateway_reaction_ids",
    }
    available = {
        source: target
        for source, target in mapping.items()
        if source in live.columns
    }
    if not available:
        return static_evidence.copy()
    live = live[
        ["exchange_reaction_id", "model_metabolite_id", *available]
    ].rename(columns=available)
    live = live.drop_duplicates(
        ["exchange_reaction_id", "model_metabolite_id"],
        keep="first",
    )
    result = static_evidence.copy()
    overlay_columns = list(available.values())
    result = result.drop(columns=overlay_columns, errors="ignore")
    return result.merge(
        live,
        on=["exchange_reaction_id", "model_metabolite_id"],
        how="left",
        validate="one_to_one",
    )


def merge_exchange_blacklist(
    registry: pd.DataFrame,
    *,
    gem_key: str,
    blacklist_path: str | Path | None = None,
) -> tuple[pd.DataFrame, str]:
    """Merge active user blacklist penalties into an exchange registry."""

    path = (
        Path(blacklist_path)
        if blacklist_path is not None
        else exchange_blacklist_path(gem_key)
    )
    enriched = registry.copy()
    if not path.exists():
        return _empty_blacklist_columns(
            enriched,
            f"exchange blacklist disabled: file not found at {path}",
        )
    blacklist = pd.read_csv(path, sep="\t")
    required = {"exchange_reaction_id", "model_metabolite_id"}
    if not required.issubset(blacklist.columns):
        return _empty_blacklist_columns(
            enriched,
            f"exchange blacklist ignored: {path} lacks required keys",
        )

    prepared = blacklist.copy()
    if "active" not in prepared.columns:
        prepared["active"] = True
    if "penalty_multiplier" not in prepared.columns:
        prepared["penalty_multiplier"] = 1e-3
    if "reason" not in prepared.columns:
        prepared["reason"] = ""
    prepared = prepared.loc[
        :,
        [
            "exchange_reaction_id",
            "model_metabolite_id",
            "active",
            "penalty_multiplier",
            "reason",
        ],
    ].drop_duplicates(
        ["exchange_reaction_id", "model_metabolite_id"],
        keep="first",
    )
    prepared = prepared.rename(
        columns={
            "model_metabolite_id": "metabolite_id",
            "active": "blacklist_active",
            "penalty_multiplier": "blacklist_penalty_multiplier",
            "reason": "blacklist_reason",
        }
    )
    prepared["blacklist_active"] = prepared["blacklist_active"].map(_as_bool)
    enriched = enriched.drop(
        columns=[
            "blacklist_active",
            "blacklist_penalty_multiplier",
            "blacklist_reason",
        ],
        errors="ignore",
    )
    enriched["exchange_reaction_id"] = enriched.apply(
        registry_exchange_reaction_id,
        axis=1,
    )
    enriched = enriched.merge(
        prepared,
        on=["exchange_reaction_id", "metabolite_id"],
        how="left",
        validate="many_to_one",
    )
    matched = int(enriched["blacklist_penalty_multiplier"].notna().sum())
    enriched["blacklist_active"] = enriched["blacklist_active"].map(_as_bool)
    active = int(enriched["blacklist_active"].sum())
    enriched["blacklist_penalty_multiplier"] = pd.to_numeric(
        enriched["blacklist_penalty_multiplier"],
        errors="coerce",
    ).fillna(1.0)
    enriched["blacklist_reason"] = enriched["blacklist_reason"].fillna("")
    return (
        enriched,
        "exchange blacklist loaded: "
        f"path={path}, matched_candidates={matched}/{len(enriched)}, active={active}",
    )


def registry_exchange_reaction_id(row: Mapping[str, object]) -> str:
    """Resolve the existing or generated exchange ID used by structural code."""

    existing = _split_tupleish(row.get("existing_exchange_reaction_ids"))
    if existing:
        return str(existing[0])
    return f"UNPOOLED_EX_{row.get('metabolite_id', '')}"


def _empty_blacklist_columns(
    registry: pd.DataFrame,
    message: str,
) -> tuple[pd.DataFrame, str]:
    result = registry.copy()
    result["blacklist_active"] = False
    result["blacklist_penalty_multiplier"] = 1.0
    result["blacklist_reason"] = ""
    return result, message


def _split_tupleish(value: object) -> tuple[str, ...]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ()
    if isinstance(value, tuple | list | set):
        return tuple(str(item) for item in value if str(item))
    text = str(value).strip()
    if not text:
        return ()
    if text.startswith(("(", "[")):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, tuple | list | set):
            return tuple(str(item) for item in parsed if str(item))
    return tuple(part.strip() for part in text.split("|") if part.strip())


def _as_bool(value: object) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in {"", "0", "false", "f", "no", "n", "none", "nan"}:
            return False
        if text in {"1", "true", "t", "yes", "y"}:
            return True
    return bool(value)
