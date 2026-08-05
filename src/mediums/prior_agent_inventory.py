"""Reproducible GEM inventory for agent-assisted medium prior curation.

The inventory contains model facts only. Agent or literature assertions belong
in the normalized evidence-claim registry described in ``prior_agent_plan.md``;
keeping the layers separate prevents a later agent run from rewriting GEM
topology, identifiers, or GPR provenance.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import cobra
from cobra.util.solver import linear_reaction_coefficients
import pandas as pd


INVENTORY_SCHEMA_VERSION = "prior_agent_inventory.v2"
_LIST_SEPARATOR = "|"

PRIOR_AGENT_INVENTORY_COLUMNS = (
    "inventory_schema_version",
    "model_id",
    "canonical_metabolite_key",
    "base_metabolite_id",
    "model_metabolite_id",
    "metabolite_name",
    "compartment_id",
    "compartment_name",
    "formula",
    "charge",
    "inchi",
    "inchikey",
    "hmdb_ids",
    "chebi_ids",
    "kegg_ids",
    "pubchem_ids",
    "lipidmaps_ids",
    "bigg_ids",
    "vmh_ids",
    "metanetx_ids",
    "sbo_ids",
    "reaction_count",
    "reaction_ids",
    "gene_associated_reaction_count",
    "gene_associated_reaction_ids",
    "associated_gene_count",
    "associated_gene_ids",
    "producer_reaction_count",
    "producer_reaction_ids",
    "consumer_reaction_count",
    "consumer_reaction_ids",
    "boundary_reaction_count",
    "boundary_reaction_ids",
    "has_exchange",
    "exchange_reaction_ids",
    "exchange_source_capable",
    "exchange_sink_capable",
    "transport_reaction_count",
    "transport_reaction_ids",
    "same_identity_transport_reaction_count",
    "same_identity_transport_reaction_ids",
    "gene_supported_transport",
    "transport_gene_count",
    "transport_gene_ids",
    "transport_gpr_rules",
    "objective_reaction_ids",
    "current_static_evidence_available",
    "current_static_evidence_row_count",
    "current_evidence_exchange_reaction_ids",
    "current_evidence_candidate_types",
    "current_evidence_mapping_methods",
    "current_evidence_hmdb_ids",
    "current_evidence_chebi_ids",
    "current_evidence_hmdb_statuses",
    "current_evidence_hmdb_source_terms",
    "current_evidence_hmdb_role_terms",
    "current_evidence_hmdb_foodb_ids",
    "current_evidence_normal_blood_record_count",
    "current_evidence_normal_blood_numeric_count",
    "current_evidence_hmdb_transporter_gene_names",
    "current_evidence_hmdb_transporter_uniprot_ids",
    "current_evidence_transport_tcdb_ids",
    "current_evidence_labels",
    "agent_review_tier",
    "agent_review_priority",
    "agent_review_status",
)

PRIOR_AGENT_WORKLIST_COLUMNS = (
    "inventory_schema_version",
    "model_id",
    "canonical_metabolite_key",
    "base_metabolite_id",
    "preferred_model_metabolite_id",
    "model_metabolite_count",
    "model_metabolite_ids",
    "metabolite_name",
    "alternative_model_names",
    "compartments",
    "formulas",
    "charges",
    "inchi",
    "inchikey",
    "hmdb_ids",
    "chebi_ids",
    "kegg_ids",
    "pubchem_ids",
    "lipidmaps_ids",
    "bigg_ids",
    "vmh_ids",
    "metanetx_ids",
    "reaction_count",
    "reaction_ids",
    "gene_associated_reaction_count",
    "gene_associated_reaction_ids",
    "associated_gene_count",
    "associated_gene_ids",
    "producer_reaction_count",
    "producer_reaction_ids",
    "consumer_reaction_count",
    "consumer_reaction_ids",
    "has_exchange",
    "exchange_reaction_ids",
    "exchange_source_capable",
    "exchange_sink_capable",
    "transport_reaction_count",
    "transport_reaction_ids",
    "same_identity_transport_reaction_count",
    "same_identity_transport_reaction_ids",
    "gene_supported_transport",
    "transport_gene_count",
    "transport_gene_ids",
    "current_static_evidence_available",
    "current_static_evidence_row_count",
    "current_evidence_exchange_reaction_ids",
    "current_evidence_candidate_types",
    "current_evidence_mapping_methods",
    "current_evidence_hmdb_ids",
    "current_evidence_chebi_ids",
    "current_evidence_hmdb_statuses",
    "current_evidence_hmdb_source_terms",
    "current_evidence_hmdb_role_terms",
    "current_evidence_hmdb_foodb_ids",
    "current_evidence_normal_blood_record_count",
    "current_evidence_normal_blood_numeric_count",
    "current_evidence_hmdb_transporter_gene_names",
    "current_evidence_hmdb_transporter_uniprot_ids",
    "current_evidence_transport_tcdb_ids",
    "current_evidence_labels",
    "agent_review_tier",
    "agent_review_priority",
    "agent_review_status",
)

_ANNOTATION_KEYS = {
    "inchi": ("inchi",),
    "hmdb_ids": ("hmdb",),
    "chebi_ids": ("chebi",),
    "kegg_ids": ("kegg.compound",),
    "pubchem_ids": ("pubchem.compound",),
    "lipidmaps_ids": ("lipidmaps",),
    "bigg_ids": ("bigg.metabolite",),
    "vmh_ids": ("vmhmetabolite",),
    "metanetx_ids": ("metanetx.chemical",),
    "sbo_ids": ("sbo",),
}

_TABLE_ID_COLUMNS = {
    "inchikey": ("metInChIKey", "inchikey"),
    "hmdb_ids": ("metHMDBID",),
    "chebi_ids": ("metChEBIID",),
    "kegg_ids": ("metKEGGID",),
    "pubchem_ids": ("metPubChemID",),
    "lipidmaps_ids": ("metLipidMapsID",),
    "bigg_ids": ("metBiGGID", "metRecon3DID"),
    "metanetx_ids": ("metMetaNetXID",),
}

_AGGREGATED_LIST_COLUMNS = (
    "model_metabolite_id",
    "metabolite_name",
    "compartment_id",
    "formula",
    "charge",
    "inchi",
    "inchikey",
    "hmdb_ids",
    "chebi_ids",
    "kegg_ids",
    "pubchem_ids",
    "lipidmaps_ids",
    "bigg_ids",
    "vmh_ids",
    "metanetx_ids",
    "reaction_ids",
    "gene_associated_reaction_ids",
    "associated_gene_ids",
    "producer_reaction_ids",
    "consumer_reaction_ids",
    "exchange_reaction_ids",
    "transport_reaction_ids",
    "same_identity_transport_reaction_ids",
    "transport_gene_ids",
    "current_evidence_exchange_reaction_ids",
    "current_evidence_candidate_types",
    "current_evidence_mapping_methods",
    "current_evidence_hmdb_ids",
    "current_evidence_chebi_ids",
    "current_evidence_hmdb_statuses",
    "current_evidence_hmdb_source_terms",
    "current_evidence_hmdb_role_terms",
    "current_evidence_hmdb_foodb_ids",
    "current_evidence_hmdb_transporter_gene_names",
    "current_evidence_hmdb_transporter_uniprot_ids",
    "current_evidence_transport_tcdb_ids",
    "current_evidence_labels",
)


def build_prior_agent_inventory(
    model: cobra.Model,
    *,
    metabolite_table: pd.DataFrame | str | Path | None = None,
    static_evidence: pd.DataFrame | str | Path | None = None,
) -> pd.DataFrame:
    """Return one model-fact row for every metabolite occurrence in ``model``."""

    table = _read_optional_table(metabolite_table)
    table_by_id = _rows_by_key(table, "mets")
    evidence = _read_optional_table(static_evidence)
    evidence_by_id = _group_rows(evidence, "model_metabolite_id")

    model_id = str(model.id or "model")
    base_ids = {
        str(metabolite.id): _base_metabolite_id(
            str(metabolite.id),
            str(getattr(metabolite, "compartment", "") or ""),
            table_by_id.get(str(metabolite.id), {}),
        )
        for metabolite in model.metabolites
    }
    exchange_ids = {str(reaction.id) for reaction in model.exchanges}
    boundary_ids = {str(reaction.id) for reaction in model.boundary}
    objective_coefficients = {
        str(reaction.id): float(coefficient)
        for reaction, coefficient in linear_reaction_coefficients(model).items()
        if abs(float(coefficient)) > 0.0
    }
    reaction_facts = {
        str(reaction.id): _reaction_facts(
            reaction,
            base_ids=base_ids,
            boundary_ids=boundary_ids,
        )
        for reaction in model.reactions
    }

    rows: list[dict[str, object]] = []
    for metabolite in model.metabolites:
        metabolite_id = str(metabolite.id)
        compartment = str(getattr(metabolite, "compartment", "") or "")
        reactions = sorted(metabolite.reactions, key=lambda reaction: str(reaction.id))
        reaction_ids = [str(reaction.id) for reaction in reactions]
        internal_reactions = [
            reaction
            for reaction in reactions
            if str(reaction.id) not in boundary_ids
        ]
        gene_reactions = [reaction for reaction in reactions if reaction.genes]
        associated_genes = {
            str(gene.id)
            for reaction in gene_reactions
            for gene in reaction.genes
        }
        producer_ids = [
            str(reaction.id)
            for reaction in internal_reactions
            if _can_produce(reaction, metabolite)
        ]
        consumer_ids = [
            str(reaction.id)
            for reaction in internal_reactions
            if _can_consume(reaction, metabolite)
        ]
        exchange_reactions = [
            reaction for reaction in reactions if str(reaction.id) in exchange_ids
        ]
        transport_reactions = [
            reaction
            for reaction in reactions
            if reaction_facts[str(reaction.id)]["is_transport"]
        ]
        same_identity_transports = [
            reaction
            for reaction in transport_reactions
            if metabolite_id
            in reaction_facts[str(reaction.id)]["same_identity_metabolite_ids"]
        ]
        transport_genes = {
            str(gene.id)
            for reaction in transport_reactions
            for gene in reaction.genes
        }
        transport_gprs = [
            f"{reaction.id}:{reaction.gene_reaction_rule}"
            for reaction in transport_reactions
            if str(reaction.gene_reaction_rule or "").strip()
        ]
        table_row = table_by_id.get(metabolite_id, {})
        evidence_rows = evidence_by_id.get(metabolite_id, ())
        row = {
            "inventory_schema_version": INVENTORY_SCHEMA_VERSION,
            "model_id": model_id,
            "canonical_metabolite_key": f"{model_id}:{base_ids[metabolite_id]}",
            "base_metabolite_id": base_ids[metabolite_id],
            "model_metabolite_id": metabolite_id,
            "metabolite_name": str(getattr(metabolite, "name", "") or metabolite_id),
            "compartment_id": compartment,
            "compartment_name": str(model.compartments.get(compartment, compartment)),
            "formula": str(getattr(metabolite, "formula", "") or ""),
            "charge": getattr(metabolite, "charge", None),
            "reaction_count": len(reaction_ids),
            "reaction_ids": _join(reaction_ids),
            "gene_associated_reaction_count": len(gene_reactions),
            "gene_associated_reaction_ids": _join(
                str(reaction.id) for reaction in gene_reactions
            ),
            "associated_gene_count": len(associated_genes),
            "associated_gene_ids": _join(associated_genes),
            "producer_reaction_count": len(producer_ids),
            "producer_reaction_ids": _join(producer_ids),
            "consumer_reaction_count": len(consumer_ids),
            "consumer_reaction_ids": _join(consumer_ids),
            "boundary_reaction_count": sum(
                reaction_id in boundary_ids for reaction_id in reaction_ids
            ),
            "boundary_reaction_ids": _join(
                reaction_id for reaction_id in reaction_ids if reaction_id in boundary_ids
            ),
            "has_exchange": bool(exchange_reactions),
            "exchange_reaction_ids": _join(
                str(reaction.id) for reaction in exchange_reactions
            ),
            "exchange_source_capable": any(
                _can_produce(reaction, metabolite) for reaction in exchange_reactions
            ),
            "exchange_sink_capable": any(
                _can_consume(reaction, metabolite) for reaction in exchange_reactions
            ),
            "transport_reaction_count": len(transport_reactions),
            "transport_reaction_ids": _join(
                str(reaction.id) for reaction in transport_reactions
            ),
            "same_identity_transport_reaction_count": len(same_identity_transports),
            "same_identity_transport_reaction_ids": _join(
                str(reaction.id) for reaction in same_identity_transports
            ),
            "gene_supported_transport": bool(transport_genes),
            "transport_gene_count": len(transport_genes),
            "transport_gene_ids": _join(transport_genes),
            "transport_gpr_rules": " || ".join(sorted(set(transport_gprs))),
            "objective_reaction_ids": _join(
                reaction_id
                for reaction_id in reaction_ids
                if reaction_id in objective_coefficients
            ),
            "current_static_evidence_available": bool(evidence_rows),
            "current_static_evidence_row_count": len(evidence_rows),
            "current_evidence_exchange_reaction_ids": _evidence_values(
                evidence_rows, "exchange_reaction_id"
            ),
            "current_evidence_candidate_types": _evidence_values(
                evidence_rows, "candidate_type"
            ),
            "current_evidence_mapping_methods": _evidence_values(
                evidence_rows, "mapping_method"
            ),
            "current_evidence_hmdb_ids": _evidence_values(evidence_rows, "hmdb_id"),
            "current_evidence_chebi_ids": _evidence_values(evidence_rows, "chebi_id"),
            "current_evidence_hmdb_statuses": _evidence_values(
                evidence_rows, "hmdb_status"
            ),
            "current_evidence_hmdb_source_terms": _evidence_values(
                evidence_rows, "hmdb_source_terms"
            ),
            "current_evidence_hmdb_role_terms": _evidence_values(
                evidence_rows, "hmdb_role_terms"
            ),
            "current_evidence_hmdb_foodb_ids": _evidence_values(
                evidence_rows, "hmdb_foodb_id"
            ),
            "current_evidence_normal_blood_record_count": _evidence_max(
                evidence_rows, "normal_blood_concentration_record_count"
            ),
            "current_evidence_normal_blood_numeric_count": _evidence_max(
                evidence_rows, "normal_blood_concentration_numeric_count"
            ),
            "current_evidence_hmdb_transporter_gene_names": _evidence_values(
                evidence_rows, "hmdb_transporter_gene_names"
            ),
            "current_evidence_hmdb_transporter_uniprot_ids": _evidence_values(
                evidence_rows, "hmdb_transporter_uniprot_ids"
            ),
            "current_evidence_transport_tcdb_ids": _evidence_values(
                evidence_rows, "transport_tcdb_ids"
            ),
            "current_evidence_labels": _evidence_values(evidence_rows, "static_labels"),
            "agent_review_status": "pending",
        }
        row.update(_identity_columns(metabolite, table_row))
        tier, priority = _review_tier(row)
        row["agent_review_tier"] = tier
        row["agent_review_priority"] = priority
        rows.append(row)

    inventory = pd.DataFrame(rows, columns=PRIOR_AGENT_INVENTORY_COLUMNS)
    return inventory.sort_values(
        ["agent_review_priority", "canonical_metabolite_key", "compartment_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_prior_agent_worklist(inventory: pd.DataFrame) -> pd.DataFrame:
    """Collapse compartment occurrences into canonical agent review tasks."""

    missing = set(PRIOR_AGENT_INVENTORY_COLUMNS) - set(inventory.columns)
    if missing:
        raise ValueError(f"Prior-agent inventory is missing columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for canonical_key, group in inventory.groupby(
        "canonical_metabolite_key", sort=True, dropna=False
    ):
        values = {
            column: _union_column(group[column])
            for column in _AGGREGATED_LIST_COLUMNS
        }
        reaction_ids = _split(values["reaction_ids"])
        gene_reaction_ids = _split(values["gene_associated_reaction_ids"])
        genes = _split(values["associated_gene_ids"])
        producers = _split(values["producer_reaction_ids"])
        consumers = _split(values["consumer_reaction_ids"])
        transports = _split(values["transport_reaction_ids"])
        same_identity_transports = _split(
            values["same_identity_transport_reaction_ids"]
        )
        transport_genes = _split(values["transport_gene_ids"])
        names = _split(values["metabolite_name"])
        preferred_id = _preferred_metabolite_id(group)
        preferred_name = _preferred_name(group, preferred_id)
        tier_row = group.sort_values(
            ["agent_review_priority", "model_metabolite_id"], kind="mergesort"
        ).iloc[0]
        rows.append(
            {
                "inventory_schema_version": INVENTORY_SCHEMA_VERSION,
                "model_id": str(group.iloc[0]["model_id"]),
                "canonical_metabolite_key": str(canonical_key),
                "base_metabolite_id": str(group.iloc[0]["base_metabolite_id"]),
                "preferred_model_metabolite_id": preferred_id,
                "model_metabolite_count": len(group),
                "model_metabolite_ids": values["model_metabolite_id"],
                "metabolite_name": preferred_name,
                "alternative_model_names": _join(name for name in names if name != preferred_name),
                "compartments": values["compartment_id"],
                "formulas": values["formula"],
                "charges": values["charge"],
                "inchi": values["inchi"],
                "inchikey": values["inchikey"],
                "hmdb_ids": values["hmdb_ids"],
                "chebi_ids": values["chebi_ids"],
                "kegg_ids": values["kegg_ids"],
                "pubchem_ids": values["pubchem_ids"],
                "lipidmaps_ids": values["lipidmaps_ids"],
                "bigg_ids": values["bigg_ids"],
                "vmh_ids": values["vmh_ids"],
                "metanetx_ids": values["metanetx_ids"],
                "reaction_count": len(reaction_ids),
                "reaction_ids": values["reaction_ids"],
                "gene_associated_reaction_count": len(gene_reaction_ids),
                "gene_associated_reaction_ids": values["gene_associated_reaction_ids"],
                "associated_gene_count": len(genes),
                "associated_gene_ids": values["associated_gene_ids"],
                "producer_reaction_count": len(producers),
                "producer_reaction_ids": values["producer_reaction_ids"],
                "consumer_reaction_count": len(consumers),
                "consumer_reaction_ids": values["consumer_reaction_ids"],
                "has_exchange": bool(group["has_exchange"].astype(bool).any()),
                "exchange_reaction_ids": values["exchange_reaction_ids"],
                "exchange_source_capable": bool(
                    group["exchange_source_capable"].astype(bool).any()
                ),
                "exchange_sink_capable": bool(
                    group["exchange_sink_capable"].astype(bool).any()
                ),
                "transport_reaction_count": len(transports),
                "transport_reaction_ids": values["transport_reaction_ids"],
                "same_identity_transport_reaction_count": len(same_identity_transports),
                "same_identity_transport_reaction_ids": values[
                    "same_identity_transport_reaction_ids"
                ],
                "gene_supported_transport": bool(
                    group["gene_supported_transport"].astype(bool).any()
                ),
                "transport_gene_count": len(transport_genes),
                "transport_gene_ids": values["transport_gene_ids"],
                "current_static_evidence_available": bool(
                    group["current_static_evidence_available"].astype(bool).any()
                ),
                "current_static_evidence_row_count": int(
                    group["current_static_evidence_row_count"].sum()
                ),
                "current_evidence_exchange_reaction_ids": values[
                    "current_evidence_exchange_reaction_ids"
                ],
                "current_evidence_candidate_types": values[
                    "current_evidence_candidate_types"
                ],
                "current_evidence_mapping_methods": values[
                    "current_evidence_mapping_methods"
                ],
                "current_evidence_hmdb_ids": values["current_evidence_hmdb_ids"],
                "current_evidence_chebi_ids": values["current_evidence_chebi_ids"],
                "current_evidence_hmdb_statuses": values[
                    "current_evidence_hmdb_statuses"
                ],
                "current_evidence_hmdb_source_terms": values[
                    "current_evidence_hmdb_source_terms"
                ],
                "current_evidence_hmdb_role_terms": values[
                    "current_evidence_hmdb_role_terms"
                ],
                "current_evidence_hmdb_foodb_ids": values[
                    "current_evidence_hmdb_foodb_ids"
                ],
                "current_evidence_normal_blood_record_count": int(
                    group["current_evidence_normal_blood_record_count"].max()
                ),
                "current_evidence_normal_blood_numeric_count": int(
                    group["current_evidence_normal_blood_numeric_count"].max()
                ),
                "current_evidence_hmdb_transporter_gene_names": values[
                    "current_evidence_hmdb_transporter_gene_names"
                ],
                "current_evidence_hmdb_transporter_uniprot_ids": values[
                    "current_evidence_hmdb_transporter_uniprot_ids"
                ],
                "current_evidence_transport_tcdb_ids": values[
                    "current_evidence_transport_tcdb_ids"
                ],
                "current_evidence_labels": values["current_evidence_labels"],
                "agent_review_tier": str(tier_row["agent_review_tier"]),
                "agent_review_priority": int(tier_row["agent_review_priority"]),
                "agent_review_status": "pending",
            }
        )

    return pd.DataFrame(rows, columns=PRIOR_AGENT_WORKLIST_COLUMNS).sort_values(
        ["agent_review_priority", "canonical_metabolite_key"],
        kind="mergesort",
    ).reset_index(drop=True)


def write_prior_agent_inventory(
    inventory: pd.DataFrame,
    worklist: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str,
    input_paths: Mapping[str, str | Path | None] | None = None,
) -> dict[str, Path]:
    """Write occurrence/worklist TSVs plus a source-fingerprinted summary."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "inventory": output / f"{prefix}_prior_agent_metabolite_inventory.tsv",
        "worklist": output / f"{prefix}_prior_agent_worklist.tsv",
        "summary": output / f"{prefix}_prior_agent_inventory_summary.json",
    }
    inventory.to_csv(paths["inventory"], sep="\t", index=False)
    worklist.to_csv(paths["worklist"], sep="\t", index=False)
    source_files = {
        name: _file_metadata(path)
        for name, path in (input_paths or {}).items()
        if path is not None
    }
    summary = {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_ids": sorted(inventory["model_id"].astype(str).unique()),
        "model_metabolite_occurrences": int(len(inventory)),
        "canonical_metabolites": int(len(worklist)),
        "occurrences_with_exchange": int(inventory["has_exchange"].astype(bool).sum()),
        "canonical_metabolites_with_exchange": int(
            worklist["has_exchange"].astype(bool).sum()
        ),
        "canonical_metabolites_with_transport": int(
            worklist["transport_reaction_count"].gt(0).sum()
        ),
        "canonical_metabolites_with_gene_supported_transport": int(
            worklist["gene_supported_transport"].astype(bool).sum()
        ),
        "canonical_metabolites_linked_to_current_static_evidence": int(
            worklist["current_static_evidence_available"].astype(bool).sum()
        ),
        "review_tier_counts": {
            str(key): int(value)
            for key, value in worklist["agent_review_tier"].value_counts().items()
        },
        "source_files": source_files,
    }
    paths["summary"].write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return paths


def _reaction_facts(
    reaction: cobra.Reaction,
    *,
    base_ids: Mapping[str, str],
    boundary_ids: set[str],
) -> dict[str, object]:
    compartments = {
        str(getattr(metabolite, "compartment", "") or "")
        for metabolite in reaction.metabolites
    }
    is_transport = len(compartments) > 1 and str(reaction.id) not in boundary_ids
    by_base: dict[str, list[cobra.Metabolite]] = {}
    if is_transport:
        for metabolite in reaction.metabolites:
            by_base.setdefault(base_ids[str(metabolite.id)], []).append(metabolite)
    same_identity_ids = {
        str(metabolite.id)
        for metabolites in by_base.values()
        if len(
            {
                str(getattr(metabolite, "compartment", "") or "")
                for metabolite in metabolites
            }
        )
        > 1
        for metabolite in metabolites
    }
    return {
        "is_transport": is_transport,
        "same_identity_metabolite_ids": same_identity_ids,
    }


def _can_produce(reaction: cobra.Reaction, metabolite: cobra.Metabolite) -> bool:
    coefficient = float(reaction.metabolites[metabolite])
    return max(coefficient * float(reaction.lower_bound), coefficient * float(reaction.upper_bound)) > 0.0


def _can_consume(reaction: cobra.Reaction, metabolite: cobra.Metabolite) -> bool:
    coefficient = float(reaction.metabolites[metabolite])
    return min(coefficient * float(reaction.lower_bound), coefficient * float(reaction.upper_bound)) < 0.0


def _identity_columns(
    metabolite: cobra.Metabolite,
    table_row: Mapping[str, object],
) -> dict[str, str]:
    annotations = getattr(metabolite, "annotation", {}) or {}
    result: dict[str, str] = {}
    for output_column, keys in _ANNOTATION_KEYS.items():
        values: list[object] = []
        for key in keys:
            values.extend(_as_values(annotations.get(key)))
        result[output_column] = _join(values)
    for output_column, table_columns in _TABLE_ID_COLUMNS.items():
        values = list(_split(result.get(output_column, "")))
        for column in table_columns:
            values.extend(_as_values(table_row.get(column)))
        result[output_column] = _join(values)
    result.setdefault("inchikey", "")
    return result


def _review_tier(row: Mapping[str, object]) -> tuple[str, int]:
    if bool(row.get("has_exchange")):
        return "existing_exchange", 1
    if int(row.get("same_identity_transport_reaction_count") or 0) > 0:
        return "same_identity_transport", 2
    if str(row.get("compartment_id") or "").casefold() in {"e", "extracellular"}:
        return "other_extracellular", 3
    if int(row.get("transport_reaction_count") or 0) > 0:
        return "other_transport_associated", 4
    return "internal", 5


def _base_metabolite_id(
    metabolite_id: str,
    compartment: str,
    table_row: Mapping[str, object],
) -> str:
    table_base = _text(table_row.get("metsNoComp"))
    if table_base:
        return table_base
    if compartment and metabolite_id.endswith(compartment):
        head = metabolite_id[: -len(compartment)]
        if head and (head.endswith("_") or re.fullmatch(r"MAM\d+", head)):
            return head.rstrip("_")
    bracket = re.fullmatch(r"(.+)\[([A-Za-z][A-Za-z0-9_]*)\]", metabolite_id)
    if bracket:
        return bracket.group(1)
    suffix = re.fullmatch(r"(.+)_([A-Za-z][A-Za-z0-9_]*)", metabolite_id)
    if suffix and suffix.group(2) == compartment:
        return suffix.group(1)
    return metabolite_id


def _preferred_metabolite_id(group: pd.DataFrame) -> str:
    compartment_priority = {"e": 0, "extracellular": 0, "c": 1, "cytosol": 1}
    ranked = sorted(
        group[["model_metabolite_id", "compartment_id"]].itertuples(index=False),
        key=lambda row: (
            compartment_priority.get(str(row.compartment_id).casefold(), 2),
            str(row.model_metabolite_id),
        ),
    )
    return str(ranked[0].model_metabolite_id)


def _preferred_name(group: pd.DataFrame, preferred_id: str) -> str:
    preferred = group.loc[
        group["model_metabolite_id"].astype(str).eq(preferred_id), "metabolite_name"
    ]
    if not preferred.empty and _text(preferred.iloc[0]):
        return _text(preferred.iloc[0])
    names = [_text(value) for value in group["metabolite_name"] if _text(value)]
    return Counter(names).most_common(1)[0][0] if names else preferred_id


def _read_optional_table(value: pd.DataFrame | str | Path | None) -> pd.DataFrame:
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path = Path(value)
    separator = "\t" if path.suffix.casefold() in {".tsv", ".txt"} else ","
    return pd.read_csv(
        path,
        sep=separator,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def _rows_by_key(frame: pd.DataFrame, key: str) -> dict[str, dict[str, object]]:
    if frame.empty or key not in frame.columns:
        return {}
    return {
        _text(row.get(key)): row
        for row in frame.to_dict(orient="records")
        if _text(row.get(key))
    }


def _group_rows(
    frame: pd.DataFrame, key: str
) -> dict[str, tuple[dict[str, object], ...]]:
    if frame.empty or key not in frame.columns:
        return {}
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in frame.to_dict(orient="records"):
        value = _text(row.get(key))
        if value:
            grouped.setdefault(value, []).append(row)
    return {key_: tuple(rows) for key_, rows in grouped.items()}


def _evidence_values(
    rows: Iterable[Mapping[str, object]], column: str
) -> str:
    return _join(
        item
        for row in rows
        for item in _as_values(row.get(column))
    )


def _evidence_max(
    rows: Iterable[Mapping[str, object]], column: str
) -> int:
    values = [
        number
        for row in rows
        if (number := _as_nonnegative_int(row.get(column))) is not None
    ]
    return max(values, default=0)


def _as_nonnegative_int(value: object) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return max(0, int(number))


def _union_column(series: pd.Series) -> str:
    return _join(item for value in series for item in _as_values(value))


def _as_values(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_text(item) for item in value if _text(item)]
    return list(_split(str(value)))


def _split(value: object) -> tuple[str, ...]:
    text = _text(value)
    if not text:
        return ()
    return tuple(
        item.strip()
        for item in text.split(_LIST_SEPARATOR)
        if item.strip()
    )


def _join(values: Iterable[object]) -> str:
    normalized = sorted({_text(value) for value in values if _text(value)})
    return _LIST_SEPARATOR.join(normalized)


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.casefold() == "nan" else text


def _file_metadata(path_value: str | Path) -> dict[str, object]:
    path = Path(path_value)
    metadata: dict[str, object] = {"path": str(path)}
    if not path.exists():
        metadata["exists"] = False
        return metadata
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata.update(
        {
            "exists": True,
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }
    )
    return metadata
