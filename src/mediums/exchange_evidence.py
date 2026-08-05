"""Context-aware evidence priors for GEM exchange candidates.

The static registry built here sits between the GEM-specific exchange
preprocessing and the dynamic source/sink opening algorithms.  It deliberately
separates two concerns:

* static evidence extraction: identifiers, HMDB observations, molecule class,
  size, and GEM transport support;
* dynamic ranking: source/sink plausibility for a user-selected context such as
  healthy blood, sick tissue, or cancer.

This keeps database parsing reproducible while allowing the dashboard to change
organ/fluid and disease-state assumptions without rebuilding the static table.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import math
import re
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import cobra
import pandas as pd

from gem.exchange_registry import (
    ExchangeCandidateConfig,
    build_exchange_metabolite_registry,
)
from .evidence_claims import (
    TRANSPORT_SEMANTIC_COLUMNS,
    TRANSPORT_SPECIFICITY_COLUMNS,
    ExchangeEvidenceClaimProvider,
    add_transport_specificity_columns,
    build_exchange_evidence_claims,
)
from .evidence_scoring import EvidenceV2Config, score_exchange_evidence_claims
from .paths import DATA_ROOT

if TYPE_CHECKING:
    from .medium import MediumProfile


DEFAULT_HMDB_FULL_XML = (
    DATA_ROOT / "metabolites/hmdb_metabolites/hmdb_metabolites.xml"
)
DEFAULT_HMDB_SERUM_XML = (
    DATA_ROOT / "metabolites/serum_metabolites/serum_metabolites.xml"
)
DEFAULT_HMDB_XML = (
    DEFAULT_HMDB_FULL_XML if DEFAULT_HMDB_FULL_XML.exists() else DEFAULT_HMDB_SERUM_XML
)
DEFAULT_SUPPLEMENTAL_HMDB_XMLS = (
    (DEFAULT_HMDB_SERUM_XML,)
    if DEFAULT_HMDB_FULL_XML.exists() and DEFAULT_HMDB_SERUM_XML.exists()
    else ()
)
DEFAULT_HUMAN_GEM_METABOLITES_TABLE = DATA_ROOT / "metabolites.tsv"
DEFAULT_HUMAN_GEM_INCHIKEY_TABLE = (
    DATA_ROOT / "human_gem_data/modelCuration/metabolites_SMILES_Inchi.tsv"
)
DEFAULT_CHEBI_JSON = DATA_ROOT / "chebi/chebi.json"
_EVIDENCE_KEY_COLUMNS = ("model_metabolite_id", "exchange_reaction_id")

STATIC_EVIDENCE_COLUMNS = [
    "exchange_reaction_id",
    "model_metabolite_id",
    "model_metabolite_name",
    "compartment",
    "candidate_type",
    "priority_before_evidence",
    "source_allowed_before_evidence",
    "sink_allowed_before_evidence",
    "source_penalty_before_evidence",
    "sink_penalty_before_evidence",
    "artificial_or_pool_metabolite",
    "aggregate_or_pool_gateway",
    "currency_or_cofactor_registry",
    "supply_class",
    "topology_role",
    "source_policy",
    "downstream_gateway_risk",
    "artificial_gateway_reaction_ids",
    "existing_exchange_reaction_ids",
    "transport_reaction_ids",
    "transport_tcdb_ids",
    "transport_gpr_rules",
    "transport_reaction_count",
    "transport_gene_supported_reaction_count",
    "transport_gene_supported_fraction",
    "transport_reversible_reaction_count",
    "transport_irreversible_reaction_count",
    "has_transport",
    "source_transport_supported",
    "sink_transport_supported",
    "gene_associated_transport",
    "transport_gene_ids",
    *TRANSPORT_SPECIFICITY_COLUMNS,
    *TRANSPORT_SEMANTIC_COLUMNS,
    "hmdb_id",
    "hmdb_name",
    "hmdb_status",
    "hmdb_state",
    "hmdb_drugbank_id",
    "hmdb_foodb_id",
    "hmdb_source_terms",
    "hmdb_source_paths",
    "hmdb_role_terms",
    "hmdb_role_paths",
    "mapping_method",
    "mapping_confidence",
    "mapping_ambiguity",
    "all_hmdb_candidates",
    "chebi_id",
    "kegg_id",
    "bigg_id",
    "vmh_id",
    "pubchem_id",
    "chebi_label",
    "chebi_role_labels",
    "chebi_ancestor_labels",
    "is_chebi_drug",
    "is_chebi_pharmaceutical",
    "is_chebi_xenobiotic",
    "is_chebi_toxin_or_poison",
    "is_chebi_pesticide",
    "is_chebi_pollutant_or_contaminant",
    "is_chebi_carcinogen_or_mutagen",
    "is_chebi_pathogenetic_role",
    "is_chebi_carcinogen_or_pathogenetic",
    "is_chebi_nutrient",
    "is_chebi_food_component",
    "is_chebi_vitamin",
    "is_chebi_cofactor",
    "is_chebi_undesired_exogenous",
    "inferred_parent_chebi_id",
    "inferred_parent_chebi_label",
    "inferred_parent_match",
    "inferred_parent_mapping_method",
    "inferred_parent_mapping_confidence",
    "is_inferred_undesired_exogenous",
    "inchikey",
    "chemical_formula",
    "molecular_weight",
    "taxonomy_direct_parent",
    "taxonomy_super_class",
    "taxonomy_class",
    "taxonomy_sub_class",
    "biospecimen_locations",
    "tissue_locations",
    "cellular_locations",
    "normal_biospecimens",
    "abnormal_biospecimens",
    "normal_concentration_count",
    "abnormal_concentration_count",
    "normal_concentration_biospecimen_counts_json",
    "abnormal_concentration_biospecimen_counts_json",
    "normal_blood_concentration_record_count",
    "normal_blood_concentration_numeric_count",
    "normal_blood_concentration_unparsed_count",
    "normal_blood_concentration_median_umol_l",
    "normal_blood_concentration_q25_umol_l",
    "normal_blood_concentration_q75_umol_l",
    "normal_blood_concentration_units",
    "normal_blood_concentration_pubmed_ids",
    "abnormal_blood_concentration_record_count",
    "abnormal_blood_concentration_numeric_count",
    "abnormal_blood_concentration_unparsed_count",
    "abnormal_blood_concentration_median_umol_l",
    "abnormal_blood_concentration_q25_umol_l",
    "abnormal_blood_concentration_q75_umol_l",
    "abnormal_blood_concentration_units",
    "abnormal_blood_concentration_pubmed_ids",
    "hmdb_protein_association_count",
    "hmdb_protein_association_types",
    "hmdb_transporter_association_count",
    "hmdb_transporter_gene_names",
    "hmdb_transporter_uniprot_ids",
    "hmdb_transporter_protein_accessions",
    "hmdb_carrier_association_count",
    "hmdb_carrier_gene_names",
    "hmdb_carrier_uniprot_ids",
    "hmdb_enzyme_association_count",
    "disease_names",
    "pathway_names",
    "metabolite_type",
    "metabolite_role",
    "is_small_molecule",
    "is_large_molecule",
    "is_protein_or_peptide",
    "is_lipid",
    "is_activated_cofactor",
    "is_phosphorylated_intermediate",
    "is_nucleotide_sugar",
    "is_polymer_or_storage",
    "is_drug_or_xenobiotic",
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
    "static_labels",
    "static_reason",
]

RANK_COLUMNS = [
    *STATIC_EVIDENCE_COLUMNS,
    "context_organ",
    "context_state",
    "context_presence_score",
    "normal_context_evidence",
    "abnormal_context_evidence",
    "tissue_context_evidence",
    "molecule_type_score",
    "source_transport_score",
    "sink_transport_score",
    "mapping_score",
    "source_penalty",
    "sink_penalty",
    "source_prior_score",
    "sink_prior_score",
    "source_priority_label",
    "sink_priority_label",
    "rank_reason",
]

_HMDB_NS = "{http://www.hmdb.ca}"
_SEPARATOR = "|"
_ATOMIC_WEIGHTS = {
    "H": 1.00794,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "P": 30.973762,
    "S": 32.065,
    "Na": 22.989769,
    "K": 39.0983,
    "Cl": 35.453,
    "F": 18.998403,
    "Br": 79.904,
    "I": 126.90447,
    "Mg": 24.305,
    "Ca": 40.078,
    "Fe": 55.845,
    "Zn": 65.38,
}


@dataclass(frozen=True)
class EvidenceBuildConfig:
    """Inputs used to build the static exchange evidence table."""

    hmdb_xml_path: Path = DEFAULT_HMDB_XML
    supplemental_hmdb_xml_paths: tuple[Path, ...] = DEFAULT_SUPPLEMENTAL_HMDB_XMLS
    metabolite_table_path: Path | None = DEFAULT_HUMAN_GEM_METABOLITES_TABLE
    chebi_json_path: Path | None = None
    exchange_config: ExchangeCandidateConfig = field(default_factory=ExchangeCandidateConfig)
    include_evidence_added_exchange_candidates: bool = True


@dataclass(frozen=True)
class EvidenceRankingContext:
    """User-selected biological context for exchange prior ranking."""

    organ: str = "blood"
    state: str = "healthy"

    def __post_init__(self) -> None:
        state = str(self.state).strip().lower()
        if state not in {"healthy", "sick", "cancerous"}:
            raise ValueError("state must be one of: healthy, sick, cancerous.")
        object.__setattr__(self, "organ", str(self.organ).strip().lower() or "blood")
        object.__setattr__(self, "state", state)


@dataclass(frozen=True)
class EvidenceScoringWeights:
    """Transparent weights for context-dependent exchange scoring."""

    presence: float = 0.30
    role: float = 0.15
    molecule_type: float = 0.14
    transport: float = 0.25
    mapping: float = 0.08
    registry: float = 0.08
    large_molecule_source_penalty: float = 0.45
    activated_cofactor_source_penalty: float = 0.55
    cofactor_or_carrier_source_penalty: float = 0.35
    intracellular_nucleotide_source_penalty: float = 0.55
    vitamin_derived_cofactor_source_penalty: float = 0.18
    prosthetic_group_source_penalty: float = 0.60
    phosphorylated_intermediate_source_penalty: float = 0.35
    polymer_source_penalty: float = 0.35
    artificial_penalty: float = 0.8
    currency_penalty: float = 0.75
    forbidden_direction_penalty: float = 0.8


@dataclass(frozen=True)
class HMDBMetaboliteRecord:
    """Compact HMDB record used by the static evidence table."""

    accession: str
    secondary_accessions: tuple[str, ...]
    name: str
    synonyms: tuple[str, ...]
    status: str
    state: str
    drugbank_id: str
    foodb_id: str
    source_terms: tuple[str, ...]
    source_paths: tuple[str, ...]
    role_terms: tuple[str, ...]
    role_paths: tuple[str, ...]
    chemical_formula: str
    molecular_weight: float | None
    inchikey: str
    chebi_id: str
    kegg_id: str
    bigg_id: str
    vmh_id: str
    pubchem_id: str
    taxonomy_direct_parent: str
    taxonomy_super_class: str
    taxonomy_class: str
    taxonomy_sub_class: str
    biospecimen_locations: tuple[str, ...]
    tissue_locations: tuple[str, ...]
    cellular_locations: tuple[str, ...]
    normal_biospecimens: tuple[str, ...]
    abnormal_biospecimens: tuple[str, ...]
    normal_concentration_count: int
    abnormal_concentration_count: int
    normal_concentration_biospecimen_counts_json: str
    abnormal_concentration_biospecimen_counts_json: str
    normal_blood_concentration_record_count: int
    normal_blood_concentration_numeric_count: int
    normal_blood_concentration_unparsed_count: int
    normal_blood_concentration_median_umol_l: float | None
    normal_blood_concentration_q25_umol_l: float | None
    normal_blood_concentration_q75_umol_l: float | None
    normal_blood_concentration_units: tuple[str, ...]
    normal_blood_concentration_pubmed_ids: tuple[str, ...]
    abnormal_blood_concentration_record_count: int
    abnormal_blood_concentration_numeric_count: int
    abnormal_blood_concentration_unparsed_count: int
    abnormal_blood_concentration_median_umol_l: float | None
    abnormal_blood_concentration_q25_umol_l: float | None
    abnormal_blood_concentration_q75_umol_l: float | None
    abnormal_blood_concentration_units: tuple[str, ...]
    abnormal_blood_concentration_pubmed_ids: tuple[str, ...]
    protein_association_count: int
    protein_association_types: tuple[str, ...]
    transporter_association_count: int
    transporter_gene_names: tuple[str, ...]
    transporter_uniprot_ids: tuple[str, ...]
    transporter_protein_accessions: tuple[str, ...]
    carrier_association_count: int
    carrier_gene_names: tuple[str, ...]
    carrier_uniprot_ids: tuple[str, ...]
    enzyme_association_count: int
    disease_names: tuple[str, ...]
    pathway_names: tuple[str, ...]


@dataclass(frozen=True)
class ChEBIAnnotation:
    """Ontology-derived ChEBI roles for one molecule."""

    chebi_id: str
    label: str
    lookup_names: tuple[str, ...]
    lookup_xrefs: tuple[str, ...]
    role_labels: tuple[str, ...]
    ancestor_labels: tuple[str, ...]
    is_drug: bool
    is_pharmaceutical: bool
    is_xenobiotic: bool
    is_toxin_or_poison: bool
    is_pesticide: bool
    is_pollutant_or_contaminant: bool
    is_carcinogen_or_mutagen: bool
    is_pathogenetic_role: bool
    is_carcinogen_or_pathogenetic: bool
    is_nutrient: bool
    is_food_component: bool
    is_vitamin: bool
    is_cofactor: bool

    @property
    def is_undesired_exogenous(self) -> bool:
        return bool(
            self.is_drug
            or self.is_pharmaceutical
            or self.is_xenobiotic
            or self.is_toxin_or_poison
            or self.is_pesticide
            or self.is_pollutant_or_contaminant
            or self.is_carcinogen_or_mutagen
        )


@dataclass(frozen=True)
class ChEBIParentInference:
    """Conservative parent-compound evidence inferred from a derivative name."""

    annotation: ChEBIAnnotation
    matched_name: str
    transformation_markers: tuple[str, ...]
    confidence: float


def build_static_exchange_evidence(
    model: cobra.Model,
    *,
    config: EvidenceBuildConfig | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Build one static evidence row per preprocessed exchange candidate.

    Native GEM/open exchange candidates remain the only source/sink-enabled
    rows.  When enabled, evidence-added rows are diagnostic model metabolites
    with HMDB fluid evidence but no native exchange candidate; they are kept
    source/sink-disabled so downstream opening algorithms do not use them
    unless explicitly opted in later.
    """

    config = config or EvidenceBuildConfig()
    _progress(progress_callback, "building preprocessed exchange candidate registry")
    registry = build_exchange_metabolite_registry(
        model,
        metabolite_table=config.metabolite_table_path,
        config=config.exchange_config,
    )
    _progress(progress_callback, f"exchange candidates: {len(registry)}")

    model_identity = _model_metabolite_identity_table(
        model,
        metabolite_table_path=config.metabolite_table_path,
    )
    wanted_ids = _wanted_external_ids(registry, model_identity)
    candidate_names = registry["metabolite_name"].dropna().astype(str).tolist()
    if config.include_evidence_added_exchange_candidates:
        wanted_ids = _merge_wanted_ids(
            wanted_ids,
            _wanted_model_external_ids(model_identity),
        )
        candidate_names.extend(
            str(metabolite.name)
            for metabolite in model.metabolites
            if str(getattr(metabolite, "name", "") or "").strip()
        )
    _progress(
        progress_callback,
        "parsing HMDB XML for candidate identifiers "
        f"({sum(len(values) for values in wanted_ids.values())} requested IDs)",
    )
    hmdb_records = load_hmdb_records_for_candidates(
        config.hmdb_xml_path,
        wanted_ids=wanted_ids,
        candidate_names=candidate_names,
        progress_callback=progress_callback,
    )
    primary_path = Path(config.hmdb_xml_path).resolve()
    default_full_path = DEFAULT_HMDB_FULL_XML.resolve()
    if primary_path == default_full_path:
        for supplemental_path in config.supplemental_hmdb_xml_paths:
            path = Path(supplemental_path)
            if not path.exists() or path.resolve() == primary_path:
                continue
            _progress(progress_callback, f"parsing supplemental HMDB XML: {path}")
            hmdb_records.extend(
                load_hmdb_records_for_candidates(
                    path,
                    wanted_ids=wanted_ids,
                    candidate_names=candidate_names,
                    progress_callback=progress_callback,
                )
            )
    indexes = _build_hmdb_indexes(hmdb_records)
    rows: list[dict[str, object]] = []
    reactions_by_id = {str(reaction.id): reaction for reaction in model.reactions}
    metabolites_by_id = {str(metabolite.id): metabolite for metabolite in model.metabolites}
    for candidate in registry.to_dict(orient="records"):
        rows.append(
            _static_evidence_row(
                candidate,
                model_identity=model_identity,
                indexes=indexes,
                reactions_by_id=reactions_by_id,
                metabolites_by_id=metabolites_by_id,
            )
        )
    if config.include_evidence_added_exchange_candidates:
        added_candidates = _evidence_added_candidate_records(
            model,
            registry=registry,
            model_identity=model_identity,
            indexes=indexes,
            progress_callback=progress_callback,
        )
        _progress(progress_callback, f"evidence-added diagnostic candidates: {len(added_candidates)}")
        for candidate in added_candidates:
            rows.append(
                _static_evidence_row(
                    candidate,
                    model_identity=model_identity,
                    indexes=indexes,
                    reactions_by_id=reactions_by_id,
                    metabolites_by_id=metabolites_by_id,
                    prefer_fluid_hmdb=True,
                )
            )
    evidence = _static_evidence_frame(rows)
    if config.chebi_json_path is not None:
        evidence = enrich_static_evidence_with_chebi(
            evidence,
            chebi_json_path=config.chebi_json_path,
            progress_callback=progress_callback,
        )
    evidence = add_transport_specificity_columns(evidence)
    _progress(progress_callback, f"static evidence rows: {len(evidence)}")
    return evidence


def enrich_static_evidence_with_chebi(
    static_evidence: pd.DataFrame,
    *,
    chebi_json_path: str | Path = DEFAULT_CHEBI_JSON,
    progress_callback: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Add ChEBI ontology role flags to an existing static evidence table.

    This is intentionally a pure TSV/JSON enrichment step.  It does not parse
    HMDB and can therefore update existing static registries reproducibly.
    ChEBI roles are ontology-derived from direct ``has role`` edges and
    ``is_a`` ancestry, with name patterns used only as a last defensive layer.
    Unmapped transformed compounds can inherit an undesirable-exogenous flag
    from an embedded ChEBI parent name (for example, a glutathione conjugate of
    a drug). The inferred parent is kept in dedicated provenance columns and
    never replaces the exact compound's ChEBI identifier.
    """

    evidence = static_evidence.copy()
    chebi_ids = set()
    for value in evidence.get("chebi_id", pd.Series(dtype=object)).dropna():
        chebi_ids.update(_split_identifier_values(value))
    query_names: set[str] = set()
    query_xrefs: set[str] = set()
    for row in evidence.to_dict(orient="records"):
        query_names.update(_chebi_query_names_for_row(row))
        query_xrefs.update(_chebi_query_xrefs_for_row(row))
    annotations = load_chebi_annotations(
        chebi_json_path,
        chebi_ids=chebi_ids,
        query_names=query_names,
        query_xrefs=query_xrefs,
        progress_callback=progress_callback,
    )
    rows: list[dict[str, object]] = []
    for row in evidence.to_dict(orient="records"):
        annotation = _best_chebi_annotation_for_row(row, annotations)
        enriched = dict(row)
        original_labels = set(
            _split_text_values(enriched.get("static_labels"))
        )
        had_prior_enrichment = any(
            label.startswith("chebi_") or label.startswith("inferred_")
            for label in original_labels
        )
        base_labels = {
            label
            for label in original_labels
            if not label.startswith("chebi_")
            and not label.startswith("inferred_")
            and not label.startswith("metabolic_role_")
        }
        enriched["static_labels"] = _join(sorted(base_labels))
        enriched["static_reason"] = _strip_chebi_enrichment_reason(
            enriched.get("static_reason")
        )
        enriched["is_drug_or_xenobiotic"] = bool(
            "drug_or_xenobiotic" in base_labels
            or (
                not had_prior_enrichment
                and _as_bool(row.get("is_drug_or_xenobiotic"))
            )
        )
        parent_inference = (
            _best_chebi_parent_inference_for_row(row, annotations)
            if annotation is None
            else None
        )
        direct_undesired = (
            _chebi_annotation_is_undesired_for_row(annotation, enriched)
            if annotation is not None
            else False
        )
        if annotation is not None:
            enriched["chebi_id"] = annotation.chebi_id
        enriched.update(
            _chebi_annotation_columns(
                annotation,
                is_undesired_exogenous=direct_undesired,
            )
        )
        enriched.update(_chebi_parent_inference_columns(parent_inference))
        if annotation is not None:
            enriched["is_drug_or_xenobiotic"] = bool(
                _as_bool(enriched.get("is_drug_or_xenobiotic"))
                or direct_undesired
            )
            labels = set(_split_text_values(enriched.get("static_labels")))
            labels.update(
                _chebi_static_labels(
                    annotation,
                    is_undesired_exogenous=direct_undesired,
                )
            )
            enriched["static_labels"] = _join(sorted(labels))
            reason = _as_text(enriched.get("static_reason"))
            chebi_reason = _chebi_reason(
                annotation,
                is_undesired_exogenous=direct_undesired,
            )
            enriched["static_reason"] = (
                f"{reason}; {chebi_reason}" if reason else chebi_reason
            )
        if parent_inference is not None:
            enriched["is_drug_or_xenobiotic"] = True
            labels = set(_split_text_values(enriched.get("static_labels")))
            labels.update(
                (
                    "inferred_undesired_exogenous_derivative",
                    "inferred_parent_chebi_mapped",
                )
            )
            enriched["static_labels"] = _join(sorted(labels))
            reason = _as_text(enriched.get("static_reason"))
            parent_reason = _chebi_parent_inference_reason(parent_inference)
            enriched["static_reason"] = (
                f"{reason}; {parent_reason}" if reason else parent_reason
            )
        semantic_mapping = _chebi_mapping_semantic_columns(enriched)
        enriched.update(semantic_mapping)
        metabolic_role = _database_metabolic_role_columns(enriched)
        enriched.update(metabolic_role)
        physiological_source = _physiological_source_role_columns(enriched)
        enriched.update(physiological_source)
        gateway_risk = _source_gateway_risk_columns(enriched)
        enriched.update(gateway_risk)
        labels = set(_split_text_values(enriched.get("static_labels")))
        labels.add(f"metabolic_role_{metabolic_role['metabolic_role_class']}")
        labels.add(
            "physiological_source_"
            f"{physiological_source['physiological_source_class']}"
        )
        if semantic_mapping["chebi_mapping_semantic_status"] == "mismatch":
            labels.add("chebi_semantic_mismatch")
        if gateway_risk["source_gateway_risk_class"] != "none":
            labels.add(
                f"source_gateway_risk_{gateway_risk['source_gateway_risk_class']}"
            )
        enriched["static_labels"] = _join(sorted(labels))
        reason = _as_text(enriched.get("static_reason"))
        role_reason = _database_metabolic_role_reason(metabolic_role)
        source_reason = _physiological_source_role_reason(physiological_source)
        semantic_reason = _chebi_mapping_semantic_reason(semantic_mapping)
        gateway_reason = _source_gateway_risk_reason(gateway_risk)
        enriched["static_reason"] = "; ".join(
            part
            for part in (
                reason,
                semantic_reason,
                role_reason,
                source_reason,
                gateway_reason,
            )
            if part
        )
        rows.append(enriched)
    return add_transport_specificity_columns(
        _static_evidence_frame(
            rows,
            preferred_extra_columns=static_evidence.columns,
        )
    )


def refresh_static_evidence_derived_fields(
    static_evidence: pd.DataFrame,
) -> pd.DataFrame:
    """Recompute lightweight classifications without reloading HMDB or ChEBI."""

    rows: list[dict[str, object]] = []
    for raw_row in static_evidence.to_dict(orient="records"):
        row = dict(raw_row)
        row.update(_chebi_mapping_semantic_columns(row))
        row.update(_stored_chebi_safety_role_columns(row))
        labels = set(_split_text_values(row.get("static_labels")))
        had_database_enrichment = any(
            label.startswith("chebi_") or label.startswith("inferred_")
            for label in labels
        ) or bool(
            _as_text(row.get("chebi_id"))
            and any(
                _as_bool(row.get(column))
                for column in (
                    "is_chebi_drug",
                    "is_chebi_pharmaceutical",
                    "is_chebi_xenobiotic",
                    "is_chebi_toxin_or_poison",
                    "is_chebi_pesticide",
                    "is_chebi_pollutant_or_contaminant",
                    "is_chebi_carcinogen_or_mutagen",
                    "is_chebi_nutrient",
                    "is_chebi_food_component",
                    "is_chebi_vitamin",
                )
            )
        )
        base_drug_or_xenobiotic = bool(
            "drug_or_xenobiotic" in labels
            or (
                not had_database_enrichment
                and _as_bool(raw_row.get("is_drug_or_xenobiotic"))
            )
        )
        direct_undesired = _row_has_direct_undesired_chebi_evidence(row)
        row["is_chebi_undesired_exogenous"] = direct_undesired
        row["is_drug_or_xenobiotic"] = bool(
            base_drug_or_xenobiotic
            or direct_undesired
            or _as_bool(row.get("is_inferred_undesired_exogenous"))
        )
        # Downstream classifications must see the freshly resolved safety
        # fields, not stale values persisted by an earlier registry build.
        row.update(_database_metabolic_role_columns(row))
        row.update(_physiological_source_role_columns(row))
        row.update(_source_gateway_risk_columns(row))
        row.update(_physiological_metabolite_status_columns(row))
        labels.discard("chebi_undesired_exogenous")
        labels = {
            label
            for label in labels
            if not label.startswith("metabolic_role_")
            and not label.startswith("physiological_source_")
            and not label.startswith("source_gateway_risk_")
            and label != "chebi_semantic_mismatch"
        }
        if direct_undesired:
            labels.add("chebi_undesired_exogenous")
        labels.add(f"metabolic_role_{row['metabolic_role_class']}")
        labels.add(
            f"physiological_source_{row['physiological_source_class']}"
        )
        if row["chebi_mapping_semantic_status"] == "mismatch":
            labels.add("chebi_semantic_mismatch")
        if row["source_gateway_risk_class"] != "none":
            labels.add(
                f"source_gateway_risk_{row['source_gateway_risk_class']}"
            )
        row["static_labels"] = _join(sorted(labels))
        reason = _strip_metabolic_role_reason(row.get("static_reason"))
        reason = _strip_physiological_source_reason(reason)
        reason = _strip_chebi_semantic_reason(reason)
        role_reason = _database_metabolic_role_reason(row)
        source_reason = _physiological_source_role_reason(row)
        semantic_reason = _chebi_mapping_semantic_reason(row)
        gateway_reason = _source_gateway_risk_reason(row)
        row["static_reason"] = "; ".join(
            part
            for part in (
                reason,
                semantic_reason,
                role_reason,
                source_reason,
                gateway_reason,
            )
            if part
        )
        rows.append(row)
    return add_transport_specificity_columns(
        _static_evidence_frame(
            rows,
            preferred_extra_columns=static_evidence.columns,
        )
    )


def annotate_static_evidence_with_internal_producibility(
    model: cobra.Model,
    static_evidence: pd.DataFrame,
    *,
    medium: "MediumProfile | None" = None,
    solver: str = "glpk",
    tolerance: float = 1e-9,
    progress_callback: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Test whether flagged cofactor forms can be produced without importing them.

    The check is intentionally targeted to prosthetic-group candidates. For
    each candidate, its source exchange is closed, a temporary demand is placed
    on the corresponding intracellular form, and production is maximized under
    the supplied broad biological medium. Artificial pool gateways are disabled.
    A positive solution is only called ``supported`` when at least one active
    producer is gene-associated and no artificial gateway is required.
    """

    if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ValueError("tolerance must be finite and >= 0.")
    evidence = static_evidence.copy()
    defaults: dict[str, object] = {
        "internal_producibility": "not_applicable",
        "maximum_production_flux": math.nan,
        "production_compartment": "",
        "production_reactions": "",
        "production_requires_artificial_gateway": False,
        "production_gene_supported": False,
    }
    for column, default in defaults.items():
        if column not in evidence:
            evidence[column] = default

    targeted = evidence[
        evidence.apply(
            lambda row: _as_bool(row.get("is_prosthetic_group")),
            axis=1,
        )
    ]
    if targeted.empty:
        return refresh_static_evidence_derived_fields(evidence)

    from forward.io import configure_solver, copy_model
    from forward.reaction_expansion import is_artificial_objective_reaction
    from mediums.apply import apply_medium_profile

    working = copy_model(model)
    configure_solver(working, solver)
    if medium is not None:
        apply_medium_profile(working, medium)
    _progress(
        progress_callback,
        f"internal producibility checks start: candidates={len(targeted)}, solver={solver}",
    )
    records: dict[tuple[str, str], dict[str, object]] = {}
    for checked, row in enumerate(targeted.to_dict(orient="records"), start=1):
        key = (
            _as_text(row.get("exchange_reaction_id")),
            _as_text(row.get("model_metabolite_id")),
        )
        records[key] = _internal_producibility_record(
            working,
            row,
            tolerance=float(tolerance),
            is_artificial_objective_reaction=is_artificial_objective_reaction,
        )
        if checked % 20 == 0 or checked == len(targeted):
            _progress(
                progress_callback,
                f"internal producibility checks: {checked}/{len(targeted)}",
            )

    keys = list(
        zip(
            evidence["exchange_reaction_id"].astype(str),
            evidence["model_metabolite_id"].astype(str),
            strict=False,
        )
    )
    for column, default in defaults.items():
        evidence[column] = [
            records.get(key, {}).get(column, default)
            for key in keys
        ]
    return refresh_static_evidence_derived_fields(evidence)


def _internal_producibility_record(
    model: cobra.Model,
    row: Mapping[str, object],
    *,
    tolerance: float,
    is_artificial_objective_reaction,
) -> dict[str, object]:
    target_metabolites = _internal_counterpart_metabolites(
        model,
        _as_text(row.get("model_metabolite_id")),
    )
    if not target_metabolites:
        return {
            "internal_producibility": "ambiguous",
            "maximum_production_flux": math.nan,
            "production_compartment": "",
            "production_reactions": "",
            "production_requires_artificial_gateway": False,
            "production_gene_supported": False,
        }

    best_flux = 0.0
    best_target = None
    best_producers: tuple[str, ...] = ()
    best_gene_supported = False
    best_artificial = False
    exchange_id = _as_text(row.get("exchange_reaction_id"))
    gateway_ids = set(
        _split_tupleish(
            row.get("artificial_gateway_reaction_ids")
            or row.get("pool_gateway_reaction_ids")
        )
    )
    try:
        for target in target_metabolites:
            with model:
                if exchange_id in model.reactions:
                    reaction = model.reactions.get_by_id(exchange_id)
                    reaction.lower_bound = max(0.0, float(reaction.lower_bound))
                for reaction_id in gateway_ids:
                    if reaction_id in model.reactions:
                        model.reactions.get_by_id(reaction_id).bounds = (0.0, 0.0)
                demand = model.add_boundary(
                    target,
                    type="demand",
                    reaction_id=f"PRODUCIBILITY_DM_{target.id}",
                )
                model.objective = demand
                solution = model.optimize()
                value = (
                    float(solution.objective_value)
                    if str(solution.status).lower() == "optimal"
                    and solution.objective_value is not None
                    else 0.0
                )
                producers = tuple(
                    sorted(
                        str(reaction.id)
                        for reaction in target.reactions
                        if str(reaction.id) != str(demand.id)
                        and float(
                            reaction.metabolites.get(target, 0.0)
                            * solution.fluxes.get(str(reaction.id), 0.0)
                        )
                        > float(tolerance)
                    )
                )
                gene_supported = any(
                    bool(
                        str(
                            model.reactions.get_by_id(reaction_id).gene_reaction_rule
                        ).strip()
                    )
                    for reaction_id in producers
                )
                artificial = any(
                    reaction_id in gateway_ids
                    or is_artificial_objective_reaction(
                        model.reactions.get_by_id(reaction_id)
                    )
                    for reaction_id in producers
                )
                if value > best_flux:
                    best_flux = value
                    best_target = target
                    best_producers = producers
                    best_gene_supported = gene_supported
                    best_artificial = artificial
    except Exception:
        return {
            "internal_producibility": "ambiguous",
            "maximum_production_flux": math.nan,
            "production_compartment": "",
            "production_reactions": "",
            "production_requires_artificial_gateway": False,
            "production_gene_supported": False,
        }

    if best_flux <= float(tolerance):
        status = "unsupported"
    elif best_gene_supported and not best_artificial:
        status = "supported"
    else:
        status = "conditional"
    return {
        "internal_producibility": status,
        "maximum_production_flux": float(best_flux),
        "production_compartment": (
            str(best_target.compartment) if best_target is not None else ""
        ),
        "production_reactions": _join(best_producers),
        "production_requires_artificial_gateway": bool(best_artificial),
        "production_gene_supported": bool(best_gene_supported),
    }


def _internal_counterpart_metabolites(
    model: cobra.Model,
    metabolite_id: str,
) -> tuple[cobra.Metabolite, ...]:
    if metabolite_id not in model.metabolites:
        return ()
    source = model.metabolites.get_by_id(metabolite_id)
    source_base = _metabolite_compartmentless_id(str(source.id))
    source_name = _normalize_name(getattr(source, "name", ""))
    candidates = [
        metabolite
        for metabolite in model.metabolites
        if str(getattr(metabolite, "compartment", "")) not in {"e", "extracellular"}
        and (
            _metabolite_compartmentless_id(str(metabolite.id)) == source_base
            or (
                source_name
                and _normalize_name(getattr(metabolite, "name", "")) == source_name
            )
        )
    ]
    return tuple(sorted(candidates, key=lambda metabolite: str(metabolite.id)))


def _metabolite_compartmentless_id(metabolite_id: str) -> str:
    text = str(metabolite_id)
    if re.fullmatch(r"MAM\d+[a-z]", text):
        return text[:-1]
    return re.sub(r"(?:_|\[)[a-z]+\\]?$", "", text, flags=re.IGNORECASE)


def _static_evidence_frame(
    rows: Iterable[Mapping[str, object]],
    *,
    preferred_extra_columns: Iterable[object] = (),
) -> pd.DataFrame:
    """Order canonical fields first while retaining provider extensions."""

    frame = pd.DataFrame(list(rows))
    missing_columns = [
        column for column in STATIC_EVIDENCE_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        # Extend the frame in one allocation. Repeated column insertion makes
        # wide provider registries heavily fragmented and slows every rebuild.
        frame = frame.reindex(columns=[*frame.columns, *missing_columns])
    canonical = list(STATIC_EVIDENCE_COLUMNS)
    preferred_extras = [
        str(column)
        for column in preferred_extra_columns
        if str(column) in frame.columns and str(column) not in canonical
    ]
    trailing_extras = [
        str(column)
        for column in frame.columns
        if str(column) not in canonical and str(column) not in preferred_extras
    ]
    return frame.loc[:, [*canonical, *preferred_extras, *trailing_extras]]


def load_chebi_annotations(
    chebi_json_path: str | Path,
    *,
    chebi_ids: Iterable[object],
    query_names: Iterable[object] = (),
    query_xrefs: Iterable[object] = (),
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, ChEBIAnnotation]:
    """Return ontology-derived annotations for requested ChEBI IDs.

    ChEBI's JSON export is an ontology graph.  We classify compounds by
    following ``is_a`` ancestry and ``has role`` edges, instead of relying on
    fragile name regexes.  Name matching is still used inside
    ``_label_matches_any`` as a defensive fallback for ontology variants.
    """

    normalized_ids = {
        normalized
        for value in chebi_ids
        for normalized in [_normalize_chebi_id(value)]
        if normalized
    }
    normalized_query_names = {
        normalized
        for value in query_names
        for normalized in [_normalize_chebi_lookup_text(value)]
        if normalized
    }
    normalized_query_xrefs = {
        normalized
        for value in query_xrefs
        for normalized in [_normalize_chebi_xref(value)]
        if normalized
    }
    embedded_parent_terms = _chebi_embedded_parent_terms(normalized_query_names)
    if not normalized_ids and not normalized_query_names and not normalized_query_xrefs:
        return {}
    path = Path(chebi_json_path)
    if not path.exists():
        raise FileNotFoundError(f"ChEBI JSON file does not exist: {path}")
    _progress(
        progress_callback,
        "loading ChEBI ontology: "
        f"path={path}, requested_ids={len(normalized_ids)}, "
        f"query_names={len(normalized_query_names)}, query_xrefs={len(normalized_query_xrefs)}",
    )
    with path.open() as handle:
        payload = json.load(handle)
    graph = (payload.get("graphs") or [{}])[0]
    labels: dict[str, str] = {}
    lookup_names_by_id: dict[str, set[str]] = defaultdict(set)
    lookup_xrefs_by_id: dict[str, set[str]] = defaultdict(set)
    name_to_ids: dict[str, set[str]] = defaultdict(set)
    xref_to_ids: dict[str, set[str]] = defaultdict(set)
    for node in graph.get("nodes", []):
        chebi_id = _normalize_chebi_id(node.get("id"))
        if not chebi_id:
            continue
        labels[chebi_id] = str(node.get("lbl", "") or "")
        for name in _chebi_node_lookup_names(node):
            normalized_name = _normalize_chebi_lookup_text(name)
            if normalized_name:
                lookup_names_by_id[chebi_id].add(normalized_name)
                name_to_ids[normalized_name].add(chebi_id)
                if normalized_name in embedded_parent_terms:
                    normalized_ids.add(chebi_id)
        for xref in _chebi_node_lookup_xrefs(node):
            normalized_xref = _normalize_chebi_xref(xref)
            if normalized_xref:
                lookup_xrefs_by_id[chebi_id].add(normalized_xref)
                xref_to_ids[normalized_xref].add(chebi_id)
    for query_name in normalized_query_names:
        normalized_ids.update(name_to_ids.get(query_name, set()))
    for query_xref in normalized_query_xrefs:
        normalized_ids.update(xref_to_ids.get(query_xref, set()))
    parents: dict[str, set[str]] = defaultdict(set)
    roles: dict[str, set[str]] = defaultdict(set)
    for edge in graph.get("edges", []):
        subject = _normalize_chebi_id(edge.get("sub"))
        object_id = _normalize_chebi_id(edge.get("obj"))
        if not subject or not object_id:
            continue
        pred = str(edge.get("pred", ""))
        if pred == "is_a":
            parents[subject].add(object_id)
        elif pred.endswith("RO_0000087"):
            roles[subject].add(object_id)
    annotations: dict[str, ChEBIAnnotation] = {}
    for chebi_id in sorted(normalized_ids):
        if chebi_id not in labels:
            continue
        ancestor_ids = _chebi_ancestors(chebi_id, parents)
        direct_role_ids = set(roles.get(chebi_id, set()))
        role_ids = set(direct_role_ids)
        for role_id in list(direct_role_ids):
            role_ids.update(_chebi_ancestors(role_id, parents))
        # Some ChEBI classes are themselves subclasses of drug/nutrient/etc.
        role_ids.update(
            ancestor_id
            for ancestor_id in ancestor_ids
            if _is_role_like_chebi_label(labels.get(ancestor_id, ""))
        )
        role_labels = tuple(sorted({labels.get(role_id, "") for role_id in role_ids if labels.get(role_id, "")}))
        ancestor_labels = tuple(
            sorted(
                {
                    labels.get(ancestor_id, "")
                    for ancestor_id in ancestor_ids
                    if labels.get(ancestor_id, "")
                }
            )
        )
        label_pool = " | ".join(
            (labels.get(chebi_id, ""), *role_labels, *ancestor_labels)
        ).lower()
        is_carcinogen_or_mutagen = _label_matches_any(
            label_pool,
            (
                "carcinogenic agent",
                "carcinogen",
                "mutagen",
                # ChEBI does not assign an explicit carcinogenic role to every
                # N-nitrosamine. The chemical class is nevertheless unsuitable
                # as a default nutrient/source prior and is treated
                # conservatively as hazardous evidence.
                "nitrosamine",
                "n-nitroso compound",
            ),
        )
        is_pathogenetic_role = _label_matches_any(
            label_pool,
            (
                "aetiopathogenetic role",
                "etiopathogenetic role",
                "pathogenetic role",
            ),
        )
        annotations[chebi_id] = ChEBIAnnotation(
            chebi_id=chebi_id,
            label=labels.get(chebi_id, ""),
            lookup_names=tuple(sorted(lookup_names_by_id.get(chebi_id, set()))),
            lookup_xrefs=tuple(sorted(lookup_xrefs_by_id.get(chebi_id, set()))),
            role_labels=_compact_labels(role_labels),
            ancestor_labels=_compact_labels(ancestor_labels),
            is_drug=_label_matches_any(label_pool, ("drug",)),
            is_pharmaceutical=_label_matches_any(label_pool, ("pharmaceutical", "radiopharmaceutical")),
            is_xenobiotic=_label_matches_any(label_pool, ("xenobiotic",)),
            is_toxin_or_poison=_label_matches_any(label_pool, ("toxin", "poison")),
            is_pesticide=_label_matches_any(label_pool, ("pesticide",)),
            is_pollutant_or_contaminant=_label_matches_any(
                label_pool,
                ("pollutant", "contaminant"),
            ),
            is_carcinogen_or_mutagen=is_carcinogen_or_mutagen,
            is_pathogenetic_role=is_pathogenetic_role,
            is_carcinogen_or_pathogenetic=(
                is_carcinogen_or_mutagen or is_pathogenetic_role
            ),
            is_nutrient=_label_matches_any(label_pool, ("nutrient", "micronutrient", "macronutrient")),
            is_food_component=_label_matches_any(
                label_pool,
                ("food component", "food", "nutraceutical"),
            ),
            is_vitamin=_label_matches_any(label_pool, ("vitamin",)),
            is_cofactor=_label_matches_any(label_pool, ("cofactor",)),
        )
    _progress(
        progress_callback,
        f"loaded ChEBI annotations: matched={len(annotations)}/{len(normalized_ids)}",
    )
    return annotations


def _chebi_ancestors(
    chebi_id: str,
    parents: Mapping[str, set[str]],
    *,
    max_nodes: int = 5000,
) -> set[str]:
    ancestors: set[str] = set()
    stack = list(parents.get(chebi_id, set()))
    while stack and len(ancestors) < max_nodes:
        parent = stack.pop()
        if parent in ancestors:
            continue
        ancestors.add(parent)
        stack.extend(parents.get(parent, set()) - ancestors)
    return ancestors


def _best_chebi_annotation_for_row(
    row: Mapping[str, object],
    annotations: Mapping[str, ChEBIAnnotation],
) -> ChEBIAnnotation | None:
    for value in _split_identifier_values(row.get("chebi_id")):
        normalized = _normalize_chebi_id(value)
        if normalized and normalized in annotations:
            return annotations[normalized]
    query_names = {
        name
        for value in _chebi_query_names_for_row(row)
        for name in [_normalize_chebi_lookup_text(value)]
        if name
    }
    query_xrefs = {
        xref
        for value in _chebi_query_xrefs_for_row(row)
        for xref in [_normalize_chebi_xref(value)]
        if xref
    }
    candidates = [
        annotation
        for annotation in annotations.values()
        if query_names.intersection(annotation.lookup_names)
        or query_xrefs.intersection(annotation.lookup_xrefs)
    ]
    if candidates:
        return sorted(candidates, key=_chebi_annotation_priority, reverse=True)[0]
    return None


def _best_chebi_parent_inference_for_row(
    row: Mapping[str, object],
    annotations: Mapping[str, ChEBIAnnotation],
) -> ChEBIParentInference | None:
    """Infer an undesirable parent only from explicit derivative name structure.

    The parent alias must be a contiguous phrase within the candidate name,
    leave at least one transformation marker outside that phrase, and resolve
    to an undesirable ChEBI annotation. This avoids treating arbitrary partial
    name overlap as chemical parentage.
    """

    query_names = {
        normalized
        for value in _chebi_query_names_for_row(row)
        for normalized in [_normalize_chebi_lookup_text(value)]
        if normalized
    }
    matches: list[tuple[tuple[int, int, int], ChEBIParentInference]] = []
    for annotation in annotations.values():
        if not _is_unambiguously_undesired_parent(annotation):
            continue
        for parent_name in annotation.lookup_names:
            parent_tokens = tuple(parent_name.split())
            if not _is_specific_parent_name(parent_tokens):
                continue
            for query_name in query_names:
                query_tokens = tuple(query_name.split())
                remainder = _tokens_outside_contiguous_phrase(
                    query_tokens,
                    parent_tokens,
                )
                if remainder is None:
                    continue
                markers = _derivative_markers(remainder)
                if not markers:
                    continue
                confidence = 0.82 if len(parent_tokens) >= 2 else 0.72
                inference = ChEBIParentInference(
                    annotation=annotation,
                    matched_name=parent_name,
                    transformation_markers=markers,
                    confidence=confidence,
                )
                priority = (
                    len(parent_tokens),
                    len(parent_name),
                    len(annotation.role_labels),
                )
                matches.append((priority, inference))
    if not matches:
        return None
    return max(matches, key=lambda item: item[0])[1]


def _is_unambiguously_undesired_parent(annotation: ChEBIAnnotation) -> bool:
    """Exclude endogenous compounds that happen to also have a drug role."""

    if not annotation.is_undesired_exogenous:
        return False
    if (
        annotation.is_nutrient
        or annotation.is_food_component
        or annotation.is_vitamin
        or annotation.is_cofactor
    ):
        return False
    role_labels = {_normalize_name(label) for label in annotation.role_labels}
    if role_labels.intersection(
        {
            "endogenous metabolite",
            "fundamental metabolite",
            "human metabolite",
            "mammalian metabolite",
        }
    ):
        return False
    # A generic ChEBI "drug" role is too broad: dopamine and several fatty
    # acids have one. Require stronger exogenous evidence for inheritance.
    return bool(
        annotation.is_pharmaceutical
        or annotation.is_xenobiotic
        or annotation.is_toxin_or_poison
        or annotation.is_pesticide
        or annotation.is_pollutant_or_contaminant
        or annotation.is_carcinogen_or_pathogenetic
    )


def _chebi_annotation_is_undesired_for_row(
    annotation: ChEBIAnnotation,
    row: Mapping[str, object],
) -> bool:
    """Resolve ChEBI therapeutic roles against direct nutrient evidence."""

    enriched = dict(row)
    enriched.update(_chebi_annotation_columns(annotation))
    enriched["chebi_role_labels"] = _join(annotation.role_labels)
    return _row_has_direct_undesired_chebi_evidence(enriched)


def _row_has_direct_undesired_chebi_evidence(
    row: Mapping[str, object],
) -> bool:
    """Apply the same evidence hierarchy using stored ChEBI columns."""

    safety_roles = _stored_chebi_safety_role_columns(row)
    if any(
        _as_bool(row.get(column))
        for column in (
            "is_chebi_toxin_or_poison",
            "is_chebi_pesticide",
            "is_chebi_pollutant_or_contaminant",
        )
    ) or _as_bool(safety_roles["is_chebi_carcinogen_or_mutagen"]):
        return True
    if _direct_physiological_source_evidence(row):
        return False
    if any(
        _as_bool(row.get(column))
        for column in (
            "is_chebi_nutrient",
            "is_chebi_food_component",
            "is_chebi_vitamin",
        )
    ):
        return False
    normal_fluid_evidence = bool(
        _split_text_values(row.get("normal_biospecimens"))
        or _as_float(row.get("normal_concentration_count"), 0.0) > 0.0
    )
    if (
        _as_text(row.get("metabolite_role"))
        in {"core_blood_nutrient", "common_context_nutrient"}
        and normal_fluid_evidence
        and _as_bool(row.get("source_transport_supported"))
        and _as_bool(row.get("gene_associated_transport"))
    ):
        return False
    role_labels = {
        _normalize_name(label)
        for label in _split_text_values(row.get("chebi_role_labels"))
    }
    if (
        not _as_bool(row.get("is_chebi_xenobiotic"))
        and role_labels.intersection(
            {
                "endogenous metabolite",
                "fundamental metabolite",
                "human metabolite",
                "mammalian metabolite",
            }
        )
    ):
        return False
    return any(
        _as_bool(row.get(column))
        for column in (
            "is_chebi_drug",
            "is_chebi_pharmaceutical",
            # ChEBI's drug hierarchy can inherit ``xenobiotic`` into normal
            # metabolites, so it follows the same physiological exceptions.
            "is_chebi_xenobiotic",
        )
    )


def _direct_physiological_source_evidence(
    row: Mapping[str, object],
) -> tuple[str, ...]:
    """Return evidence for a directly observed, transportable nutrient source.

    ChEBI can assign ``drug`` or ``pharmaceutical`` roles to normal nutrients
    because they are also administered therapeutically. Such a generic role is
    not a safety contradiction when four independent observations agree:
    high-confidence identity, normal-fluid quantification, cell-entry support,
    and nutrient ontology. Hard hazard roles are resolved before this helper
    and therefore cannot be overridden by it.
    """

    mapping_method = _normalize_name(row.get("mapping_method"))
    mapping_confidence = _as_float(row.get("mapping_confidence"), 0.0)
    exact_identity = bool(
        mapping_confidence >= 0.9
        and mapping_method.startswith("exact ")
        and (_as_text(row.get("hmdb_id")) or _as_text(row.get("chebi_id")))
    )
    normal_fluid_measurement = bool(
        _as_float(row.get("normal_concentration_count"), 0.0) > 0.0
        and (
            _split_text_values(row.get("normal_biospecimens"))
            or _split_text_values(row.get("biospecimen_locations"))
        )
    )
    gene_supported_transport = bool(
        _as_bool(row.get("source_gene_supported_transport"))
        or (
            _as_bool(row.get("source_transport_supported"))
            and _as_bool(row.get("gene_associated_transport"))
        )
    )
    passive_transport = _as_bool(row.get("source_passive_transport_plausible"))
    source_transport = bool(gene_supported_transport or passive_transport)

    ontology_text = _normalize_name(
        " ".join(
            _as_text(row.get(column))
            for column in (
                "chebi_role_labels",
                "chebi_ancestor_labels",
                "taxonomy_direct_parent",
                "taxonomy_super_class",
                "taxonomy_class",
                "taxonomy_sub_class",
            )
        )
    )
    curated_nutrient = _as_text(row.get("metabolite_role")) in {
        "core_blood_nutrient",
        "common_context_nutrient",
    }
    explicit_nutrient_role = any(
        _as_bool(row.get(column))
        for column in (
            "is_chebi_nutrient",
            "is_chebi_food_component",
            "is_chebi_vitamin",
        )
    )
    hmdb_source_text = _normalize_name(
        " ".join(
            (
                _as_text(row.get("hmdb_source_terms")),
                _as_text(row.get("hmdb_source_paths")),
            )
        )
    )
    hmdb_food_source = bool(
        re.search(r"\bfood\b|\bdietary\b|\bnutrient\b", hmdb_source_text)
    )
    essential_or_dietary_ontology = bool(
        re.search(
            r"\bessential (?:fatty acid|amino acid|nutrient)\b"
            r"|\bdietary (?:fatty acid|amino acid|nutrient)\b",
            ontology_text,
        )
    )
    nutrient_ontology = bool(
        curated_nutrient
        or explicit_nutrient_role
        or hmdb_food_source
        or essential_or_dietary_ontology
    )
    if not all(
        (
            exact_identity,
            normal_fluid_measurement,
            source_transport,
            nutrient_ontology,
        )
    ):
        return ()

    evidence = [
        f"exact_identity:{mapping_method.replace(' ', '_')}",
        "normal_fluid_measurement",
        (
            "gene_supported_transport"
            if gene_supported_transport
            else "passive_transport"
        ),
    ]
    if curated_nutrient:
        evidence.append("curated_nutrient")
    elif explicit_nutrient_role:
        evidence.append("chebi_nutrient_role")
    elif hmdb_food_source:
        evidence.append("hmdb_food_source")
    else:
        evidence.append("essential_or_dietary_ontology")
    return tuple(evidence)


def _stored_chebi_safety_role_columns(
    row: Mapping[str, object],
) -> dict[str, bool]:
    """Split the legacy combined disease-role flag using stored ChEBI labels.

    ChEBI's ``pathogenetic role`` is broad and can annotate normal nutrients
    involved in disease biology. It is retained as diagnostic evidence, but
    only explicit carcinogen/mutagen roles are treated as hard safety evidence.
    """

    label_pool = " | ".join(
        (
            _as_text(row.get("chebi_role_labels")),
            _as_text(row.get("chebi_ancestor_labels")),
        )
    ).lower()
    has_specific_fields = (
        "is_chebi_carcinogen_or_mutagen" in row
        or "is_chebi_pathogenetic_role" in row
    )
    carcinogen_or_mutagen = bool(
        _as_bool(row.get("is_chebi_carcinogen_or_mutagen"))
        or _label_matches_any(
            label_pool,
            (
                "carcinogenic agent",
                "carcinogen",
                "mutagen",
                "nitrosamine",
                "n-nitroso compound",
            ),
        )
    )
    pathogenetic_role = bool(
        _as_bool(row.get("is_chebi_pathogenetic_role"))
        or _label_matches_any(
            label_pool,
            (
                "aetiopathogenetic role",
                "etiopathogenetic role",
                "pathogenetic role",
            ),
        )
    )
    if not has_specific_fields and not label_pool.strip(" |"):
        carcinogen_or_mutagen = _as_bool(
            row.get("is_chebi_carcinogen_or_pathogenetic")
        )
    return {
        "is_chebi_carcinogen_or_mutagen": bool(carcinogen_or_mutagen),
        "is_chebi_pathogenetic_role": bool(pathogenetic_role),
        "is_chebi_carcinogen_or_pathogenetic": bool(
            carcinogen_or_mutagen or pathogenetic_role
        ),
    }


def _chebi_annotation_columns(
    annotation: ChEBIAnnotation | None,
    *,
    is_undesired_exogenous: bool | None = None,
) -> dict[str, object]:
    if annotation is None:
        return {
            "chebi_label": "",
            "chebi_role_labels": "",
            "chebi_ancestor_labels": "",
            "is_chebi_drug": False,
            "is_chebi_pharmaceutical": False,
            "is_chebi_xenobiotic": False,
            "is_chebi_toxin_or_poison": False,
            "is_chebi_pesticide": False,
            "is_chebi_pollutant_or_contaminant": False,
            "is_chebi_carcinogen_or_mutagen": False,
            "is_chebi_pathogenetic_role": False,
            "is_chebi_carcinogen_or_pathogenetic": False,
            "is_chebi_nutrient": False,
            "is_chebi_food_component": False,
            "is_chebi_vitamin": False,
            "is_chebi_cofactor": False,
            "is_chebi_undesired_exogenous": False,
        }
    return {
        "chebi_label": annotation.label,
        "chebi_role_labels": _join(annotation.role_labels),
        "chebi_ancestor_labels": _join(annotation.ancestor_labels),
        "is_chebi_drug": annotation.is_drug,
        "is_chebi_pharmaceutical": annotation.is_pharmaceutical,
        "is_chebi_xenobiotic": annotation.is_xenobiotic,
        "is_chebi_toxin_or_poison": annotation.is_toxin_or_poison,
        "is_chebi_pesticide": annotation.is_pesticide,
        "is_chebi_pollutant_or_contaminant": annotation.is_pollutant_or_contaminant,
        "is_chebi_carcinogen_or_mutagen": annotation.is_carcinogen_or_mutagen,
        "is_chebi_pathogenetic_role": annotation.is_pathogenetic_role,
        "is_chebi_carcinogen_or_pathogenetic": annotation.is_carcinogen_or_pathogenetic,
        "is_chebi_nutrient": annotation.is_nutrient,
        "is_chebi_food_component": annotation.is_food_component,
        "is_chebi_vitamin": annotation.is_vitamin,
        "is_chebi_cofactor": annotation.is_cofactor,
        "is_chebi_undesired_exogenous": (
            annotation.is_undesired_exogenous
            if is_undesired_exogenous is None
            else bool(is_undesired_exogenous)
        ),
    }


def _chebi_parent_inference_columns(
    inference: ChEBIParentInference | None,
) -> dict[str, object]:
    if inference is None:
        return {
            "inferred_parent_chebi_id": "",
            "inferred_parent_chebi_label": "",
            "inferred_parent_match": "",
            "inferred_parent_mapping_method": "",
            "inferred_parent_mapping_confidence": 0.0,
            "is_inferred_undesired_exogenous": False,
        }
    return {
        "inferred_parent_chebi_id": inference.annotation.chebi_id,
        "inferred_parent_chebi_label": inference.annotation.label,
        "inferred_parent_match": inference.matched_name,
        "inferred_parent_mapping_method": "embedded_transformation_parent",
        "inferred_parent_mapping_confidence": inference.confidence,
        "is_inferred_undesired_exogenous": True,
    }


def _chebi_static_labels(
    annotation: ChEBIAnnotation,
    *,
    is_undesired_exogenous: bool | None = None,
) -> tuple[str, ...]:
    labels = ["chebi_ontology_mapped"]
    undesired = (
        annotation.is_undesired_exogenous
        if is_undesired_exogenous is None
        else bool(is_undesired_exogenous)
    )
    for flag, label in (
        (annotation.is_drug, "chebi_drug"),
        (annotation.is_pharmaceutical, "chebi_pharmaceutical"),
        (annotation.is_xenobiotic, "chebi_xenobiotic"),
        (annotation.is_toxin_or_poison, "chebi_toxin_or_poison"),
        (annotation.is_pesticide, "chebi_pesticide"),
        (annotation.is_pollutant_or_contaminant, "chebi_pollutant_or_contaminant"),
        (annotation.is_carcinogen_or_mutagen, "chebi_carcinogen_or_mutagen"),
        (annotation.is_pathogenetic_role, "chebi_pathogenetic_role"),
        (annotation.is_carcinogen_or_pathogenetic, "chebi_carcinogen_or_pathogenetic"),
        (annotation.is_nutrient, "chebi_nutrient"),
        (annotation.is_food_component, "chebi_food_component"),
        (annotation.is_vitamin, "chebi_vitamin"),
        (annotation.is_cofactor, "chebi_cofactor"),
        (undesired, "chebi_undesired_exogenous"),
    ):
        if flag:
            labels.append(label)
    return tuple(labels)


def _chebi_reason(
    annotation: ChEBIAnnotation,
    *,
    is_undesired_exogenous: bool | None = None,
) -> str:
    labels = _chebi_static_labels(
        annotation,
        is_undesired_exogenous=is_undesired_exogenous,
    )
    roles = annotation.role_labels[:8]
    return (
        f"ChEBI={annotation.chebi_id}; chebi_label={annotation.label}; "
        f"chebi_labels={_join(labels)}; chebi_roles={_join(roles)}"
    )


def _chebi_parent_inference_reason(inference: ChEBIParentInference) -> str:
    return (
        "inferred undesirable parent: "
        f"ChEBI={inference.annotation.chebi_id}; "
        f"parent_label={inference.annotation.label}; "
        f"matched_name={inference.matched_name}; "
        f"transformations={_join(inference.transformation_markers)}; "
        f"confidence={inference.confidence:.2f}"
    )


def _strip_chebi_enrichment_reason(value: object) -> str:
    """Remove prior generated enrichment suffixes before a reproducible rerun."""

    reason = _as_text(value)
    marker_positions = [
        position
        for marker in (
            "; ChEBI=",
            "; inferred undesirable parent:",
            "; metabolic role=",
            "ChEBI=",
            "inferred undesirable parent:",
            "metabolic role=",
        )
        for position in [reason.find(marker)]
        if position >= 0
    ]
    if marker_positions:
        reason = reason[: min(marker_positions)]
    return reason.rstrip("; ")


def _strip_metabolic_role_reason(value: object) -> str:
    reason = _as_text(value)
    marker = "; metabolic role="
    position = reason.find(marker)
    if position >= 0:
        reason = reason[:position]
    return reason.rstrip("; ")


def _strip_physiological_source_reason(value: object) -> str:
    reason = _as_text(value)
    marker = "; physiological source="
    position = reason.find(marker)
    if position >= 0:
        reason = reason[:position]
    return reason.rstrip("; ")


def _strip_chebi_semantic_reason(value: object) -> str:
    reason = _as_text(value)
    marker = "; ChEBI semantic mapping="
    position = reason.find(marker)
    if position >= 0:
        reason = reason[:position]
    return reason.rstrip("; ")


_SEMANTIC_NAME_STOPWORDS = frozenset(
    {
        "acid",
        "anion",
        "cation",
        "compound",
        "d",
        "ion",
        "l",
        "molecule",
        "r",
        "s",
        "salt",
    }
)


def _chebi_mapping_semantic_columns(
    row: Mapping[str, object],
) -> dict[str, object]:
    """Check that a ChEBI cross-reference names the same chemical entity.

    HMDB and GEM annotations occasionally contain stale or incorrect ChEBI
    cross-references. Raw identifiers remain preserved, but role assertions
    from an obvious name mismatch must not become nutrient or drug evidence.
    """

    chebi_id = _as_text(row.get("chebi_id"))
    chebi_label = _normalize_name(row.get("chebi_label"))
    candidate_names = tuple(
        name
        for name in (
            _normalize_name(row.get("model_metabolite_name")),
            _normalize_name(row.get("hmdb_name")),
        )
        if name
    )
    if not chebi_id or not chebi_label or not candidate_names:
        status = "not_assessable"
        similarity = math.nan
        usable = True
        reason = "identifier or comparable chemical name is unavailable"
    else:
        similarity = max(
            _chemical_name_similarity(candidate_name, chebi_label)
            for candidate_name in candidate_names
        )
        if similarity >= 0.50:
            status = "consistent"
            usable = True
            reason = "ChEBI label agrees with a GEM/HMDB chemical name"
        elif similarity < 0.28:
            status = "mismatch"
            usable = False
            reason = (
                "ChEBI label has no credible semantic overlap with the "
                "GEM/HMDB chemical names"
            )
        else:
            status = "uncertain"
            usable = True
            reason = "ChEBI label agreement is weak but not contradictory"
    return {
        "chebi_mapping_semantic_status": status,
        "chebi_name_similarity": float(similarity),
        "chebi_role_evidence_usable": bool(usable),
        "chebi_mapping_semantic_reason": reason,
    }


def _chemical_name_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if min(len(left), len(right)) >= 5 and (left in right or right in left):
        return 0.92
    left_tokens = {
        token
        for token in left.split()
        if token not in _SEMANTIC_NAME_STOPWORDS and len(token) > 1
    }
    right_tokens = {
        token
        for token in right.split()
        if token not in _SEMANTIC_NAME_STOPWORDS and len(token) > 1
    }
    token_score = (
        2.0
        * len(left_tokens & right_tokens)
        / max(1, len(left_tokens) + len(right_tokens))
    )
    sequence_score = SequenceMatcher(None, left, right).ratio()
    return min(1.0, max(token_score, 0.8 * sequence_score))


_CANONICAL_CURRENCY_NAMES = {
    "adp",
    "amp",
    "atp",
    "coa",
    "coenzyme a",
    "fad",
    "fadh2",
    "gdp",
    "gtp",
    "h",
    "h2o",
    "nad",
    "nadh",
    "nadp",
    "nadph",
    "orthophosphate",
    "pi",
    "ppi",
    "proton",
    "ubiquinol",
    "ubiquinone",
    "water",
}

_PHYSIOLOGIC_ELECTROLYTE_NAMES = frozenset(
    {
        "ca",
        "ca2",
        "calcium",
        "chloride",
        "cl",
        "copper",
        "cu",
        "cu2",
        "fe2",
        "fe3",
        "iron",
        "k",
        "magnesium",
        "mg",
        "mg2",
        "mn",
        "mn2",
        "na",
        "potassium",
        "selenate",
        "selenite",
        "sodium",
        "zn",
        "zn2",
        "zinc",
    }
)

_VITAMIN_SOURCE_NAMES = frozenset(
    {
        "ascorbate",
        "ascorbic acid",
        "biotin",
        "carnitine",
        "folate",
        "folic acid",
        "l carnitine",
        "nicotinamide",
        "nicotinate",
        "pantothenate",
        "pantothenic acid",
        "pyridoxal",
        "pyridoxine",
        "retinal",
        "retinol",
        "riboflavin",
        "thiamin",
        "thiamine",
    }
)

_PEPTIDE_RESIDUE_PREFIXES = frozenset(
    {
        "alanyl",
        "arginyl",
        "asparaginyl",
        "aspartyl",
        "cysteinyl",
        "glutaminyl",
        "glutamyl",
        "glycyl",
        "histidyl",
        "isoleucyl",
        "leucyl",
        "lysyl",
        "methionyl",
        "phenylalanyl",
        "prolyl",
        "seryl",
        "threonyl",
        "tryptophanyl",
        "tyrosyl",
        "valyl",
    }
)

_PEPTIDE_TERMINAL_AMINO_ACIDS = frozenset(
    {
        "alanine",
        "arginine",
        "asparagine",
        "aspartate",
        "aspartic acid",
        "cysteine",
        "glutamate",
        "glutamic acid",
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
    }
)


def _database_metabolic_role_columns(
    row: Mapping[str, object],
) -> dict[str, object]:
    """Classify intracellular carrier roles from database ontology fields.

    This classification intentionally does not decide graph reachability.
    Instead, it identifies compounds whose observation in a fluid is weak
    evidence for intact uptake: nucleotide phosphates, cofactor forms, and
    prosthetic groups.
    """

    name = _normalize_name(
        _first_nonempty(
            (
                row.get("model_metabolite_name"),
                row.get("hmdb_name"),
                row.get("chebi_label"),
            )
        )
    )
    ontology_text = _normalize_name(
        " ".join(
            _as_text(row.get(column))
            for column in (
                "chebi_label",
                "chebi_role_labels",
                "chebi_ancestor_labels",
                "taxonomy_direct_parent",
                "taxonomy_class",
                "taxonomy_sub_class",
                "hmdb_source_terms",
                "hmdb_source_paths",
                "hmdb_role_terms",
                "model_metabolite_name",
                "hmdb_name",
            )
        )
    )
    evidence: set[str] = set()
    polyglutamyl_folate = bool(
        re.search(
            r"\b(?:di|tri|tetra|penta|hexa|hepta)?glutamyl folate\b"
            r"|\bfolate glu \d+\b",
            ontology_text,
        )
    )
    physiologic_circulating_folate = bool(
        re.search(
            r"\b5 methyl thf\b|\b5 methyltetrahydrofol",
            ontology_text,
        )
        and (
            re.search(
                r"\bblood\b|\bserum\b|\bplasma\b",
                _normalize_name(
                    " ".join(
                        _as_text(row.get(column))
                        for column in (
                            "normal_biospecimens",
                            "biospecimen_locations",
                        )
                    )
                ),
            )
            or (
                _as_bool(row.get("source_transport_supported"))
                and _as_bool(row.get("gene_associated_transport"))
            )
        )
    )
    if polyglutamyl_folate:
        evidence.add("database_polyglutamyl_folate")
    if physiologic_circulating_folate:
        evidence.add("physiologic_circulating_folate")
    canonical_currency = name in _CANONICAL_CURRENCY_NAMES
    if canonical_currency:
        evidence.add("canonical_currency_name")

    intracellular_nucleotide = bool(
        re.search(
            r"\b(?:deoxy)?ribonucleotide(?:s)?\b"
            r"|\bmononucleotide(?:s)?\b"
            r"|\bnucleotide(?:s)?\b"
            r"|\bnucleoside(?: \d+)? (?:mono|di|tri)?phosphate(?:s)?\b"
            r"|\bribonucleoside (?:mono|di|tri)phosphate(?:s)?\b",
            ontology_text,
        )
    )
    if intracellular_nucleotide:
        evidence.add("database_nucleotide_phosphate_class")

    prosthetic_group = bool(
        re.search(r"\bprosthetic group\b|\blipoamide(?:s)?\b", ontology_text)
    )
    if prosthetic_group:
        evidence.add("database_prosthetic_group_class")

    cofactor_or_carrier = bool(
        canonical_currency
        or re.search(
            r"\bcoenzyme\b|\belectron carrier\b|\bprosthetic group\b"
            r"|\bfolic acids?\b|\bfolate\b|\btetrahydrofol"
            r"|\blipoamide(?:s)?\b|\blipoic acid\b"
            r"|\bcoenzyme a\b"
            r"|\b(?:acetyl|malonyl|methylmalonyl|benzoyl|[a-z0-9]+oyl) coa\b"
            r"|\bglutathione\b"
            r"|\bs adenosyl(?:methionine|homocysteine)\b"
            r"|\bflavin\b|\bcobalamin\b|\bcobamide\b"
            r"|\bquinone\b|\bquinol\b|\bheme\b"
            r"|\bphosphopantetheine\b|\bpyridoxal phosphate\b"
            r"|\bthiamin(?:e)? (?:pyro|di)phosphate\b",
            ontology_text,
        )
    )
    if cofactor_or_carrier:
        evidence.add("database_cofactor_or_carrier_class")

    vitamin_role = bool(
        _as_bool(row.get("is_chebi_vitamin"))
        or re.search(r"\bb vitamin\b|\bvitamin b\d+\b", ontology_text)
        or polyglutamyl_folate
        or physiologic_circulating_folate
    )
    vitamin_derived_cofactor = bool(cofactor_or_carrier and vitamin_role)
    if vitamin_derived_cofactor:
        evidence.add("database_vitamin_derived_cofactor")

    activated_vitamin_form = bool(
        re.search(
            r"\btetrahydrofol"
            r"|\b5 methyl thf\b"
            r"|\b(?:di|tri|tetra|penta|hexa|hepta)?glutamyl folate\b"
            r"|\bfolate glu \d+\b"
            r"|\bflavin adenine dinucleotide\b"
            r"|\bpyridoxal phosphate\b"
            r"|\bthiamin(?:e)? (?:pyro|di)phosphate\b"
            r"|\bcobamamide\b",
            ontology_text,
        )
        and not physiologic_circulating_folate
    )
    importable_vitamin_precursor = bool(
        (vitamin_role or physiologic_circulating_folate)
        and not canonical_currency
        and not intracellular_nucleotide
        and not prosthetic_group
        and not activated_vitamin_form
        and not _as_bool(row.get("is_activated_cofactor"))
        and not _as_bool(row.get("is_nucleotide_sugar"))
        and not _as_bool(row.get("is_phosphorylated_intermediate"))
    )
    if importable_vitamin_precursor:
        evidence.add("database_importable_vitamin_precursor")

    if canonical_currency:
        role_class = "canonical_currency"
    elif prosthetic_group:
        role_class = "prosthetic_group"
    elif intracellular_nucleotide:
        role_class = "intracellular_nucleotide"
    elif importable_vitamin_precursor:
        role_class = "importable_vitamin_precursor"
    elif vitamin_derived_cofactor:
        role_class = "vitamin_derived_cofactor"
    elif cofactor_or_carrier:
        role_class = "cofactor_or_carrier"
    else:
        role_class = "ordinary_metabolite"

    return {
        "metabolic_role_class": role_class,
        "is_cofactor_or_carrier": cofactor_or_carrier,
        "is_intracellular_nucleotide": intracellular_nucleotide,
        "is_vitamin_derived_cofactor": vitamin_derived_cofactor,
        "is_importable_vitamin_precursor": importable_vitamin_precursor,
        "is_physiologic_circulating_folate": physiologic_circulating_folate,
        "is_prosthetic_group": prosthetic_group,
        "is_canonical_currency": canonical_currency,
        "metabolic_role_evidence": _join(sorted(evidence)),
    }


def _physiological_source_role_columns(
    row: Mapping[str, object],
) -> dict[str, object]:
    """Classify whether an extracellular compound is a plausible source.

    Fluid detection and transport are deliberately not used as nutrient
    labels here. A bile acid, signaling lipid, or peptide can circulate and
    enter cells without being a biologically sensible default medium source.
    The resulting classes provide graded evidence; they are not hard filters.
    """

    name = _normalize_name(
        _first_nonempty(
            (
                row.get("model_metabolite_name"),
                row.get("hmdb_name"),
                row.get("chebi_label"),
            )
        )
    )
    ontology_text = _normalize_name(
        " ".join(
            _as_text(row.get(column))
            for column in (
                "model_metabolite_name",
                "hmdb_name",
                "chebi_label",
                "chebi_role_labels",
                "chebi_ancestor_labels",
                "taxonomy_direct_parent",
                "taxonomy_super_class",
                "taxonomy_class",
                "taxonomy_sub_class",
                "hmdb_source_terms",
                "hmdb_source_paths",
                "hmdb_role_terms",
            )
        )
    )
    peptide_structure_text = _normalize_name(
        " ".join(
            _as_text(row.get(column))
            for column in (
                "model_metabolite_name",
                "hmdb_name",
                "chebi_label",
                "chebi_ancestor_labels",
                "taxonomy_direct_parent",
            )
        )
    )
    evidence: set[str] = set()
    chebi_role_usable = _as_bool(
        row.get("chebi_role_evidence_usable", True)
    )
    direct_source_evidence = _direct_physiological_source_evidence(row)
    if direct_source_evidence:
        evidence.update(direct_source_evidence)

    small_peptide = bool(
        (
            re.search(
                r"\bdipeptide\b|\btripeptide\b|\boligopeptide\b"
                r"|\bpeptide\b|\bpeptides\b",
                peptide_structure_text,
            )
            or _looks_like_short_peptide_name(name)
        )
        and not re.search(r"\bpeptide transporter\b", peptide_structure_text)
    )
    if small_peptide:
        evidence.add("database_small_peptide_class")

    bile_acid = bool(
        re.search(
            r"\bbile acid\b|\bbile acids\b|\bcholanic acid conjugate\b"
            r"|\bglycinated bile\b|\btaurine conjugated bile\b",
            ontology_text,
        )
    )
    if bile_acid:
        evidence.add("database_bile_acid_class")

    lipid_mediator = bool(
        re.search(
            r"\beicosanoid\b|\bprostaglandin\b|\bthromboxane\b"
            r"|\bleukotriene\b|\bresolvin\b|\bprotectin\b"
            r"|\bsteroid hormone\b|\bhormone\b",
            ontology_text,
        )
    )
    if lipid_mediator:
        evidence.add("database_lipid_mediator_or_hormone_class")

    lysophospholipid = bool(
        re.search(
            r"\blysophosphatidyl[a-z0-9]*\b|\blysophospholipid\b"
            r"|\bmonoacylglycerophospho\b"
            r"|\b1 o acyl sn glycero 3 phosphocholine\b"
            r"|\b2 o acyl sn glycero 3 phosphocholine\b",
            ontology_text,
        )
    )
    if lysophospholipid:
        evidence.add("database_lysophospholipid_class")

    endogenous_conjugate = bool(
        re.search(
            r"\bn acylglycine\b|\bglycinated bile\b"
            r"|\bsteroid sulfates?\b|\bsulfated steroids?\b"
            r"|\bglucuronide\b|\bmercapturic acid\b"
            r"|\bglutathione conjugate\b",
            ontology_text,
        )
    )
    if endogenous_conjugate:
        evidence.add("database_endogenous_conjugate_class")

    inorganic_ion = bool(
        re.search(
            r"\binorganic ion\b|\bmonoatomic (?:cation|anion|ion)\b"
            r"|\belemental molecular entity\b",
            ontology_text,
        )
    )
    physiologic_electrolyte = bool(
        inorganic_ion and name in _PHYSIOLOGIC_ELECTROLYTE_NAMES
    )
    other_inorganic_ion = bool(inorganic_ion and not physiologic_electrolyte)
    if physiologic_electrolyte:
        evidence.add("curated_physiologic_electrolyte")
    elif other_inorganic_ion:
        evidence.add("database_noncanonical_inorganic_ion")

    role = _as_text(row.get("metabolite_role"))
    nutrient_or_vitamin = bool(
        direct_source_evidence
        or role in {"core_blood_nutrient", "common_context_nutrient"}
        or _as_bool(row.get("is_importable_vitamin_precursor"))
        or _as_bool(row.get("is_physiologic_circulating_folate"))
        or name in _VITAMIN_SOURCE_NAMES
        or (
            chebi_role_usable
            and any(
                _as_bool(row.get(column))
                for column in (
                    "is_chebi_nutrient",
                    "is_chebi_food_component",
                    "is_chebi_vitamin",
                )
            )
        )
    )
    if nutrient_or_vitamin:
        evidence.add("database_or_curated_nutrient_source")

    chebi_undesired = bool(
        chebi_role_usable
        and any(
            _as_bool(row.get(column))
            for column in (
                "is_chebi_undesired_exogenous",
                "is_chebi_toxin_or_poison",
                "is_chebi_pesticide",
                "is_chebi_pollutant_or_contaminant",
                "is_chebi_carcinogen_or_mutagen",
            )
        )
    )
    undesired = bool(
        chebi_undesired
        or _as_bool(row.get("is_inferred_undesired_exogenous"))
        or (
            _as_bool(row.get("is_drug_or_xenobiotic"))
            and row.get("chebi_mapping_semantic_status") != "mismatch"
        )
    )
    externally_supported_nonproduced = _externally_supported_nonproduced_form(row)
    environmental_currency = (
        _as_text(row.get("supply_class")) == "environmental_currency"
    )
    intracellular = not (
        externally_supported_nonproduced or environmental_currency
    ) and any(
        _as_bool(row.get(column))
        for column in (
            "is_canonical_currency",
            "is_prosthetic_group",
            "is_intracellular_nucleotide",
            "is_activated_cofactor",
            "is_nucleotide_sugar",
            "is_phosphorylated_intermediate",
            "is_polymer_or_storage",
        )
    )

    if undesired:
        source_class = "undesired_exogenous"
    elif intracellular:
        source_class = "intracellular_or_cofactor"
    elif small_peptide:
        source_class = "small_peptide"
    elif bile_acid:
        source_class = "bile_acid_or_conjugate"
    elif lipid_mediator:
        source_class = "lipid_mediator_or_hormone"
    elif lysophospholipid:
        source_class = "lysophospholipid"
    elif endogenous_conjugate:
        source_class = "endogenous_metabolic_conjugate"
    elif physiologic_electrolyte:
        source_class = "physiologic_electrolyte"
    elif nutrient_or_vitamin:
        source_class = "nutrient_or_vitamin"
    elif other_inorganic_ion:
        source_class = "other_inorganic_ion"
    else:
        source_class = "ordinary_or_unknown"

    return {
        "physiological_source_class": source_class,
        "is_small_peptide": small_peptide,
        "is_bile_acid_or_conjugate": bile_acid,
        "is_lipid_mediator_or_hormone": lipid_mediator,
        "is_lysophospholipid": lysophospholipid,
        "is_endogenous_metabolic_conjugate": endogenous_conjugate,
        "is_physiologic_electrolyte": physiologic_electrolyte,
        "is_other_inorganic_ion": other_inorganic_ion,
        "is_nutrient_or_vitamin_source": nutrient_or_vitamin,
        "physiological_source_evidence": _join(sorted(evidence)),
        "direct_physiological_source_support": bool(direct_source_evidence),
        "direct_physiological_source_evidence": _join(
            direct_source_evidence
        ),
    }


def _physiological_metabolite_status_columns(
    row: Mapping[str, object],
) -> dict[str, object]:
    """Separate molecule legitimacy from how the GEM represents it downstream."""

    undesired = bool(
        _row_has_direct_undesired_chebi_evidence(row)
        or _as_bool(row.get("is_inferred_undesired_exogenous"))
    )
    normal_measurement = bool(
        _as_float(row.get("normal_concentration_count"), 0.0) > 0.0
        or _split_text_values(row.get("normal_biospecimens"))
    )
    curated_source = bool(
        _as_bool(row.get("is_nutrient_or_vitamin_source"))
        or _as_bool(row.get("is_physiologic_electrolyte"))
        or _as_bool(row.get("is_physiologic_circulating_folate"))
    )
    mapping_confidence = _as_float(row.get("mapping_confidence"), 0.0)
    mapped = bool(
        _as_text(row.get("hmdb_id"))
        or _as_text(row.get("chebi_id"))
        or mapping_confidence >= 0.75
    )
    if undesired:
        status = "contradicted"
    elif mapped and (normal_measurement or curated_source):
        status = "supported"
    else:
        status = "uncertain"

    supply_class = _as_text(row.get("supply_class"))
    source_policy = _as_text(row.get("source_policy"))
    source_allowed = _as_bool(row.get("source_allowed_before_evidence"))
    artificial_candidate = bool(
        _as_bool(row.get("artificial_or_pool_metabolite"))
        or _as_bool(row.get("aggregate_or_pool_gateway"))
    )
    producibility = _as_text(row.get("internal_producibility"))
    if (
        undesired
        or artificial_candidate
        or supply_class in {"catalytic_carrier", "artificial_pool"}
        or source_policy == "forbidden"
    ):
        eligibility = "forbidden"
    elif not source_allowed:
        eligibility = "forbidden"
    elif status == "supported" and (
        producibility != "supported"
        or not _as_bool(row.get("is_prosthetic_group"))
    ):
        eligibility = "allowed"
    else:
        eligibility = "penalized"
    return {
        "physiological_metabolite_status": status,
        "source_eligibility": eligibility,
    }


def _looks_like_short_peptide_name(name: str) -> bool:
    """Recognize systematic residue names when ontology mapping is absent."""

    tokens = name.split()
    if len(tokens) < 2 or len(tokens) > 5:
        return False
    for terminal_length in (1, 2):
        if len(tokens) <= terminal_length:
            continue
        terminal = " ".join(tokens[-terminal_length:])
        prefixes = tokens[:-terminal_length]
        if (
            terminal in _PEPTIDE_TERMINAL_AMINO_ACIDS
            and all(token in _PEPTIDE_RESIDUE_PREFIXES for token in prefixes)
        ):
            return True
    return False


_D_AMINO_ACID_NAMES = frozenset(
    {
        "alanine",
        "arginine",
        "asparagine",
        "aspartate",
        "aspartic acid",
        "citrulline",
        "cysteine",
        "glutamate",
        "glutamic acid",
        "glutamine",
        "histidine",
        "isoleucine",
        "leucine",
        "lysine",
        "methionine",
        "ornithine",
        "phenylalanine",
        "proline",
        "serine",
        "threonine",
        "tryptophan",
        "tyrosine",
        "valine",
    }
)


def _source_gateway_risk_columns(
    row: Mapping[str, object],
) -> dict[str, object]:
    """Classify intact-source forms that can bypass realistic nutrient entry.

    These are evidence rules, not structural exclusions. They reduce the
    source prior while retaining candidates for contexts with direct evidence.
    """

    name = _normalize_name(
        _first_nonempty(
            (
                row.get("model_metabolite_name"),
                row.get("hmdb_name"),
                row.get("chebi_label"),
            )
        )
    )
    ontology_text = _normalize_name(
        " ".join(
            _as_text(row.get(column))
            for column in (
                "model_metabolite_name",
                "hmdb_name",
                "chebi_label",
                "taxonomy_direct_parent",
                "taxonomy_class",
                "taxonomy_sub_class",
                "metabolic_role_class",
            )
        )
    )
    gene_supported = bool(
        _as_bool(row.get("gene_supported_transport"))
        or (
            _as_bool(row.get("gene_associated_transport"))
            and _split_text_values(row.get("transport_gene_ids"))
        )
    )
    physiologic_folate = _as_bool(
        row.get("is_physiologic_circulating_folate")
    )
    polyglutamyl_folate = bool(
        re.search(
            r"\b(?:di|tri|tetra|penta|hexa|hepta)?glutamyl folate\b"
            r"|\bfolate glu \d+\b",
            ontology_text,
        )
    )
    free_carnitine = bool(re.fullmatch(r"(?:l |s )?carnitine", name))
    acylcarnitine = bool(
        not free_carnitine
        and re.search(r"\bcarnitine\b|\bcarnitinium\b", ontology_text)
    )
    complex_lipid_cargo = bool(
        re.search(
            r"\bcholesteryl\b|\bcholesterol ester\b|\bcardiolipin\b"
            r"|\btriacylglycerol\b|\btriglyceride\b|\bchylomicron\b"
            r"|\blipoprotein\b",
            ontology_text,
        )
    )
    d_amino_acid = False
    d_match = re.match(r"^d ([a-z ]+)$", name)
    if d_match:
        d_amino_acid = d_match.group(1).strip() in _D_AMINO_ACID_NAMES

    risks: list[tuple[float, str]] = []
    if polyglutamyl_folate:
        risks.append(
            (
                1.0,
                "polyglutamyl folate is an intracellular retained form, not a "
                "plausible intact nutrient",
            )
        )
    importable_nonproduced_form = _externally_supported_nonproduced_form(row)
    environmental_currency = (
        _as_text(row.get("supply_class")) == "environmental_currency"
    )
    if (
        not physiologic_folate
        and not importable_nonproduced_form
        and not environmental_currency
        and any(
            _as_bool(row.get(column))
            for column in (
                "is_canonical_currency",
                "is_prosthetic_group",
                "is_intracellular_nucleotide",
                "is_activated_cofactor",
                "is_nucleotide_sugar",
            )
        )
    ):
        risks.append(
            (
                0.85,
                "activated intracellular cofactor/carrier form lacks a "
                "physiologic intact-source role",
            )
        )
    elif (
        not physiologic_folate
        and not importable_nonproduced_form
        and not environmental_currency
        and _as_bool(row.get("is_cofactor_or_carrier"))
    ):
        risks.append(
            (
                0.65,
                "cofactor/carrier form requires direct intact-transport evidence",
            )
        )
    if acylcarnitine:
        risks.append(
            (
                0.35 if gene_supported else 0.65,
                "acylcarnitine is a circulating metabolic state marker and "
                "requires molecular-form-specific transport evidence",
            )
        )
    if complex_lipid_cargo:
        risks.append(
            (
                0.40 if gene_supported else 0.70,
                "complex lipid cargo requires particle or molecular-form-specific "
                "cell-entry evidence",
            )
        )
    if d_amino_acid:
        risks.append(
            (
                0.65,
                "nonphysiological D-amino-acid stereoisomer requires direct "
                "context and transport evidence",
            )
        )

    score = max((risk for risk, _reason in risks), default=0.0)
    if score >= 0.7:
        risk_class = "high"
    elif score >= 0.4:
        risk_class = "moderate"
    elif score > 0.0:
        risk_class = "low"
    else:
        risk_class = "none"
    return {
        "is_polyglutamyl_folate": polyglutamyl_folate,
        "is_acylcarnitine": acylcarnitine,
        "is_complex_lipid_cargo": complex_lipid_cargo,
        "is_nonphysiological_amino_acid_stereoisomer": d_amino_acid,
        "source_gateway_risk_class": risk_class,
        "source_gateway_risk_score": float(score),
        "source_gateway_risk_reason": " | ".join(
            reason
            for _risk, reason in sorted(risks, reverse=True)
        ),
    }


def _source_gateway_risk_reason(
    classification: Mapping[str, object],
) -> str:
    risk_class = _as_text(classification.get("source_gateway_risk_class"))
    if not risk_class or risk_class == "none":
        return ""
    return (
        f"source gateway risk={risk_class} "
        f"({float(classification.get('source_gateway_risk_score', 0.0)):.3g}); "
        f"{classification.get('source_gateway_risk_reason', '')}"
    )


def _chebi_mapping_semantic_reason(
    classification: Mapping[str, object],
) -> str:
    status = _as_text(classification.get("chebi_mapping_semantic_status"))
    if not status or status == "not_assessable":
        return ""
    similarity = _as_float(
        classification.get("chebi_name_similarity"),
        math.nan,
    )
    similarity_text = (
        f"{similarity:.3g}" if math.isfinite(similarity) else "NA"
    )
    return (
        f"ChEBI semantic mapping={status} "
        f"(name_similarity={similarity_text}); "
        f"{classification.get('chebi_mapping_semantic_reason', '')}"
    )


def _database_metabolic_role_reason(
    classification: Mapping[str, object],
) -> str:
    return (
        f"metabolic role={classification['metabolic_role_class']}; "
        f"role_evidence={classification['metabolic_role_evidence'] or 'none'}"
    )


def _physiological_source_role_reason(
    classification: Mapping[str, object],
) -> str:
    return (
        f"physiological source={classification['physiological_source_class']}; "
        "source_evidence="
        f"{classification['physiological_source_evidence'] or 'none'}"
    )


def _compact_labels(labels: Iterable[str], *, max_labels: int = 24) -> tuple[str, ...]:
    kept = [label for label in sorted(set(labels)) if label]
    return tuple(kept[:max_labels])


def _is_role_like_chebi_label(label: str) -> bool:
    text = str(label).lower()
    return any(
        token in text
        for token in (
            "role",
            "drug",
            "xenobiotic",
            "nutrient",
            "vitamin",
            "cofactor",
            "toxin",
            "poison",
            "pesticide",
            "pollutant",
            "contaminant",
            "carcinogenic",
            "carcinogen",
            "mutagen",
            "pathogenetic",
            "aetiopathogenetic",
            "etiopathogenetic",
            "pharmaceutical",
            "food",
        )
    )


def _chebi_annotation_priority(annotation: ChEBIAnnotation) -> tuple[int, int, int]:
    """Prefer specific, interpretable ChEBI matches when a name has aliases."""

    return (
        int(annotation.is_undesired_exogenous),
        int(annotation.is_nutrient or annotation.is_food_component),
        len(annotation.role_labels),
    )


def _chebi_query_names_for_row(row: Mapping[str, object]) -> tuple[str, ...]:
    """Return exact ChEBI label/synonym queries derived from GEM/HMDB names."""

    names: list[str] = []
    for column in ("chebi_label", "hmdb_name", "model_metabolite_name"):
        text = _as_text(row.get(column))
        if not text:
            continue
        names.append(text)
        names.extend(re.findall(r"\(([^()]*)\)", text))
    expanded: list[str] = []
    for name in names:
        normalized = _normalize_chebi_lookup_text(name)
        if not normalized:
            continue
        expanded.append(name)
        # Common spelling variants present across GEM/HMDB/ChEBI.
        if normalized == "cyclosporine":
            expanded.extend(("cyclosporin A", "ciclosporin", "cyclosporine A"))
        elif normalized == "cyclosporin":
            expanded.extend(("cyclosporin A", "cyclosporine", "ciclosporin"))
    return tuple(dict.fromkeys(expanded))


_DERIVATIVE_MARKER_STEMS = (
    "acetyl",
    "conjugat",
    "cystein",
    "demethyl",
    "desmethyl",
    "epoxid",
    "glucuron",
    "glutathion",
    "glycin",
    "hydrox",
    "keto",
    "lacton",
    "mercaptur",
    "metabolite",
    "methyl",
    "oxide",
    "oxo",
    "sulfat",
    "sulfox",
    "taurin",
)


def _derivative_markers(tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                token
                for token in tokens
                if any(token.startswith(stem) for stem in _DERIVATIVE_MARKER_STEMS)
            }
        )
    )


def _chebi_embedded_parent_terms(query_names: Iterable[str]) -> set[str]:
    """Return plausible parent-name n-grams from transformed candidate names."""

    terms: set[str] = set()
    for query_name in query_names:
        tokens = tuple(query_name.split())
        if len(tokens) < 2 or not _derivative_markers(tokens):
            continue
        max_width = min(8, len(tokens) - 1)
        for width in range(1, max_width + 1):
            for start in range(0, len(tokens) - width + 1):
                phrase_tokens = tokens[start : start + width]
                if not _is_specific_parent_name(phrase_tokens):
                    continue
                remainder = tokens[:start] + tokens[start + width :]
                if _derivative_markers(remainder):
                    terms.add(" ".join(phrase_tokens))
    return terms


def _is_specific_parent_name(tokens: Sequence[str]) -> bool:
    text = " ".join(tokens)
    return bool(tokens) and len(text) >= 7 and text not in {
        "compound",
        "conjugate",
        "metabolite",
        "pharmaceutical",
        "xenobiotic",
    }


def _tokens_outside_contiguous_phrase(
    tokens: Sequence[str],
    phrase: Sequence[str],
) -> tuple[str, ...] | None:
    if not phrase or len(phrase) >= len(tokens):
        return None
    width = len(phrase)
    for start in range(0, len(tokens) - width + 1):
        if tuple(tokens[start : start + width]) == tuple(phrase):
            return tuple(tokens[:start]) + tuple(tokens[start + width :])
    return None


def _chebi_query_xrefs_for_row(row: Mapping[str, object]) -> tuple[str, ...]:
    xrefs: list[str] = []
    for column, prefix in (
        ("hmdb_id", "hmdb"),
        ("pubchem_id", "pubchem"),
        ("kegg_id", "kegg.compound"),
        ("kegg_id", "kegg.drug"),
    ):
        for value in _split_identifier_values(row.get(column)):
            if value:
                xrefs.append(f"{prefix}:{value}")
    return tuple(dict.fromkeys(xrefs))


def _chebi_node_lookup_names(node: Mapping[str, object]) -> tuple[str, ...]:
    meta = node.get("meta") if isinstance(node.get("meta"), Mapping) else {}
    names = [_as_text(node.get("lbl"))]
    synonyms = meta.get("synonyms") if isinstance(meta, Mapping) else None
    if isinstance(synonyms, list):
        names.extend(
            _as_text(synonym.get("val"))
            for synonym in synonyms
            if isinstance(synonym, Mapping)
        )
    return tuple(name for name in names if name)


def _chebi_node_lookup_xrefs(node: Mapping[str, object]) -> tuple[str, ...]:
    meta = node.get("meta") if isinstance(node.get("meta"), Mapping) else {}
    raw_xrefs = meta.get("xrefs") if isinstance(meta, Mapping) else None
    if not isinstance(raw_xrefs, list):
        return ()
    return tuple(
        _as_text(xref.get("val"))
        for xref in raw_xrefs
        if isinstance(xref, Mapping) and _as_text(xref.get("val"))
    )


def _normalize_chebi_lookup_text(value: object) -> str:
    text = _normalize_name(value)
    # ChEBI generally uses the IUPAC-style "sulf*" spelling, while GEM/HMDB
    # names may use the British "sulph*" spelling.  Normalize only this common
    # chemistry variant so exact synonym lookup remains conservative.
    text = re.sub(r"\bsulph", "sulf", text)
    return text


def _normalize_chebi_xref(value: object) -> str:
    text = _as_text(value).lower()
    if not text:
        return ""
    text = text.replace("pubchem.compound:", "pubchem:")
    text = text.replace("pubchem:", "pubchem:")
    text = text.replace("hmdb:", "hmdb:")
    text = text.replace("kegg.drug:", "kegg.drug:")
    text = text.replace("kegg.compound:", "kegg.compound:")
    return re.sub(r"\s+", "", text)


def _label_matches_any(label_pool: str, tokens: Sequence[str]) -> bool:
    text = str(label_pool).lower()
    return any(re.search(rf"\b{re.escape(token)}\b", text) for token in tokens)


def load_hmdb_records_for_candidates(
    hmdb_xml_path: str | Path,
    *,
    wanted_ids: Mapping[str, set[str]] | None = None,
    candidate_names: Sequence[str] = (),
    progress_callback: Callable[[str], None] | None = None,
) -> list[HMDBMetaboliteRecord]:
    """Stream HMDB XML and keep compact records relevant to exchange candidates."""

    path = Path(hmdb_xml_path)
    if not path.exists():
        raise FileNotFoundError(f"HMDB XML file does not exist: {path}")
    wanted = {
        key: {_normalize_external_id(value) for value in values if _normalize_external_id(value)}
        for key, values in (wanted_ids or {}).items()
    }
    wanted_names = {_normalize_name(name) for name in candidate_names if _normalize_name(name)}
    records: list[HMDBMetaboliteRecord] = []
    seen = 0
    for _event, elem in ET.iterparse(path, events=("end",)):
        if _strip_ns(elem.tag) != "metabolite":
            continue
        seen += 1
        if _hmdb_element_is_wanted(
            elem,
            wanted=wanted,
            wanted_names=wanted_names,
        ):
            records.append(_parse_hmdb_metabolite(elem))
        elem.clear()
        if progress_callback is not None and seen % 5000 == 0:
            progress_callback(f"parsed HMDB records={seen}, matched={len(records)}")
    _progress(progress_callback, f"parsed HMDB records={seen}, matched={len(records)}")
    return records


def _hmdb_element_is_wanted(
    elem: ET.Element,
    *,
    wanted: Mapping[str, set[str]],
    wanted_names: set[str],
) -> bool:
    """Perform the cheap identifier/name filter before rich HMDB parsing."""

    accession_values = (
        _child_text(elem, "accession"),
        *_child_texts(_child(elem, "secondary_accessions"), "accession"),
    )
    if any(
        _normalize_external_id(value) in wanted.get("hmdb", set())
        for value in accession_values
        if value
    ):
        return True
    checks = {
        "chebi": _child_text(elem, "chebi_id"),
        "kegg": _child_text(elem, "kegg_id"),
        "bigg": _child_text(elem, "bigg_id"),
        "vmh": _child_text(elem, "vmh_id"),
        "pubchem": _child_text(elem, "pubchem_compound_id"),
        "inchikey": _child_text(elem, "inchikey"),
    }
    checks["inchikey_core"] = _inchikey_core(checks["inchikey"])
    if any(
        (normalized := _normalize_external_id(value))
        and normalized in wanted.get(key, set())
        for key, value in checks.items()
    ):
        return True
    names = {
        _normalize_name(value)
        for value in (
            _child_text(elem, "name"),
            *_child_texts(_child(elem, "synonyms"), "synonym"),
        )
        if value
    }
    return bool(wanted_names.intersection(names))


def rank_exchange_evidence(
    static_evidence: pd.DataFrame,
    *,
    context: EvidenceRankingContext | None = None,
    weights: EvidenceScoringWeights | None = None,
) -> pd.DataFrame:
    """Rank source/sink plausibility for a context from static evidence rows."""

    context = context or EvidenceRankingContext()
    weights = weights or EvidenceScoringWeights()
    refreshed = refresh_static_evidence_derived_fields(static_evidence)
    return _rank_exchange_evidence_refreshed(
        refreshed,
        context=context,
        weights=weights,
        include_static=True,
    )


def _rank_exchange_evidence_refreshed(
    refreshed: pd.DataFrame,
    *,
    context: EvidenceRankingContext,
    weights: EvidenceScoringWeights,
    include_static: bool,
) -> pd.DataFrame:
    """Score an already enriched table, optionally returning only comparison data."""

    rows: list[dict[str, object]] = []
    for row in refreshed.to_dict(orient="records"):
        presence = _context_presence(row, context=context)
        role_score = max(
            _role_score(_as_text(row.get("metabolite_role"))),
            _chebi_role_score(row),
        )
        molecule_type_score = _molecule_type_score(row)
        source_transport = _source_transport_score(row)
        sink_transport = _sink_transport_score(row)
        mapping_score = _clip01(_as_float(row.get("mapping_confidence"), 0.0))
        registry_score = _registry_priority_score(_as_text(row.get("priority_before_evidence")))
        source_penalty = _source_penalty(row, weights=weights)
        sink_penalty = _sink_penalty(row, weights=weights)
        source_score = _clip01(
            weights.presence * presence["score"]
            + weights.role * role_score
            + weights.molecule_type * molecule_type_score
            + weights.transport * source_transport
            + weights.mapping * mapping_score
            + weights.registry * registry_score
            - source_penalty
        )
        sink_score = _clip01(
            weights.presence * presence["score"]
            + 0.10 * role_score
            + 0.12 * molecule_type_score
            + weights.transport * sink_transport
            + weights.mapping * mapping_score
            + weights.registry * registry_score
            - sink_penalty
        )
        ranked = (
            dict(row)
            if include_static
            else {column: row.get(column) for column in _EVIDENCE_KEY_COLUMNS}
        )
        ranked.update(
            {
                "context_organ": context.organ,
                "context_state": context.state,
                "context_presence_score": presence["score"],
                "normal_context_evidence": presence["normal_context"],
                "abnormal_context_evidence": presence["abnormal_context"],
                "tissue_context_evidence": presence["tissue_context"],
                "molecule_type_score": molecule_type_score,
                "source_transport_score": source_transport,
                "sink_transport_score": sink_transport,
                "mapping_score": mapping_score,
                "source_penalty": source_penalty,
                "sink_penalty": sink_penalty,
                "source_prior_score": source_score,
                "sink_prior_score": sink_score,
                "source_priority_label": _priority_label(source_score),
                "sink_priority_label": _priority_label(sink_score),
                "rank_reason": _rank_reason(
                    row,
                    presence=presence,
                    source_score=source_score,
                    sink_score=sink_score,
                    source_penalty=source_penalty,
                ),
            }
        )
        rows.append(ranked)
    columns = (
        RANK_COLUMNS
        if include_static
        else [
            *_EVIDENCE_KEY_COLUMNS,
            "source_prior_score",
            "sink_prior_score",
            "source_priority_label",
            "sink_priority_label",
            "rank_reason",
        ]
    )
    ranked = pd.DataFrame(rows, columns=columns)
    if ranked.empty:
        return ranked
    sort_columns = ["source_prior_score", "sink_prior_score"]
    if include_static:
        sort_columns.append("mapping_confidence")
    return ranked.sort_values(
        sort_columns,
        ascending=[False] * len(sort_columns),
        kind="mergesort",
    ).reset_index(drop=True)


def rank_exchange_evidence_v2(
    static_evidence: pd.DataFrame,
    *,
    context: EvidenceRankingContext | None = None,
    config: EvidenceV2Config | None = None,
    providers: Sequence[ExchangeEvidenceClaimProvider] | None = None,
    include_legacy: bool = True,
    legacy_weights: EvidenceScoringWeights | None = None,
) -> pd.DataFrame:
    """Rank candidates with evidence-v2 and optionally retain legacy scores.

    ``source_probability`` describes biological plausibility under the
    observed claims. ``source_evidence_confidence`` describes evidence
    coverage. ``source_prior_score`` is the confidence-shrunk selection prior
    intended for the structural opening engine.
    """

    context = context or EvidenceRankingContext()
    refreshed = refresh_static_evidence_derived_fields(static_evidence)
    claims = build_exchange_evidence_claims(
        refreshed,
        context=context,
        providers=providers,
        transport_specificity_precomputed=True,
    )
    ranked = score_exchange_evidence_claims(
        refreshed,
        claims,
        config=config,
    )
    ranked["source_prior_score"] = ranked["source_selection_prior"]
    ranked["sink_prior_score"] = ranked["sink_selection_prior"]
    ranked["source_priority_label"] = ranked["source_prior_score"].map(
        _evidence_v2_priority_label
    )
    ranked["sink_priority_label"] = ranked["sink_prior_score"].map(
        _evidence_v2_priority_label
    )
    ranked["rank_reason"] = ranked["source_evidence_summary"]

    if include_legacy:
        legacy_columns = _rank_exchange_evidence_refreshed(
            refreshed,
            context=context,
            weights=legacy_weights or EvidenceScoringWeights(),
            include_static=False,
        ).rename(
            columns={
                "source_prior_score": "legacy_source_prior_score",
                "sink_prior_score": "legacy_sink_prior_score",
                "source_priority_label": "legacy_source_priority_label",
                "sink_priority_label": "legacy_sink_priority_label",
                "rank_reason": "legacy_rank_reason",
            }
        )
        ranked = ranked.merge(
            legacy_columns,
            how="left",
            on=list(_EVIDENCE_KEY_COLUMNS),
            validate="one_to_one",
        )
        ranked["source_prior_delta_v2_minus_legacy"] = (
            ranked["source_prior_score"] - ranked["legacy_source_prior_score"]
        )
        ranked["sink_prior_delta_v2_minus_legacy"] = (
            ranked["sink_prior_score"] - ranked["legacy_sink_prior_score"]
        )

    return ranked.sort_values(
        ["source_prior_score", "sink_prior_score", "mapping_confidence"],
        ascending=[False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)


def write_exchange_evidence_outputs(
    static_evidence: pd.DataFrame,
    ranked_evidence: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str,
    ranked_filename: str | None = None,
) -> dict[str, Path]:
    """Write static and ranked exchange evidence tables."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    static_path = out / f"{prefix}_exchange_evidence_static.tsv"
    ranked_path = out / (ranked_filename or f"{prefix}_exchange_evidence_ranked.tsv")
    static_evidence.to_csv(static_path, sep="\t", index=False)
    ranked_evidence.to_csv(ranked_path, sep="\t", index=False)
    return {"static": static_path, "ranked": ranked_path}


def _static_evidence_row(
    candidate: Mapping[str, object],
    *,
    model_identity: Mapping[str, Mapping[str, object]],
    indexes: Mapping[str, Mapping[str, list[HMDBMetaboliteRecord]]],
    reactions_by_id: Mapping[str, cobra.Reaction],
    metabolites_by_id: Mapping[str, cobra.Metabolite],
    prefer_fluid_hmdb: bool = False,
) -> dict[str, object]:
    metabolite_id = str(candidate["metabolite_id"])
    identity = model_identity.get(metabolite_id, {})
    hmdb, method, confidence, ambiguity, all_candidates = _match_hmdb_record(
        candidate,
        identity=identity,
        indexes=indexes,
        prefer_fluid=prefer_fluid_hmdb,
    )
    transport = _transport_support(
        metabolite_id,
        _split_tupleish(candidate.get("transport_reaction_ids")),
        reactions_by_id=reactions_by_id,
    )
    model_metabolite = metabolites_by_id.get(metabolite_id)
    formula = _first_nonempty(
        [
            _as_text(candidate.get("formula")),
            _as_text(identity.get("formula")),
            _as_text(hmdb.chemical_formula if hmdb else ""),
            _as_text(getattr(model_metabolite, "formula", "")),
        ]
    )
    molecular_weight = _first_float(
        [
            hmdb.molecular_weight if hmdb else None,
            _formula_molecular_weight(formula),
        ]
    )
    type_info = _classify_metabolite(
        name=_as_text(candidate.get("metabolite_name")),
        formula=formula,
        molecular_weight=molecular_weight,
        taxonomy=" ".join(
            [
                hmdb.taxonomy_direct_parent if hmdb else "",
                hmdb.taxonomy_super_class if hmdb else "",
                hmdb.taxonomy_class if hmdb else "",
                hmdb.taxonomy_sub_class if hmdb else "",
            ]
        ),
        annotations=" ".join(str(value) for value in identity.values()),
        registry_candidate=candidate,
    )
    static_labels = _static_labels(candidate, hmdb, transport, type_info)
    exchange_ids = _split_tupleish(candidate.get("existing_exchange_reaction_ids"))
    return {
        "exchange_reaction_id": exchange_ids[0] if exchange_ids else f"UNPOOLED_EX_{metabolite_id}",
        "model_metabolite_id": metabolite_id,
        "model_metabolite_name": _as_text(candidate.get("metabolite_name")),
        "compartment": _as_text(candidate.get("compartment")),
        "candidate_type": _as_text(candidate.get("candidate_type")),
        "priority_before_evidence": _as_text(candidate.get("priority")),
        "source_allowed_before_evidence": bool(candidate.get("source_allowed")),
        "sink_allowed_before_evidence": bool(candidate.get("sink_allowed")),
        "source_penalty_before_evidence": _as_float(candidate.get("source_penalty_factor"), 0.0),
        "sink_penalty_before_evidence": _as_float(candidate.get("sink_penalty_factor"), 0.0),
        "artificial_or_pool_metabolite": bool(candidate.get("artificial_or_pool_metabolite")),
        "aggregate_or_pool_gateway": bool(candidate.get("aggregate_or_pool_gateway")),
        "currency_or_cofactor_registry": bool(candidate.get("currency_or_cofactor")),
        "supply_class": _as_text(candidate.get("supply_class")),
        "topology_role": _as_text(candidate.get("topology_role")),
        "source_policy": _as_text(candidate.get("source_policy")),
        "downstream_gateway_risk": _as_text(
            candidate.get("downstream_gateway_risk")
        ),
        "artificial_gateway_reaction_ids": _join(
            _split_tupleish(candidate.get("artificial_gateway_reaction_ids"))
        ),
        "existing_exchange_reaction_ids": _join(exchange_ids),
        "transport_reaction_ids": _join(transport["reaction_ids"]),
        "transport_tcdb_ids": _join(transport["tcdb_ids"]),
        "transport_gpr_rules": _join(transport["gpr_rules"]),
        "transport_reaction_count": transport["reaction_count"],
        "transport_gene_supported_reaction_count": transport[
            "gene_supported_reaction_count"
        ],
        "transport_gene_supported_fraction": transport[
            "gene_supported_fraction"
        ],
        "transport_reversible_reaction_count": transport[
            "reversible_reaction_count"
        ],
        "transport_irreversible_reaction_count": transport[
            "irreversible_reaction_count"
        ],
        "has_transport": bool(transport["reaction_ids"]),
        "source_transport_supported": bool(transport["source_supported"]),
        "sink_transport_supported": bool(transport["sink_supported"]),
        "gene_associated_transport": bool(transport["gene_associated"]),
        "transport_gene_ids": _join(transport["gene_ids"]),
        "hmdb_id": hmdb.accession if hmdb else "",
        "hmdb_name": hmdb.name if hmdb else "",
        "hmdb_status": hmdb.status if hmdb else "",
        "hmdb_state": hmdb.state if hmdb else "",
        "hmdb_drugbank_id": hmdb.drugbank_id if hmdb else "",
        "hmdb_foodb_id": hmdb.foodb_id if hmdb else "",
        "hmdb_source_terms": _join(hmdb.source_terms if hmdb else ()),
        "hmdb_source_paths": _join(hmdb.source_paths if hmdb else ()),
        "hmdb_role_terms": _join(hmdb.role_terms if hmdb else ()),
        "hmdb_role_paths": _join(hmdb.role_paths if hmdb else ()),
        "mapping_method": method,
        "mapping_confidence": confidence,
        "mapping_ambiguity": ambiguity,
        "all_hmdb_candidates": _join(all_candidates),
        "chebi_id": _first_nonempty([identity.get("chebi_id"), hmdb.chebi_id if hmdb else ""]),
        "kegg_id": _first_nonempty([identity.get("kegg_id"), hmdb.kegg_id if hmdb else ""]),
        "bigg_id": _first_nonempty([identity.get("bigg_id"), hmdb.bigg_id if hmdb else ""]),
        "vmh_id": _first_nonempty([identity.get("vmh_id"), hmdb.vmh_id if hmdb else ""]),
        "pubchem_id": _first_nonempty([identity.get("pubchem_id"), hmdb.pubchem_id if hmdb else ""]),
        **_chebi_annotation_columns(None),
        **_chebi_parent_inference_columns(None),
        "inchikey": _first_nonempty([identity.get("inchikey"), hmdb.inchikey if hmdb else ""]),
        "chemical_formula": formula,
        "molecular_weight": molecular_weight if molecular_weight is not None else math.nan,
        "taxonomy_direct_parent": hmdb.taxonomy_direct_parent if hmdb else "",
        "taxonomy_super_class": hmdb.taxonomy_super_class if hmdb else "",
        "taxonomy_class": hmdb.taxonomy_class if hmdb else "",
        "taxonomy_sub_class": hmdb.taxonomy_sub_class if hmdb else "",
        "biospecimen_locations": _join(hmdb.biospecimen_locations if hmdb else ()),
        "tissue_locations": _join(hmdb.tissue_locations if hmdb else ()),
        "cellular_locations": _join(hmdb.cellular_locations if hmdb else ()),
        "normal_biospecimens": _join(hmdb.normal_biospecimens if hmdb else ()),
        "abnormal_biospecimens": _join(hmdb.abnormal_biospecimens if hmdb else ()),
        "normal_concentration_count": hmdb.normal_concentration_count if hmdb else 0,
        "abnormal_concentration_count": hmdb.abnormal_concentration_count if hmdb else 0,
        "normal_concentration_biospecimen_counts_json": (
            hmdb.normal_concentration_biospecimen_counts_json if hmdb else "{}"
        ),
        "abnormal_concentration_biospecimen_counts_json": (
            hmdb.abnormal_concentration_biospecimen_counts_json if hmdb else "{}"
        ),
        "normal_blood_concentration_record_count": (
            hmdb.normal_blood_concentration_record_count if hmdb else 0
        ),
        "normal_blood_concentration_numeric_count": (
            hmdb.normal_blood_concentration_numeric_count if hmdb else 0
        ),
        "normal_blood_concentration_unparsed_count": (
            hmdb.normal_blood_concentration_unparsed_count if hmdb else 0
        ),
        "normal_blood_concentration_median_umol_l": (
            hmdb.normal_blood_concentration_median_umol_l
            if hmdb and hmdb.normal_blood_concentration_median_umol_l is not None
            else math.nan
        ),
        "normal_blood_concentration_q25_umol_l": (
            hmdb.normal_blood_concentration_q25_umol_l
            if hmdb and hmdb.normal_blood_concentration_q25_umol_l is not None
            else math.nan
        ),
        "normal_blood_concentration_q75_umol_l": (
            hmdb.normal_blood_concentration_q75_umol_l
            if hmdb and hmdb.normal_blood_concentration_q75_umol_l is not None
            else math.nan
        ),
        "normal_blood_concentration_units": _join(
            hmdb.normal_blood_concentration_units if hmdb else ()
        ),
        "normal_blood_concentration_pubmed_ids": _join(
            hmdb.normal_blood_concentration_pubmed_ids if hmdb else ()
        ),
        "abnormal_blood_concentration_record_count": (
            hmdb.abnormal_blood_concentration_record_count if hmdb else 0
        ),
        "abnormal_blood_concentration_numeric_count": (
            hmdb.abnormal_blood_concentration_numeric_count if hmdb else 0
        ),
        "abnormal_blood_concentration_unparsed_count": (
            hmdb.abnormal_blood_concentration_unparsed_count if hmdb else 0
        ),
        "abnormal_blood_concentration_median_umol_l": (
            hmdb.abnormal_blood_concentration_median_umol_l
            if hmdb and hmdb.abnormal_blood_concentration_median_umol_l is not None
            else math.nan
        ),
        "abnormal_blood_concentration_q25_umol_l": (
            hmdb.abnormal_blood_concentration_q25_umol_l
            if hmdb and hmdb.abnormal_blood_concentration_q25_umol_l is not None
            else math.nan
        ),
        "abnormal_blood_concentration_q75_umol_l": (
            hmdb.abnormal_blood_concentration_q75_umol_l
            if hmdb and hmdb.abnormal_blood_concentration_q75_umol_l is not None
            else math.nan
        ),
        "abnormal_blood_concentration_units": _join(
            hmdb.abnormal_blood_concentration_units if hmdb else ()
        ),
        "abnormal_blood_concentration_pubmed_ids": _join(
            hmdb.abnormal_blood_concentration_pubmed_ids if hmdb else ()
        ),
        "hmdb_protein_association_count": (
            hmdb.protein_association_count if hmdb else 0
        ),
        "hmdb_protein_association_types": _join(
            hmdb.protein_association_types if hmdb else ()
        ),
        "hmdb_transporter_association_count": (
            hmdb.transporter_association_count if hmdb else 0
        ),
        "hmdb_transporter_gene_names": _join(
            hmdb.transporter_gene_names if hmdb else ()
        ),
        "hmdb_transporter_uniprot_ids": _join(
            hmdb.transporter_uniprot_ids if hmdb else ()
        ),
        "hmdb_transporter_protein_accessions": _join(
            hmdb.transporter_protein_accessions if hmdb else ()
        ),
        "hmdb_carrier_association_count": (
            hmdb.carrier_association_count if hmdb else 0
        ),
        "hmdb_carrier_gene_names": _join(
            hmdb.carrier_gene_names if hmdb else ()
        ),
        "hmdb_carrier_uniprot_ids": _join(
            hmdb.carrier_uniprot_ids if hmdb else ()
        ),
        "hmdb_enzyme_association_count": (
            hmdb.enzyme_association_count if hmdb else 0
        ),
        "disease_names": _join(hmdb.disease_names if hmdb else ()),
        "pathway_names": _join(hmdb.pathway_names if hmdb else ()),
        "metabolite_type": type_info["type"],
        "metabolite_role": type_info["role"],
        "is_small_molecule": bool(type_info["small"]),
        "is_large_molecule": bool(type_info["large"]),
        "is_protein_or_peptide": bool(type_info["protein"]),
        "is_lipid": bool(type_info["lipid"]),
        "is_activated_cofactor": bool(type_info["activated_cofactor"]),
        "is_phosphorylated_intermediate": bool(type_info["phosphorylated_intermediate"]),
        "is_nucleotide_sugar": bool(type_info["nucleotide_sugar"]),
        "is_polymer_or_storage": bool(type_info["polymer"]),
        "is_drug_or_xenobiotic": bool(type_info["drug"]),
        "metabolic_role_class": "ordinary_metabolite",
        "is_cofactor_or_carrier": False,
        "is_intracellular_nucleotide": False,
        "is_vitamin_derived_cofactor": False,
        "is_prosthetic_group": False,
        "is_canonical_currency": False,
        "metabolic_role_evidence": "",
        "physiological_metabolite_status": "uncertain",
        "source_eligibility": (
            "allowed" if bool(candidate.get("source_allowed")) else "forbidden"
        ),
        "internal_producibility": "not_assessed",
        "maximum_production_flux": math.nan,
        "production_compartment": "",
        "production_reactions": "",
        "production_requires_artificial_gateway": False,
        "production_gene_supported": False,
        "static_labels": _join(static_labels),
        "static_reason": _static_reason(hmdb, transport, type_info, method),
    }


def _parse_hmdb_metabolite(elem: ET.Element) -> HMDBMetaboliteRecord:
    molecular_weight = _optional_float(_child_text(elem, "average_molecular_weight"))
    normal_concentrations = _hmdb_concentration_summary(
        _child(elem, "normal_concentrations"),
        molecular_weight=molecular_weight,
    )
    abnormal_concentrations = _hmdb_concentration_summary(
        _child(elem, "abnormal_concentrations"),
        molecular_weight=molecular_weight,
    )
    source_terms, source_paths = _hmdb_ontology_branch(
        elem,
        root_term="Disposition",
        branch_term="Source",
    )
    role_terms, role_paths = _hmdb_ontology_branch(
        elem,
        root_term="Role",
    )
    proteins = _hmdb_protein_association_summary(elem)
    return HMDBMetaboliteRecord(
        accession=_child_text(elem, "accession"),
        secondary_accessions=tuple(_child_texts(_child(elem, "secondary_accessions"), "accession")),
        name=_child_text(elem, "name"),
        synonyms=tuple(_child_texts(_child(elem, "synonyms"), "synonym")),
        status=_child_text(elem, "status"),
        state=_child_text(elem, "state"),
        drugbank_id=_child_text(elem, "drugbank_id"),
        foodb_id=_child_text(elem, "foodb_id"),
        source_terms=source_terms,
        source_paths=source_paths,
        role_terms=role_terms,
        role_paths=role_paths,
        chemical_formula=_child_text(elem, "chemical_formula"),
        molecular_weight=molecular_weight,
        inchikey=_child_text(elem, "inchikey"),
        chebi_id=_child_text(elem, "chebi_id"),
        kegg_id=_child_text(elem, "kegg_id"),
        bigg_id=_child_text(elem, "bigg_id"),
        vmh_id=_child_text(elem, "vmh_id"),
        pubchem_id=_child_text(elem, "pubchem_compound_id"),
        taxonomy_direct_parent=_nested_text(elem, ("taxonomy", "direct_parent")),
        taxonomy_super_class=_nested_text(elem, ("taxonomy", "super_class")),
        taxonomy_class=_nested_text(elem, ("taxonomy", "class")),
        taxonomy_sub_class=_nested_text(elem, ("taxonomy", "sub_class")),
        biospecimen_locations=tuple(
            _child_texts(
                _nested_child(elem, ("biological_properties", "biospecimen_locations")),
                "biospecimen",
            )
        ),
        tissue_locations=tuple(
            _child_texts(
                _nested_child(elem, ("biological_properties", "tissue_locations")),
                "tissue",
            )
        ),
        cellular_locations=tuple(
            _child_texts(
                _nested_child(elem, ("biological_properties", "cellular_locations")),
                "cellular",
            )
        ),
        normal_biospecimens=normal_concentrations["biospecimens"],
        abnormal_biospecimens=abnormal_concentrations["biospecimens"],
        normal_concentration_count=normal_concentrations["record_count"],
        abnormal_concentration_count=abnormal_concentrations["record_count"],
        normal_concentration_biospecimen_counts_json=normal_concentrations[
            "biospecimen_counts_json"
        ],
        abnormal_concentration_biospecimen_counts_json=abnormal_concentrations[
            "biospecimen_counts_json"
        ],
        normal_blood_concentration_record_count=normal_concentrations[
            "blood_record_count"
        ],
        normal_blood_concentration_numeric_count=normal_concentrations[
            "blood_numeric_count"
        ],
        normal_blood_concentration_unparsed_count=normal_concentrations[
            "blood_unparsed_count"
        ],
        normal_blood_concentration_median_umol_l=normal_concentrations[
            "blood_median_umol_l"
        ],
        normal_blood_concentration_q25_umol_l=normal_concentrations[
            "blood_q25_umol_l"
        ],
        normal_blood_concentration_q75_umol_l=normal_concentrations[
            "blood_q75_umol_l"
        ],
        normal_blood_concentration_units=normal_concentrations["blood_units"],
        normal_blood_concentration_pubmed_ids=normal_concentrations[
            "blood_pubmed_ids"
        ],
        abnormal_blood_concentration_record_count=abnormal_concentrations[
            "blood_record_count"
        ],
        abnormal_blood_concentration_numeric_count=abnormal_concentrations[
            "blood_numeric_count"
        ],
        abnormal_blood_concentration_unparsed_count=abnormal_concentrations[
            "blood_unparsed_count"
        ],
        abnormal_blood_concentration_median_umol_l=abnormal_concentrations[
            "blood_median_umol_l"
        ],
        abnormal_blood_concentration_q25_umol_l=abnormal_concentrations[
            "blood_q25_umol_l"
        ],
        abnormal_blood_concentration_q75_umol_l=abnormal_concentrations[
            "blood_q75_umol_l"
        ],
        abnormal_blood_concentration_units=abnormal_concentrations["blood_units"],
        abnormal_blood_concentration_pubmed_ids=abnormal_concentrations[
            "blood_pubmed_ids"
        ],
        protein_association_count=proteins["association_count"],
        protein_association_types=proteins["association_types"],
        transporter_association_count=proteins["transporter_count"],
        transporter_gene_names=proteins["transporter_gene_names"],
        transporter_uniprot_ids=proteins["transporter_uniprot_ids"],
        transporter_protein_accessions=proteins[
            "transporter_protein_accessions"
        ],
        carrier_association_count=proteins["carrier_count"],
        carrier_gene_names=proteins["carrier_gene_names"],
        carrier_uniprot_ids=proteins["carrier_uniprot_ids"],
        enzyme_association_count=proteins["enzyme_count"],
        disease_names=tuple(_child_texts(_child(elem, "diseases"), "disease/name")),
        pathway_names=tuple(
            _child_texts(
                _nested_child(elem, ("biological_properties", "pathways")),
                "pathway/name",
            )
        ),
    )


def _build_hmdb_indexes(records: Sequence[HMDBMetaboliteRecord]) -> dict[str, dict[str, list[HMDBMetaboliteRecord]]]:
    indexes: dict[str, dict[str, list[HMDBMetaboliteRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        for value in (record.accession, *record.secondary_accessions):
            _add_index(indexes, "hmdb", value, record)
        _add_index(indexes, "chebi", record.chebi_id, record)
        _add_index(indexes, "kegg", record.kegg_id, record)
        _add_index(indexes, "bigg", record.bigg_id, record)
        _add_index(indexes, "vmh", record.vmh_id, record)
        _add_index(indexes, "pubchem", record.pubchem_id, record)
        _add_index(indexes, "inchikey", record.inchikey, record)
        _add_index(indexes, "inchikey_core", _inchikey_core(record.inchikey), record)
        for value in (record.name, *record.synonyms):
            normalized = _normalize_name(value)
            if normalized:
                indexes["name"][normalized].append(record)
    return {key: dict(value) for key, value in indexes.items()}


def _add_index(
    indexes: defaultdict[str, defaultdict[str, list[HMDBMetaboliteRecord]]],
    key: str,
    value: object,
    record: HMDBMetaboliteRecord,
) -> None:
    normalized = _normalize_external_id(value)
    if normalized:
        indexes[key][normalized].append(record)


def _match_hmdb_record(
    candidate: Mapping[str, object],
    *,
    identity: Mapping[str, object],
    indexes: Mapping[str, Mapping[str, list[HMDBMetaboliteRecord]]],
    prefer_fluid: bool = False,
) -> tuple[HMDBMetaboliteRecord | None, str, float, str, tuple[str, ...]]:
    ordered_checks = (
        ("hmdb", "hmdb_id", 1.0),
        ("inchikey", "inchikey", 0.98),
        ("inchikey_core", "inchikey_core", 0.92),
        ("chebi", "chebi_id", 0.95),
        ("kegg", "kegg_id", 0.9),
        ("vmh", "vmh_id", 0.85),
        ("bigg", "bigg_id", 0.82),
        ("pubchem", "pubchem_id", 0.8),
    )
    for index_name, identity_key, confidence in ordered_checks:
        values = _split_identifier_values(identity.get(identity_key))
        matches: list[HMDBMetaboliteRecord] = []
        for value in values:
            matches.extend(indexes.get(index_name, {}).get(_normalize_external_id(value), []))
        if matches:
            if prefer_fluid and not any(_hmdb_has_fluid_evidence(record) for record in matches):
                matches.extend(_hmdb_name_matches(candidate, identity, indexes))
            return _choose_match(
                matches,
                f"exact_{index_name}",
                confidence,
                prefer_fluid=prefer_fluid,
            )
    matches = _hmdb_name_matches(candidate, identity, indexes)
    if matches:
        return _choose_match(matches, "name_or_synonym", 0.65, prefer_fluid=prefer_fluid)
    return None, "unmapped", 0.0, "unmapped", ()


def _hmdb_name_matches(
    candidate: Mapping[str, object],
    identity: Mapping[str, object],
    indexes: Mapping[str, Mapping[str, list[HMDBMetaboliteRecord]]],
) -> list[HMDBMetaboliteRecord]:
    names = [
        _as_text(candidate.get("metabolite_name")),
        _as_text(identity.get("name")),
        _as_text(identity.get("bigg_id")),
        _as_text(identity.get("vmh_id")),
    ]
    matches: list[HMDBMetaboliteRecord] = []
    for name in names:
        normalized = _normalize_name(name)
        if normalized:
            matches.extend(indexes.get("name", {}).get(normalized, []))
    return matches


def _choose_match(
    matches: Sequence[HMDBMetaboliteRecord],
    method: str,
    confidence: float,
    *,
    prefer_fluid: bool = False,
) -> tuple[HMDBMetaboliteRecord, str, float, str, tuple[str, ...]]:
    unique = {record.accession: record for record in matches if record.accession}
    if prefer_fluid:
        ordered = tuple(
            record.accession
            for record in sorted(
                unique.values(),
                key=lambda record: (
                    _hmdb_fluid_evidence_score(record),
                    record.normal_concentration_count,
                    record.abnormal_concentration_count,
                    record.accession,
                ),
                reverse=True,
            )
        )
    else:
        ordered = tuple(sorted(unique))
    ambiguity = "unique" if len(ordered) <= 1 else "ambiguous"
    adjusted = confidence if ambiguity == "unique" else confidence * 0.75
    return unique[ordered[0]], method, adjusted, ambiguity, ordered


def _model_metabolite_identity_table(
    model: cobra.Model,
    *,
    metabolite_table_path: str | Path | None,
) -> dict[str, dict[str, object]]:
    table_records = _read_human_gem_metabolite_table(metabolite_table_path)
    identities: dict[str, dict[str, object]] = {}
    for metabolite in model.metabolites:
        metabolite_id = str(metabolite.id)
        annotations = _annotation_identity(getattr(metabolite, "annotation", {}) or {})
        table_record = table_records.get(metabolite_id, {})
        identity = {
            "name": getattr(metabolite, "name", "") or "",
            "formula": getattr(metabolite, "formula", "") or "",
            "base_metabolite_id": _first_nonempty(
                [table_record.get("base_metabolite_id"), _base_metabolite_id(metabolite_id)]
            ),
            "hmdb_id": _first_nonempty([annotations.get("hmdb_id"), table_record.get("hmdb_id")]),
            "chebi_id": _first_nonempty([annotations.get("chebi_id"), table_record.get("chebi_id")]),
            "kegg_id": _first_nonempty([annotations.get("kegg_id"), table_record.get("kegg_id")]),
            "bigg_id": _first_nonempty([annotations.get("bigg_id"), table_record.get("bigg_id")]),
            "vmh_id": _first_nonempty([annotations.get("vmh_id"), table_record.get("vmh_id")]),
            "pubchem_id": _first_nonempty([annotations.get("pubchem_id"), table_record.get("pubchem_id")]),
            "inchikey": _first_nonempty([annotations.get("inchikey"), table_record.get("inchikey")]),
        }
        identity["inchikey_core"] = _inchikey_core(identity["inchikey"])
        identities[metabolite_id] = identity
    return identities


def _read_human_gem_metabolite_table(path: str | Path | None) -> dict[str, dict[str, str]]:
    if path is None or not Path(path).exists():
        return {}
    table = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    inchikey_by_metabolite = _read_human_gem_inchikey_table(DEFAULT_HUMAN_GEM_INCHIKEY_TABLE)
    records: dict[str, dict[str, str]] = {}
    for row in table.to_dict(orient="records"):
        metabolite_id = str(row.get("mets", "")).strip()
        if not metabolite_id:
            continue
        records[metabolite_id] = {
            "base_metabolite_id": row.get("metsNoComp", ""),
            "hmdb_id": row.get("metHMDBID", ""),
            "chebi_id": row.get("metChEBIID", ""),
            "kegg_id": row.get("metKEGGID", ""),
            "bigg_id": row.get("metBiGGID", ""),
            "vmh_id": row.get("metVMHID", "") or row.get("metRecon3DID", ""),
            "pubchem_id": row.get("metPubChemID", ""),
            "inchikey": row.get("metInChIKey", "") or inchikey_by_metabolite.get(metabolite_id, ""),
        }
    return records


def _read_human_gem_inchikey_table(path: str | Path) -> dict[str, str]:
    """Read optional Human-GEM structure mappings without making them required.

    The canonical metabolite table does not always contain InChIKeys, while
    Human-GEM's curation data often does.  The first block of an InChIKey gives
    a robust connectivity match that helps align protonation/stereochemistry
    variants, for example CDP-choline versus Cytidine-5'-diphosphocholine.
    """

    table_path = Path(path)
    if not table_path.exists():
        return {}
    table = pd.read_csv(table_path, sep="\t", dtype=str).fillna("")
    if "mets" not in table.columns or "inchikey" not in table.columns:
        return {}
    records: dict[str, str] = {}
    for row in table.to_dict(orient="records"):
        metabolite_id = str(row.get("mets", "")).strip()
        inchikey = str(row.get("inchikey", "")).strip()
        if metabolite_id and inchikey:
            records[metabolite_id] = inchikey
    return records


def _annotation_identity(annotation: Mapping[str, object]) -> dict[str, str]:
    def value(*keys: str) -> str:
        for key in keys:
            if key in annotation:
                return _join(_split_identifier_values(annotation[key]))
        return ""

    return {
        "hmdb_id": value("hmdb", "hmdb_id"),
        "chebi_id": value("chebi", "chebi_id"),
        "kegg_id": value("kegg.compound", "kegg_id"),
        "bigg_id": value("bigg.metabolite", "bigg_id"),
        "vmh_id": value("vmhmetabolite", "vmh_id"),
        "pubchem_id": value("pubchem.compound", "pubchem_id"),
        "inchikey": value("inchikey", "inchi_key"),
    }


def _wanted_external_ids(
    registry: pd.DataFrame,
    model_identity: Mapping[str, Mapping[str, object]],
) -> dict[str, set[str]]:
    wanted: dict[str, set[str]] = defaultdict(set)
    key_map = {
        "hmdb_id": "hmdb",
        "chebi_id": "chebi",
        "kegg_id": "kegg",
        "bigg_id": "bigg",
        "vmh_id": "vmh",
        "pubchem_id": "pubchem",
        "inchikey": "inchikey",
        "inchikey_core": "inchikey_core",
    }
    for metabolite_id in registry["metabolite_id"].dropna().astype(str):
        identity = model_identity.get(metabolite_id, {})
        for identity_key, wanted_key in key_map.items():
            for value in _split_identifier_values(identity.get(identity_key)):
                normalized = _normalize_external_id(value)
                if normalized:
                    wanted[wanted_key].add(normalized)
    return dict(wanted)


def _wanted_model_external_ids(
    model_identity: Mapping[str, Mapping[str, object]],
) -> dict[str, set[str]]:
    wanted: dict[str, set[str]] = defaultdict(set)
    key_map = {
        "hmdb_id": "hmdb",
        "chebi_id": "chebi",
        "kegg_id": "kegg",
        "bigg_id": "bigg",
        "vmh_id": "vmh",
        "pubchem_id": "pubchem",
        "inchikey": "inchikey",
        "inchikey_core": "inchikey_core",
    }
    for identity in model_identity.values():
        for identity_key, wanted_key in key_map.items():
            for value in _split_identifier_values(identity.get(identity_key)):
                normalized = _normalize_external_id(value)
                if normalized:
                    wanted[wanted_key].add(normalized)
    return dict(wanted)


def _merge_wanted_ids(
    left: Mapping[str, set[str]],
    right: Mapping[str, set[str]],
) -> dict[str, set[str]]:
    merged: dict[str, set[str]] = defaultdict(set)
    for source in (left, right):
        for key, values in source.items():
            merged[key].update(values)
    return dict(merged)


def _evidence_added_candidate_records(
    model: cobra.Model,
    *,
    registry: pd.DataFrame,
    model_identity: Mapping[str, Mapping[str, object]],
    indexes: Mapping[str, Mapping[str, list[HMDBMetaboliteRecord]]],
    progress_callback: Callable[[str], None] | None = None,
) -> list[dict[str, object]]:
    """Return diagnostic non-native exchange candidates with HMDB fluid evidence.

    The builder collapses compartment variants to one representative base
    metabolite.  This avoids creating parallel diagnostic exchanges for
    cytosol/ER/mitochondrial copies of the same biochemical entity.
    """

    represented_bases = {
        _base_metabolite_id_for_identity(str(row["metabolite_id"]), model_identity)
        for row in registry.to_dict(orient="records")
    }
    best_by_base: dict[str, tuple[float, dict[str, object]]] = {}
    scanned = 0
    for metabolite in model.metabolites:
        scanned += 1
        metabolite_id = str(metabolite.id)
        base_id = _base_metabolite_id_for_identity(metabolite_id, model_identity)
        if not base_id or base_id in represented_bases:
            continue
        identity = model_identity.get(metabolite_id, {})
        candidate = _evidence_added_candidate_record(metabolite, identity=identity)
        hmdb, _method, confidence, _ambiguity, _all_candidates = _match_hmdb_record(
            candidate,
            identity=identity,
            indexes=indexes,
            prefer_fluid=True,
        )
        if hmdb is None or not _hmdb_has_fluid_evidence(hmdb):
            continue
        score = (
            _evidence_added_compartment_preference(str(getattr(metabolite, "compartment", "") or ""))
            + 10.0 * _hmdb_fluid_evidence_score(hmdb)
            + confidence
        )
        if base_id not in best_by_base or score > best_by_base[base_id][0]:
            best_by_base[base_id] = (score, candidate)
    _progress(
        progress_callback,
        "scanned model metabolites for evidence-added candidates: "
        f"{scanned}, retained_bases={len(best_by_base)}",
    )
    return [
        candidate
        for _score, candidate in sorted(
            best_by_base.values(),
            key=lambda item: str(item[1]["metabolite_id"]),
        )
    ]


def _evidence_added_candidate_record(
    metabolite: cobra.Metabolite,
    *,
    identity: Mapping[str, object],
) -> dict[str, object]:
    return {
        "metabolite_id": str(metabolite.id),
        "metabolite_name": getattr(metabolite, "name", "") or str(metabolite.id),
        "compartment": getattr(metabolite, "compartment", "") or "",
        "formula": getattr(metabolite, "formula", "") or _as_text(identity.get("formula")),
        "candidate_type": "evidence_added_exchange_candidate",
        "priority": "P4",
        "source_allowed": False,
        "sink_allowed": False,
        "source_penalty_factor": 1000.0,
        "sink_penalty_factor": 1000.0,
        "artificial_or_pool_metabolite": False,
        "aggregate_or_pool_gateway": False,
        "currency_or_cofactor": False,
        "existing_exchange_reaction_ids": (),
        "transport_reaction_ids": (),
    }


def _base_metabolite_id_for_identity(
    metabolite_id: str,
    model_identity: Mapping[str, Mapping[str, object]],
) -> str:
    identity = model_identity.get(metabolite_id, {})
    return _first_nonempty([identity.get("base_metabolite_id"), _base_metabolite_id(metabolite_id)])


def _base_metabolite_id(metabolite_id: str) -> str:
    text = str(metabolite_id)
    if re.match(r"^MAM\d+[a-z]$", text):
        return text[:-1]
    if "_" in text:
        head, tail = text.rsplit("_", 1)
        if len(tail) <= 2:
            return head
    return text


def _evidence_added_compartment_preference(compartment: str) -> float:
    normalized = str(compartment).strip().lower()
    return {
        "e": 5.0,
        "c": 4.0,
        "r": 3.0,
        "m": 2.5,
        "g": 2.0,
        "l": 1.5,
        "n": 1.0,
    }.get(normalized, 0.0)


def _hmdb_has_fluid_evidence(record: HMDBMetaboliteRecord) -> bool:
    return _hmdb_fluid_evidence_score(record) > 0.0


def _hmdb_fluid_evidence_score(record: HMDBMetaboliteRecord) -> float:
    score = 0.0
    if _contains_fluid_label(record.normal_biospecimens):
        score = max(score, 3.0)
    if _contains_fluid_label(record.abnormal_biospecimens):
        score = max(score, 2.5)
    if _contains_fluid_label(record.biospecimen_locations):
        score = max(score, 2.0)
    if _contains_fluid_label(record.tissue_locations):
        score = max(score, 1.0)
    return score


def _contains_fluid_label(values: Iterable[object]) -> bool:
    fluid_terms = (
        "blood",
        "serum",
        "plasma",
        "cerebrospinal fluid",
        "csf",
        "interstitial fluid",
        "extracellular fluid",
        "lymph",
    )
    normalized_values = [_normalize_name(value) for value in values]
    return any(any(term in value for term in fluid_terms) for value in normalized_values)


def _transport_support(
    metabolite_id: str,
    reaction_ids: Sequence[str],
    *,
    reactions_by_id: Mapping[str, cobra.Reaction],
) -> dict[str, object]:
    source_supported = False
    sink_supported = False
    gene_associated = False
    gene_ids: set[str] = set()
    tcdb_ids: set[str] = set()
    gpr_rules: set[str] = set()
    gene_supported_reaction_count = 0
    reversible_reaction_count = 0
    irreversible_reaction_count = 0
    kept_reaction_ids: list[str] = []
    for reaction_id in sorted(set(reaction_ids)):
        reaction = reactions_by_id.get(str(reaction_id))
        if reaction is None:
            continue
        metabolites = {str(metabolite.id): coefficient for metabolite, coefficient in reaction.metabolites.items()}
        if metabolite_id not in metabolites:
            continue
        kept_reaction_ids.append(str(reaction.id))
        coeff = float(metabolites[metabolite_id])
        if (coeff < 0.0 and float(reaction.upper_bound) > 1e-12) or (
            coeff > 0.0 and float(reaction.lower_bound) < -1e-12
        ):
            source_supported = True
        if (coeff > 0.0 and float(reaction.upper_bound) > 1e-12) or (
            coeff < 0.0 and float(reaction.lower_bound) < -1e-12
        ):
            sink_supported = True
        gpr_rule = str(getattr(reaction, "gene_reaction_rule", "") or "").strip()
        if gpr_rule:
            gene_associated = True
            gene_supported_reaction_count += 1
            gpr_rules.add(gpr_rule)
            gene_ids.update(str(gene.id) for gene in reaction.genes)
        annotation = getattr(reaction, "annotation", {}) or {}
        if isinstance(annotation, Mapping):
            for key in ("tcdb", "TCDB", "tcdb.id", "tcdb_id"):
                tcdb_ids.update(_split_identifier_values(annotation.get(key)))
        if float(reaction.lower_bound) < -1e-12 and float(reaction.upper_bound) > 1e-12:
            reversible_reaction_count += 1
        else:
            irreversible_reaction_count += 1
    reaction_count = len(set(kept_reaction_ids))
    return {
        "reaction_ids": tuple(sorted(set(kept_reaction_ids))),
        "tcdb_ids": tuple(sorted(tcdb_ids)),
        "gpr_rules": tuple(sorted(gpr_rules)),
        "reaction_count": reaction_count,
        "gene_supported_reaction_count": gene_supported_reaction_count,
        "gene_supported_fraction": (
            gene_supported_reaction_count / reaction_count
            if reaction_count
            else math.nan
        ),
        "reversible_reaction_count": reversible_reaction_count,
        "irreversible_reaction_count": irreversible_reaction_count,
        "source_supported": source_supported,
        "sink_supported": sink_supported,
        "gene_associated": gene_associated,
        "gene_ids": tuple(sorted(gene_ids)),
    }


def _classify_metabolite(
    *,
    name: str,
    formula: str,
    molecular_weight: float | None,
    taxonomy: str,
    annotations: str,
    registry_candidate: Mapping[str, object],
) -> dict[str, object]:
    text = f"{name} {formula} {taxonomy} {annotations}".lower()
    large = bool(molecular_weight is not None and molecular_weight > 1000.0)
    protein = large and _matches(text, (r"\bprotein\b", r"\bpeptide\b", r"\bapo[a-z0-9]*\b"))
    lipid = _matches(text, (r"\blipid\b", r"\bfatty\b", r"\bcardiolipin\b", r"\bcholesterol\b"))
    activated = _matches(
        text,
        (
            r"\batp\b",
            r"\bnadh\b",
            r"\bnadph\b",
            r"\bacetyl[- ]coa\b",
            r"\bmalonyl[- ]coa\b",
            r"\bcoa\b",
            r"\bprpp\b",
            r"\bs-adenosyl[- ]?methionine\b",
            r"\bsam\b",
        ),
    )
    nucleotide_sugar = _matches(text, (r"\budp[- ]", r"\budp_", r"\budp[a-z]", r"\bcdp[- ]", r"\bgdp[- ]"))
    phosphorylated = _matches(
        text,
        (
            r"glucose[- ]6[- ]phosphate",
            r"fructose[- ]1,?6[- ]bisphosphate",
            r"phosphoenolpyruvate",
            r"\bphosphate\b",
            r"\bbisphosphate\b",
        ),
    )
    polymer = _matches(text, (r"\bglycogen\b", r"\bpolymer\b", r"\bproteoglycan\b"))
    drug = _matches(text, (r"\bdrug\b", r"\bxenobiotic\b", r"\bpharmaceutical\b"))
    small = (
        molecular_weight is not None
        and molecular_weight <= 800.0
        and not protein
        and not polymer
        and not bool(registry_candidate.get("artificial_or_pool_metabolite"))
    )
    role = _metabolite_role(name, text)
    if protein:
        metabolite_type = "protein_or_peptide"
    elif activated or nucleotide_sugar:
        metabolite_type = "activated_cofactor_or_donor"
    elif polymer:
        metabolite_type = "polymer_or_storage"
    elif lipid:
        metabolite_type = "lipid"
    elif small:
        metabolite_type = "small_molecule"
    else:
        metabolite_type = "unknown_or_context_specific"
    return {
        "type": metabolite_type,
        "role": role,
        "small": small,
        "large": large,
        "protein": protein,
        "lipid": lipid,
        "activated_cofactor": activated,
        "phosphorylated_intermediate": phosphorylated and not _matches(text, (r"\bphosphate\b.*\bserum\b",)),
        "nucleotide_sugar": nucleotide_sugar,
        "polymer": polymer,
        "drug": drug,
    }


def _metabolite_role(name: str, text: str) -> str:
    normalized = _normalize_name(name)
    core = {
        "glucose",
        "d glucose",
        "l lactate",
        "lactic acid",
        "glutamine",
        "l glutamine",
        "alanine",
        "l alanine",
        "leucine",
        "l leucine",
        "isoleucine",
        "l isoleucine",
        "valine",
        "l valine",
        "lysine",
        "l lysine",
        "methionine",
        "l methionine",
        "phenylalanine",
        "l phenylalanine",
    }
    medium = {
        "serine",
        "l serine",
        "glycine",
        "asparagine",
        "l asparagine",
        "proline",
        "l proline",
        "arginine",
        "l arginine",
        "ornithine",
        "citrulline",
        "pyruvate",
        "acetate",
        "citrate",
        "cystine",
        "choline",
        "uridine",
        "inosine",
        "hypoxanthine",
    }
    if normalized in core:
        return "core_blood_nutrient"
    if normalized in medium:
        return "common_context_nutrient"
    if _matches(text, (r"\bamino acid\b", r"\bnucleoside\b", r"\bnucleobase\b")):
        return "common_context_nutrient"
    if _matches(text, (r"\bwaste\b", r"\bcatabolite\b", r"\blactate\b")):
        return "secretion_or_exchange_product"
    return "context_specific_or_unknown"


def _static_labels(
    candidate: Mapping[str, object],
    hmdb: HMDBMetaboliteRecord | None,
    transport: Mapping[str, object],
    type_info: Mapping[str, object],
) -> tuple[str, ...]:
    labels: list[str] = []
    if hmdb is not None:
        labels.append("hmdb_mapped")
    else:
        labels.append("hmdb_unmapped")
    if hmdb and hmdb.normal_concentration_count:
        labels.append("has_normal_concentration")
    if hmdb and hmdb.abnormal_concentration_count:
        labels.append("has_abnormal_concentration")
    if transport.get("source_supported"):
        labels.append("source_transport_supported")
    if transport.get("sink_supported"):
        labels.append("sink_transport_supported")
    if transport.get("gene_associated"):
        labels.append("gene_associated_transport")
    for flag, label in (
        ("small", "small_molecule"),
        ("large", "large_molecule"),
        ("protein", "protein_or_peptide"),
        ("activated_cofactor", "activated_cofactor"),
        ("phosphorylated_intermediate", "phosphorylated_intermediate"),
        ("nucleotide_sugar", "nucleotide_sugar"),
        ("polymer", "polymer_or_storage"),
        ("drug", "drug_or_xenobiotic"),
    ):
        if type_info.get(flag):
            labels.append(label)
    if candidate.get("artificial_or_pool_metabolite"):
        labels.append("artificial_or_pool")
    if candidate.get("aggregate_or_pool_gateway"):
        labels.append("aggregate_or_pool_gateway")
    if candidate.get("currency_or_cofactor"):
        labels.append("registry_currency_or_cofactor")
    return tuple(sorted(set(labels)))


def _static_reason(
    hmdb: HMDBMetaboliteRecord | None,
    transport: Mapping[str, object],
    type_info: Mapping[str, object],
    method: str,
) -> str:
    parts = [f"mapping={method}"]
    if hmdb is not None:
        parts.append(f"HMDB={hmdb.accession}")
        if hmdb.normal_concentration_count:
            parts.append(f"normal_measurements={hmdb.normal_concentration_count}")
    else:
        parts.append("no HMDB evidence")
    if transport.get("source_supported"):
        parts.append("uptake transport supported")
    if transport.get("gene_associated"):
        parts.append("gene-associated transport")
    parts.append(f"type={type_info['type']}")
    return "; ".join(parts)


def _context_presence(
    row: Mapping[str, object],
    *,
    context: EvidenceRankingContext,
) -> dict[str, object]:
    aliases = _context_aliases(context.organ)
    normal = _has_context_label(row.get("normal_biospecimens"), aliases)
    abnormal = _has_context_label(row.get("abnormal_biospecimens"), aliases)
    biospecimen = _has_context_label(row.get("biospecimen_locations"), aliases)
    tissue = _has_context_label(row.get("tissue_locations"), aliases)
    disease = _disease_matches(row.get("disease_names"), context=context)
    score = 0.0
    if normal:
        score = max(score, 1.0)
    if biospecimen:
        score = max(score, 0.8)
    if tissue:
        score = max(score, 0.55)
    if context.state in {"sick", "cancerous"} and abnormal:
        score = max(score, 0.75)
    elif abnormal:
        score = max(score, 0.35)
    if disease:
        score = max(score, 0.7 if context.state == "cancerous" else 0.45)
    return {
        "score": score,
        "normal_context": normal,
        "abnormal_context": abnormal,
        "tissue_context": tissue,
        "biospecimen_context": biospecimen,
        "disease_context": disease,
    }


def _context_aliases(organ: str) -> tuple[str, ...]:
    normalized = _normalize_name(organ)
    if normalized in {"blood", "serum", "plasma", "blood type medium"}:
        return ("blood", "serum", "plasma")
    if normalized in {"csf", "cerebrospinal fluid"}:
        return ("csf", "cerebrospinal fluid")
    return (normalized,)


def _has_context_label(values: object, aliases: Sequence[str]) -> bool:
    text_values = [_normalize_name(value) for value in _split_text_values(values)]
    return any(any(alias in value for alias in aliases) for value in text_values)


def _disease_matches(values: object, *, context: EvidenceRankingContext) -> bool:
    text = " ".join(_split_text_values(values)).lower()
    if context.state == "cancerous":
        return bool(re.search(r"cancer|tumou?r|neoplasm|carcinoma|leukemia|lymphoma", text))
    if context.state == "sick":
        return bool(text.strip())
    return False


def _role_score(role: str) -> float:
    return {
        "core_blood_nutrient": 1.0,
        "common_context_nutrient": 0.72,
        "secretion_or_exchange_product": 0.65,
        "context_specific_or_unknown": 0.35,
    }.get(role, 0.35)


def _chebi_role_score(row: Mapping[str, object]) -> float:
    if not _as_bool(row.get("chebi_role_evidence_usable", True)):
        return 0.0
    if _as_bool(row.get("is_chebi_nutrient")) or _as_bool(row.get("is_chebi_food_component")):
        return 0.85
    if _as_bool(row.get("is_chebi_vitamin")):
        return 0.80
    if _as_bool(row.get("is_chebi_cofactor")):
        return 0.35
    if _has_undesired_exogenous_evidence(row):
        return 0.05
    return 0.0


def _molecule_type_score(row: Mapping[str, object]) -> float:
    if _has_undesired_exogenous_evidence(row):
        return 0.08
    if _as_text(row.get("supply_class")) == "environmental_currency":
        return 0.9
    if _externally_supported_nonproduced_form(row):
        return 0.8
    if _as_bool(row.get("is_canonical_currency")):
        return 0.05
    if _as_bool(row.get("is_prosthetic_group")):
        return 0.12
    if _as_bool(row.get("is_intracellular_nucleotide")):
        return 0.12
    if _as_bool(row.get("is_vitamin_derived_cofactor")):
        return 0.40
    if _as_bool(row.get("is_cofactor_or_carrier")):
        return 0.25
    if bool(row.get("is_activated_cofactor")) or bool(row.get("is_nucleotide_sugar")):
        return 0.12
    if bool(row.get("is_phosphorylated_intermediate")):
        return 0.25
    if bool(row.get("is_protein_or_peptide")) or bool(row.get("is_large_molecule")):
        return 0.15
    if bool(row.get("is_polymer_or_storage")):
        return 0.2
    if bool(row.get("is_lipid")):
        return 0.45
    if bool(row.get("is_small_molecule")):
        return 1.0
    return 0.45


def _source_transport_score(row: Mapping[str, object]) -> float:
    if bool(row.get("source_transport_supported")) and bool(row.get("gene_associated_transport")):
        return 1.0
    if bool(row.get("source_transport_supported")):
        return 0.30
    if bool(row.get("has_transport")):
        return 0.20
    if _as_text(row.get("existing_exchange_reaction_ids")):
        return 0.08
    return 0.0


def _sink_transport_score(row: Mapping[str, object]) -> float:
    if bool(row.get("sink_transport_supported")) and bool(row.get("gene_associated_transport")):
        return 1.0
    if bool(row.get("sink_transport_supported")):
        return 0.75
    if bool(row.get("has_transport")):
        return 0.45
    if _as_text(row.get("existing_exchange_reaction_ids")):
        return 0.35
    return 0.1


def _registry_priority_score(priority: str) -> float:
    return {"P1": 1.0, "P2": 0.78, "P3": 0.55, "P4": 0.25, "P5": 0.0}.get(priority, 0.2)


def _source_penalty(row: Mapping[str, object], *, weights: EvidenceScoringWeights) -> float:
    penalty = 0.0
    if not bool(row.get("source_allowed_before_evidence")):
        penalty += weights.forbidden_direction_penalty
    if bool(row.get("artificial_or_pool_metabolite")) or bool(row.get("aggregate_or_pool_gateway")):
        penalty += weights.artificial_penalty
    environmental_currency = (
        _as_text(row.get("supply_class")) == "environmental_currency"
    )
    if bool(row.get("currency_or_cofactor_registry")) and not environmental_currency:
        penalty += weights.currency_penalty
    elif _as_bool(row.get("is_canonical_currency")) and not environmental_currency:
        penalty += weights.currency_penalty
    if bool(row.get("is_protein_or_peptide")) or bool(row.get("is_large_molecule")):
        penalty += weights.large_molecule_source_penalty
    if bool(row.get("is_activated_cofactor")) or bool(row.get("is_nucleotide_sugar")):
        penalty += weights.activated_cofactor_source_penalty
    if (
        _as_bool(row.get("is_prosthetic_group"))
        and _as_text(row.get("internal_producibility")) == "supported"
    ):
        penalty += weights.prosthetic_group_source_penalty
    elif _as_bool(row.get("is_intracellular_nucleotide")):
        penalty += weights.intracellular_nucleotide_source_penalty
    elif _as_bool(row.get("is_vitamin_derived_cofactor")):
        penalty += weights.vitamin_derived_cofactor_source_penalty
    elif (
        _as_bool(row.get("is_cofactor_or_carrier"))
        and not _externally_supported_nonproduced_form(row)
    ):
        penalty += weights.cofactor_or_carrier_source_penalty
    if bool(row.get("is_phosphorylated_intermediate")):
        penalty += weights.phosphorylated_intermediate_source_penalty
    if bool(row.get("is_polymer_or_storage")):
        penalty += weights.polymer_source_penalty
    if bool(row.get("is_lipid")) and _as_text(row.get("metabolite_role")) == "context_specific_or_unknown":
        penalty += 0.35
    if bool(row.get("is_drug_or_xenobiotic")):
        penalty += 0.45
    if _has_undesired_exogenous_evidence(row):
        penalty += 0.55
    if _as_bool(row.get("is_chebi_toxin_or_poison")) or _as_bool(row.get("is_chebi_pesticide")):
        penalty += 0.25
    return penalty


def _externally_supported_nonproduced_form(
    row: Mapping[str, object],
) -> bool:
    if _as_text(row.get("internal_producibility")) != "unsupported":
        return False
    if not (
        _as_bool(row.get("is_prosthetic_group"))
        or _as_bool(row.get("is_cofactor_or_carrier"))
    ):
        return False
    return bool(
        _as_bool(row.get("source_gene_supported_transport"))
        or _as_bool(row.get("gene_supported_transport"))
        or (
            _as_float(row.get("normal_concentration_count"), 0.0) > 0.0
            and (
                _as_text(row.get("normal_biospecimens"))
                or _as_text(row.get("biospecimen_locations"))
            )
        )
    )


def _has_undesired_exogenous_evidence(row: Mapping[str, object]) -> bool:
    return bool(
        (
            _as_bool(row.get("chebi_role_evidence_usable", True))
            and _as_bool(row.get("is_chebi_undesired_exogenous"))
        )
        or _as_bool(row.get("is_inferred_undesired_exogenous"))
    )


def _sink_penalty(row: Mapping[str, object], *, weights: EvidenceScoringWeights) -> float:
    penalty = 0.0
    if not bool(row.get("sink_allowed_before_evidence")):
        penalty += weights.forbidden_direction_penalty
    if bool(row.get("artificial_or_pool_metabolite")) or bool(row.get("aggregate_or_pool_gateway")):
        penalty += 0.7 * weights.artificial_penalty
    if bool(row.get("currency_or_cofactor_registry")):
        penalty += 0.5 * weights.currency_penalty
    return penalty


def _priority_label(score: float) -> str:
    if score >= 0.97:
        return "high"
    if score >= 0.38:
        return "medium"
    return "low"


def _evidence_v2_priority_label(score: float) -> str:
    if score >= 0.50:
        return "high"
    if score >= 0.08:
        return "medium"
    return "low"


def _rank_reason(
    row: Mapping[str, object],
    *,
    presence: Mapping[str, object],
    source_score: float,
    sink_score: float,
    source_penalty: float,
) -> str:
    parts = [
        f"context_presence={presence['score']:.2g}",
        f"type={row.get('metabolite_type')}",
        f"role={row.get('metabolite_role')}",
        f"source={source_score:.3g}",
        f"sink={sink_score:.3g}",
    ]
    if source_penalty:
        parts.append(f"source_penalty={source_penalty:.3g}")
    labels = _as_text(row.get("static_labels"))
    if labels:
        parts.append(f"labels={labels}")
    return "; ".join(parts)


def _split_identifier_values(value: object) -> tuple[str, ...]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        return tuple(part.strip() for part in re.split(r"[;|,]", text) if part.strip())
    if isinstance(value, Iterable):
        values: list[str] = []
        for item in value:
            values.extend(_split_identifier_values(item))
        return tuple(values)
    return (str(value).strip(),)


def _split_tupleish(value: object) -> tuple[str, ...]:
    if isinstance(value, tuple):
        return tuple(str(item) for item in value)
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    text = _as_text(value)
    if not text:
        return ()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    return tuple(part.strip(" '\"") for part in re.split(r"[|,]", text) if part.strip(" '\""))


def _split_text_values(value: object) -> tuple[str, ...]:
    return tuple(_split_tupleish(value))


def _normalize_external_id(value: object) -> str:
    text = _as_text(value)
    if not text:
        return ""
    text = text.strip()
    if text.upper().startswith("CHEBI:"):
        return "CHEBI:" + text.split(":", 1)[1]
    if text.upper().startswith("HMDB"):
        digits = re.sub(r"\D", "", text)
        return f"HMDB{digits.zfill(7)}" if digits else text.upper()
    return text.upper()


def _normalize_chebi_id(value: object) -> str:
    text = _as_text(value)
    if not text:
        return ""
    match = re.search(r"CHEBI[:_/](\d+)", text, flags=re.IGNORECASE)
    if match:
        return f"CHEBI:{match.group(1)}"
    match = re.search(r"obo/CHEBI_(\d+)", text, flags=re.IGNORECASE)
    if match:
        return f"CHEBI:{match.group(1)}"
    if re.fullmatch(r"\d+", text):
        return f"CHEBI:{text}"
    return ""


def _normalize_name(value: object) -> str:
    text = _as_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _inchikey_core(value: object) -> str:
    text = _as_text(value).strip()
    if not text:
        return ""
    return text.split("-", 1)[0].upper()


def _formula_molecular_weight(formula: str | None) -> float | None:
    if formula is None:
        return None
    text = str(formula).strip()
    if not text or re.search(r"[RX]", text):
        return None
    total = 0.0
    matched = False
    for element, count_text in re.findall(r"([A-Z][a-z]?)([0-9.]*)", text):
        if element not in _ATOMIC_WEIGHTS:
            continue
        count = float(count_text) if count_text else 1.0
        total += _ATOMIC_WEIGHTS[element] * count
        matched = True
    return total if matched and total > 0.0 else None


def _child(elem: ET.Element | None, tag: str) -> ET.Element | None:
    if elem is None:
        return None
    return elem.find(f"{_HMDB_NS}{tag}")


def _nested_child(elem: ET.Element | None, path: Sequence[str]) -> ET.Element | None:
    current = elem
    for tag in path:
        current = _child(current, tag)
        if current is None:
            return None
    return current


def _child_text(elem: ET.Element | None, tag: str) -> str:
    child = _child(elem, tag)
    return "" if child is None or child.text is None else child.text.strip()


def _nested_text(elem: ET.Element | None, path: Sequence[str]) -> str:
    child = _nested_child(elem, path)
    return "" if child is None or child.text is None else child.text.strip()


def _child_texts(elem: ET.Element | None, path: str) -> list[str]:
    if elem is None:
        return []
    parts = path.split("/")
    if len(parts) == 1:
        children = elem.findall(f"{_HMDB_NS}{parts[0]}")
    else:
        children = elem.findall("/".join(f"{_HMDB_NS}{part}" for part in parts))
    return [child.text.strip() for child in children if child.text and child.text.strip()]


def _hmdb_concentration_summary(
    elem: ET.Element | None,
    *,
    molecular_weight: float | None,
) -> dict[str, object]:
    """Summarize HMDB concentration records without inventing measurements.

    Concentration magnitudes are normalized only when the units are molar, or
    when a mass concentration can be converted using the record molecular
    weight. Qualifiers such as ``<`` and ``>`` are retained as non-numeric
    records because they are detection limits, not central measurements.
    """

    concentrations = (
        [] if elem is None else elem.findall(f"{_HMDB_NS}concentration")
    )
    biospecimen_counts: Counter[str] = Counter()
    blood_values: list[float] = []
    blood_units: set[str] = set()
    blood_pubmed_ids: set[str] = set()
    blood_record_count = 0
    for concentration in concentrations:
        biospecimen = _child_text(concentration, "biospecimen")
        if biospecimen:
            biospecimen_counts[biospecimen] += 1
        if not _is_blood_biospecimen(biospecimen):
            continue
        blood_record_count += 1
        value = _child_text(concentration, "concentration_value")
        units = _child_text(concentration, "concentration_units")
        if units:
            blood_units.add(units)
        converted = _concentration_to_umol_l(
            value,
            units,
            molecular_weight=molecular_weight,
        )
        if converted is not None:
            blood_values.append(converted)
        blood_pubmed_ids.update(
            _child_texts(_child(concentration, "references"), "reference/pubmed_id")
        )

    return {
        "biospecimens": tuple(sorted(biospecimen_counts, key=str.casefold)),
        "record_count": len(concentrations),
        "biospecimen_counts_json": json.dumps(
            dict(sorted(biospecimen_counts.items(), key=lambda item: item[0].casefold())),
            sort_keys=True,
            separators=(",", ":"),
        ),
        "blood_record_count": blood_record_count,
        "blood_numeric_count": len(blood_values),
        "blood_unparsed_count": max(0, blood_record_count - len(blood_values)),
        "blood_median_umol_l": _linear_quantile(blood_values, 0.5),
        "blood_q25_umol_l": _linear_quantile(blood_values, 0.25),
        "blood_q75_umol_l": _linear_quantile(blood_values, 0.75),
        "blood_units": tuple(sorted(blood_units, key=str.casefold)),
        "blood_pubmed_ids": tuple(sorted(blood_pubmed_ids)),
    }


def _is_blood_biospecimen(value: object) -> bool:
    text = _normalize_name(value)
    return any(term in text for term in ("blood", "plasma", "serum"))


def _concentration_to_umol_l(
    value: object,
    units: object,
    *,
    molecular_weight: float | None,
) -> float | None:
    text = _as_text(value).strip()
    if not text or text.startswith(("<", ">", "~")):
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if match is None:
        return None
    numeric = float(match.group(0))
    if not math.isfinite(numeric) or numeric < 0.0:
        return None

    unit = (
        _as_text(units)
        .strip()
        .casefold()
        .replace("μ", "u")
        .replace("µ", "u")
        .replace(" ", "")
    )
    molar_factors = {
        "m": 1e6,
        "mol/l": 1e6,
        "mol/liter": 1e6,
        "mm": 1e3,
        "mmol/l": 1e3,
        "mmol/liter": 1e3,
        "um": 1.0,
        "umol/l": 1.0,
        "umol/liter": 1.0,
        "nm": 1e-3,
        "nmol/l": 1e-3,
        "nmol/liter": 1e-3,
        "pm": 1e-6,
        "pmol/l": 1e-6,
        "pmol/liter": 1e-6,
    }
    if unit in molar_factors:
        return numeric * molar_factors[unit]

    if molecular_weight is None or not math.isfinite(molecular_weight) or molecular_weight <= 0:
        return None
    mass_factors = {
        "g/l": 1e6,
        "mg/l": 1e3,
        "mg/dl": 1e4,
        "ug/l": 1.0,
        "ug/dl": 10.0,
        "ng/ml": 1.0,
    }
    factor = mass_factors.get(unit)
    return None if factor is None else numeric * factor / molecular_weight


def _linear_quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * float(probability)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _hmdb_ontology_branch(
    elem: ET.Element,
    *,
    root_term: str,
    branch_term: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ontology = _child(elem, "ontology")
    if ontology is None:
        return (), ()
    root = next(
        (
            candidate
            for candidate in ontology.findall(f"{_HMDB_NS}root")
            if _child_text(candidate, "term").casefold() == root_term.casefold()
        ),
        None,
    )
    if root is None:
        return (), ()
    selected = root
    base_path = (_child_text(root, "term"),)
    if branch_term is not None:
        found = _find_hmdb_ontology_descendant(root, branch_term)
        if found is None:
            return (), ()
        selected, path_to_branch = found
        base_path = (*base_path, *path_to_branch)

    paths: set[tuple[str, ...]] = set()

    def walk(node: ET.Element, parent_path: tuple[str, ...]) -> None:
        descendants = _child(node, "descendants")
        if descendants is None:
            return
        for child in descendants.findall(f"{_HMDB_NS}descendant"):
            term = _child_text(child, "term")
            if not term:
                continue
            path = (*parent_path, term)
            paths.add(path)
            walk(child, path)

    walk(selected, base_path)
    terms = tuple(sorted({path[-1] for path in paths}, key=str.casefold))
    rendered_paths = tuple(
        " > ".join(path) for path in sorted(paths, key=lambda path: tuple(map(str.casefold, path)))
    )
    return terms, rendered_paths


def _find_hmdb_ontology_descendant(
    node: ET.Element,
    term: str,
    path: tuple[str, ...] = (),
) -> tuple[ET.Element, tuple[str, ...]] | None:
    descendants = _child(node, "descendants")
    if descendants is None:
        return None
    for child in descendants.findall(f"{_HMDB_NS}descendant"):
        child_term = _child_text(child, "term")
        child_path = (*path, child_term) if child_term else path
        if child_term.casefold() == term.casefold():
            return child, child_path
        nested = _find_hmdb_ontology_descendant(child, term, child_path)
        if nested is not None:
            return nested
    return None


def _hmdb_protein_association_summary(elem: ET.Element) -> dict[str, object]:
    associations = _child(elem, "protein_associations")
    proteins = (
        [] if associations is None else associations.findall(f"{_HMDB_NS}protein")
    )
    types: Counter[str] = Counter()
    normalized_type_counts: Counter[str] = Counter()
    by_type: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"genes": set(), "uniprot": set(), "accessions": set()}
    )
    for protein in proteins:
        protein_type = _child_text(protein, "protein_type") or "Unknown"
        normalized_type = protein_type.casefold()
        types[protein_type] += 1
        normalized_type_counts[normalized_type] += 1
        bucket = by_type[normalized_type]
        gene_name = _child_text(protein, "gene_name")
        uniprot_id = _child_text(protein, "uniprot_id")
        protein_accession = _child_text(protein, "protein_accession")
        if gene_name:
            bucket["genes"].add(gene_name)
        if uniprot_id:
            bucket["uniprot"].add(uniprot_id)
        if protein_accession:
            bucket["accessions"].add(protein_accession)

    transporter = by_type["transporter"]
    carrier = by_type["carrier"]
    return {
        "association_count": len(proteins),
        "association_types": tuple(
            f"{name}:{count}"
            for name, count in sorted(types.items(), key=lambda item: item[0].casefold())
        ),
        "transporter_count": normalized_type_counts.get("transporter", 0),
        "transporter_gene_names": tuple(sorted(transporter["genes"])),
        "transporter_uniprot_ids": tuple(sorted(transporter["uniprot"])),
        "transporter_protein_accessions": tuple(sorted(transporter["accessions"])),
        "carrier_count": normalized_type_counts.get("carrier", 0),
        "carrier_gene_names": tuple(sorted(carrier["genes"])),
        "carrier_uniprot_ids": tuple(sorted(carrier["uniprot"])),
        "enzyme_count": normalized_type_counts.get("enzyme", 0),
    }


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _optional_float(value: object) -> float | None:
    try:
        text = _as_text(value)
        return float(text) if text else None
    except (TypeError, ValueError):
        return None


def _first_float(values: Sequence[float | None]) -> float | None:
    for value in values:
        if value is not None and math.isfinite(float(value)):
            return float(value)
    return None


def _as_float(value: object, default: float) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    text = str(value).strip().lower()
    if not text:
        return False
    return text in {"1", "true", "yes", "y", "t"}


def _first_nonempty(values: Sequence[object]) -> str:
    for value in values:
        text = _as_text(value)
        if text:
            return text
    return ""


def _join(values: Iterable[object]) -> str:
    return _SEPARATOR.join(str(value) for value in values if _as_text(value))


def _matches(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _progress(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        callback(message)
