"""Extended evidence-claim schema and its projection to the vendored scorer.

The vendored deterministic scorer (``mediums.evidence_scoring``) consumes the 17
columns in ``mediums.evidence_claims.EVIDENCE_CLAIM_COLUMNS``. The registry plan
(section 6.3) requires roughly sixty fields per claim so that every score can be
traced to a source record, a context, and an extraction provenance.

Both are satisfied by treating the rich row as authoritative and the 17-column
form as a *projection*: :func:`to_evidence_v2_frame` narrows a rich claim frame
for scoring, and nothing in the pipeline ever discards provenance in order to
fit the older shape.

Confidence is never stored as a single opaque number. It is the product of five
recorded components (plan section 11)::

    confidence = identity_confidence
               * source_quality
               * context_specificity
               * extraction_confidence
               * directness_factor

so a weak component is visible rather than averaged away.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import datetime as _dt
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from mediums.evidence_claims import (
    EVIDENCE_AXES,
    EVIDENCE_CLAIM_COLUMNS,
    EVIDENCE_DIRECTIONS,
    EVIDENCE_POLARITIES,
    EVIDENCE_STATUSES,
)


SCHEMA_VERSION = "prior_agent_claim.v2"

# ---------------------------------------------------------------- vocabularies

#: Controlled claim types (plan section 7). A claim carrying a type outside this
#: set is rejected by :func:`validate_rich_claims` rather than silently kept.
CLAIM_TYPES: tuple[str, ...] = (
    "exact_external_identifier_mapping",
    "parent_derivative_identity_relation",
    "healthy_fluid_presence_or_nondetection",
    "tissue_or_interstitial_presence",
    "quantitative_normal_concentration",
    "disease_associated_concentration_or_detection_change",
    "dietary_occurrence_and_oral_exposure",
    "endogenous_synthesis_or_degradation",
    "essential_nutrient_or_vitamin_role",
    "intracellular_cofactor_or_currency_role",
    "direct_cellular_uptake",
    "direct_secretion_or_excretion",
    "transporter_substrate_relationship",
    "transporter_tissue_cell_expression",
    "passive_permeability",
    "native_gem_exchange_representation",
    "gem_transport_path_representation",
    "internal_producibility",
    "drug_or_pharmaceutical_role",
    "toxin_pollutant_pesticide_carcinogen",
    "physiological_versus_pharmacological_concentration",
    "artificial_pool_gateway_representation",
    "unresolved_or_contradictory_identity",
)

#: Identity resolution outcomes (plan section 6.1).
IDENTITY_STATUSES: tuple[str, ...] = (
    "resolved_exact",
    "resolved_parent",
    "ambiguous",
    "conflicting",
    "unmapped",
)

#: How close the evidence is to a direct measurement in the requested context.
#: Values are the plan's section 11 starting factors and are **uncalibrated**
#: until checked against a reviewed benchmark.
DIRECTNESS_FACTORS: Mapping[str, float] = {
    "direct_quantitative_exact_context": 1.00,
    "direct_human_transport_exact_compound": 0.95,
    "curated_database_with_primary_source": 0.90,
    "direct_human_measurement_parent_context": 0.80,
    "human_tissue_outside_context": 0.65,
    "animal": 0.45,
    "cell_line_only": 0.35,
    "mechanistic_or_structural_inference": 0.25,
    "llm_knowledge_no_source": 0.20,
}

#: How a structured value came to exist.
EXTRACTION_METHODS: tuple[str, ...] = (
    "deterministic_parser",
    "llm_structured_extraction",
    "manual",
    "llm_knowledge",
)

#: Statuses that represent an actual observation. Every other status is a
#: statement about *our knowledge*, not about the metabolite, and must never be
#: aggregated as if it were a negative observation.
OBSERVED_STATUSES: frozenset[str] = frozenset({"observed_positive", "observed_negative"})

#: Cap applied to any claim whose only support is model knowledge (section 10).
LLM_KNOWLEDGE_CONFIDENCE_CAP = 0.20


RICH_CLAIM_COLUMNS: tuple[str, ...] = (
    # identity of the claim itself
    "claim_id",
    "schema_version",
    "metabolite_id_internal",
    "canonical_metabolite_key",
    "model_metabolite_id",
    "exchange_reaction_id",
    # context
    "context_id",
    "context_organ",
    "context_state",
    "species_taxid",
    # assertion
    "field_id",
    "direction",
    "evidence_axis",
    "claim_type",
    "status",
    "polarity",
    "strength",
    "confidence",
    # confidence components (never collapsed)
    "identity_confidence",
    "source_quality",
    "context_specificity",
    "extraction_confidence",
    "directness",
    "directness_factor",
    # evidence-side context, which may differ from the requested context
    "evidence_species_taxid",
    "biospecimen",
    "organ",
    "tissue",
    "cell_type",
    "disease_id",
    "disease_name",
    "disease_subtype",
    "study_design",
    "sample_count",
    "measurement_method",
    # quantitative payload, in source units
    "measured_value",
    "value_unit",
    "reference_low",
    "reference_high",
    "normalized_value",
    "normalized_unit",
    "normalization_method",
    "detection_frequency",
    "effect_direction",
    "effect_size",
    "effect_uncertainty",
    "p_value",
    "chemical_form_reported",
    # transport specifics
    "transport_mode",
    "transport_gene_ids",
    "transport_protein_ids",
    "membrane_side",
    "transport_direction",
    # provenance
    "source_provider",
    "provider_version",
    "source_record_id",
    "source_url",
    "pmid",
    "pmcid",
    "doi",
    "citation",
    "supporting_text",
    "source_locator",
    "source_record_hash",
    "retrieved_at",
    "accessed_at",
    "extraction_method",
    "agent_model",
    "agent_prompt_version",
    "agent_run_id",
    "independence_group_id",
    # review
    "review_status",
    "reviewer",
    "reviewed_at",
    "reason",
    "raw_value",
)


def _utcnow() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat()


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


@dataclass
class RichClaim:
    """One atomic assertion about one metabolite in one context.

    A claim is never a summary of several papers: two studies reporting the same
    concentration are two claims sharing an ``independence_group_id`` when they
    are not independent.
    """

    metabolite_id_internal: str
    field_id: str
    evidence_axis: str
    claim_type: str
    status: str
    source_provider: str
    provider_version: str

    canonical_metabolite_key: str = ""
    model_metabolite_id: str = ""
    exchange_reaction_id: str = ""

    context_id: str = "ctx:blood/healthy/9606"
    context_organ: str = "blood"
    context_state: str = "healthy"
    species_taxid: int = 9606

    direction: str = "both"
    polarity: str = "unknown"
    strength: float = 0.0

    identity_confidence: float = 1.0
    source_quality: float = 1.0
    context_specificity: float = 1.0
    extraction_confidence: float = 1.0
    directness: str = "curated_database_with_primary_source"

    evidence_species_taxid: int | None = None
    biospecimen: str = ""
    organ: str = ""
    tissue: str = ""
    cell_type: str = ""
    disease_id: str = ""
    disease_name: str = ""
    disease_subtype: str = ""
    study_design: str = ""
    sample_count: int | None = None
    measurement_method: str = ""

    measured_value: float | None = None
    value_unit: str = ""
    reference_low: float | None = None
    reference_high: float | None = None
    normalized_value: float | None = None
    normalized_unit: str = ""
    normalization_method: str = ""
    detection_frequency: float | None = None
    effect_direction: str = ""
    effect_size: float | None = None
    effect_uncertainty: str = ""
    p_value: float | None = None
    chemical_form_reported: str = ""

    transport_mode: str = ""
    transport_gene_ids: str = ""
    transport_protein_ids: str = ""
    membrane_side: str = ""
    transport_direction: str = ""

    source_record_id: str = ""
    source_url: str = ""
    pmid: str = ""
    pmcid: str = ""
    doi: str = ""
    citation: str = ""
    supporting_text: str = ""
    source_locator: str = ""
    source_record_hash: str = ""
    retrieved_at: str = field(default_factory=_utcnow)
    accessed_at: str = field(default_factory=_utcnow)
    extraction_method: str = "deterministic_parser"
    agent_model: str = ""
    agent_prompt_version: str = ""
    agent_run_id: str = ""
    independence_group_id: str = ""

    review_status: str = "pending"
    reviewer: str = ""
    reviewed_at: str = ""
    reason: str = ""
    raw_value: str = ""

    schema_version: str = SCHEMA_VERSION
    claim_id: str = ""

    def __post_init__(self) -> None:
        if self.evidence_axis not in EVIDENCE_AXES:
            raise ValueError(f"unknown evidence_axis: {self.evidence_axis!r}")
        if self.claim_type not in CLAIM_TYPES:
            raise ValueError(f"unknown claim_type: {self.claim_type!r}")
        if self.status not in EVIDENCE_STATUSES:
            raise ValueError(f"unknown status: {self.status!r}")
        if self.polarity not in EVIDENCE_POLARITIES:
            raise ValueError(f"unknown polarity: {self.polarity!r}")
        if self.direction not in EVIDENCE_DIRECTIONS:
            raise ValueError(f"unknown direction: {self.direction!r}")
        if self.directness not in DIRECTNESS_FACTORS:
            raise ValueError(f"unknown directness: {self.directness!r}")
        if self.extraction_method not in EXTRACTION_METHODS:
            raise ValueError(f"unknown extraction_method: {self.extraction_method!r}")

        # A non-observation carries no support magnitude. This is what keeps
        # "we did not look" from reading like "it is not there".
        if self.status not in OBSERVED_STATUSES:
            self.strength = 0.0
            if self.polarity != "not_applicable":
                self.polarity = "unknown"

        for name in ("identity_confidence", "source_quality", "context_specificity",
                     "extraction_confidence", "strength"):
            setattr(self, name, _clamp(getattr(self, name)))

        if not self.claim_id:
            self.claim_id = self.compute_claim_id()

    # ---------------------------------------------------------------- confidence

    @property
    def directness_factor(self) -> float:
        return DIRECTNESS_FACTORS[self.directness]

    @property
    def confidence(self) -> float:
        """Component-wise confidence (plan section 11).

        An unobserved status has no evidential confidence: the uncertainty it
        creates is handled by the scorer widening its interval, not by this
        field carrying a number that would look like support.
        """
        if self.status not in OBSERVED_STATUSES:
            return 0.0
        value = (
            self.identity_confidence
            * self.source_quality
            * self.context_specificity
            * self.extraction_confidence
            * self.directness_factor
        )
        if self.extraction_method == "llm_knowledge":
            value = min(value, LLM_KNOWLEDGE_CONFIDENCE_CAP)
        return _clamp(value)

    def compute_claim_id(self) -> str:
        """Content-derived identifier: the same assertion hashes the same way."""
        payload = json.dumps(
            {
                "m": self.metabolite_id_internal,
                "f": self.field_id,
                "ctx": self.context_id,
                "axis": self.evidence_axis,
                "type": self.claim_type,
                "dir": self.direction,
                "status": self.status,
                "provider": self.source_provider,
                "version": self.provider_version,
                "record": self.source_record_id,
                "value": self.measured_value,
                "unit": self.value_unit,
                "specimen": self.biospecimen,
                "disease": self.disease_name,
            },
            sort_keys=True,
        )
        return "clm_" + hashlib.sha256(payload.encode()).hexdigest()[:24]

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["confidence"] = self.confidence
        row["directness_factor"] = self.directness_factor
        return {column: row.get(column, "") for column in RICH_CLAIM_COLUMNS}


def claims_to_frame(claims: Iterable[RichClaim]) -> pd.DataFrame:
    """Build a rich claim frame with the full column set, even when empty."""
    rows = [claim.to_row() for claim in claims]
    if not rows:
        return pd.DataFrame(columns=list(RICH_CLAIM_COLUMNS))
    return pd.DataFrame(rows, columns=list(RICH_CLAIM_COLUMNS))


def to_evidence_v2_frame(rich: pd.DataFrame) -> pd.DataFrame:
    """Project rich claims onto the vendored 17-column scorer contract.

    The projection is lossy **by design** — it is the scorer's input, not the
    stored record. ``source_provider``/``provider_version`` alias onto the older
    ``provider``/``provider_version`` names, as the integration guide allows.
    """
    if rich.empty:
        return pd.DataFrame(columns=list(EVIDENCE_CLAIM_COLUMNS))

    out = pd.DataFrame(index=rich.index)
    out["model_metabolite_id"] = rich.get("model_metabolite_id", "")
    out["exchange_reaction_id"] = rich.get("exchange_reaction_id", "")
    out["context_organ"] = rich.get("context_organ", "")
    out["context_state"] = rich.get("context_state", "")
    out["direction"] = rich.get("direction", "both")
    out["evidence_axis"] = rich.get("evidence_axis", "")
    out["claim_type"] = rich.get("claim_type", "")
    status = rich.get("status", "").astype(str)
    polarity = rich.get("polarity", "unknown").astype(str)
    # The vendored scorer enforces a strict pairing: observed_positive<->supports,
    # observed_negative<->contradicts, and any other status carries neither.
    # A non-directional observation (a descriptor such as molecular weight, or a
    # presence fact with polarity 'unknown') is real evidence but not source/sink
    # SUPPORT, so we down-map its status to 'not_applicable' for scoring while the
    # rich store keeps the true observed_positive. This preserves the scorer's
    # invariant without inventing a directional polarity the claim never had.
    directional = polarity.isin(["supports", "contradicts"])
    scorer_status = status.where(directional, other="not_applicable")
    scorer_polarity = polarity.where(
        directional & status.isin(["observed_positive", "observed_negative"]),
        other="not_applicable",
    )
    out["status"] = scorer_status
    out["polarity"] = scorer_polarity
    strength = pd.to_numeric(rich.get("strength", 0.0), errors="coerce").fillna(0.0)
    confidence = pd.to_numeric(rich.get("confidence", 0.0), errors="coerce").fillna(0.0)
    out["strength"] = strength.where(directional, other=0.0)
    out["confidence"] = confidence.where(directional, other=0.0)
    out["provider"] = rich.get("source_provider", "")
    out["provider_version"] = rich.get("provider_version", "")
    out["source_identifier"] = rich.get("source_record_id", "")
    out["citation"] = rich.get("citation", "")
    out["raw_value"] = rich.get("raw_value", "")
    out["reason"] = rich.get("reason", "")
    return out[list(EVIDENCE_CLAIM_COLUMNS)]


def validate_rich_claims(rich: pd.DataFrame) -> pd.DataFrame:
    """Return one row per detected violation; an empty frame means valid.

    Deterministic gate applied after any extraction, before a claim is stored.
    """
    problems: list[dict[str, Any]] = []

    def flag(index: Any, rule: str, detail: str) -> None:
        problems.append({"row": index, "rule": rule, "detail": detail})

    if rich.empty:
        return pd.DataFrame(columns=["row", "rule", "detail"])

    missing = [c for c in RICH_CLAIM_COLUMNS if c not in rich.columns]
    if missing:
        flag("*", "missing_columns", ", ".join(missing))
        return pd.DataFrame(problems)

    for index, row in rich.iterrows():
        status = str(row["status"])
        axis = str(row["evidence_axis"])

        if axis not in EVIDENCE_AXES:
            flag(index, "unknown_axis", axis)
        if str(row["claim_type"]) not in CLAIM_TYPES:
            flag(index, "unknown_claim_type", str(row["claim_type"]))
        if status not in EVIDENCE_STATUSES:
            flag(index, "unknown_status", status)

        for name in ("strength", "confidence", "identity_confidence", "source_quality",
                     "context_specificity", "extraction_confidence"):
            value = pd.to_numeric(row.get(name), errors="coerce")
            if pd.notna(value) and not 0.0 <= float(value) <= 1.0:
                flag(index, "out_of_range", f"{name}={value}")

        # Unobserved statuses must not carry support.
        if status not in OBSERVED_STATUSES:
            if float(pd.to_numeric(row.get("strength"), errors="coerce") or 0.0) != 0.0:
                flag(index, "unobserved_with_strength", status)
            if float(pd.to_numeric(row.get("confidence"), errors="coerce") or 0.0) != 0.0:
                flag(index, "unobserved_with_confidence", status)

        # An observation must say where it came from.
        if status in OBSERVED_STATUSES:
            if not str(row.get("source_record_id") or "").strip():
                flag(index, "observation_without_source_record", str(row.get("source_provider")))
            if not str(row.get("source_record_hash") or "").strip():
                flag(index, "observation_without_payload_hash", str(row.get("source_provider")))

        # A quantitative value must carry its unit; we never guess one.
        value = pd.to_numeric(row.get("measured_value"), errors="coerce")
        if pd.notna(value) and not str(row.get("value_unit") or "").strip():
            flag(index, "value_without_unit", str(value))

        # Model knowledge is capped and must be reviewable.
        if str(row.get("extraction_method")) == "llm_knowledge":
            conf = float(pd.to_numeric(row.get("confidence"), errors="coerce") or 0.0)
            if conf > LLM_KNOWLEDGE_CONFIDENCE_CAP:
                flag(index, "llm_knowledge_over_cap", f"{conf}")
            if str(row.get("polarity")) not in {"unknown", "not_applicable"}:
                flag(index, "llm_knowledge_with_polarity", str(row.get("polarity")))

        # Disease evidence may not be filed as healthy-context support.
        if str(row.get("context_state")) == "healthy" and str(row.get("disease_name") or "").strip():
            flag(index, "disease_evidence_in_healthy_context", str(row.get("disease_name")))

        # A claim on a resolved-identity axis needs an identity confidence.
        if axis != "identity" and status in OBSERVED_STATUSES:
            ic = float(pd.to_numeric(row.get("identity_confidence"), errors="coerce") or 0.0)
            if ic <= 0.0:
                flag(index, "biological_claim_without_identity", str(row.get("metabolite_id_internal")))

    return pd.DataFrame(problems, columns=["row", "rule", "detail"])


def assign_independence_groups(
    rich: pd.DataFrame,
    *,
    keys: Sequence[str] = ("pmid", "doi", "source_record_id"),
) -> pd.DataFrame:
    """Group claims that are not independent observations.

    Two claims derived from the same publication — or from a database record
    that copied that publication — share a group so the scorer cannot count
    them as independent support (a stated acceptance criterion).
    """
    if rich.empty:
        return rich

    out = rich.copy()
    assigned: list[str] = []
    for _, row in out.iterrows():
        existing = str(row.get("independence_group_id") or "").strip()
        if existing:
            assigned.append(existing)
            continue
        token = ""
        for key in keys:
            value = str(row.get(key) or "").strip()
            if value:
                token = f"{key}:{value}"
                break
        if not token:
            token = (
                f"solo:{row.get('metabolite_id_internal')}:{row.get('field_id')}:"
                f"{row.get('source_provider')}:{row.get('claim_id')}"
            )
        assigned.append("grp_" + hashlib.sha256(token.encode()).hexdigest()[:16])
    out["independence_group_id"] = assigned
    return out
