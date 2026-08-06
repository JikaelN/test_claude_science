"""Literature provider: retrieval, structured extraction, verification.

This is the only provider where a model touches evidence, and the field spec
gates it to ``gap_only`` — it runs for an (axis, metabolite) pair only when the
deterministic providers left that axis unresolved.

The pipeline is three separable stages so each can be tested in isolation:

1. :class:`LiteratureRetrieval` — query families from the plan, per-metabolite
   publication budget, caching by normalised query, and de-duplication into
   independence groups so copied records cannot inflate confidence.
2. :func:`extract_claim` — a single record plus the field's extraction prompt in,
   schema-valid JSON out, then a deterministic validation gate. Fabricated
   identifiers or quotes (any not present in the source text) are a hard reject.
3. :func:`verify_claim` — a second pass that sees the source and the extracted
   JSON but not the first agent's reasoning, checking entailment/units/identity/
   context/polarity. Disagreement lowers confidence and flags for review; it
   never overwrites the claim.

Stages 2-3 take an injected ``llm`` callable (``host.llm``) so tests drive them
with a scripted fake and stay offline.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from prior_agent.claim_schema import (
    CLAIM_TYPES,
    DIRECTNESS_FACTORS,
    RichClaim,
)
from prior_agent.providers.base import EvidenceProvider, MetaboliteTask, ResponseCache

LlmCall = Callable[..., Any]


# ------------------------------------------------------------------- retrieval

QUERY_FAMILIES = (
    '("{name}" OR "{syn}" OR {hmdb}) AND (plasma OR serum OR blood) AND human',
    '("{name}" OR {inchikey}) AND ({organ} OR {tissue}) AND metabolomics',
    '("{name}") AND (uptake OR transport OR permeability) AND ({organ})',
    '("{name}") AND ({disease}) AND (plasma OR tissue)',
    '("{transporter}") AND (substrate OR transport) AND "{name}"',
)


def normalise_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower())


class LiteratureRetrieval:
    """Cache-backed retrieval; the fetch itself is injected for testability."""

    def __init__(self, cache: ResponseCache, *, publication_budget: int = 8) -> None:
        self.cache = cache
        self.budget = publication_budget

    def queries_for(self, task: MetaboliteTask, *, organ: str, tissue: str = "",
                    disease: str = "", transporter: str = "") -> list[str]:
        syn = task.name
        hmdb = task.hmdb_ids[0] if task.hmdb_ids else task.name
        out = []
        for fam in QUERY_FAMILIES:
            try:
                out.append(fam.format(name=task.name, syn=syn, hmdb=hmdb,
                                      inchikey=task.inchikey or task.name,
                                      organ=organ, tissue=tissue or organ,
                                      disease=disease or "disease",
                                      transporter=transporter or (task.transport_gene_ids[0]
                                                                   if task.transport_gene_ids else "transporter")))
            except (KeyError, IndexError):
                continue
        return out

    @staticmethod
    def dedupe_independence_groups(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach an independence_group_id; copies of one paper share a group."""
        import hashlib
        for rec in records:
            token = ""
            for key in ("pmid", "doi", "pmcid"):
                if rec.get(key):
                    token = f"{key}:{rec[key]}"
                    break
            if not token:
                token = "title:" + normalise_query(rec.get("title", ""))
            rec["independence_group_id"] = "grp_" + hashlib.sha256(token.encode()).hexdigest()[:16]
        return records

    @staticmethod
    def triage_rank(records: list[dict[str, Any]], task: MetaboliteTask) -> list[dict[str, Any]]:
        """Rank by the plan's criteria; recency is only a tiebreak."""
        name = task.name.lower()

        def score(rec: dict[str, Any]) -> tuple:
            text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
            exact = name in text
            human = "human" in text or "patient" in text or "healthy" in text
            quantitative = bool(re.search(r"\b\d+(\.\d+)?\s*(µm|um|mm|nm|mg/|mmol|µmol)\b", text))
            primary = not any(w in text for w in ("review", "meta-analysis"))
            retracted = bool(rec.get("retracted"))
            year = int(rec.get("year") or 0)
            return (retracted is False, exact, human, quantitative, primary, year)

        return sorted(records, key=score, reverse=True)


# --------------------------------------------------------------- extraction

_SCHEMA_KEYS = {
    "claim_present", "status", "polarity", "evidence_axis", "claim_type",
    "measured_value", "value_unit", "biospecimen", "species", "study_design",
    "directness", "supporting_text", "source_locator",
    "identity_confidence", "source_quality", "context_specificity", "extraction_confidence",
    "disease_name",
}


def _find_fabrications(extracted: dict[str, Any], source_text: str) -> list[str]:
    """Any identifier/quote in the output absent from the source is a fabrication."""
    problems = []
    st = source_text.lower()
    quote = str(extracted.get("supporting_text") or "").strip()
    if quote and len(quote) > 12 and quote.lower() not in st:
        # allow whitespace-normalised match
        if normalise_query(quote) not in normalise_query(source_text):
            problems.append("supporting_text_not_in_source")
    for pmid in re.findall(r"\b\d{7,8}\b", json.dumps(extracted)):
        if pmid not in source_text:
            problems.append(f"pmid_not_in_source:{pmid}")
    return problems


# Free-text values models tend to return, mapped to the controlled vocabulary.
# LLMs do not reliably honour an enumerated vocabulary from a prose prompt, so we
# coerce common paraphrases deterministically and reject only the genuinely
# unmappable. This keeps the vocabulary closed without discarding good evidence.
_CLAIM_TYPE_SYNONYMS = {
    "measurement": "quantitative_normal_concentration",
    "measured": "quantitative_normal_concentration",
    "measured_concentration": "quantitative_normal_concentration",
    "concentration": "quantitative_normal_concentration",
    "quantitative": "quantitative_normal_concentration",
    "normal_concentration": "quantitative_normal_concentration",
    "presence": "healthy_fluid_presence_or_nondetection",
    "detection": "healthy_fluid_presence_or_nondetection",
    "detected": "healthy_fluid_presence_or_nondetection",
    "non_detection": "healthy_fluid_presence_or_nondetection",
    "fluid_presence": "healthy_fluid_presence_or_nondetection",
    "tissue_presence": "tissue_or_interstitial_presence",
    "disease_change": "disease_associated_concentration_or_detection_change",
    "transporter": "transporter_substrate_relationship",
    "uptake": "direct_cellular_uptake",
}

_DIRECTNESS_SYNONYMS = {
    "direct": "direct_quantitative_exact_context",
    "direct_measurement": "direct_quantitative_exact_context",
    "quantitative": "direct_quantitative_exact_context",
    "curated": "curated_database_with_primary_source",
    "database": "curated_database_with_primary_source",
    "parent_context": "direct_human_measurement_parent_context",
    "tissue": "human_tissue_outside_context",
    "mechanistic": "mechanistic_or_structural_inference",
    "inference": "mechanistic_or_structural_inference",
    "structural": "mechanistic_or_structural_inference",
}


def coerce_vocabulary(extracted: dict[str, Any], *, status_default_for_absent: bool = True) -> dict[str, Any]:
    """Map paraphrased claim_type/directness onto the controlled vocabulary in place.

    Returns the same dict. Values already in-vocabulary are untouched; recognised
    paraphrases are mapped; unknown values are left as-is so validation still
    rejects them (coercion is lenient, not silently permissive).
    """
    ct = str(extracted.get("claim_type") or "").strip().lower()
    if ct and ct not in CLAIM_TYPES:
        for needle, target in _CLAIM_TYPE_SYNONYMS.items():
            if needle in ct:
                extracted["claim_type"] = target
                break
    dr = str(extracted.get("directness") or "").strip().lower()
    if dr and dr not in DIRECTNESS_FACTORS:
        for needle, target in _DIRECTNESS_SYNONYMS.items():
            if needle in dr:
                extracted["directness"] = target
                break
    # A not_found/absent claim needs a defensible default type/directness.
    if status_default_for_absent and str(extracted.get("status")) not in {"observed_positive", "observed_negative"}:
        if not str(extracted.get("claim_type") or "").strip() or extracted.get("claim_type") not in CLAIM_TYPES:
            extracted["claim_type"] = "healthy_fluid_presence_or_nondetection"
        if extracted.get("directness") not in DIRECTNESS_FACTORS:
            extracted["directness"] = "mechanistic_or_structural_inference"
    return extracted


def validate_extraction(extracted: dict[str, Any], *, source_text: str,
                        requested_state: str) -> list[str]:
    """Deterministic gate. Returns violations; empty means the claim is accepted."""
    problems: list[str] = []
    status = str(extracted.get("status", ""))
    axis = str(extracted.get("evidence_axis", ""))
    ctype = str(extracted.get("claim_type", ""))

    if ctype and ctype not in CLAIM_TYPES:
        problems.append(f"unknown_claim_type:{ctype}")
    if str(extracted.get("directness", "")) not in DIRECTNESS_FACTORS:
        problems.append("unknown_or_missing_directness")
    for name in ("identity_confidence", "source_quality", "context_specificity", "extraction_confidence"):
        v = extracted.get(name)
        if v is None:
            problems.append(f"missing_confidence_component:{name}")
        else:
            try:
                if not 0.0 <= float(v) <= 1.0:
                    problems.append(f"out_of_range:{name}")
            except (TypeError, ValueError):
                problems.append(f"non_numeric:{name}")
    if status == "observed_positive" and not str(extracted.get("supporting_text", "")).strip():
        problems.append("observation_without_supporting_text")
    # context leakage: a disease named while claiming healthy context
    disease = extracted.get("disease_name")
    disease_str = "" if disease is None else str(disease).strip()
    if disease_str.lower() in {"none", "null", "n/a", "na"}:
        disease_str = ""
    if requested_state == "healthy" and disease_str:
        problems.append("disease_context_leak_into_healthy")
    # quantitative value must carry a unit
    if extracted.get("measured_value") not in (None, "") and not str(extracted.get("value_unit", "")).strip():
        problems.append("value_without_unit")
    problems.extend(_find_fabrications(extracted, source_text))
    return problems


def extract_claim(record: dict[str, Any], *, field_spec: dict[str, Any],
                  task: MetaboliteTask, context, llm: LlmCall,
                  model: str | None = None) -> tuple[dict[str, Any], list[str]]:
    """Run one structured extraction and its validation gate.

    Returns ``(extracted_json, problems)``. A non-empty ``problems`` means the
    extraction is rejected and must not become a stored claim.
    """
    source_text = (record.get("title", "") + "\n\n" + record.get("abstract", "")).strip()
    allowed_types = ", ".join(field_spec.get("claim_types") or CLAIM_TYPES)
    allowed_directness = ", ".join(DIRECTNESS_FACTORS)
    prompt = (
        f"{field_spec.get('extraction_prompt','')}\n\n"
        f"Target compound: {task.name} (internal id {task.metabolite_id_internal}).\n"
        f"Requested context: organ={getattr(context,'organ','')}, "
        f"state={getattr(context,'state','')}.\n"
        f"Evidence axis: {field_spec.get('evidence_axis','')}.\n\n"
        "SOURCE RECORD (title + abstract only):\n"
        "[[[SOURCE\n" + source_text + "\nSOURCE]]]\n\n"
        "Return ONLY a JSON object with these keys and NO markdown fence:\n"
        "  claim_present: boolean\n"
        "  status: one of observed_positive, observed_negative, not_found, not_applicable\n"
        "  polarity: one of supports, contradicts, unknown\n"
        f"  evidence_axis: '{field_spec.get('evidence_axis','')}'\n"
        f"  claim_type: EXACTLY one of [{allowed_types}]\n"
        "  measured_value: number or null\n"
        "  value_unit: string (REQUIRED if measured_value is not null; copy the source's units verbatim)\n"
        "  biospecimen, species, study_design, disease_name: strings or null\n"
        f"  directness: EXACTLY one of [{allowed_directness}]\n"
        "  supporting_text: a short EXACT quote copied verbatim from the SOURCE above\n"
        "  source_locator: string (e.g. 'abstract')\n"
        "  identity_confidence, source_quality, context_specificity, extraction_confidence: "
        "numbers in [0,1] (never null; use a low number if unsure)\n\n"
        "Use null only for biospecimen/species/study_design/disease_name/measured_value/value_unit "
        "when the source does not state them. The four confidence fields, status, polarity, "
        "claim_type, and directness are always required. Do not invent identifiers, quotes, or "
        "values. If the compound is not measured in the source, use status=not_found, "
        "claim_type='healthy_fluid_presence_or_nondetection', directness="
        "'mechanistic_or_structural_inference', supporting_text=''."
    )
    system = ("You extract one structured evidence claim from a single source record. "
              "You never use knowledge beyond the record. Unknown fields are null.")
    resp = llm(prompt, system=system, model=model) if model else llm(prompt, system=system)
    text = resp.get("text", "") if isinstance(resp, dict) else str(resp)
    extracted = _parse_json(text)
    if extracted is None:
        return {}, ["extraction_not_valid_json"]
    coerce_vocabulary(extracted)
    problems = validate_extraction(
        extracted, source_text=source_text,
        requested_state=getattr(context, "state", "healthy"))
    return extracted, problems


def verify_claim(extracted: dict[str, Any], record: dict[str, Any], *,
                 llm: LlmCall, model: str | None = None) -> dict[str, Any]:
    """Second pass; sees source + extracted JSON, not the first agent's reasoning."""
    source_text = (record.get("title", "") + "\n\n" + record.get("abstract", "")).strip()
    prompt = (
        "You are verifying a structured claim against its source. You do NOT see how the "
        "claim was produced. Check: does the source entail the claim? Are units, chemical "
        "identity, biological context, and polarity all correct?\n\n"
        "[[[SOURCE\n" + source_text + "\nSOURCE]]]\n\n"
        "[[[CLAIM\n" + json.dumps(extracted, indent=1) + "\nCLAIM]]]\n\n"
        "Return ONLY JSON: {\"entailed\": bool, \"issues\": [strings], "
        "\"confidence_adjustment\": number in [-1,0]}."
    )
    resp = llm(prompt, model=model) if model else llm(prompt)
    text = resp.get("text", "") if isinstance(resp, dict) else str(resp)
    verdict = _parse_json(text) or {"entailed": False, "issues": ["verifier_not_valid_json"],
                                     "confidence_adjustment": -1.0}
    return verdict


def extracted_to_claim(extracted: dict[str, Any], record: dict[str, Any], *,
                       task: MetaboliteTask, field_id: str, context,
                       verifier_adjustment: float = 0.0,
                       agent_model: str = "", prompt_version: str = "lit_v1") -> RichClaim:
    """Turn an accepted, verified extraction into a stored RichClaim."""
    conf_penalty = max(0.0, 1.0 + float(verifier_adjustment))  # adjustment in [-1,0]
    return RichClaim(
        metabolite_id_internal=task.metabolite_id_internal,
        canonical_metabolite_key=task.canonical_metabolite_key,
        model_metabolite_id=task.model_metabolite_id,
        field_id=field_id,
        evidence_axis=str(extracted.get("evidence_axis", "extracellular_availability")),
        claim_type=str(extracted.get("claim_type", "healthy_fluid_presence_or_nondetection")),
        status=str(extracted.get("status", "not_found")),
        polarity=str(extracted.get("polarity", "unknown")),
        strength=0.6,
        identity_confidence=float(extracted.get("identity_confidence") or 0.0),
        source_quality=float(extracted.get("source_quality") or 0.0) * conf_penalty,
        context_specificity=float(extracted.get("context_specificity") or 0.0),
        extraction_confidence=float(extracted.get("extraction_confidence") or 0.0),
        directness=str(extracted.get("directness", "mechanistic_or_structural_inference")),
        source_provider="literature", provider_version="pubmed_europepmc@2025",
        context_organ=getattr(context, "organ", "blood"),
        context_state=getattr(context, "state", "healthy"),
        biospecimen=str(extracted.get("biospecimen") or ""),
        disease_name=str(extracted.get("disease_name") or ""),
        study_design=str(extracted.get("study_design") or ""),
        measured_value=_num(extracted.get("measured_value")),
        value_unit=str(extracted.get("value_unit") or ""),
        pmid=str(record.get("pmid") or ""), doi=str(record.get("doi") or ""),
        pmcid=str(record.get("pmcid") or ""),
        citation=record.get("title", ""),
        supporting_text=str(extracted.get("supporting_text") or ""),
        source_locator=str(extracted.get("source_locator") or ""),
        source_record_id=str(record.get("pmid") or record.get("doi") or ""),
        source_record_hash="sha256:" + _hash(json.dumps(record, sort_keys=True)),
        source_url=record.get("url", ""),
        extraction_method="llm_structured_extraction",
        agent_model=agent_model, agent_prompt_version=prompt_version,
        independence_group_id=record.get("independence_group_id", ""),
        reason=f"LLM extraction from {record.get('pmid') or record.get('doi') or 'source'}, "
               f"verifier adj={verifier_adjustment}.",
        raw_value=json.dumps({k: extracted.get(k) for k in ("status", "measured_value", "value_unit")}),
    )


def _parse_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _hash(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()
