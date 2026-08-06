"""HMDB provider: presence, concentration, disease modulation, transporters.

Reads the per-metabolite record cached by ``fetch.hmdb_fetch`` and emits one
claim per atomic fact:

* one presence claim per biospecimen the compound is recorded in;
* one quantitative claim per *individual* normal-concentration record, in its
  own units, never averaged;
* one disease-modulation claim per disease, filed in the disease context so it
  cannot leak into the healthy prior;
* one transporter-association claim per associated protein.

Curated HMDB records linked to a primary publication get directness
``curated_database_with_primary_source``. Records with no concentrations yield
``not_found`` (searched, nothing there), distinct from ``not_queried`` (the XML
was never supplied).
"""

from __future__ import annotations

import re

from prior_agent.claim_schema import RichClaim
from prior_agent.providers.base import EvidenceProvider, MetaboliteTask, ResponseCache

# Biospecimen strings HMDB uses that count as the extracellular blood context.
_BLOOD_SPECIMENS = {"blood", "serum", "plasma"}


def _specimen_matches_context(specimen: str, organ: str) -> bool:
    s = specimen.strip().lower()
    o = organ.strip().lower()
    if o in _BLOOD_SPECIMENS:
        return s in _BLOOD_SPECIMENS
    return s == o or o in s


class HMDBProvider(EvidenceProvider):
    name = "hmdb"
    version = "HMDB_5.0_2021-11"
    fields = ("extracellular_presence", "normal_concentration",
              "disease_modulation", "transporter_substrate")

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        record = self.cache.get("hmdb", task.metabolite_id_internal)
        organ = getattr(context, "organ", "blood")
        state = getattr(context, "state", "healthy")
        if record is None:
            return [self._missing(
                task, field_id="extracellular_presence", evidence_axis="extracellular_availability",
                claim_type="healthy_fluid_presence_or_nondetection", status="not_queried",
                reason="HMDB snapshot not supplied for this metabolite.", context=context)]
        payload = record.get("payload") or {}
        ph = ResponseCache.payload_hash(record)
        if not payload.get("found"):
            return [self._missing(
                task, field_id="extracellular_presence", evidence_axis="extracellular_availability",
                claim_type="healthy_fluid_presence_or_nondetection", status="not_found",
                reason="No HMDB record matched this metabolite's accession.", context=context)]

        acc = payload.get("accession", "")
        url = record.get("url", "")
        claims: list[RichClaim] = []

        def mk(**kw):
            defaults = dict(
                metabolite_id_internal=task.metabolite_id_internal,
                canonical_metabolite_key=task.canonical_metabolite_key,
                model_metabolite_id=task.model_metabolite_id,
                source_provider=self.name, provider_version=self.version,
                context_organ=organ, context_state=state,
                source_record_id=acc, source_url=url, source_record_hash=ph,
                identity_confidence=0.85, source_quality=0.9,
            )
            defaults.update(kw)
            return RichClaim(**defaults)

        # ---- presence per biospecimen (extracellular availability)
        specimens = {s.lower() for s in payload.get("biospecimen_locations", [])}
        specimens |= {c.get("biospecimen", "").lower() for c in payload.get("normal_concentrations", [])}
        specimens.discard("")
        matched_specimen = any(_specimen_matches_context(s, organ) for s in specimens)
        if specimens:
            claims.append(mk(
                field_id="extracellular_presence", evidence_axis="extracellular_availability",
                claim_type="healthy_fluid_presence_or_nondetection",
                status="observed_positive" if matched_specimen else "not_found",
                polarity="supports" if matched_specimen else "unknown",
                strength=0.7 if matched_specimen else 0.0,
                context_specificity=1.0 if matched_specimen else 0.4,
                directness="curated_database_with_primary_source",
                biospecimen=";".join(sorted(specimens)),
                reason=(f"HMDB records {task.name} in {sorted(specimens)}; "
                        f"{'matches' if matched_specimen else 'does not match'} context organ '{organ}'."),
                raw_value=f"biospecimens={sorted(specimens)}"))

        # ---- one quantitative claim per normal-concentration record
        for c in payload.get("normal_concentrations", []):
            val, unit = c.get("value", ""), c.get("units", "")
            if not val:
                continue
            low, high, point = _parse_conc(val)
            in_ctx = _specimen_matches_context(c.get("biospecimen", ""), organ)
            n = _sample_count(c.get("comment", ""))
            claims.append(mk(
                field_id="normal_concentration", evidence_axis="extracellular_availability",
                claim_type="quantitative_normal_concentration",
                status="observed_positive", polarity="supports", strength=0.8,
                context_specificity=1.0 if in_ctx else 0.4,
                directness="direct_quantitative_exact_context" if in_ctx
                           else "direct_human_measurement_parent_context",
                biospecimen=c.get("biospecimen", ""),
                measured_value=point, reference_low=low, reference_high=high,
                value_unit=unit, sample_count=n,
                measurement_method="", study_design="cohort",
                pmid=(c.get("pmids") or [""])[0],
                supporting_text=f"{c.get('biospecimen','')}: {val} {unit} ({c.get('age','')})",
                reason=f"HMDB normal concentration {val} {unit} in {c.get('biospecimen','')}.",
                raw_value=f"{val} {unit}"))

        # ---- disease modulation: filed in the DISEASE context, never healthy
        for d in payload.get("diseases", []):
            claims.append(mk(
                field_id="disease_modulation", evidence_axis="extracellular_availability",
                claim_type="disease_associated_concentration_or_detection_change",
                status="observed_positive", polarity="supports", strength=0.5,
                context_state="sick",  # NOT the healthy requested context
                context_specificity=0.6,
                directness="curated_database_with_primary_source",
                disease_name=d.get("name", ""), disease_id=("OMIM:" + d["omim_id"]) if d.get("omim_id") else "",
                effect_direction="associated",
                pmid=(d.get("pmids") or [""])[0],
                reason=f"HMDB links {task.name} to disease '{d.get('name','')}'. Disease context only.",
                raw_value=f"disease={d.get('name','')}"))

        # ---- transporter/enzyme protein associations
        for p in payload.get("protein_associations", []):
            if not p.get("uniprot_id") and not p.get("gene_name"):
                continue
            is_transporter = "transport" in (p.get("protein_type", "") + p.get("name", "")).lower()
            claims.append(mk(
                field_id="transporter_substrate", evidence_axis="cell_entry",
                claim_type="transporter_substrate_relationship" if is_transporter
                           else "endogenous_synthesis_or_degradation",
                status="observed_positive" if is_transporter else "not_applicable",
                polarity="supports" if is_transporter else "not_applicable",
                strength=0.5 if is_transporter else 0.0,
                context_specificity=0.7,
                directness="curated_database_with_primary_source",
                transport_gene_ids=p.get("gene_name", ""),
                transport_protein_ids=p.get("uniprot_id", ""),
                supporting_text=f"{p.get('name','')} ({p.get('protein_type','')})",
                reason=(f"HMDB protein association {p.get('gene_name','')}/{p.get('uniprot_id','')}"
                        f"{' as transporter' if is_transporter else ' (metabolising enzyme, not transport)'}."),
                raw_value=f"gene={p.get('gene_name','')};uniprot={p.get('uniprot_id','')}"))

        return claims or [self._missing(
            task, field_id="normal_concentration", evidence_axis="extracellular_availability",
            claim_type="quantitative_normal_concentration", status="not_found",
            reason="HMDB record present but no concentrations, diseases, or proteins.", context=context)]


def _parse_conc(text: str) -> tuple[float | None, float | None, float | None]:
    """Return (low, high, point) from strings like '51.2 +/- 17.6' or '10-20'."""
    t = text.strip().replace("−", "-")
    m = re.match(r"([\d.]+)\s*(?:\+/-|±)\s*([\d.]+)", t)
    if m:
        mean, sd = float(m.group(1)), float(m.group(2))
        return (mean - sd, mean + sd, mean)
    m = re.match(r"([\d.]+)\s*[-–]\s*([\d.]+)", t)
    if m:
        return (float(m.group(1)), float(m.group(2)), None)
    m = re.match(r"([\d.]+)", t)
    if m:
        return (None, None, float(m.group(1)))
    return (None, None, None)


def _sample_count(comment: str) -> int | None:
    m = re.search(r"\bn\s*=\s*(\d+)", comment or "", re.I)
    return int(m.group(1)) if m else None
