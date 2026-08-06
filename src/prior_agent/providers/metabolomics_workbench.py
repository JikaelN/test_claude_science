"""Metabolomics Workbench / RefMet provider.

Standardises the analyte through RefMet and records whether Metabolomics
Workbench carries a matching compound entry. In this build it contributes
identity-standardisation and a presence signal; quantitative study extraction is
left as a documented extension (the per-study data tables need study-specific
parsing that the pilot scopes out — see notes_for_integration).

RefMet ``/rest/refmet/match/<name>`` is the verified-working route. The
``/rest/refmet/name/<name>/all`` and ``/rest/compound/pubchem_cid/<cid>/all``
routes returned empty for several probes and are treated as best-effort.
"""

from __future__ import annotations

from prior_agent.claim_schema import RichClaim
from prior_agent.providers.base import EvidenceProvider, MetaboliteTask, ResponseCache


class MetabolomicsWorkbenchProvider(EvidenceProvider):
    name = "metabolomics_workbench"
    version = "mw_rest_refmet@2025"
    fields = ("extracellular_presence", "normal_concentration")

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        record = self.cache.get("metabolomics_workbench", task.metabolite_id_internal)
        if record is None:
            return [self._missing(
                task, field_id="extracellular_presence", evidence_axis="extracellular_availability",
                claim_type="tissue_or_interstitial_presence", status="not_queried",
                reason="Metabolomics Workbench not queried.", context=context)]
        payload = record.get("payload") or {}
        ph = ResponseCache.payload_hash(record)
        refmet = payload.get("refmet") or {}
        if not refmet.get("refmet_name"):
            return [self._missing(
                task, field_id="extracellular_presence", evidence_axis="extracellular_availability",
                claim_type="tissue_or_interstitial_presence", status="not_found",
                reason="No RefMet standardised name matched this metabolite.", context=context)]
        return [RichClaim(
            metabolite_id_internal=task.metabolite_id_internal,
            canonical_metabolite_key=task.canonical_metabolite_key,
            model_metabolite_id=task.model_metabolite_id,
            field_id="extracellular_presence", evidence_axis="identity",
            claim_type="exact_external_identifier_mapping",
            status="observed_positive", polarity="supports", strength=0.4,
            identity_confidence=0.8, source_quality=0.8,
            context_specificity=0.5, extraction_confidence=1.0,
            directness="curated_database_with_primary_source",
            source_provider=self.name, provider_version=self.version,
            context_organ=getattr(context, "organ", "blood"),
            context_state=getattr(context, "state", "healthy"),
            source_record_id=refmet.get("refmet_id", ""),
            source_url="https://www.metabolomicsworkbench.org/databases/refmet/",
            source_record_hash=ph,
            chemical_form_reported=refmet.get("refmet_name", ""),
            supporting_text=(f"RefMet {refmet.get('refmet_name','')} "
                             f"({refmet.get('super_class','')}/{refmet.get('main_class','')})"),
            reason=("Metabolomics Workbench RefMet standardises this analyte name; "
                    "supports measurability in human metabolomics studies."),
            raw_value=f"refmet={refmet.get('refmet_name','')}")]
