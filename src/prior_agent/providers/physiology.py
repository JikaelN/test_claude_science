"""Physiology providers: GEM/Rhea transport, transporter tissue expression.

* :class:`GEMTransportProvider` reads the pinned model's own transport topology
  from the worklist. It establishes *model representation*, not physiology, and
  its claims carry a shared ``independence_group_id`` with any Rhea evidence for
  the same metabolite so a model fact and the reaction it was built from are not
  counted as two independent observations.
* :class:`RheaTransportProvider` keeps only Rhea reactions flagged
  ``is_transport`` in which this compound's ChEBI id is a participant — genuine
  substrate evidence. Family membership or a related compound's transport is not
  evidence for this substrate.
* :class:`ExpressionProvider` is ``modifier_only``: with no supporting substrate
  claim it contributes nothing, and blood/serum/plasma contexts are
  ``not_applicable`` because a fluid has no tissue expression.
"""

from __future__ import annotations

from prior_agent.claim_schema import RichClaim
from prior_agent.providers.base import EvidenceProvider, MetaboliteTask, ResponseCache

_FLUID_CONTEXTS = {"blood", "serum", "plasma", "csf", "urine", "bile"}


class GEMTransportProvider(EvidenceProvider):
    """Model-representation claims from the pinned Human-GEM topology."""

    name = "gem_transport"
    version = "Human-GEM_v2.0.0"
    fields = ("transporter_substrate", "model_representation")

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        organ = getattr(context, "organ", "blood")
        state = getattr(context, "state", "healthy")
        group = f"grp_gem_{task.canonical_metabolite_key}"
        claims: list[RichClaim] = []

        has_exchange = bool(task.exchange_reaction_ids)
        claims.append(RichClaim(
            metabolite_id_internal=task.metabolite_id_internal,
            canonical_metabolite_key=task.canonical_metabolite_key,
            model_metabolite_id=task.model_metabolite_id,
            exchange_reaction_id=task.exchange_reaction_ids[0] if has_exchange else "",
            field_id="model_representation", evidence_axis="model_representation",
            claim_type="native_gem_exchange_representation" if has_exchange
                       else "gem_transport_path_representation",
            status="observed_positive" if (has_exchange or task.transport_gene_ids) else "not_applicable",
            polarity="supports" if (has_exchange or task.transport_gene_ids) else "not_applicable",
            strength=1.0 if has_exchange else (0.5 if task.transport_gene_ids else 0.0),
            identity_confidence=1.0, source_quality=1.0, context_specificity=1.0,
            extraction_confidence=1.0, directness="curated_database_with_primary_source",
            source_provider=self.name, provider_version=self.version,
            context_organ=organ, context_state=state,
            source_record_id=task.model_metabolite_id,
            source_record_hash="model:Human-GEM_v2.0.0",
            independence_group_id=group,
            transport_gene_ids=";".join(task.transport_gene_ids),
            reason=("Native Human-GEM exchange reaction present." if has_exchange
                    else "No native exchange; transport path in model." if task.transport_gene_ids
                    else "Internal metabolite: no exchange or transport in model."),
            raw_value=f"exchanges={list(task.exchange_reaction_ids)}"))

        # Gene-supported transport is a distinct, model-representation fact.
        if task.transport_gene_ids:
            claims.append(RichClaim(
                metabolite_id_internal=task.metabolite_id_internal,
                canonical_metabolite_key=task.canonical_metabolite_key,
                model_metabolite_id=task.model_metabolite_id,
                field_id="transporter_substrate", evidence_axis="cell_entry",
                claim_type="gem_transport_path_representation",
                status="observed_positive", polarity="supports", strength=0.4,
                identity_confidence=1.0, source_quality=0.7,
                context_specificity=1.0, extraction_confidence=1.0,
                directness="mechanistic_or_structural_inference",
                source_provider=self.name, provider_version=self.version,
                context_organ=organ, context_state=state,
                source_record_id=task.model_metabolite_id,
                source_record_hash="model:Human-GEM_v2.0.0",
                independence_group_id=group,
                transport_gene_ids=";".join(task.transport_gene_ids),
                reason=("Human-GEM has a gene-supported transport reaction for this metabolite. "
                        "Model representation, not confirmed physiological transport."),
                raw_value=f"transport_genes={list(task.transport_gene_ids)}"))
        return claims


class RheaTransportProvider(EvidenceProvider):
    """Substrate evidence from Rhea transport reactions."""

    name = "rhea_transport"
    version = "rhea@2025"
    fields = ("transporter_substrate",)

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        record = self.cache.get("rhea_transport", task.metabolite_id_internal)
        if record is None:
            return [self._missing(
                task, field_id="transporter_substrate", evidence_axis="cell_entry",
                claim_type="transporter_substrate_relationship", status="not_queried",
                reason="Rhea not queried (no ChEBI id or fetch not run).", context=context)]
        payload = record.get("payload") or {}
        transport_rxns = payload.get("transport_reactions") or []
        ph = ResponseCache.payload_hash(record)
        if not transport_rxns:
            return [self._missing(
                task, field_id="transporter_substrate", evidence_axis="cell_entry",
                claim_type="transporter_substrate_relationship", status="not_found",
                reason="No Rhea transport reaction lists this compound as a participant.", context=context)]
        group = f"grp_gem_{task.canonical_metabolite_key}"  # shared with GEM transport
        out = []
        for rxn in transport_rxns[:10]:
            out.append(RichClaim(
                metabolite_id_internal=task.metabolite_id_internal,
                canonical_metabolite_key=task.canonical_metabolite_key,
                model_metabolite_id=task.model_metabolite_id,
                field_id="transporter_substrate", evidence_axis="cell_entry",
                claim_type="transporter_substrate_relationship",
                status="observed_positive", polarity="supports", strength=0.7,
                identity_confidence=0.9, source_quality=0.9,
                context_specificity=0.7, extraction_confidence=1.0,
                directness="curated_database_with_primary_source",
                source_provider=self.name, provider_version=self.version,
                context_organ=getattr(context, "organ", "blood"),
                context_state=getattr(context, "state", "healthy"),
                source_record_id=rxn.get("rhea_id", ""),
                source_url=f"https://www.rhea-db.org/rhea/{rxn.get('rhea_id','').replace('RHEA:','')}",
                source_record_hash=ph, independence_group_id=group,
                transport_mode="carrier_mediated",
                supporting_text=rxn.get("equation", "")[:180],
                reason=f"Rhea transport reaction {rxn.get('rhea_id','')} lists this compound as a participant.",
                raw_value=rxn.get("rhea_id", "")))
        return out


class ExpressionProvider(EvidenceProvider):
    """Transporter tissue/cell expression (HPA). Modifier-only.

    Contributes only in an organ/tissue context, and only as a confidence
    modifier on an existing substrate claim; a fluid context is not_applicable.
    """

    name = "hpa_expression"
    version = "HPA@2025"
    fields = ("transporter_expression",)

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        organ = getattr(context, "organ", "blood")
        state = getattr(context, "state", "healthy")
        if organ.strip().lower() in _FLUID_CONTEXTS:
            return [self._missing(
                task, field_id="transporter_expression", evidence_axis="cell_entry",
                claim_type="transporter_tissue_cell_expression", status="not_applicable",
                reason=f"Context organ '{organ}' is a fluid; tissue expression is not applicable.",
                context=context)]
        if not task.transport_gene_ids:
            return [self._missing(
                task, field_id="transporter_expression", evidence_axis="cell_entry",
                claim_type="transporter_tissue_cell_expression", status="not_applicable",
                reason="No transporter gene to check expression for; nothing to modify.",
                context=context)]
        record = self.cache.get("hpa_expression", task.metabolite_id_internal)
        if record is None:
            return [self._missing(
                task, field_id="transporter_expression", evidence_axis="cell_entry",
                claim_type="transporter_tissue_cell_expression", status="not_queried",
                reason="HPA expression not fetched.", context=context)]
        payload = record.get("payload") or {}
        ph = ResponseCache.payload_hash(record)
        rows = payload.get("expression") or []
        hits = [r for r in rows if _organ_match(r.get("tissue", ""), organ)]
        if not hits:
            return [self._missing(
                task, field_id="transporter_expression", evidence_axis="cell_entry",
                claim_type="transporter_tissue_cell_expression", status="not_found",
                reason=f"Mapped transporter genes not expressed in '{organ}' per HPA.", context=context)]
        best = max(hits, key=lambda r: r.get("ntpm", 0.0))
        return [RichClaim(
            metabolite_id_internal=task.metabolite_id_internal,
            canonical_metabolite_key=task.canonical_metabolite_key,
            model_metabolite_id=task.model_metabolite_id,
            field_id="transporter_expression", evidence_axis="cell_entry",
            claim_type="transporter_tissue_cell_expression",
            status="observed_positive", polarity="supports", strength=0.3,
            identity_confidence=0.9, source_quality=0.8,
            context_specificity=1.0, extraction_confidence=1.0,
            directness="human_tissue_outside_context",  # caps at 0.65 per spec
            source_provider=self.name, provider_version=self.version,
            context_organ=organ, context_state=state,
            source_record_id=best.get("gene", ""), source_record_hash=ph,
            organ=organ, transport_gene_ids=best.get("gene", ""),
            measured_value=best.get("ntpm"), value_unit="nTPM",
            reason=(f"Transporter {best.get('gene','')} expressed at {best.get('ntpm')} nTPM in {organ} (HPA). "
                    "Modifies confidence in an existing substrate claim; not a substrate claim itself."),
            raw_value=f"{best.get('gene','')}={best.get('ntpm')}nTPM")]


def _organ_match(tissue: str, organ: str) -> bool:
    t, o = tissue.strip().lower(), organ.strip().lower()
    return bool(t) and (t == o or o in t or t in o)
