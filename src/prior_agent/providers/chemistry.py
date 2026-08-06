"""Chemistry providers: identity, molecular size, role/safety.

These are Tier 0-1 deterministic providers (`llm_policy: never` in the field
spec). They read PubChem and ChEBI payloads from the :class:`ResponseCache` and
emit claims on the ``identity``, ``cell_entry``, ``source_role`` and ``safety``
axes.

Identity resolution is the gatekeeper: nothing biological may be asserted while
identity is ``ambiguous``/``conflicting``/``unmapped`` (field spec
``chemical_identity.gates``). A Human-GEM *pool* metabolite — a lipid class or a
generic gateway rather than one molecule — resolves to ``ambiguous`` and never
acquires a single member's structure.
"""

from __future__ import annotations

import re

from prior_agent.claim_schema import RichClaim
from prior_agent.providers.base import EvidenceProvider, MetaboliteTask, ResponseCache


_POOL_MARKERS = (
    "pool", "-ld", "ld pool", "sphingomyelin", "cholesterol-ester pool",
)
_GENERIC_LIPID_CLASSES = (
    "pc", "pe", "ps", "pi", "pg", "pa", "cl", "tag", "dag", "mag", "cer", "sm",
)


def _is_pool_or_class(name: str) -> bool:
    low = name.strip().lower()
    if "pool" in low:
        return True
    # bare lipid-class token, e.g. "PI pool" already caught; "PC-LD" style
    head = re.split(r"[\s\-/]", low)[0] if low else ""
    return head in _GENERIC_LIPID_CLASSES and ("pool" in low or low.endswith(("-ld", " ld")))


def _inchikey_blocks(inchikey: str) -> tuple[str, str, str]:
    parts = (inchikey or "").strip().split("-")
    while len(parts) < 3:
        parts.append("")
    return parts[0], parts[1], parts[2]


class IdentityProvider(EvidenceProvider):
    """Resolve a canonical metabolite to an exact chemical entity.

    Resolution ladder, best first:
      1. full three-block InChIKey agreement across sources -> resolved_exact
      2. a single curated ChEBI or HMDB id with a structure  -> resolved_exact
      3. first-block-only InChIKey agreement (skeleton match) -> resolved_parent
      4. name / single external id, no structure confirmation -> resolved_parent
      5. multiple conflicting structures                      -> conflicting
      6. pool / generic lipid class                           -> ambiguous
      7. nothing resolvable                                   -> unmapped
    """

    name = "chem_identity"
    version = "pubchem+chebi@2025"
    fields = ("chemical_identity",)

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        base = dict(
            metabolite_id_internal=task.metabolite_id_internal,
            canonical_metabolite_key=task.canonical_metabolite_key,
            model_metabolite_id=task.model_metabolite_id,
            field_id="chemical_identity",
            evidence_axis="identity",
            claim_type="exact_external_identifier_mapping",
            source_provider=self.name,
            provider_version=self.version,
            context_organ=getattr(context, "organ", "blood"),
            context_state=getattr(context, "state", "healthy"),
        )

        # Pools and generic lipid classes are ambiguous by construction.
        if _is_pool_or_class(task.name):
            pool_base = {**base, "claim_type": "unresolved_or_contradictory_identity"}
            return [RichClaim(
                **pool_base,
                status="unmapped",
                identity_confidence=0.0,
                chemical_form_reported="unresolved_pool",
                reason=(
                    f"'{task.name}' is a Human-GEM lipid pool / generic class, not a single "
                    "molecular species; identity is ambiguous and biological propagation is blocked."
                ),
                raw_value="identity_status=ambiguous",
            )]

        pubchem = self.cache.get("pubchem_identity", task.metabolite_id_internal)
        chebi = self.cache.get("chebi_identity", task.metabolite_id_internal)
        ph = ResponseCache.payload_hash(pubchem)
        ch = ResponseCache.payload_hash(chebi)

        pc_key = _norm_key((pubchem or {}).get("payload", {}).get("inchikey", "")) if pubchem else ""
        ce_key = _norm_key((chebi or {}).get("payload", {}).get("inchikey", "")) if chebi else ""
        model_key = _norm_key(task.inchikey)

        candidates = {k for k in (pc_key, ce_key, model_key) if k}
        record_id = _first_source_id(pubchem, chebi, task)
        url = (pubchem or {}).get("url") or (chebi or {}).get("url") or ""

        if not candidates and not (task.chebi_ids or task.hmdb_ids or task.pubchem_ids):
            unmapped_base = {**base, "claim_type": "unresolved_or_contradictory_identity"}
            return [RichClaim(
                **unmapped_base,
                status="unmapped",
                identity_confidence=0.0,
                source_record_id=record_id,
                source_record_hash=ph or ch,
                reason="No InChIKey and no external identifier resolved this metabolite.",
                raw_value="identity_status=unmapped",
            )]

        full_blocks = {k for k in candidates}
        first_blocks = {k.split("-")[0] for k in candidates}

        if len(candidates) >= 2 and len(full_blocks) > 1 and len(first_blocks) > 1:
            status, ident_conf, form, chem_status, reason = (
                "observed_positive", 0.4, "conflicting", "conflicting",
                f"Sources disagree on structure: {sorted(candidates)}.",
            )
            claim_type = "unresolved_or_contradictory_identity"
        elif len(full_blocks) == 1 and len(candidates) >= 2:
            status, ident_conf, form, chem_status, reason = (
                "observed_positive", 0.98, "exact", "resolved_exact",
                "Full InChIKey agrees across sources.",
            )
            claim_type = "exact_external_identifier_mapping"
        elif len(first_blocks) == 1 and len(candidates) >= 2:
            status, ident_conf, form, chem_status, reason = (
                "observed_positive", 0.75, "stereo_or_protonation_unresolved", "resolved_parent",
                "Skeleton (first InChIKey block) agrees; stereochemistry/protonation not confirmed.",
            )
            claim_type = "parent_derivative_identity_relation"
        elif len(candidates) == 1:
            status, ident_conf, form, chem_status, reason = (
                "observed_positive", 0.85, "exact", "resolved_exact",
                "Single confirmed structure from one source.",
            )
            claim_type = "exact_external_identifier_mapping"
        else:
            status, ident_conf, form, chem_status, reason = (
                "observed_positive", 0.55, "id_only", "resolved_parent",
                "Resolved by external identifier without a confirmed structure.",
            )
            claim_type = "parent_derivative_identity_relation"

        base["claim_type"] = claim_type
        return [RichClaim(
            **base,
            status=status,
            polarity="supports",
            strength=1.0,
            identity_confidence=ident_conf,
            source_quality=0.9,
            context_specificity=1.0,
            extraction_confidence=1.0,
            directness="curated_database_with_primary_source",
            chemical_form_reported=form,
            source_record_id=record_id,
            source_url=url,
            source_record_hash=ph or ch,
            reason=reason,
            raw_value=f"identity_status={chem_status}; inchikeys={sorted(candidates)}",
        )]


class MolecularPropertyProvider(EvidenceProvider):
    """Molecular-size and permeability descriptors from PubChem.

    Emits one numeric claim per descriptor on the ``cell_entry`` axis with
    claim_type ``passive_permeability``. These support a permeability
    *hypothesis* only: polarity stays ``unknown`` so a favourable logP can never
    be aggregated as transporter evidence.
    """

    name = "chem_properties"
    version = "pubchem@2025"
    fields = ("molecular_size",)

    _DESCRIPTORS = (
        ("MolecularWeight", "molecular_weight", "g/mol"),
        ("HeavyAtomCount", "heavy_atom_count", "count"),
        ("XLogP", "xlogp", "dimensionless"),
        ("TPSA", "tpsa", "angstrom^2"),
        ("HBondDonorCount", "hbond_donor_count", "count"),
        ("HBondAcceptorCount", "hbond_acceptor_count", "count"),
        ("RotatableBondCount", "rotatable_bond_count", "count"),
        ("Charge", "formal_charge", "e"),
    )

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        record = self.cache.get("pubchem_properties", task.metabolite_id_internal)
        if record is None:
            return [self._missing(
                task, field_id="molecular_size", evidence_axis="cell_entry",
                claim_type="passive_permeability", status="not_queried",
                reason="PubChem properties not fetched for this metabolite.", context=context,
            )]
        payload = record.get("payload") or {}
        props = payload.get("properties") or payload
        if not props:
            return [self._missing(
                task, field_id="molecular_size", evidence_axis="cell_entry",
                claim_type="passive_permeability", status="not_found",
                reason="PubChem returned no property record.", context=context,
            )]
        ph = ResponseCache.payload_hash(record)
        cid = str(payload.get("cid") or props.get("CID") or "")
        claims: list[RichClaim] = []
        for src_field, name, unit in self._DESCRIPTORS:
            if src_field not in props or props[src_field] in (None, ""):
                continue
            try:
                value = float(props[src_field])
            except (TypeError, ValueError):
                continue
            claims.append(RichClaim(
                metabolite_id_internal=task.metabolite_id_internal,
                canonical_metabolite_key=task.canonical_metabolite_key,
                model_metabolite_id=task.model_metabolite_id,
                field_id="molecular_size",
                evidence_axis="cell_entry",
                claim_type="passive_permeability",
                status="observed_positive",
                polarity="unknown",  # descriptor, not transport evidence
                strength=0.0,
                identity_confidence=0.9, source_quality=0.9,
                context_specificity=1.0, extraction_confidence=1.0,
                directness="curated_database_with_primary_source",
                source_provider=self.name, provider_version=self.version,
                context_organ=getattr(context, "organ", "blood"),
                context_state=getattr(context, "state", "healthy"),
                measured_value=value, value_unit=unit,
                measurement_method="computed_descriptor",
                source_record_id=f"CID{cid}" if cid else "",
                source_url=record.get("url", ""),
                source_record_hash=ph,
                chemical_form_reported=name,
                reason=f"PubChem computed {name}={value} {unit}.",
                raw_value=f"{name}={value}",
            ))
        # GEM-vs-PubChem formula/charge disagreement is itself a claim.
        pc_formula = str(props.get("MolecularFormula", "")).strip()
        if pc_formula and task.formula and pc_formula != task.formula:
            claims.append(RichClaim(
                metabolite_id_internal=task.metabolite_id_internal,
                canonical_metabolite_key=task.canonical_metabolite_key,
                model_metabolite_id=task.model_metabolite_id,
                field_id="molecular_size", evidence_axis="identity",
                claim_type="unresolved_or_contradictory_identity",
                status="observed_positive", polarity="unknown", strength=0.0,
                identity_confidence=0.5, source_quality=0.9,
                directness="curated_database_with_primary_source",
                source_provider=self.name, provider_version=self.version,
                context_organ=getattr(context, "organ", "blood"),
                context_state=getattr(context, "state", "healthy"),
                source_record_id=f"CID{cid}" if cid else "", source_record_hash=ph,
                reason=f"Formula disagreement: GEM={task.formula} vs PubChem={pc_formula}.",
                raw_value=f"gem_formula={task.formula};pubchem_formula={pc_formula}",
            ))
        return claims or [self._missing(
            task, field_id="molecular_size", evidence_axis="cell_entry",
            claim_type="passive_permeability", status="not_found",
            reason="No usable numeric descriptors in PubChem record.", context=context,
        )]


# ChEBI role ancestry -> field-spec vocabulary. Ontology-derived only; no
# substring inference from the compound name.
_ROLE_MAP = {
    "drug": "drug", "pharmaceutical": "drug", "medication": "drug",
    "prodrug": "drug", "drug metabolite": "drug_metabolite",
    "vitamin": "vitamin", "vitamin (role)": "vitamin",
    "cofactor": "cofactor", "coenzyme": "cofactor",
    "nutrient": "nutrient", "micronutrient": "nutrient",
    "essential amino acid": "nutrient", "nutraceutical": "nutrient",
    "food": "food_component", "food additive": "food_component",
    "flavour": "food_component", "nutrient (role)": "nutrient",
    "toxin": "toxin", "mycotoxin": "toxin", "poison": "toxin",
    "carcinogen": "carcinogen", "carcinogenic agent": "carcinogen",
    "mutagen": "carcinogen",
    "pollutant": "pollutant", "environmental contaminant": "pollutant",
    "pesticide": "pesticide", "herbicide": "pesticide", "insecticide": "pesticide",
    "xenobiotic": "xenobiotic_other",
}


class RoleSafetyProvider(EvidenceProvider):
    """Exogenous type (ChEBI roles) and hazard classification (PubChem GHS).

    Multi-valued: an endogenous metabolite that is also an administered drug
    returns both. Roles are read from ChEBI ``has role`` ancestry, never guessed
    from the name. GHS describes handling hazard of the pure substance, not
    physiological risk at circulating concentration; per the field spec, a
    safety classification requires human review and may not be set by literature
    or model knowledge.
    """

    name = "chem_roles"
    version = "chebi+pubchem_ghs@2025"
    fields = ("exogenous_type", "safety_classification")

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        claims: list[RichClaim] = []
        claims.extend(self._roles(task, context))
        claims.extend(self._safety(task, context))
        return claims

    def _roles(self, task: MetaboliteTask, context) -> list[RichClaim]:  # noqa: ANN001
        record = self.cache.get("chebi_roles", task.metabolite_id_internal)
        if record is None:
            return [self._missing(
                task, field_id="exogenous_type", evidence_axis="source_role",
                claim_type="drug_or_pharmaceutical_role", status="not_queried",
                reason="ChEBI roles not fetched.", context=context,
            )]
        payload = record.get("payload") or {}
        roles = payload.get("roles") or []
        ph = ResponseCache.payload_hash(record)
        chebi_id = str(payload.get("chebi_accession") or "")
        mapped: dict[str, str] = {}
        for role in roles:
            low = str(role).strip().lower()
            for needle, category in _ROLE_MAP.items():
                if needle in low:
                    mapped.setdefault(category, str(role))
        if not mapped:
            return [self._missing(
                task, field_id="exogenous_type", evidence_axis="source_role",
                claim_type="endogenous_synthesis_or_degradation", status="not_found",
                reason="No exogenous/nutrient role in ChEBI ancestry.", context=context,
            )]
        claim_type_for = {
            "drug": "drug_or_pharmaceutical_role", "drug_metabolite": "drug_or_pharmaceutical_role",
            "toxin": "toxin_pollutant_pesticide_carcinogen",
            "carcinogen": "toxin_pollutant_pesticide_carcinogen",
            "pollutant": "toxin_pollutant_pesticide_carcinogen",
            "pesticide": "toxin_pollutant_pesticide_carcinogen",
            "vitamin": "essential_nutrient_or_vitamin_role",
            "nutrient": "essential_nutrient_or_vitamin_role",
            "cofactor": "intracellular_cofactor_or_currency_role",
            "food_component": "dietary_occurrence_and_oral_exposure",
            "xenobiotic_other": "toxin_pollutant_pesticide_carcinogen",
        }
        out = []
        for category, source_role in mapped.items():
            out.append(RichClaim(
                metabolite_id_internal=task.metabolite_id_internal,
                canonical_metabolite_key=task.canonical_metabolite_key,
                model_metabolite_id=task.model_metabolite_id,
                field_id="exogenous_type", evidence_axis="source_role",
                claim_type=claim_type_for.get(category, "drug_or_pharmaceutical_role"),
                status="observed_positive", polarity="supports", strength=0.8,
                identity_confidence=0.9, source_quality=0.9,
                context_specificity=1.0, extraction_confidence=1.0,
                directness="curated_database_with_primary_source",
                source_provider=self.name, provider_version=self.version,
                context_organ=getattr(context, "organ", "blood"),
                context_state=getattr(context, "state", "healthy"),
                source_record_id=chebi_id, source_url=record.get("url", ""),
                source_record_hash=ph,
                supporting_text=f"ChEBI role: {source_role}",
                reason=f"ChEBI ontology role '{source_role}' -> {category}.",
                raw_value=f"role={category}",
            ))
        return out

    def _safety(self, task: MetaboliteTask, context) -> list[RichClaim]:  # noqa: ANN001
        record = self.cache.get("pubchem_safety", task.metabolite_id_internal)
        if record is None:
            return [self._missing(
                task, field_id="safety_classification", evidence_axis="safety",
                claim_type="toxin_pollutant_pesticide_carcinogen", status="not_queried",
                reason="PubChem GHS not fetched.", context=context,
            )]
        payload = record.get("payload") or {}
        ghs = payload.get("ghs")
        ph = ResponseCache.payload_hash(record)
        if not ghs:
            return [self._missing(
                task, field_id="safety_classification", evidence_axis="safety",
                claim_type="toxin_pollutant_pesticide_carcinogen", status="not_found",
                reason="No GHS classification in PubChem.", context=context,
            )]
        picto = ghs.get("pictograms") or []
        signals = ghs.get("signals") or []
        cid = str(ghs.get("cid") or "")
        return [RichClaim(
            metabolite_id_internal=task.metabolite_id_internal,
            canonical_metabolite_key=task.canonical_metabolite_key,
            model_metabolite_id=task.model_metabolite_id,
            field_id="safety_classification", evidence_axis="safety",
            claim_type="toxin_pollutant_pesticide_carcinogen",
            status="observed_positive", polarity="supports", strength=0.6,
            identity_confidence=0.9, source_quality=0.8,
            context_specificity=0.5,  # handling hazard, not in-context physiology
            extraction_confidence=1.0,
            directness="curated_database_with_primary_source",
            source_provider=self.name, provider_version=self.version,
            context_organ=getattr(context, "organ", "blood"),
            context_state=getattr(context, "state", "healthy"),
            source_record_id=f"CID{cid}" if cid else "",
            source_url=record.get("url", ""), source_record_hash=ph,
            review_status="requires_review",  # field-spec gate
            supporting_text="; ".join(str(s) for s in (ghs.get("hazard_statements") or [])[:4]),
            reason=(
                f"PubChem GHS signals={signals} pictograms={picto}. Handling hazard of the pure "
                "substance; not proof of physiological risk at circulating concentration. Review required."
            ),
            raw_value=f"pictograms={picto}",
        )]


def _norm_key(inchikey: str) -> str:
    return (inchikey or "").strip().upper()


def _first_source_id(pubchem, chebi, task: MetaboliteTask) -> str:  # noqa: ANN001
    if pubchem:
        cid = (pubchem.get("payload") or {}).get("cid")
        if cid:
            return f"CID{cid}"
    if chebi:
        acc = (chebi.get("payload") or {}).get("chebi_accession")
        if acc:
            return str(acc)
    if task.chebi_ids:
        return task.chebi_ids[0]
    if task.hmdb_ids:
        return task.hmdb_ids[0]
    if task.pubchem_ids:
        return f"CID{task.pubchem_ids[0]}"
    return ""
