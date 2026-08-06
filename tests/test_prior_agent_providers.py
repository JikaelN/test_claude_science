"""Semantic tests for the prior-agent providers and claim schema.

These assert the plan's non-negotiable rules (sections 2 and 11), driven by
recorded fixtures so the suite is offline and deterministic. They are the
regression gate the plan asks for: the seven missingness states stay distinct,
missingness never becomes a zero score, and disease/expression evidence cannot
leak into a healthy prior.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mediums.evidence_claims import EvidenceContext
from prior_agent.claim_schema import (
    RichClaim,
    claims_to_frame,
    to_evidence_v2_frame,
    validate_rich_claims,
    assign_independence_groups,
    LLM_KNOWLEDGE_CONFIDENCE_CAP,
)
from prior_agent.providers.base import MetaboliteTask, ResponseCache
from prior_agent.providers.chemistry import (
    IdentityProvider, MolecularPropertyProvider, RoleSafetyProvider,
)
from prior_agent.providers.hmdb import HMDBProvider, _parse_conc
from prior_agent.providers.physiology import (
    GEMTransportProvider, ExpressionProvider,
)


@pytest.fixture
def cache(tmp_path) -> ResponseCache:
    return ResponseCache(tmp_path / "cache")


@pytest.fixture
def blood():
    return EvidenceContext(organ="blood", state="healthy")


def _task(**kw) -> MetaboliteTask:
    base = dict(metabolite_id_internal="met:k", canonical_metabolite_key="k",
                model_metabolite_id="MAM00001e", name="glucose")
    base.update(kw)
    return MetaboliteTask(**base)


# ---------------------------------------------------------------- claim schema

def test_unobserved_status_carries_no_support():
    c = RichClaim(metabolite_id_internal="m", field_id="f", evidence_axis="cell_entry",
                  claim_type="transporter_substrate_relationship", status="not_found",
                  source_provider="p", provider_version="1", polarity="unknown", strength=0.9)
    assert c.strength == 0.0        # forced to zero
    assert c.confidence == 0.0      # an unobserved status has no evidential confidence


def test_confidence_is_component_product():
    c = RichClaim(metabolite_id_internal="m", field_id="f", evidence_axis="extracellular_availability",
                  claim_type="quantitative_normal_concentration", status="observed_positive",
                  source_provider="p", provider_version="1", polarity="supports", strength=1.0,
                  identity_confidence=0.9, source_quality=0.8, context_specificity=1.0,
                  extraction_confidence=1.0, directness="curated_database_with_primary_source")
    assert abs(c.confidence - 0.9 * 0.8 * 1.0 * 1.0 * 0.90) < 1e-9


def test_llm_knowledge_confidence_capped():
    c = RichClaim(metabolite_id_internal="m", field_id="f", evidence_axis="source_role",
                  claim_type="drug_or_pharmaceutical_role", status="observed_positive",
                  source_provider="llm_knowledge", provider_version="x", polarity="supports",
                  strength=1.0, identity_confidence=1.0, source_quality=1.0,
                  context_specificity=1.0, extraction_confidence=1.0,
                  directness="curated_database_with_primary_source",
                  extraction_method="llm_knowledge")
    assert c.confidence <= LLM_KNOWLEDGE_CONFIDENCE_CAP


def test_independence_group_shared_by_same_pmid():
    a = RichClaim(metabolite_id_internal="m", field_id="f", evidence_axis="extracellular_availability",
                  claim_type="quantitative_normal_concentration", status="observed_positive",
                  source_provider="literature", provider_version="1", polarity="supports",
                  strength=0.5, pmid="12345678", source_record_id="12345678",
                  source_record_hash="h")
    b = RichClaim(metabolite_id_internal="m", field_id="g", evidence_axis="extracellular_availability",
                  claim_type="tissue_or_interstitial_presence", status="observed_positive",
                  source_provider="literature", provider_version="1", polarity="supports",
                  strength=0.5, pmid="12345678", source_record_id="12345678",
                  source_record_hash="h")
    frame = assign_independence_groups(claims_to_frame([a, b]))
    assert frame.independence_group_id.nunique() == 1


def test_v2_projection_enforces_polarity_pairing():
    # A non-directional observation (polarity unknown) must NOT reach the scorer
    # as observed_positive+supports; it down-maps to not_applicable.
    c = RichClaim(metabolite_id_internal="m", field_id="molecular_size", evidence_axis="cell_entry",
                  claim_type="passive_permeability", status="observed_positive",
                  source_provider="chem_properties", provider_version="1",
                  polarity="unknown", strength=0.0, measured_value=180.0, value_unit="g/mol")
    v2 = to_evidence_v2_frame(claims_to_frame([c]))
    assert v2.iloc[0]["status"] == "not_applicable"
    assert v2.iloc[0]["polarity"] == "not_applicable"


# ---------------------------------------------------------------- chemistry

def test_pool_resolves_ambiguous_not_a_member(cache, blood):
    t = _task(name="PI pool", chebi_ids=("CHEBI:28494",))
    claims = IdentityProvider(cache).collect(t, context=blood)
    assert claims[0].status == "unmapped"
    assert "pool" in claims[0].reason.lower()
    # a pool must never claim a resolved exact structure
    assert "resolved_exact" not in claims[0].raw_value


def test_identity_first_block_only_is_parent_not_exact(cache, blood):
    cache.put("pubchem_identity", "met:k", {"cid": 1, "inchikey": "AAAAAAAAAAAAAA-BBBBBBBBBB-C"})
    cache.put("chebi_identity", "met:k", {"chebi_accession": "CHEBI:1",
                                          "inchikey": "AAAAAAAAAAAAAA-XXXXXXXXXX-Y"})
    t = _task(chebi_ids=("CHEBI:1",))
    c = IdentityProvider(cache).collect(t, context=blood)[0]
    assert "resolved_parent" in c.raw_value
    assert "resolved_exact" not in c.raw_value


def test_molecular_size_is_not_transport_support(cache, blood):
    cache.put("pubchem_properties", "met:k",
              {"cid": 5793, "properties": {"MolecularWeight": 180.16, "XLogP": -3.2,
                                           "TPSA": 110.4, "HeavyAtomCount": 12}})
    claims = MolecularPropertyProvider(cache).collect(_task(), context=blood)
    assert claims  # descriptors emitted
    for c in claims:
        # every descriptor is polarity 'unknown' so it can never aggregate as support
        assert c.polarity == "unknown"
        assert c.strength == 0.0


def test_safety_requires_review_and_records_hazard(cache, blood):
    cache.put("pubchem_safety", "met:k",
              {"cid": 186907, "ghs": {"cid": 186907, "signals": ["Danger"],
                                      "pictograms": ["Health Hazard"],
                                      "hazard_statements": ["H350: May cause cancer"]}})
    claims = RoleSafetyProvider(cache).collect(_task(name="aflatoxin B1"), context=blood)
    safety = [c for c in claims if c.evidence_axis == "safety"]
    assert safety and safety[0].review_status == "requires_review"


def test_role_multi_valued(cache, blood):
    cache.put("chebi_roles", "met:k",
              {"chebi_accession": "CHEBI:1", "roles": ["vitamin (role)", "drug"]})
    claims = RoleSafetyProvider(cache).collect(_task(chebi_ids=("CHEBI:1",)), context=blood)
    roles = {c.raw_value for c in claims if c.field_id == "exogenous_type"}
    assert any("vitamin" in r for r in roles) and any("drug" in r for r in roles)


# ---------------------------------------------------------------- HMDB

def _hmdb_payload(**over):
    base = {"found": True, "accession": "HMDB0000122", "name": "glucose",
            "biospecimen_locations": ["Blood"], "tissue_locations": [],
            "cellular_locations": [],
            "normal_concentrations": [
                {"biospecimen": "Blood", "value": "4.9 +/- 0.6", "units": "mM",
                 "age": "Adult", "sex": "Both", "condition": "Normal",
                 "comment": "n=20", "pmids": ["11111111"]}],
            "abnormal_concentrations": [],
            "diseases": [{"name": "Diabetes", "omim_id": "125853", "pmids": ["22222222"]}],
            "protein_associations": [{"gene_name": "SLC2A2", "uniprot_id": "P11168",
                                      "name": "Glucose transporter 2",
                                      "protein_type": "transporter"}]}
    base.update(over)
    return base


def test_hmdb_no_record_is_not_found_not_zero(cache, blood):
    cache.put("hmdb", "met:k", {"found": False, "requested_accession": "HMDB0000122"})
    c = HMDBProvider(cache).collect(_task(hmdb_ids=("HMDB0000122",)), context=blood)[0]
    assert c.status == "not_found"          # searched, nothing matched
    assert c.status != "not_queried"        # distinct from "never looked"


def test_hmdb_snapshot_absent_is_not_queried(cache, blood):
    # no cache entry at all -> the snapshot was never supplied
    c = HMDBProvider(cache).collect(_task(hmdb_ids=("HMDB0000122",)), context=blood)[0]
    assert c.status == "not_queried"


def test_hmdb_units_preserved_never_converted(cache, blood):
    cache.put("hmdb", "met:k", _hmdb_payload())
    claims = HMDBProvider(cache).collect(_task(hmdb_ids=("HMDB0000122",)), context=blood)
    conc = [c for c in claims if c.field_id == "normal_concentration"]
    assert conc and conc[0].value_unit == "mM"   # exactly as HMDB reported
    assert conc[0].sample_count == 20


def test_hmdb_disease_confined_to_sick_context(cache, blood):
    cache.put("hmdb", "met:k", _hmdb_payload())
    claims = HMDBProvider(cache).collect(_task(hmdb_ids=("HMDB0000122",)), context=blood)
    dz = [c for c in claims if c.field_id == "disease_modulation"]
    assert dz and all(c.context_state == "sick" for c in dz)  # never healthy


def test_conc_parser():
    lo, hi, pt = _parse_conc("4.9 +/- 0.6")
    assert (round(lo, 3), round(hi, 3), pt) == (4.3, 5.5, 4.9)
    assert _parse_conc("10-20") == (10.0, 20.0, None)
    lo, hi, pt = _parse_conc("7.3")
    assert pt == 7.3 and lo is None


# ---------------------------------------------------------------- physiology

def test_expression_not_applicable_in_fluid(cache, blood):
    t = _task(transport_gene_ids=("ENSG00000117394",))
    c = ExpressionProvider(cache).collect(t, context=blood)[0]
    assert c.status == "not_applicable"   # a fluid has no tissue expression


def test_expression_needs_a_substrate_gene(cache):
    ctx = EvidenceContext(organ="liver", state="healthy")
    c = ExpressionProvider(cache).collect(_task(transport_gene_ids=()), context=ctx)[0]
    assert c.status == "not_applicable"   # nothing to modify


def test_gem_transport_is_model_representation(cache, blood):
    t = _task(exchange_reaction_ids=("MAR09034",), transport_gene_ids=("ENSG1",))
    claims = GEMTransportProvider(cache).collect(t, context=blood)
    rep = [c for c in claims if c.evidence_axis == "model_representation"][0]
    assert rep.claim_type == "native_gem_exchange_representation"
    # GEM + Rhea evidence for one metabolite share an independence group
    groups = {c.independence_group_id for c in claims}
    assert len(groups) == 1


def test_full_frame_validates_clean(cache, blood):
    cache.put("hmdb", "met:k", _hmdb_payload())
    cache.put("pubchem_properties", "met:k",
              {"cid": 5793, "properties": {"MolecularWeight": 180.16, "XLogP": -3.2}})
    claims = (HMDBProvider(cache).collect(_task(hmdb_ids=("HMDB0000122",)), context=blood)
              + MolecularPropertyProvider(cache).collect(_task(), context=blood)
              + GEMTransportProvider(cache).collect(_task(exchange_reaction_ids=("MAR1",)), context=blood))
    problems = validate_rich_claims(claims_to_frame(claims))
    assert problems.empty, problems.to_dict("records")
