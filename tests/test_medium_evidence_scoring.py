from __future__ import annotations

import math

import pandas as pd
import pytest

from mediums.evidence_claims import (
    EVIDENCE_CLAIM_COLUMNS,
    EvidenceContext,
    build_exchange_evidence_claims,
)
from mediums.evidence_scoring import EvidenceV2Config, score_exchange_evidence_claims
from mediums.exchange_evidence import (
    EvidenceRankingContext,
    rank_exchange_evidence_v2,
)


def _candidate(
    metabolite_id: str,
    *,
    mapped: bool = True,
    blood: bool = True,
    transport_gene: str = "",
    nutrient_role: str = "context_specific_or_unknown",
) -> dict[str, object]:
    return {
        "model_metabolite_id": metabolite_id,
        "model_metabolite_name": metabolite_id,
        "exchange_reaction_id": f"EX_{metabolite_id}",
        "candidate_type": "existing_exchange",
        "priority_before_evidence": "P1",
        "source_allowed_before_evidence": True,
        "sink_allowed_before_evidence": True,
        "mapping_method": "exact_hmdb" if mapped else "unmapped",
        "mapping_confidence": 1.0 if mapped else 0.0,
        "hmdb_id": f"HMDB_{metabolite_id}" if mapped else "",
        "chebi_id": f"CHEBI:{metabolite_id}" if mapped else "",
        "normal_biospecimens": "Blood" if blood else "",
        "abnormal_biospecimens": "",
        "biospecimen_locations": "Blood" if blood else "",
        "tissue_locations": "",
        "normal_concentration_count": 3 if blood else 0,
        "abnormal_concentration_count": 0,
        "has_transport": bool(transport_gene),
        "source_transport_supported": bool(transport_gene),
        "sink_transport_supported": bool(transport_gene),
        "gene_associated_transport": bool(transport_gene),
        "transport_reaction_ids": f"T_{metabolite_id}" if transport_gene else "",
        "transport_gene_ids": transport_gene,
        "metabolite_role": nutrient_role,
        "metabolite_type": "small_molecule",
        "is_small_molecule": True,
        "is_large_molecule": False,
        "is_protein_or_peptide": False,
        "is_lipid": False,
        "is_activated_cofactor": False,
        "is_nucleotide_sugar": False,
        "is_phosphorylated_intermediate": False,
        "is_polymer_or_storage": False,
        "is_canonical_currency": False,
        "currency_or_cofactor_registry": False,
        "is_cofactor_or_carrier": False,
        "is_intracellular_nucleotide": False,
        "is_vitamin_derived_cofactor": False,
        "is_prosthetic_group": False,
        "artificial_or_pool_metabolite": False,
        "aggregate_or_pool_gateway": False,
        "is_chebi_nutrient": False,
        "is_chebi_food_component": False,
        "is_chebi_undesired_exogenous": False,
        "is_inferred_undesired_exogenous": False,
        "is_drug_or_xenobiotic": False,
    }


def _claim(
    metabolite_id: str,
    *,
    status: str,
    polarity: str,
    strength: float | None,
) -> dict[str, object]:
    return {
        "model_metabolite_id": metabolite_id,
        "exchange_reaction_id": f"EX_{metabolite_id}",
        "context_organ": "blood",
        "context_state": "healthy",
        "direction": "source",
        "evidence_axis": "extracellular_availability",
        "claim_type": "test",
        "status": status,
        "polarity": polarity,
        "strength": math.nan if strength is None else strength,
        "confidence": 1.0,
        "provider": "test",
        "provider_version": "1",
        "source_identifier": "",
        "citation": "",
        "raw_value": "",
        "reason": "",
    }


def test_unknown_evidence_is_distinct_from_explicit_contradiction() -> None:
    static = pd.DataFrame(
        [
            _candidate("unknown", mapped=False, blood=False),
            _candidate("contradicted", mapped=False, blood=False),
        ]
    )
    claims = pd.DataFrame(
        [
            _claim(
                "unknown",
                status="not_found",
                polarity="unknown",
                strength=None,
            ),
            _claim(
                "contradicted",
                status="observed_negative",
                polarity="contradicts",
                strength=1.0,
            ),
        ],
        columns=EVIDENCE_CLAIM_COLUMNS,
    )

    scored = score_exchange_evidence_claims(static, claims).set_index(
        "model_metabolite_id"
    )
    assert scored.loc[
        "unknown", "source_extracellular_availability_probability"
    ] == pytest.approx(EvidenceV2Config().source_axis_priors["extracellular_availability"])
    assert (
        scored.loc[
            "contradicted", "source_extracellular_availability_probability"
        ]
        < scored.loc["unknown", "source_extracellular_availability_probability"]
    )
    assert (
        scored.loc["unknown", "source_extracellular_availability_status"]
        == "unknown"
    )
    assert (
        scored.loc["contradicted", "source_extracellular_availability_status"]
        == "contradicted"
    )


def test_v2_separates_probability_confidence_and_selection_prior() -> None:
    candidate = _candidate(
        "glucose",
        transport_gene="GENE_GLC",
        nutrient_role="core_blood_nutrient",
    )
    candidate["is_chebi_nutrient"] = True
    static = pd.DataFrame([candidate])
    claims = build_exchange_evidence_claims(
        static,
        context=EvidenceContext(organ="blood", state="healthy"),
    )

    scored = score_exchange_evidence_claims(static, claims).iloc[0]
    assert 0.0 < scored["source_probability"] <= 1.0
    assert 0.0 < scored["source_evidence_confidence"] <= 1.0
    assert 0.0 < scored["source_selection_prior"] <= 1.0
    assert scored["source_selection_prior"] < scored["source_probability"]
    assert scored["source_positive_claim_count"] >= 5


def test_v2_transport_specificity_penalizes_promiscuous_gene_support() -> None:
    specific = _candidate(
        "specific_nutrient",
        transport_gene="GENE_SPECIFIC",
        nutrient_role="core_blood_nutrient",
    )
    specific["is_chebi_nutrient"] = True
    broad_rows = [
        _candidate(
            f"generic_peptide_{index}",
            mapped=False,
            blood=False,
            transport_gene="GENE_BROAD",
        )
        for index in range(25)
    ]
    for row in broad_rows:
        row["is_protein_or_peptide"] = True
        row["is_large_molecule"] = True
        row["is_small_molecule"] = False
        row["metabolite_type"] = "protein_or_peptide"
    static = pd.DataFrame([specific, *broad_rows])

    ranked = rank_exchange_evidence_v2(
        static,
        context=EvidenceRankingContext(organ="blood", state="healthy"),
    ).set_index("model_metabolite_id")

    assert ranked.loc[
        "specific_nutrient", "source_cell_entry_probability"
    ] > ranked.loc["generic_peptide_0", "source_cell_entry_probability"]
    assert (
        ranked.loc["specific_nutrient", "source_prior_score"]
        > 5.0 * ranked.loc["generic_peptide_0", "source_prior_score"]
    )
    assert ranked.loc["generic_peptide_0", "source_prior_score"] < 0.01
    assert "legacy_source_prior_score" in ranked.columns


def test_v2_safety_contradiction_cannot_be_compensated_by_other_support() -> None:
    safe = _candidate(
        "safe_nutrient",
        transport_gene="GENE_SAFE",
        nutrient_role="core_blood_nutrient",
    )
    safe["is_chebi_nutrient"] = True
    toxin = {
        **safe,
        "model_metabolite_id": "toxin",
        "model_metabolite_name": "toxin",
        "exchange_reaction_id": "EX_toxin",
        "hmdb_id": "HMDB_toxin",
        "chebi_id": "CHEBI:toxin",
        "transport_gene_ids": "GENE_TOXIN",
        "is_chebi_nutrient": False,
        "is_chebi_toxin_or_poison": True,
        "is_chebi_undesired_exogenous": True,
    }

    ranked = rank_exchange_evidence_v2(pd.DataFrame([safe, toxin])).set_index(
        "model_metabolite_id"
    )

    assert ranked.loc["safe_nutrient", "source_prior_score"] > 0.25
    assert ranked.loc["toxin", "source_safety_status"] == "contradicted"
    assert ranked.loc["toxin", "source_prior_score"] < 0.02
    assert (
        ranked.loc["toxin", "source_prior_score"]
        < 0.05 * ranked.loc["safe_nutrient", "source_prior_score"]
    )


def test_v2_benchmark_orders_nutrients_above_intracellular_cofactor() -> None:
    high = _candidate(
        "glucose",
        transport_gene="GENE_GLC",
        nutrient_role="core_blood_nutrient",
    )
    medium = _candidate(
        "serine",
        transport_gene="GENE_SER",
        nutrient_role="common_context_nutrient",
    )
    cofactor = _candidate("ATP", transport_gene="GENE_ATP")
    cofactor["is_activated_cofactor"] = True
    cofactor["is_canonical_currency"] = True
    cofactor["currency_or_cofactor_registry"] = True
    cofactor["is_chebi_nutrient"] = True
    cofactor["is_chebi_food_component"] = True

    ranked = rank_exchange_evidence_v2(
        pd.DataFrame([high, medium, cofactor])
    ).set_index("model_metabolite_id")

    assert (
        ranked.loc["glucose", "source_prior_score"]
        > ranked.loc["serine", "source_prior_score"]
        > ranked.loc["ATP", "source_prior_score"]
    )
    assert ranked.loc["ATP", "source_prior_score"] < 0.01
    assert ranked.loc["ATP", "source_source_role_status"] == "contradicted"
    assert (
        ranked.loc["ATP", "source_source_role_providers"]
        == "metabolic_role_registry"
    )


def test_v2_distinguishes_importable_vitamin_from_activated_vitamin_form() -> None:
    riboflavin = _candidate(
        "riboflavin",
        transport_gene="GENE_RIBOFLAVIN",
    )
    riboflavin.update(
        {
            "is_chebi_vitamin": True,
            "is_chebi_food_component": True,
            "is_chebi_cofactor": True,
            "chebi_role_labels": "B vitamin|cofactor|food component",
            "taxonomy_class": "Flavins",
        }
    )
    tetrahydrofolate = {
        **riboflavin,
        "model_metabolite_id": "THF",
        "model_metabolite_name": "tetrahydrofolic acid",
        "exchange_reaction_id": "EX_THF",
        "hmdb_id": "HMDB_THF",
        "chebi_id": "CHEBI:THF",
        "transport_gene_ids": "GENE_THF",
        "chebi_role_labels": "B vitamin|cofactor|tetrahydrofolic acid",
    }

    ranked = rank_exchange_evidence_v2(
        pd.DataFrame([riboflavin, tetrahydrofolate])
    ).set_index("model_metabolite_id")

    assert bool(ranked.loc["riboflavin", "is_importable_vitamin_precursor"])
    assert not bool(ranked.loc["THF", "is_importable_vitamin_precursor"])
    assert ranked.loc["riboflavin", "source_source_role_status"] == "supported"
    assert ranked.loc["THF", "source_source_role_status"] == "contradicted"
    assert (
        ranked.loc["riboflavin", "source_prior_score"]
        > 5.0 * ranked.loc["THF", "source_prior_score"]
    )


def test_v2_distinguishes_circulating_and_polyglutamyl_folate_forms() -> None:
    methyl_thf = _candidate(
        "5_methyl_THF",
        transport_gene="GENE_FOLATE",
    )
    methyl_thf.update(
        {
            "model_metabolite_name": "5-methyl-THF",
            "hmdb_name": "5-Methyltetrahydrofolic acid",
            "is_chebi_vitamin": True,
            "is_chebi_cofactor": True,
            "chebi_role_labels": "B vitamin|cofactor",
        }
    )
    polyglutamyl = _candidate(
        "heptaglutamyl_folate",
        transport_gene="",
    )
    polyglutamyl.update(
        {
            "model_metabolite_name": "heptaglutamyl-folate(DHF)",
            "hmdb_name": "Heptaglutamyl folic acid",
            "is_chebi_vitamin": True,
            "is_chebi_cofactor": True,
            "chebi_role_labels": "B vitamin|vitamin B9",
            "molecular_weight": 1345.0,
        }
    )

    ranked = rank_exchange_evidence_v2(
        pd.DataFrame([methyl_thf, polyglutamyl])
    ).set_index("model_metabolite_id")

    assert bool(
        ranked.loc["5_methyl_THF", "is_physiologic_circulating_folate"]
    )
    assert bool(ranked.loc["5_methyl_THF", "is_importable_vitamin_precursor"])
    assert ranked.loc["5_methyl_THF", "source_source_role_status"] == "supported"
    assert ranked.loc["5_methyl_THF", "source_gateway_risk_class"] == "none"

    assert bool(
        ranked.loc["heptaglutamyl_folate", "is_polyglutamyl_folate"]
    )
    assert ranked.loc[
        "heptaglutamyl_folate", "source_gateway_risk_class"
    ] == "high"
    assert ranked.loc[
        "heptaglutamyl_folate", "source_cell_entry_status"
    ] == "contradicted"
    assert (
        ranked.loc["5_methyl_THF", "source_prior_score"]
        > 10.0 * ranked.loc["heptaglutamyl_folate", "source_prior_score"]
    )


def test_v2_requires_form_specific_support_for_acylcarnitine() -> None:
    free_carnitine = _candidate(
        "L_carnitine",
        transport_gene="GENE_CARNITINE",
    )
    free_carnitine["model_metabolite_name"] = "L-carnitine"
    malonyl = _candidate("malonyl_carnitine")
    malonyl["model_metabolite_name"] = "malonyl-carnitine"
    malonyl["taxonomy_class"] = "Fatty Acyls"

    ranked = rank_exchange_evidence_v2(
        pd.DataFrame([free_carnitine, malonyl])
    ).set_index("model_metabolite_id")

    assert not bool(ranked.loc["L_carnitine", "is_acylcarnitine"])
    assert ranked.loc["L_carnitine", "source_gateway_risk_class"] == "none"
    assert bool(ranked.loc["malonyl_carnitine", "is_acylcarnitine"])
    assert ranked.loc["malonyl_carnitine", "source_gateway_risk_score"] == pytest.approx(
        0.65
    )
    assert ranked.loc[
        "malonyl_carnitine", "source_cell_entry_status"
    ] == "contradicted"


def test_v2_config_rejects_incomplete_or_invalid_axis_maps() -> None:
    with pytest.raises(ValueError, match="source_axis_priors is missing axes"):
        EvidenceV2Config(source_axis_priors={"identity": 0.5})

    gains = dict(EvidenceV2Config().axis_log_odds_gains)
    gains["identity"] = -1.0
    with pytest.raises(ValueError, match="Invalid axis_log_odds_gains"):
        EvidenceV2Config(axis_log_odds_gains=gains)

    with pytest.raises(ValueError, match="Invalid source_probability_exponents"):
        EvidenceV2Config(source_probability_exponents={"not_an_axis": 1.0})
