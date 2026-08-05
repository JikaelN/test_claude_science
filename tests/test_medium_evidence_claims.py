from __future__ import annotations

import math

import pandas as pd
import pytest

from mediums.evidence_claims import (
    ChEBIRoleEvidenceProvider,
    ChemicalSafetyEvidenceProvider,
    EVIDENCE_CLAIM_COLUMNS,
    EvidenceContext,
    GEMTransportEvidenceProvider,
    HMDBAvailabilityEvidenceProvider,
    HMDBProteinAssociationEvidenceProvider,
    HMDBSourceRoleEvidenceProvider,
    HPATransporterExpressionEvidenceProvider,
    MetabolicRoleEvidenceProvider,
    UniProtTransportEvidenceProvider,
    add_transport_specificity_columns,
    build_exchange_evidence_claims,
    validate_evidence_claims,
)


def _row(
    metabolite_id: str,
    *,
    mapped: bool = True,
    blood: bool = True,
    source_transport: bool = True,
    gene_transport: bool = True,
) -> dict[str, object]:
    return {
        "model_metabolite_id": metabolite_id,
        "exchange_reaction_id": f"EX_{metabolite_id}",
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
        "has_transport": source_transport,
        "source_transport_supported": source_transport,
        "sink_transport_supported": True,
        "gene_associated_transport": gene_transport,
        "transport_reaction_ids": f"T_{metabolite_id}" if source_transport else "",
        "transport_gene_ids": "ENSG1" if gene_transport else "",
        "is_chebi_undesired_exogenous": False,
        "is_chebi_nutrient": False,
        "is_chebi_food_component": False,
        "is_chebi_vitamin": False,
        "chebi_role_labels": "",
        "artificial_or_pool_metabolite": False,
        "aggregate_or_pool_gateway": False,
        "candidate_type": "existing_exchange",
    }


def _claim(
    claims: pd.DataFrame,
    metabolite_id: str,
    axis: str,
    direction: str,
) -> pd.Series:
    selected = claims[
        claims["model_metabolite_id"].eq(metabolite_id)
        & claims["evidence_axis"].eq(axis)
        & claims["direction"].eq(direction)
    ]
    assert len(selected) == 1
    return selected.iloc[0]


def test_claim_providers_keep_missing_database_evidence_unknown() -> None:
    claims = build_exchange_evidence_claims(
        pd.DataFrame(
            [
                _row("glucose"),
                _row("unknown_peptide", mapped=False, blood=False),
            ]
        ),
        context=EvidenceContext(organ="blood", state="healthy"),
    )

    glucose_availability = _claim(
        claims,
        "glucose",
        "extracellular_availability",
        "both",
    )
    assert glucose_availability["status"] == "observed_positive"
    assert glucose_availability["polarity"] == "supports"
    assert glucose_availability["strength"] == pytest.approx(1.0)

    peptide_identity = _claim(claims, "unknown_peptide", "identity", "both")
    peptide_availability = _claim(
        claims,
        "unknown_peptide",
        "extracellular_availability",
        "both",
    )
    assert peptide_identity["status"] == "unmapped"
    assert peptide_identity["polarity"] == "unknown"
    assert math.isnan(peptide_identity["strength"])
    assert peptide_availability["status"] == "unmapped"
    assert peptide_availability["polarity"] == "unknown"

    # Transport remains a distinct positive claim. It cannot silently become
    # evidence that this exact peptide is present in blood.
    peptide_transport = _claim(claims, "unknown_peptide", "cell_entry", "source")
    assert peptide_transport["status"] == "observed_positive"
    assert peptide_transport["polarity"] == "supports"


def test_hmdb_availability_uses_context_specific_record_counts() -> None:
    row = _row("context_count")
    row.update(
        {
            "normal_biospecimens": "Blood|Urine",
            "normal_concentration_count": 101,
            "normal_concentration_biospecimen_counts_json": (
                '{"Blood":1,"Urine":100}'
            ),
            "normal_blood_concentration_numeric_count": 1,
        }
    )
    claims = build_exchange_evidence_claims(
        pd.DataFrame([row]),
        context=EvidenceContext(organ="blood", state="healthy"),
        providers=(HMDBAvailabilityEvidenceProvider(),),
    )

    claim = _claim(
        claims,
        "context_count",
        "extracellular_availability",
        "both",
    )
    assert claim["confidence"] < 0.8
    assert "1 matching records" in claim["reason"]
    assert "1 normalized quantitative records" in claim["reason"]


def test_hmdb_source_and_transporter_associations_are_separate_claims() -> None:
    dietary = _row("dietary")
    dietary.update(
        {
            "hmdb_source_terms": "Food|Endogenous",
            "hmdb_source_paths": "Disposition > Source > Food",
            "hmdb_foodb_id": "FDB0001",
            "hmdb_transporter_association_count": 2,
            "hmdb_transporter_gene_names": "SLC1A5|SLC7A5",
            "hmdb_transporter_uniprot_ids": "Q15758|Q01650",
            "hmdb_transporter_protein_accessions": "HMDBP1|HMDBP2",
        }
    )
    endogenous = _row("endogenous")
    endogenous.update(
        {
            "hmdb_source_terms": "Endogenous",
            "hmdb_source_paths": "Disposition > Source > Endogenous",
            "hmdb_foodb_id": "FDB_NOT_DIETARY_EVIDENCE",
        }
    )
    phosphorylated = _row("phosphorylated")
    phosphorylated.update(
        {
            "hmdb_source_terms": "Food",
            "hmdb_source_paths": "Disposition > Source > Food",
            "is_phosphorylated_intermediate": True,
        }
    )
    conjugate = _row("conjugate")
    conjugate.update(
        {
            "hmdb_source_terms": "Food|Endogenous",
            "hmdb_source_paths": "Disposition > Source > Food",
            "physiological_source_class": "endogenous_metabolic_conjugate",
        }
    )
    claims = build_exchange_evidence_claims(
        pd.DataFrame([dietary, endogenous, phosphorylated, conjugate]),
        providers=(
            HMDBSourceRoleEvidenceProvider(),
            HMDBProteinAssociationEvidenceProvider(),
        ),
    )

    dietary_source = _claim(claims, "dietary", "source_role", "source")
    endogenous_source = _claim(claims, "endogenous", "source_role", "source")
    phosphorylated_source = _claim(
        claims,
        "phosphorylated",
        "source_role",
        "source",
    )
    conjugate_source = _claim(claims, "conjugate", "source_role", "source")
    transporter = _claim(claims, "dietary", "cell_entry", "both")
    assert dietary_source["status"] == "observed_positive"
    assert dietary_source["polarity"] == "supports"
    assert endogenous_source["status"] == "not_found"
    assert endogenous_source["polarity"] == "unknown"
    assert "FooDB cross-reference" in endogenous_source["reason"]
    assert phosphorylated_source["status"] == "not_applicable"
    assert phosphorylated_source["polarity"] == "unknown"
    assert conjugate_source["status"] == "not_applicable"
    assert transporter["status"] == "observed_positive"
    assert transporter["provider"] == "hmdb_protein_associations"
    assert "direction and tissue activity remain unspecified" in transporter["reason"]


def test_claim_provider_records_directional_transport_contradiction() -> None:
    row = _row(
        "one_way_product",
        source_transport=False,
        gene_transport=False,
    )
    row["has_transport"] = True
    row["gene_associated_transport"] = True
    row["transport_gene_ids"] = "ENSG2"
    claims = build_exchange_evidence_claims(pd.DataFrame([row]))

    source = _claim(claims, "one_way_product", "cell_entry", "source")
    sink = _claim(claims, "one_way_product", "cell_entry", "sink")
    assert source["status"] == "observed_negative"
    assert source["polarity"] == "contradicts"
    assert sink["status"] == "observed_positive"


def test_gem_route_without_gene_evidence_is_not_cell_entry_support() -> None:
    row = _row("unannotated_route", gene_transport=False)
    annotated = add_transport_specificity_columns(pd.DataFrame([row]))

    assert bool(annotated.loc[0, "gem_transport_route_exists"])
    assert bool(annotated.loc[0, "source_gem_transport_route_exists"])
    assert not bool(annotated.loc[0, "source_gene_supported_transport"])
    assert (
        annotated.loc[0, "source_transport_evidence_class"]
        == "route_without_gene_evidence"
    )

    claims = build_exchange_evidence_claims(
        annotated,
        providers=(GEMTransportEvidenceProvider(),),
        transport_specificity_precomputed=True,
    )
    source = _claim(claims, "unannotated_route", "cell_entry", "source")
    assert source["status"] == "not_found"
    assert source["polarity"] == "unknown"
    assert math.isnan(source["strength"])
    assert "route exists" in source["reason"]


def test_small_chebi_gas_supports_passive_transport_without_fake_gpr() -> None:
    row = _row("oxygen", gene_transport=False)
    row["chebi_ancestor_labels"] = "gas molecular entity|elemental molecule"
    row["molecular_weight"] = 31.9988
    annotated = add_transport_specificity_columns(pd.DataFrame([row]))

    assert bool(annotated.loc[0, "source_passive_transport_plausible"])
    assert (
        annotated.loc[0, "source_transport_evidence_class"]
        == "passive_transport_plausible"
    )
    assert not bool(annotated.loc[0, "source_gene_supported_transport"])

    claims = build_exchange_evidence_claims(
        annotated,
        providers=(GEMTransportEvidenceProvider(),),
        transport_specificity_precomputed=True,
    )
    source = _claim(claims, "oxygen", "cell_entry", "source")
    assert source["status"] == "observed_positive"
    assert source["polarity"] == "supports"
    assert source["strength"] == pytest.approx(0.8)
    assert "gas molecular entity" in source["reason"]


def test_generic_transporter_is_discounted_by_candidate_substrate_breadth() -> None:
    rows = []
    for index in range(25):
        row = _row(f"peptide_{index}", mapped=index == 0, blood=index == 0)
        row["transport_gene_ids"] = "PEPT_GENERIC"
        rows.append(row)
    specific = _row("specific_nutrient")
    specific["transport_gene_ids"] = "SPECIFIC_TRANSPORTER"
    rows.append(specific)

    annotated = add_transport_specificity_columns(pd.DataFrame(rows))
    by_id = annotated.set_index("model_metabolite_id")
    assert by_id.loc["peptide_0", "transport_substrate_count"] == 25
    assert by_id.loc["peptide_0", "transport_specificity_status"] == "broad"
    assert by_id.loc["peptide_0", "transport_specificity_score"] == pytest.approx(
        1.0 / 5.0
    )
    assert by_id.loc[
        "specific_nutrient", "transport_specificity_score"
    ] == pytest.approx(1.0)

    claims = build_exchange_evidence_claims(pd.DataFrame(rows))
    peptide_transport = _claim(claims, "peptide_0", "cell_entry", "source")
    specific_transport = _claim(
        claims,
        "specific_nutrient",
        "cell_entry",
        "source",
    )
    assert peptide_transport["strength"] == pytest.approx(0.2)
    assert specific_transport["strength"] == pytest.approx(1.0)


def test_claim_builder_respects_explicit_empty_provider_sequence() -> None:
    claims = build_exchange_evidence_claims(
        pd.DataFrame([_row("glucose")]),
        providers=(),
    )

    assert claims.empty
    assert list(claims.columns) == list(EVIDENCE_CLAIM_COLUMNS)


def test_claim_builder_can_reuse_precomputed_transport_specificity() -> None:
    row = _row("specific_nutrient")
    row.update(
        {
            "transport_substrate_count": 64,
            "transport_specificity_score": 0.125,
            "transport_specificity_status": "broad",
        }
    )

    claims = build_exchange_evidence_claims(
        pd.DataFrame([row]),
        providers=(GEMTransportEvidenceProvider(),),
        transport_specificity_precomputed=True,
    )
    source = _claim(claims, "specific_nutrient", "cell_entry", "source")
    assert source["strength"] == pytest.approx(0.125)

    # A direct build still refreshes stale transport-specificity columns.
    refreshed = add_transport_specificity_columns(pd.DataFrame([row]))
    assert refreshed.loc[0, "transport_specificity_score"] == pytest.approx(1.0)


def test_claim_validation_rejects_unknown_vocabulary() -> None:
    invalid = pd.DataFrame(
        [
            {
                **{column: "" for column in EVIDENCE_CLAIM_COLUMNS},
                "model_metabolite_id": "m",
                "exchange_reaction_id": "EX_m",
                "context_organ": "blood",
                "context_state": "healthy",
                "direction": "source",
                "evidence_axis": "made_up",
                "claim_type": "test",
                "status": "not_found",
                "polarity": "unknown",
                "strength": math.nan,
                "confidence": 1.0,
                "provider": "test",
                "provider_version": "1",
            }
        ]
    )

    with pytest.raises(ValueError, match="Unknown evidence axes"):
        validate_evidence_claims(invalid)


def test_claim_validation_rejects_inconsistent_status_and_polarity() -> None:
    invalid = pd.DataFrame(
        [
            {
                **{column: "" for column in EVIDENCE_CLAIM_COLUMNS},
                "model_metabolite_id": "m",
                "exchange_reaction_id": "EX_m",
                "context_organ": "blood",
                "context_state": "healthy",
                "direction": "source",
                "evidence_axis": "safety",
                "claim_type": "test",
                "status": "observed_negative",
                "polarity": "supports",
                "strength": 1.0,
                "confidence": 1.0,
                "provider": "test",
                "provider_version": "1",
            }
        ]
    )

    with pytest.raises(ValueError, match="status and polarity are inconsistent"):
        validate_evidence_claims(invalid)


def test_hpa_provider_adds_tissue_specific_transporter_expression(tmp_path) -> None:
    hpa_path = tmp_path / "hpa.tsv"
    pd.DataFrame(
        {
            "Gene": ["ENSG1", "ENSG1", "ENSG2"],
            "Tissue": ["liver", "lung", "liver"],
            "nTPM": [12.0, 0.0, 0.0],
        }
    ).to_csv(hpa_path, sep="\t", index=False)
    positive = _row("liver_substrate")
    positive["transport_gene_ids"] = "ENSG1"
    negative = _row("silent_substrate")
    negative["transport_gene_ids"] = "ENSG2"
    provider = HPATransporterExpressionEvidenceProvider(
        path=hpa_path,
        gene_table_path=tmp_path / "missing_genes.tsv",
        mapping_paths=(),
    )

    claims = build_exchange_evidence_claims(
        pd.DataFrame([positive, negative]),
        context=EvidenceContext(organ="liver", state="healthy"),
        providers=(provider,),
    )
    expressed = _claim(claims, "liver_substrate", "cell_entry", "both")
    silent = _claim(claims, "silent_substrate", "cell_entry", "both")
    assert expressed["status"] == "observed_positive"
    assert expressed["strength"] == pytest.approx(1.0)
    assert silent["status"] == "observed_negative"
    assert silent["polarity"] == "contradicts"


def test_external_provider_gaps_are_explicit_not_queried_claims(tmp_path) -> None:
    row = _row("candidate")
    hpa = HPATransporterExpressionEvidenceProvider(
        path=tmp_path / "missing_hpa.tsv",
        gene_table_path=tmp_path / "missing_genes.tsv",
        mapping_paths=(),
    )
    uniprot = UniProtTransportEvidenceProvider(
        path=tmp_path / "missing_uniprot.tsv",
        gene_table_path=tmp_path / "missing_genes.tsv",
        mapping_paths=(),
    )

    hpa_claims = build_exchange_evidence_claims(
        pd.DataFrame([row]),
        context=EvidenceContext(organ="liver", state="healthy"),
        providers=(hpa,),
    )
    uniprot_claims = build_exchange_evidence_claims(
        pd.DataFrame([row]),
        providers=(uniprot,),
    )
    assert hpa_claims.iloc[0]["status"] == "not_queried"
    assert hpa_claims.iloc[0]["polarity"] == "unknown"
    assert uniprot_claims.iloc[0]["status"] == "not_queried"
    assert uniprot_claims.iloc[0]["polarity"] == "unknown"


def test_uniprot_provider_uses_curated_transport_and_membrane_annotations(
    tmp_path,
) -> None:
    uniprot_path = tmp_path / "uniprot.tsv"
    pd.DataFrame(
        {
            "Entry": ["P1", "P2"],
            "Ensembl": ["ENSG1", "ENSG2"],
            "Function [CC]": [
                "FUNCTION: Proton-coupled peptide transporter.",
                "FUNCTION: Cytosolic enzyme.",
            ],
            "Subcellular location [CC]": [
                "SUBCELLULAR LOCATION: Cell membrane; Multi-pass membrane protein.",
                "SUBCELLULAR LOCATION: Cytoplasm.",
            ],
            "Keywords": ["Transport; Membrane", "Enzyme"],
        }
    ).to_csv(uniprot_path, sep="\t", index=False)
    transported = _row("transported")
    transported["transport_gene_ids"] = "ENSG1"
    enzyme = _row("enzyme")
    enzyme["transport_gene_ids"] = "ENSG2"
    provider = UniProtTransportEvidenceProvider(
        path=uniprot_path,
        gene_table_path=tmp_path / "missing_genes.tsv",
        mapping_paths=(),
    )

    claims = build_exchange_evidence_claims(
        pd.DataFrame([transported, enzyme]),
        providers=(provider,),
    )
    transport_claim = _claim(claims, "transported", "cell_entry", "both")
    enzyme_claim = _claim(claims, "enzyme", "cell_entry", "both")
    assert transport_claim["status"] == "observed_positive"
    assert transport_claim["strength"] == pytest.approx(1.0)
    assert transport_claim["source_identifier"] == "P1"
    assert enzyme_claim["status"] == "not_found"
    assert enzyme_claim["polarity"] == "unknown"


def test_uniprot_provider_maps_ensembl_genes_through_humangem_accessions(
    tmp_path,
) -> None:
    gene_table = tmp_path / "genes.tsv"
    pd.DataFrame(
        {
            "genes": ["ENSG1"],
            "geneUniProtID": ["P11111"],
            "geneSymbols": ["SLC_TEST"],
        }
    ).to_csv(gene_table, sep="\t", index=False)
    uniprot_path = tmp_path / "uniprot.tsv"
    pd.DataFrame(
        {
            "Entry": ["P11111"],
            "Ensembl": ["ENST000001.1;"],
            "Protein names": ["Specific solute carrier"],
            "Function [CC]": ["FUNCTION: Transports the test substrate."],
            "Subcellular location [CC]": ["SUBCELLULAR LOCATION: Cell membrane."],
        }
    ).to_csv(uniprot_path, sep="\t", index=False)
    candidate = _row("substrate")
    candidate["transport_gene_ids"] = "ENSG1"
    provider = UniProtTransportEvidenceProvider(
        path=uniprot_path,
        gene_table_path=gene_table,
        mapping_paths=(),
    )

    claims = build_exchange_evidence_claims(
        pd.DataFrame([candidate]),
        providers=(provider,),
    )
    claim = _claim(claims, "substrate", "cell_entry", "both")

    assert claim["status"] == "observed_positive"
    assert claim["source_identifier"] == "P11111"
    assert "P11111" in claim["raw_value"]


def test_metabolic_role_provider_distinguishes_nutrients_and_cofactors() -> None:
    nutrient = _row("glucose")
    nutrient["metabolite_role"] = "core_blood_nutrient"
    cofactor = _row("atp")
    cofactor["is_canonical_currency"] = True
    provider = MetabolicRoleEvidenceProvider()

    claims = build_exchange_evidence_claims(
        pd.DataFrame([nutrient, cofactor]),
        providers=(provider,),
    )
    nutrient_claim = _claim(claims, "glucose", "source_role", "source")
    cofactor_claim = _claim(claims, "atp", "source_role", "source")

    assert nutrient_claim["polarity"] == "supports"
    assert nutrient_claim["strength"] == pytest.approx(0.9)
    assert cofactor_claim["polarity"] == "contradicts"
    assert cofactor_claim["strength"] == pytest.approx(1.0)


def test_prosthetic_group_penalty_depends_on_internal_producibility() -> None:
    unsupported = _row("lipoic_acid")
    unsupported.update(
        {
            "is_prosthetic_group": True,
            "is_cofactor_or_carrier": True,
            "internal_producibility": "unsupported",
            "physiological_metabolite_status": "supported",
            "source_gene_supported_transport": True,
        }
    )
    supported = dict(unsupported)
    supported["model_metabolite_id"] = "internal_cofactor"
    supported["exchange_reaction_id"] = "EX_internal_cofactor"
    supported["internal_producibility"] = "supported"

    claims = build_exchange_evidence_claims(
        pd.DataFrame([unsupported, supported]),
        providers=(MetabolicRoleEvidenceProvider(),),
    )

    lipoic_claim = _claim(claims, "lipoic_acid", "source_role", "source")
    internal_claim = _claim(
        claims,
        "internal_cofactor",
        "source_role",
        "source",
    )
    assert lipoic_claim["polarity"] == "supports"
    assert internal_claim["polarity"] == "contradicts"


def test_metabolic_role_provider_distinguishes_circulation_from_nutrition() -> None:
    peptide = _row("peptide")
    peptide["physiological_source_class"] = "small_peptide"
    bile_acid = _row("bile_acid")
    bile_acid["physiological_source_class"] = "bile_acid_or_conjugate"
    prostaglandin = _row("prostaglandin")
    prostaglandin["physiological_source_class"] = "lipid_mediator_or_hormone"
    sodium = _row("sodium")
    sodium["physiological_source_class"] = "physiologic_electrolyte"
    provider = MetabolicRoleEvidenceProvider()

    claims = build_exchange_evidence_claims(
        pd.DataFrame([peptide, bile_acid, prostaglandin, sodium]),
        context=EvidenceContext(organ="blood", state="healthy"),
        providers=(provider,),
    )

    for metabolite_id in ("peptide", "bile_acid", "prostaglandin"):
        claim = _claim(claims, metabolite_id, "source_role", "source")
        assert claim["polarity"] == "contradicts"
    sodium_claim = _claim(claims, "sodium", "source_role", "source")
    assert sodium_claim["polarity"] == "supports"
    assert sodium_claim["strength"] == pytest.approx(0.75)

    digestive_claims = build_exchange_evidence_claims(
        pd.DataFrame([peptide]),
        context=EvidenceContext(organ="intestine", state="healthy"),
        providers=(provider,),
    )
    digestive_peptide = _claim(
        digestive_claims,
        "peptide",
        "source_role",
        "source",
    )
    assert digestive_peptide["status"] == "not_found"
    assert digestive_peptide["polarity"] == "unknown"


def test_chebi_provider_ignores_semantically_mismatched_roles() -> None:
    row = _row("N-methylsalsolinol")
    row["chebi_label"] = "sulfur atom"
    row["chebi_role_labels"] = "food component|nutrient"
    row["is_chebi_food_component"] = True
    row["is_chebi_nutrient"] = True
    row["chebi_role_evidence_usable"] = False

    claims = build_exchange_evidence_claims(
        pd.DataFrame([row]),
        providers=(ChEBIRoleEvidenceProvider(),),
    )
    claim = _claim(
        claims,
        "N-methylsalsolinol",
        "source_role",
        "source",
    )

    assert claim["status"] == "not_applicable"
    assert claim["polarity"] == "unknown"


def test_chemical_safety_provider_only_penalizes_explicit_evidence() -> None:
    toxin = _row("toxin")
    toxin["chebi_id"] = "CHEBI:1"
    toxin["is_chebi_toxin_or_poison"] = True
    nutrient = _row("nutrient")
    nutrient["chebi_id"] = "CHEBI:2"
    nutrient["is_chebi_nutrient"] = True
    unknown = _row("unknown", mapped=False)
    provider = ChemicalSafetyEvidenceProvider()

    claims = build_exchange_evidence_claims(
        pd.DataFrame([toxin, nutrient, unknown]),
        providers=(provider,),
    )
    toxin_claim = _claim(claims, "toxin", "safety", "source")
    nutrient_claim = _claim(claims, "nutrient", "safety", "source")
    unknown_claim = _claim(claims, "unknown", "safety", "source")

    assert toxin_claim["polarity"] == "contradicts"
    assert toxin_claim["strength"] == pytest.approx(1.0)
    assert nutrient_claim["polarity"] == "supports"
    assert unknown_claim["status"] == "unmapped"
    assert unknown_claim["polarity"] == "unknown"
