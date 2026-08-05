from __future__ import annotations

from pathlib import Path
import json

import cobra
import pandas as pd

from forward.io import temporary_solver
from mediums.exchange_evidence import (
    EvidenceBuildConfig,
    EvidenceRankingContext,
    annotate_static_evidence_with_internal_producibility,
    build_static_exchange_evidence,
    enrich_static_evidence_with_chebi,
    rank_exchange_evidence,
    refresh_static_evidence_derived_fields,
)


def _toy_exchange_model() -> cobra.Model:
    with temporary_solver("glpk"):
        model = cobra.Model("exchange_evidence_toy")
    model.compartments = {"e": "extracellular", "c": "cytosol"}
    glucose_e = cobra.Metabolite(
        "glc__D_e",
        name="glucose",
        formula="C6H12O6",
        compartment="e",
    )
    glucose_e.annotation = {
        "hmdb": "HMDB0000122",
        "chebi": "CHEBI:4167",
        "kegg.compound": "C00031",
    }
    glucose_c = cobra.Metabolite("glc__D_c", name="glucose", compartment="c")
    atp_e = cobra.Metabolite(
        "atp_e",
        name="ATP",
        formula="C10H12N5O13P3",
        compartment="e",
    )
    atp_e.annotation = {"hmdb": "HMDB0000538"}
    cdp_choline_c = cobra.Metabolite(
        "cdpchol_c",
        name="CDP-choline",
        formula="C14H25N4O11P2",
        compartment="c",
    )
    cdp_choline_c.annotation = {"kegg.compound": "C00307"}

    glucose_exchange = cobra.Reaction("EX_glc__D_e")
    glucose_exchange.add_metabolites({glucose_e: -1.0})
    glucose_exchange.bounds = (-10.0, 1000.0)

    glucose_transport = cobra.Reaction("GLCt")
    glucose_transport.gene_reaction_rule = "GENE1"
    glucose_transport.annotation = {"tcdb": "2.A.1.1.4"}
    glucose_transport.add_metabolites({glucose_e: -1.0, glucose_c: 1.0})
    glucose_transport.bounds = (0.0, 1000.0)

    atp_exchange = cobra.Reaction("EX_atp_e")
    atp_exchange.add_metabolites({atp_e: -1.0})
    atp_exchange.bounds = (-10.0, 1000.0)

    model.add_reactions([glucose_exchange, glucose_transport, atp_exchange])
    model.add_metabolites([cdp_choline_c])
    return model


def test_internal_producibility_closes_candidate_source_and_uses_native_route() -> None:
    with temporary_solver("glpk"):
        model = cobra.Model("producibility")
    model.compartments = {"e": "extracellular", "c": "cytosol"}
    lipoic_e = cobra.Metabolite("lipoic_e", name="lipoic acid", compartment="e")
    lipoic_c = cobra.Metabolite("lipoic_c", name="lipoic acid", compartment="c")
    cofactor_e = cobra.Metabolite("cofactor_e", name="test cofactor", compartment="e")
    cofactor_c = cobra.Metabolite("cofactor_c", name="test cofactor", compartment="c")
    precursor_e = cobra.Metabolite("precursor_e", name="precursor", compartment="e")
    precursor_c = cobra.Metabolite("precursor_c", name="precursor", compartment="c")

    reactions = []
    for reaction_id, metabolite in (
        ("EX_lipoic_e", lipoic_e),
        ("EX_cofactor_e", cofactor_e),
        ("EX_precursor_e", precursor_e),
    ):
        reaction = cobra.Reaction(reaction_id)
        reaction.add_metabolites({metabolite: -1.0})
        reaction.bounds = (-10.0, 1000.0)
        reactions.append(reaction)
    lipoic_transport = cobra.Reaction("LIPOIC_TRANSPORT")
    lipoic_transport.add_metabolites({lipoic_e: -1.0, lipoic_c: 1.0})
    lipoic_transport.gene_reaction_rule = "LIPOIC_TRANSPORTER"
    cofactor_transport = cobra.Reaction("COFACTOR_TRANSPORT")
    cofactor_transport.add_metabolites({cofactor_e: -1.0, cofactor_c: 1.0})
    precursor_transport = cobra.Reaction("PRECURSOR_TRANSPORT")
    precursor_transport.add_metabolites({precursor_e: -1.0, precursor_c: 1.0})
    synthesis = cobra.Reaction("COFACTOR_SYNTHESIS")
    synthesis.add_metabolites({precursor_c: -1.0, cofactor_c: 1.0})
    synthesis.gene_reaction_rule = "SYNTHASE"
    model.add_reactions(
        [
            *reactions,
            lipoic_transport,
            cofactor_transport,
            precursor_transport,
            synthesis,
        ]
    )
    static = pd.DataFrame(
        [
            {
                "exchange_reaction_id": "EX_lipoic_e",
                "model_metabolite_id": "lipoic_e",
                "model_metabolite_name": "lipoic acid",
                "is_prosthetic_group": True,
                "is_cofactor_or_carrier": True,
                "normal_biospecimens": "Blood",
                "normal_concentration_count": 2,
                "gene_supported_transport": True,
                "source_allowed_before_evidence": True,
            },
            {
                "exchange_reaction_id": "EX_cofactor_e",
                "model_metabolite_id": "cofactor_e",
                "model_metabolite_name": "test cofactor",
                "is_prosthetic_group": True,
                "is_cofactor_or_carrier": True,
                "source_allowed_before_evidence": True,
            },
        ]
    )

    annotated = annotate_static_evidence_with_internal_producibility(
        model,
        static,
        solver="glpk",
    ).set_index("model_metabolite_id")

    assert annotated.loc["lipoic_e", "internal_producibility"] == "unsupported"
    assert annotated.loc["cofactor_e", "internal_producibility"] == "supported"
    assert bool(annotated.loc["cofactor_e", "production_gene_supported"]) is True
    assert "COFACTOR_SYNTHESIS" in annotated.loc[
        "cofactor_e",
        "production_reactions",
    ]


def _mini_hmdb_xml(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<hmdb xmlns="http://www.hmdb.ca">
  <metabolite>
    <accession>HMDB0000122</accession>
    <status>quantified</status>
    <name>Glucose</name>
    <synonyms><synonym>D-Glucose</synonym></synonyms>
    <chemical_formula>C6H12O6</chemical_formula>
    <average_molecular_weight>180.156</average_molecular_weight>
    <state>Solid</state>
    <drugbank_id>DB00122</drugbank_id>
    <foodb_id>FDB000756</foodb_id>
    <chebi_id>CHEBI:4167</chebi_id>
    <kegg_id>C00031</kegg_id>
    <taxonomy>
      <direct_parent>Hexoses</direct_parent>
      <super_class>Organic oxygen compounds</super_class>
      <class>Carbohydrates and carbohydrate conjugates</class>
      <sub_class>Monosaccharides</sub_class>
    </taxonomy>
    <ontology>
      <root>
        <term>Disposition</term>
        <descendants><descendant>
          <term>Source</term>
          <descendants><descendant><term>Food</term></descendant></descendants>
        </descendant></descendants>
      </root>
      <root>
        <term>Role</term>
        <descendants><descendant><term>Nutrient</term></descendant></descendants>
      </root>
    </ontology>
    <biological_properties>
      <biospecimen_locations><biospecimen>Blood</biospecimen></biospecimen_locations>
      <tissue_locations><tissue>Blood</tissue></tissue_locations>
    </biological_properties>
    <normal_concentrations>
      <concentration>
        <biospecimen>Blood</biospecimen>
        <concentration_value>5.0 +/- 0.2</concentration_value>
        <concentration_units>mM</concentration_units>
        <references><reference><pubmed_id>111</pubmed_id></reference></references>
      </concentration>
      <concentration>
        <biospecimen>Serum</biospecimen>
        <concentration_value>6000</concentration_value>
        <concentration_units>uM</concentration_units>
        <references><reference><pubmed_id>222</pubmed_id></reference></references>
      </concentration>
      <concentration>
        <biospecimen>Urine</biospecimen>
        <concentration_value>1</concentration_value>
        <concentration_units>mM</concentration_units>
      </concentration>
    </normal_concentrations>
    <protein_associations>
      <protein>
        <protein_accession>HMDBP00001</protein_accession>
        <uniprot_id>P11166</uniprot_id>
        <gene_name>SLC2A1</gene_name>
        <protein_type>Transporter</protein_type>
      </protein>
      <protein>
        <protein_accession>HMDBP00002</protein_accession>
        <uniprot_id>P02768</uniprot_id>
        <gene_name>ALB</gene_name>
        <protein_type>Carrier</protein_type>
      </protein>
    </protein_associations>
  </metabolite>
  <metabolite>
    <accession>HMDB0260340</accession>
    <name>Cytidine-5'-diphosphocholine</name>
    <synonyms>
      <synonym>Citicoline</synonym>
      <synonym>CDP-choline</synonym>
    </synonyms>
    <chemical_formula>C14H25N4O11P2</chemical_formula>
    <average_molecular_weight>488.32</average_molecular_weight>
    <kegg_id>C00307</kegg_id>
    <taxonomy>
      <direct_parent>Pyrimidine ribonucleoside diphosphates</direct_parent>
      <super_class>Nucleosides, nucleotides, and analogues</super_class>
      <class>Pyrimidine nucleotides</class>
      <sub_class>Pyrimidine ribonucleotides</sub_class>
    </taxonomy>
    <biological_properties>
      <biospecimen_locations><biospecimen>Blood</biospecimen></biospecimen_locations>
    </biological_properties>
    <normal_concentrations>
      <concentration><biospecimen>Blood</biospecimen></concentration>
    </normal_concentrations>
  </metabolite>
  <metabolite>
    <accession>HMDB0000538</accession>
    <name>ATP</name>
    <chemical_formula>C10H12N5O13P3</chemical_formula>
    <average_molecular_weight>507.18</average_molecular_weight>
    <taxonomy>
      <direct_parent>Purine ribonucleoside triphosphates</direct_parent>
      <super_class>Nucleosides, nucleotides, and analogues</super_class>
      <class>Purine nucleotides</class>
      <sub_class>Purine ribonucleotides</sub_class>
    </taxonomy>
    <normal_concentrations>
      <concentration><biospecimen>Blood</biospecimen></concentration>
    </normal_concentrations>
  </metabolite>
</hmdb>
""",
        encoding="utf-8",
    )


def test_static_exchange_evidence_maps_hmdb_and_transport(tmp_path: Path) -> None:
    xml_path = tmp_path / "hmdb.xml"
    _mini_hmdb_xml(xml_path)

    evidence = build_static_exchange_evidence(
        _toy_exchange_model(),
        config=EvidenceBuildConfig(hmdb_xml_path=xml_path, metabolite_table_path=None),
    )

    glucose = evidence.set_index("model_metabolite_id").loc["glc__D_e"]
    assert glucose["hmdb_id"] == "HMDB0000122"
    assert glucose["mapping_method"] == "exact_hmdb"
    assert bool(glucose["source_transport_supported"]) is True
    assert bool(glucose["gene_associated_transport"]) is True
    assert glucose["transport_tcdb_ids"] == "2.A.1.1.4"
    assert glucose["transport_gpr_rules"] == "GENE1"
    assert glucose["transport_gene_supported_reaction_count"] == 1
    assert glucose["transport_gene_supported_fraction"] == 1.0
    assert glucose["metabolite_type"] == "small_molecule"
    assert "has_normal_concentration" in glucose["static_labels"]
    assert glucose["hmdb_status"] == "quantified"
    assert glucose["hmdb_state"] == "Solid"
    assert glucose["hmdb_foodb_id"] == "FDB000756"
    assert glucose["hmdb_source_terms"] == "Food"
    assert glucose["hmdb_source_paths"] == "Disposition > Source > Food"
    assert glucose["hmdb_role_terms"] == "Nutrient"
    assert json.loads(glucose["normal_concentration_biospecimen_counts_json"]) == {
        "Blood": 1,
        "Serum": 1,
        "Urine": 1,
    }
    assert glucose["normal_blood_concentration_record_count"] == 2
    assert glucose["normal_blood_concentration_numeric_count"] == 2
    assert glucose["normal_blood_concentration_median_umol_l"] == 5500.0
    assert glucose["normal_blood_concentration_q25_umol_l"] == 5250.0
    assert glucose["normal_blood_concentration_q75_umol_l"] == 5750.0
    assert glucose["normal_blood_concentration_pubmed_ids"] == "111|222"
    assert glucose["hmdb_protein_association_count"] == 2
    assert glucose["hmdb_transporter_association_count"] == 1
    assert glucose["hmdb_transporter_gene_names"] == "SLC2A1"
    assert glucose["hmdb_carrier_gene_names"] == "ALB"

    atp = evidence.set_index("model_metabolite_id").loc["atp_e"]
    assert atp["hmdb_id"] == "HMDB0000538"
    assert bool(atp["is_activated_cofactor"]) is True
    assert atp["candidate_type"] == "currency_or_cofactor"

    cdp_choline = evidence.set_index("model_metabolite_id").loc["cdpchol_c"]
    assert cdp_choline["candidate_type"] == "evidence_added_exchange_candidate"
    assert cdp_choline["hmdb_id"] == "HMDB0260340"
    assert bool(cdp_choline["source_allowed_before_evidence"]) is False
    assert bool(cdp_choline["sink_allowed_before_evidence"]) is False
    assert "has_normal_concentration" in cdp_choline["static_labels"]


def _benchmark_row(name: str, *, low: bool = False) -> dict[str, object]:
    high_role = name in {
        "Glucose",
        "Lactate",
        "Glutamine",
        "Alanine",
        "Leucine",
        "Isoleucine",
        "Valine",
        "Lysine",
        "Methionine",
        "Phenylalanine",
    }
    medium_role = name in {
        "Serine",
        "Glycine",
        "Asparagine",
        "Proline",
        "Arginine",
        "Ornithine",
        "Citrulline",
        "Pyruvate",
        "Acetate",
        "Citrate",
        "Cystine",
        "Choline",
        "Uridine",
        "Inosine",
        "Hypoxanthine",
    }
    activated = name.lower() in {
        "atp",
        "nadh",
        "nadph",
        "coa",
        "acetyl-coa",
        "malonyl-coa",
        "prpp",
        "udp-glucose",
        "sam",
    }
    phosphorylated = name.lower() in {
        "glucose-6-phosphate",
        "fructose-1,6-bisphosphate",
        "phosphoenolpyruvate",
    }
    polymer = name.lower() in {"glycogen"}
    lipid = name.lower() in {"cardiolipin"}
    return {
        "exchange_reaction_id": f"EX_{name}",
        "model_metabolite_id": name,
        "model_metabolite_name": name,
        "candidate_type": "existing_exchange",
        "priority_before_evidence": "P1",
        "source_allowed_before_evidence": not activated,
        "sink_allowed_before_evidence": True,
        "artificial_or_pool_metabolite": False,
        "aggregate_or_pool_gateway": False,
        "currency_or_cofactor_registry": activated,
        "existing_exchange_reaction_ids": f"EX_{name}",
        "transport_reaction_ids": f"T_{name}" if not low else "",
        "has_transport": not low,
        "source_transport_supported": not low,
        "sink_transport_supported": True,
        "gene_associated_transport": not low,
        "hmdb_id": f"HMDB_{name}",
        "mapping_confidence": 1.0,
        "biospecimen_locations": "Blood",
        "normal_biospecimens": "Blood",
        "abnormal_biospecimens": "",
        "tissue_locations": "",
        "disease_names": "",
        "metabolite_type": "small_molecule",
        "metabolite_role": (
            "core_blood_nutrient"
            if high_role
            else "common_context_nutrient"
            if medium_role
            else "context_specific_or_unknown"
        ),
        "is_small_molecule": not (activated or polymer or lipid),
        "is_large_molecule": False,
        "is_protein_or_peptide": False,
        "is_lipid": lipid,
        "is_activated_cofactor": activated,
        "is_phosphorylated_intermediate": phosphorylated,
        "is_nucleotide_sugar": name.lower() == "udp-glucose",
        "is_polymer_or_storage": polymer,
        "is_drug_or_xenobiotic": low and name.lower() == "context-irrelevant drug",
        "static_labels": "",
    }


def test_healthy_blood_ranking_matches_benchmark_groups() -> None:
    expected_high = [
        "Glucose",
        "Lactate",
        "Glutamine",
        "Alanine",
        "Leucine",
        "Isoleucine",
        "Valine",
        "Lysine",
        "Methionine",
        "Phenylalanine",
    ]
    expected_medium = [
        "Serine",
        "Glycine",
        "Asparagine",
        "Proline",
        "Arginine",
        "Ornithine",
        "Citrulline",
        "Pyruvate",
        "Acetate",
        "Citrate",
        "Cystine",
        "Choline",
        "Uridine",
        "Inosine",
        "Hypoxanthine",
    ]
    expected_low = [
        "ATP",
        "NADH",
        "NADPH",
        "CoA",
        "Acetyl-CoA",
        "Malonyl-CoA",
        "PRPP",
        "UDP-glucose",
        "SAM",
        "Glucose-6-phosphate",
        "Fructose-1,6-bisphosphate",
        "Phosphoenolpyruvate",
        "Cardiolipin",
        "Glycogen",
        "Context-irrelevant drug",
    ]
    rows = [_benchmark_row(name) for name in expected_high + expected_medium]
    rows.extend(_benchmark_row(name, low=True) for name in expected_low)
    ranked = rank_exchange_evidence(
        pd.DataFrame(rows),
        context=EvidenceRankingContext(organ="blood", state="healthy"),
    )
    by_name = ranked.set_index("model_metabolite_name")

    assert set(by_name.loc[expected_high, "source_priority_label"]) == {"high"}
    assert set(by_name.loc[expected_medium, "source_priority_label"]) == {"medium"}
    assert set(by_name.loc[expected_low, "source_priority_label"]) == {"low"}
    assert (
        by_name.loc[expected_high, "source_prior_score"].mean()
        > by_name.loc[expected_medium, "source_prior_score"].mean()
        > by_name.loc[expected_low, "source_prior_score"].mean()
    )


def test_database_roles_penalize_intracellular_cofactors_and_nucleotides() -> None:
    thf = {
        **_benchmark_row("THF"),
        "chebi_label": "5,6,7,8-tetrahydrofolic acid",
        "chebi_role_labels": "B vitamin|vitamin B9",
        "chebi_ancestor_labels": "folic acids|L-glutamic acid derivative",
        "is_chebi_vitamin": True,
    }
    dcmp = {
        **_benchmark_row("dCMP", low=True),
        "chebi_label": "2'-deoxycytosine 5'-monophosphate",
        "chebi_ancestor_labels": "2'-deoxyribonucleotide|deoxyribonucleotide",
        "taxonomy_class": "Pyrimidine nucleotides",
        "normal_biospecimens": "Feces",
        "biospecimen_locations": "Feces|Saliva",
        "has_transport": True,
        "source_transport_supported": True,
    }
    itp = {
        **_benchmark_row("ITP", low=True),
        "chebi_label": "ITP",
        "chebi_ancestor_labels": "mononucleotide|inosine phosphate",
        "taxonomy_direct_parent": "Purine ribonucleoside triphosphates",
        "taxonomy_class": "Purine nucleotides",
        "normal_biospecimens": "",
        "biospecimen_locations": "",
        "has_transport": True,
        "source_transport_supported": True,
    }
    lipoamide = {
        **_benchmark_row("lipoamide", low=True),
        "chebi_label": "lipoamide",
        "chebi_ancestor_labels": "lipoamides|carboxamide",
        "taxonomy_direct_parent": "Lipoamides",
        "normal_biospecimens": "Saliva",
        "biospecimen_locations": "Saliva",
        "has_transport": True,
        "source_transport_supported": True,
    }

    ranked = rank_exchange_evidence(
        pd.DataFrame([thf, dcmp, itp, lipoamide]),
        context=EvidenceRankingContext(organ="blood", state="healthy"),
    ).set_index("model_metabolite_name")

    assert ranked.loc["THF", "metabolic_role_class"] == "vitamin_derived_cofactor"
    assert bool(ranked.loc["THF", "is_cofactor_or_carrier"]) is True
    assert ranked.loc["THF", "source_transport_score"] == 1.0
    assert 0.5 < ranked.loc["THF", "source_prior_score"] < 0.85

    assert ranked.loc["dCMP", "metabolic_role_class"] == "intracellular_nucleotide"
    assert ranked.loc["ITP", "metabolic_role_class"] == "intracellular_nucleotide"
    assert ranked.loc["lipoamide", "metabolic_role_class"] == "prosthetic_group"
    assert bool(ranked.loc["lipoamide", "is_cofactor_or_carrier"]) is True
    assert ranked.loc["dCMP", "source_transport_score"] == 0.30
    assert ranked.loc["ITP", "source_transport_score"] == 0.30
    assert ranked.loc["lipoamide", "source_transport_score"] == 0.30
    assert ranked.loc[["dCMP", "ITP", "lipoamide"], "source_prior_score"].max() < 0.20


def test_chebi_enrichment_penalizes_drug_roles_and_supports_nutrients(tmp_path) -> None:
    chebi_json = tmp_path / "chebi.json"
    chebi_json.write_text(
        json.dumps(
            {
                "graphs": [
                    {
                        "nodes": [
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_1", "lbl": "Test nutrient"},
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_2", "lbl": "Test drug"},
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_3", "lbl": "Glucose"},
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_33284", "lbl": "nutrient"},
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_23888", "lbl": "drug"},
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_52217", "lbl": "pharmaceutical"},
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_35703", "lbl": "xenobiotic"},
                        ],
                        "edges": [
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_1",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_33284",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_2",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_23888",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_23888",
                                "pred": "is_a",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_35703",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_3",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_23888",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_3",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_52217",
                            },
                        ],
                    }
                ]
            }
        )
    )
    rows = [
        {
            **_benchmark_row("Test nutrient"),
            "chebi_id": "CHEBI:1",
            "metabolite_role": "context_specific_or_unknown",
        },
        {
            **_benchmark_row("Test drug"),
            "chebi_id": "CHEBI:2",
            "metabolite_role": "context_specific_or_unknown",
        },
        {
            **_benchmark_row("Glucose"),
            "chebi_id": "CHEBI:3",
        },
    ]

    enriched = enrich_static_evidence_with_chebi(
        pd.DataFrame(rows),
        chebi_json_path=chebi_json,
    )
    ranked = rank_exchange_evidence(
        enriched,
        context=EvidenceRankingContext(organ="blood", state="healthy"),
    ).set_index("model_metabolite_name")

    assert bool(ranked.loc["Test nutrient", "is_chebi_nutrient"]) is True
    assert bool(ranked.loc["Test drug", "is_chebi_drug"]) is True
    assert bool(ranked.loc["Test drug", "is_chebi_xenobiotic"]) is True
    assert bool(ranked.loc["Test drug", "is_drug_or_xenobiotic"]) is True
    assert bool(ranked.loc["Glucose", "is_chebi_drug"]) is True
    assert bool(ranked.loc["Glucose", "is_chebi_undesired_exogenous"]) is False
    assert bool(ranked.loc["Glucose", "is_drug_or_xenobiotic"]) is False
    assert ranked.loc["Glucose", "source_prior_score"] > 0.9
    assert (
        ranked.loc["Test nutrient", "source_prior_score"]
        > ranked.loc["Test drug", "source_prior_score"]
    )
    assert ranked.loc["Test drug", "source_priority_label"] == "low"


def test_chebi_enrichment_falls_back_to_names_and_xrefs(tmp_path) -> None:
    chebi_json = tmp_path / "chebi.json"
    chebi_json.write_text(
        json.dumps(
            {
                "graphs": [
                    {
                        "nodes": [
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_4031",
                                "lbl": "cyclosporin A",
                                "meta": {
                                    "synonyms": [
                                        {"val": "Cyclosporine"},
                                        {"val": "Ciclosporin"},
                                    ],
                                    "xrefs": [{"val": "hmdb:HMDB0250682"}],
                                },
                            },
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_229978",
                                "lbl": "cyclosporin A sulfate",
                                "meta": {"synonyms": [{"val": "cyclosporine sulfate"}]},
                            },
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_23888", "lbl": "drug"},
                        ],
                        "edges": [
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_4031",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_23888",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_229978",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_23888",
                            },
                        ],
                    }
                ]
            }
        )
    )
    row = {
        **_benchmark_row("cyclosporine", low=True),
        "chebi_id": "",
        "hmdb_id": "HMDB0250682",
        "hmdb_name": "Cyclosporin A",
    }
    sulfate_row = {
        **_benchmark_row("cyclosporine-sulphate", low=True),
        "chebi_id": "",
        "hmdb_id": "",
        "hmdb_name": "",
    }

    enriched = enrich_static_evidence_with_chebi(
        pd.DataFrame([row, sulfate_row]),
        chebi_json_path=chebi_json,
    ).set_index("model_metabolite_name")
    cyclosporine = enriched.loc["cyclosporine"]
    sulfate = enriched.loc["cyclosporine-sulphate"]

    assert cyclosporine["chebi_id"] == "CHEBI:4031"
    assert cyclosporine["chebi_label"] == "cyclosporin A"
    assert bool(cyclosporine["is_chebi_drug"]) is True
    assert bool(cyclosporine["is_chebi_undesired_exogenous"]) is True
    assert bool(cyclosporine["is_drug_or_xenobiotic"]) is True
    assert sulfate["chebi_id"] == "CHEBI:229978"
    assert sulfate["chebi_label"] == "cyclosporin A sulfate"


def test_chebi_enrichment_treats_carcinogenic_roles_as_undesired(tmp_path) -> None:
    chebi_json = tmp_path / "chebi.json"
    chebi_json.write_text(
        json.dumps(
            {
                "graphs": [
                    {
                        "nodes": [
                            {"id": "http://purl.obolibrary.org/obo/CHEBI_2504", "lbl": "aflatoxin B1"},
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_50903",
                                "lbl": "carcinogenic agent",
                            },
                        ],
                        "edges": [
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_2504",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_50903",
                            }
                        ],
                    }
                ]
            }
        )
    )
    row = {
        **_benchmark_row("aflatoxin B1", low=True),
        "chebi_id": "CHEBI:2504",
        "metabolite_role": "context_specific_or_unknown",
    }

    enriched = enrich_static_evidence_with_chebi(
        pd.DataFrame([row]),
        chebi_json_path=chebi_json,
    ).iloc[0]

    assert bool(enriched["is_chebi_carcinogen_or_pathogenetic"]) is True
    assert bool(enriched["is_chebi_carcinogen_or_mutagen"]) is True
    assert bool(enriched["is_chebi_pathogenetic_role"]) is False
    assert bool(enriched["is_chebi_undesired_exogenous"]) is True
    assert bool(enriched["is_drug_or_xenobiotic"]) is True


def test_chebi_enrichment_treats_nitrosamine_ancestry_as_undesired(
    tmp_path,
) -> None:
    chebi_json = tmp_path / "chebi.json"
    chebi_json.write_text(
        json.dumps(
            {
                "graphs": [
                    {
                        "nodes": [
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_32692",
                                "lbl": (
                                    "4-(N-nitrosomethylamino)-1-"
                                    "(3-pyridyl)butan-1-one"
                                ),
                            },
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_35803",
                                "lbl": "nitrosamine",
                            },
                        ],
                        "edges": [
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_32692",
                                "pred": "is_a",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_35803",
                            }
                        ],
                    }
                ]
            }
        )
    )
    row = {
        **_benchmark_row(
            "4-(n-nitrosomethylamino)-1-(3-pyridyl)-1-butanone",
            low=True,
        ),
        "chebi_id": "CHEBI:32692",
        "metabolite_role": "context_specific_or_unknown",
    }

    enriched = enrich_static_evidence_with_chebi(
        pd.DataFrame([row]),
        chebi_json_path=chebi_json,
    ).iloc[0]

    assert bool(enriched["is_chebi_carcinogen_or_mutagen"]) is True
    assert bool(enriched["is_chebi_undesired_exogenous"]) is True
    assert bool(enriched["is_drug_or_xenobiotic"]) is True


def test_pathogenetic_role_is_diagnostic_not_hard_exogenous_safety_evidence() -> None:
    row = {
        **_benchmark_row("choline"),
        "chebi_id": "CHEBI:15354",
        "chebi_role_labels": "aetiopathogenetic role|food component|nutrient",
        "chebi_ancestor_labels": "cholines",
        "is_chebi_carcinogen_or_pathogenetic": True,
        "is_chebi_nutrient": True,
        "is_chebi_food_component": True,
        "normal_biospecimens": "Blood",
        "normal_concentration_count": 12,
        "source_transport_supported": True,
        "gene_associated_transport": True,
    }

    refreshed = refresh_static_evidence_derived_fields(pd.DataFrame([row])).iloc[0]

    assert bool(refreshed["is_chebi_pathogenetic_role"]) is True
    assert bool(refreshed["is_chebi_carcinogen_or_mutagen"]) is False
    assert bool(refreshed["is_chebi_carcinogen_or_pathogenetic"]) is True
    assert bool(refreshed["is_chebi_undesired_exogenous"]) is False
    assert bool(refreshed["is_drug_or_xenobiotic"]) is False


def test_direct_essential_nutrient_evidence_overrides_pharmaceutical_role() -> None:
    row = {
        **_benchmark_row("linoleate"),
        "hmdb_id": "HMDB0000673",
        "chebi_id": "CHEBI:17351",
        "mapping_method": "exact_hmdb",
        "mapping_confidence": 1.0,
        "normal_biospecimens": "Blood",
        "normal_concentration_count": 53,
        "source_transport_supported": True,
        "gene_associated_transport": True,
        "chebi_role_labels": "drug|pharmaceutical",
        "chebi_ancestor_labels": "essential fatty acid|omega-6 fatty acid",
        "is_chebi_drug": True,
        "is_chebi_pharmaceutical": True,
        "is_chebi_xenobiotic": False,
        # Simulate a stale value persisted before evidence precedence changed.
        "is_chebi_undesired_exogenous": True,
        "is_drug_or_xenobiotic": True,
    }

    refreshed = refresh_static_evidence_derived_fields(
        pd.DataFrame([row])
    ).iloc[0]

    assert bool(refreshed["direct_physiological_source_support"]) is True
    assert "essential_or_dietary_ontology" in refreshed[
        "direct_physiological_source_evidence"
    ]
    assert bool(refreshed["is_chebi_undesired_exogenous"]) is False
    assert bool(refreshed["is_drug_or_xenobiotic"]) is False
    assert refreshed["physiological_source_class"] == "nutrient_or_vitamin"
    assert refreshed["physiological_metabolite_status"] == "supported"
    assert refreshed["source_eligibility"] == "allowed"


def test_hard_toxin_evidence_overrides_direct_nutrient_conjunction() -> None:
    row = {
        **_benchmark_row("unsafe nutrient-like compound"),
        "hmdb_id": "HMDB_TOXIN",
        "chebi_id": "CHEBI:TOXIN",
        "mapping_method": "exact_hmdb",
        "mapping_confidence": 1.0,
        "normal_biospecimens": "Blood",
        "normal_concentration_count": 3,
        "source_transport_supported": True,
        "gene_associated_transport": True,
        "chebi_ancestor_labels": "essential nutrient",
        "is_chebi_toxin_or_poison": True,
        "is_chebi_drug": True,
    }

    refreshed = refresh_static_evidence_derived_fields(
        pd.DataFrame([row])
    ).iloc[0]

    assert bool(refreshed["direct_physiological_source_support"]) is True
    assert bool(refreshed["is_chebi_undesired_exogenous"]) is True
    assert bool(refreshed["is_drug_or_xenobiotic"]) is True
    assert refreshed["physiological_source_class"] == "undesired_exogenous"
    assert refreshed["physiological_metabolite_status"] == "contradicted"
    assert refreshed["source_eligibility"] == "forbidden"


def test_refresh_classifies_physiological_sources_from_database_ontology() -> None:
    rows = [
        {
            **_benchmark_row("prostaglandin A2"),
            "hmdb_name": "Prostaglandin A2",
            "chebi_label": "prostaglandin A2",
            "chebi_ancestor_labels": "eicosanoid|prostaglandin",
        },
        {
            **_benchmark_row("cholate"),
            "hmdb_name": "Cholic acid",
            "chebi_label": "cholic acid",
            "chebi_ancestor_labels": "bile acid|cholanic acids",
        },
        {
            **_benchmark_row("Glycyl-Glycine"),
            "hmdb_name": "Glycylglycine",
            "chebi_label": "glycylglycine",
            "chebi_ancestor_labels": "dipeptide|oligopeptide|peptide",
        },
        {
            **_benchmark_row("1-Oleoylglycerophosphocholine"),
            "hmdb_name": "1-Oleoylglycerophosphocholine",
            "chebi_label": "1-O-oleoyl-sn-glycero-3-phosphocholine",
            "chebi_ancestor_labels": (
                "lysophosphatidylcholine|glycerophosphocholine"
            ),
        },
        {
            **_benchmark_row("Na+"),
            "hmdb_name": "Sodium",
            "chebi_label": "sodium(1+)",
            "chebi_ancestor_labels": "inorganic ion|monoatomic cation",
        },
        {
            **_benchmark_row("Li+"),
            "hmdb_name": "Lithium",
            "chebi_label": "lithium(1+)",
            "chebi_ancestor_labels": "inorganic ion|monoatomic cation",
        },
        {
            **_benchmark_row("pantothenate"),
            "hmdb_name": "Pantothenic acid",
            "chebi_label": "pantothenic acid",
            "chebi_ancestor_labels": "pantothenic acids",
        },
        {
            **_benchmark_row("Lysyl-Lysyl-Lysine"),
            "hmdb_name": "",
            "chebi_label": "",
            "chebi_ancestor_labels": "",
        },
        {
            **_benchmark_row("glucose"),
            "metabolite_role": "core_blood_nutrient",
            "is_chebi_drug": True,
            "is_chebi_undesired_exogenous": False,
        },
        {
            **_benchmark_row("O2"),
            "chebi_ancestor_labels": "gas molecular entity|inorganic molecular entity",
            "is_chebi_drug": True,
            "is_chebi_nutrient": True,
            "is_chebi_undesired_exogenous": False,
        },
    ]

    refreshed = refresh_static_evidence_derived_fields(
        pd.DataFrame(rows)
    ).set_index("model_metabolite_name")

    assert (
        refreshed.loc["prostaglandin A2", "physiological_source_class"]
        == "lipid_mediator_or_hormone"
    )
    assert (
        refreshed.loc["cholate", "physiological_source_class"]
        == "bile_acid_or_conjugate"
    )
    assert (
        refreshed.loc["Glycyl-Glycine", "physiological_source_class"]
        == "small_peptide"
    )
    assert (
        refreshed.loc[
            "1-Oleoylglycerophosphocholine",
            "physiological_source_class",
        ]
        == "lysophospholipid"
    )
    assert (
        refreshed.loc["Na+", "physiological_source_class"]
        == "physiologic_electrolyte"
    )
    assert (
        refreshed.loc["Li+", "physiological_source_class"]
        == "other_inorganic_ion"
    )
    assert (
        refreshed.loc["pantothenate", "physiological_source_class"]
        == "nutrient_or_vitamin"
    )
    assert (
        refreshed.loc["Lysyl-Lysyl-Lysine", "physiological_source_class"]
        == "small_peptide"
    )
    assert bool(refreshed.loc["Lysyl-Lysyl-Lysine", "is_small_peptide"]) is True
    assert (
        refreshed.loc["glucose", "physiological_source_class"]
        == "nutrient_or_vitamin"
    )
    assert (
        refreshed.loc["O2", "physiological_source_class"]
        == "nutrient_or_vitamin"
    )


def test_refresh_rejects_semantically_wrong_chebi_role_mapping() -> None:
    row = {
        **_benchmark_row("N-methylsalsolinol"),
        "hmdb_name": "(S)-N-Methylsalsolinol",
        "chebi_id": "CHEBI:26833",
        "chebi_label": "sulfur atom",
        "chebi_role_labels": "food component|macronutrient|nutrient",
        "is_chebi_food_component": True,
        "is_chebi_nutrient": True,
    }

    refreshed = refresh_static_evidence_derived_fields(
        pd.DataFrame([row])
    ).iloc[0]

    assert refreshed["chebi_mapping_semantic_status"] == "mismatch"
    assert bool(refreshed["chebi_role_evidence_usable"]) is False
    assert (
        refreshed["physiological_source_class"]
        == "ordinary_or_unknown"
    )
    assert bool(refreshed["is_nutrient_or_vitamin_source"]) is False


def test_refresh_static_evidence_preserves_provider_extension_columns() -> None:
    row = {
        "exchange_reaction_id": "EX_m",
        "model_metabolite_id": "m_e",
        "custom_agent_evidence": "curated-paper-123",
    }

    refreshed = refresh_static_evidence_derived_fields(pd.DataFrame([row]))

    assert refreshed.loc[0, "custom_agent_evidence"] == "curated-paper-123"


def test_chebi_enrichment_infers_undesired_parent_for_unmapped_conjugate(
    tmp_path,
) -> None:
    chebi_json = tmp_path / "chebi.json"
    chebi_json.write_text(
        json.dumps(
            {
                "graphs": [
                    {
                        "nodes": [
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_4876",
                                "lbl": "etacrynic acid",
                                "meta": {
                                    "synonyms": [{"val": "ethacrynic acid"}],
                                },
                            },
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_23888",
                                "lbl": "drug",
                            },
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_52217",
                                "lbl": "pharmaceutical",
                            },
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_18243",
                                "lbl": "dopamine",
                            },
                            {
                                "id": "http://purl.obolibrary.org/obo/CHEBI_76924",
                                "lbl": "human metabolite",
                            },
                        ],
                        "edges": [
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_4876",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_23888",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_4876",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_52217",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_18243",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_23888",
                            },
                            {
                                "sub": "http://purl.obolibrary.org/obo/CHEBI_18243",
                                "pred": "http://purl.obolibrary.org/obo/RO_0000087",
                                "obj": "http://purl.obolibrary.org/obo/CHEBI_76924",
                            },
                        ],
                    }
                ]
            }
        )
    )
    row = {
        **_benchmark_row("S-glutathionyl-ethacrynic acid", low=True),
        "chebi_id": "",
        "hmdb_id": "",
        "hmdb_name": "",
        "mapping_method": "unmapped",
    }
    endogenous_row = {
        **_benchmark_row("S-glutathionyl-dopamine", low=True),
        "chebi_id": "",
        "hmdb_id": "",
        "hmdb_name": "",
        "mapping_method": "unmapped",
    }

    enriched = enrich_static_evidence_with_chebi(
        pd.DataFrame([row, endogenous_row]),
        chebi_json_path=chebi_json,
    ).set_index("model_metabolite_name")
    conjugate = enriched.loc["S-glutathionyl-ethacrynic acid"]
    endogenous = enriched.loc["S-glutathionyl-dopamine"]

    # The exact conjugate remains unmapped; inferred parentage has its own
    # provenance and contributes the xenobiotic classification.
    assert conjugate["chebi_id"] == ""
    assert conjugate["inferred_parent_chebi_id"] == "CHEBI:4876"
    assert conjugate["inferred_parent_chebi_label"] == "etacrynic acid"
    assert conjugate["inferred_parent_match"] == "ethacrynic acid"
    assert conjugate["inferred_parent_mapping_method"] == "embedded_transformation_parent"
    assert conjugate["inferred_parent_mapping_confidence"] == 0.82
    assert bool(conjugate["is_inferred_undesired_exogenous"]) is True
    assert bool(conjugate["is_drug_or_xenobiotic"]) is True
    assert "glutathionyl" in conjugate["static_reason"]

    # Dopamine also has a ChEBI drug role, but its explicit human-metabolite
    # role prevents that therapeutic use from being inherited as xenobiotic.
    assert endogenous["inferred_parent_chebi_id"] == ""
    assert bool(endogenous["is_inferred_undesired_exogenous"]) is False
    assert bool(endogenous["is_drug_or_xenobiotic"]) is False
