from __future__ import annotations

import cobra
import pandas as pd

from forward.io import temporary_solver
from mediums.prior_agent_inventory import (
    build_prior_agent_inventory,
    build_prior_agent_worklist,
)


def _toy_model() -> cobra.Model:
    with temporary_solver("glpk"):
        model = cobra.Model("inventory_toy")
    model.compartments = {"e": "Extracellular", "c": "Cytosol"}
    nutrient_e = cobra.Metabolite(
        "nut_e", name="nutrient", formula="C2H4O2", compartment="e"
    )
    nutrient_e.annotation = {"hmdb": "HMDB0000001", "chebi": "CHEBI:1"}
    nutrient_c = cobra.Metabolite("nut_c", name="nutrient", compartment="c")
    product_c = cobra.Metabolite(
        "product_c", name="product, alpha form", compartment="c"
    )

    exchange = cobra.Reaction("EX_nut_e")
    exchange.bounds = (-10.0, 1000.0)
    exchange.add_metabolites({nutrient_e: -1.0})
    transport = cobra.Reaction("NUT_transport")
    transport.bounds = (0.0, 1000.0)
    transport.gene_reaction_rule = "GENE_TRANSPORT"
    transport.add_metabolites({nutrient_e: -1.0, nutrient_c: 1.0})
    conversion = cobra.Reaction("NUT_conversion")
    conversion.bounds = (0.0, 1000.0)
    conversion.gene_reaction_rule = "GENE_ENZYME"
    conversion.add_metabolites({nutrient_c: -1.0, product_c: 1.0})
    model.add_reactions([exchange, transport, conversion])
    return model


def test_inventory_covers_all_metabolites_and_preserves_transport_provenance() -> None:
    model = _toy_model()
    metabolite_table = pd.DataFrame(
        [
            {"mets": "nut_e", "metsNoComp": "nut", "metHMDBID": "HMDB0000001"},
            {"mets": "nut_c", "metsNoComp": "nut", "metHMDBID": "HMDB0000001"},
            {"mets": "product_c", "metsNoComp": "product"},
        ]
    )
    static = pd.DataFrame(
        [
            {
                "model_metabolite_id": "nut_e",
                "exchange_reaction_id": "EX_nut_e",
                "candidate_type": "existing_exchange",
                "mapping_method": "exact_hmdb",
                "hmdb_id": "HMDB0000001",
                "chebi_id": "CHEBI:1",
                "hmdb_status": "quantified",
                "hmdb_source_terms": "Food|Endogenous",
                "hmdb_role_terms": "Nutrient",
                "hmdb_foodb_id": "FDB0001",
                "normal_blood_concentration_record_count": 5,
                "normal_blood_concentration_numeric_count": 3,
                "hmdb_transporter_gene_names": "SLC_TEST",
                "hmdb_transporter_uniprot_ids": "P00001",
                "transport_tcdb_ids": "2.A.1.1.1",
                "static_labels": "hmdb_mapped|source_transport_supported",
            }
        ]
    )

    inventory = build_prior_agent_inventory(
        model,
        metabolite_table=metabolite_table,
        static_evidence=static,
    ).set_index("model_metabolite_id")

    assert set(inventory.index) == {"nut_e", "nut_c", "product_c"}
    assert inventory.loc["nut_e", "canonical_metabolite_key"] == "inventory_toy:nut"
    assert bool(inventory.loc["nut_e", "has_exchange"]) is True
    assert bool(inventory.loc["nut_e", "exchange_source_capable"]) is True
    assert bool(inventory.loc["nut_e", "exchange_sink_capable"]) is True
    assert inventory.loc["nut_e", "same_identity_transport_reaction_ids"] == "NUT_transport"
    assert inventory.loc["nut_c", "transport_gene_ids"] == "GENE_TRANSPORT"
    assert bool(inventory.loc["nut_e", "current_static_evidence_available"]) is True
    assert bool(inventory.loc["nut_c", "current_static_evidence_available"]) is False
    assert inventory.loc["nut_e", "current_evidence_hmdb_statuses"] == "quantified"
    assert inventory.loc["nut_e", "current_evidence_hmdb_source_terms"] == (
        "Endogenous|Food"
    )
    assert inventory.loc["nut_e", "current_evidence_normal_blood_record_count"] == 5
    assert inventory.loc["nut_e", "current_evidence_hmdb_transporter_gene_names"] == (
        "SLC_TEST"
    )
    assert inventory.loc["nut_e", "current_evidence_transport_tcdb_ids"] == (
        "2.A.1.1.1"
    )
    assert inventory.loc["product_c", "producer_reaction_ids"] == "NUT_conversion"

    worklist = build_prior_agent_worklist(inventory.reset_index()).set_index(
        "base_metabolite_id"
    )
    assert worklist.loc["nut", "current_evidence_normal_blood_record_count"] == 5
    assert worklist.loc["nut", "current_evidence_hmdb_transporter_uniprot_ids"] == (
        "P00001"
    )


def test_worklist_groups_compartments_without_losing_occurrences() -> None:
    model = _toy_model()
    table = pd.DataFrame(
        [
            {"mets": "nut_e", "metsNoComp": "nut"},
            {"mets": "nut_c", "metsNoComp": "nut"},
            {"mets": "product_c", "metsNoComp": "product"},
        ]
    )
    inventory = build_prior_agent_inventory(model, metabolite_table=table)
    worklist = build_prior_agent_worklist(inventory).set_index("base_metabolite_id")

    assert set(worklist.index) == {"nut", "product"}
    assert worklist.loc["nut", "model_metabolite_count"] == 2
    assert worklist.loc["nut", "model_metabolite_ids"] == "nut_c|nut_e"
    assert worklist.loc["nut", "preferred_model_metabolite_id"] == "nut_e"
    assert worklist.loc["nut", "agent_review_tier"] == "existing_exchange"
    assert worklist.loc["nut", "reaction_count"] == 3
    assert worklist.loc["product", "agent_review_tier"] == "internal"
    assert worklist.loc["product", "metabolite_name"] == "product, alpha form"
