from __future__ import annotations

import cobra
import pandas as pd

from forward.io import temporary_solver
from gem import (
    ARTIFICIAL_EXCHANGE_ALLOW,
    ARTIFICIAL_EXCHANGE_PENALIZE,
    ExchangeCandidateConfig,
    build_exchange_metabolite_registry,
    export_exchange_metabolite_registry,
)


def build_exchange_registry_toy_model() -> cobra.Model:
    with temporary_solver("glpk"):
        model = cobra.Model("exchange_registry_toy")
    model.compartments = {"e": "extracellular", "c": "cytosol"}

    glucose_e = cobra.Metabolite("glc__D_e", name="D-Glucose", compartment="e")
    atp_e = cobra.Metabolite("atp_e", name="ATP", compartment="e")
    lactate_e = cobra.Metabolite("lac__L_e", name="L-Lactate", compartment="e")
    lactate_c = cobra.Metabolite("lac__L_c", name="L-Lactate", compartment="c")
    vitamin_e = cobra.Metabolite("vitamin_c_e", name="Vitamin C", compartment="e")
    oxidized_e = cobra.Metabolite("vitamin_c_ox_e", name="Oxidized vitamin C", compartment="e")
    pyruvate_c = cobra.Metabolite("pyr_c", name="Pyruvate", compartment="c")

    glucose_exchange = cobra.Reaction("EX_glc__D_e")
    glucose_exchange.add_metabolites({glucose_e: -1.0})
    glucose_exchange.bounds = (-10.0, 1000.0)

    atp_exchange = cobra.Reaction("EX_atp_e")
    atp_exchange.add_metabolites({atp_e: -1.0})
    atp_exchange.bounds = (-10.0, 1000.0)

    lactate_transport = cobra.Reaction("LACt")
    lactate_transport.add_metabolites({lactate_e: -1.0, lactate_c: 1.0})
    lactate_transport.bounds = (-1000.0, 1000.0)

    extracellular_reaction = cobra.Reaction("VITCox_e")
    extracellular_reaction.add_metabolites({vitamin_e: -1.0, oxidized_e: 1.0})
    extracellular_reaction.bounds = (0.0, 1000.0)

    cytosol_reaction = cobra.Reaction("PYRuse")
    cytosol_reaction.add_metabolites({pyruvate_c: -1.0})
    cytosol_reaction.bounds = (0.0, 1000.0)

    model.add_reactions(
        [
            glucose_exchange,
            atp_exchange,
            lactate_transport,
            extracellular_reaction,
            cytosol_reaction,
        ]
    )
    return model


def _row(registry: pd.DataFrame, metabolite_id: str) -> pd.Series:
    return registry.set_index("metabolite_id").loc[metabolite_id]


def test_exchange_registry_classifies_existing_exchange_transport_and_extracellular() -> None:
    registry = build_exchange_metabolite_registry(build_exchange_registry_toy_model())

    glucose = _row(registry, "glc__D_e")
    assert glucose["candidate_type"] == "existing_exchange"
    assert glucose["priority"] == "P1"
    assert bool(glucose["source_allowed"]) is True
    assert bool(glucose["sink_allowed"]) is True
    assert bool(glucose["nutrient_candidate"]) is True
    assert glucose["source_penalty_factor"] == 0.5
    assert glucose["existing_exchange_reaction_ids"] == ("EX_glc__D_e",)

    lactate = _row(registry, "lac__L_e")
    assert lactate["candidate_type"] == "extracellular_transport_supported"
    assert lactate["priority"] == "P2"
    assert bool(lactate["secretion_candidate"]) is True
    assert lactate["sink_penalty_factor"] == 1.0
    assert lactate["transport_reaction_ids"] == ("LACt",)

    vitamin = _row(registry, "vitamin_c_e")
    assert vitamin["candidate_type"] == "extracellular_no_exchange"
    assert vitamin["priority"] == "P3"
    assert bool(vitamin["nutrient_candidate"]) is True
    assert vitamin["source_penalty_factor"] == 2.5


def test_exchange_registry_keeps_currency_metabolites_as_forbidden_diagnostics() -> None:
    registry = build_exchange_metabolite_registry(build_exchange_registry_toy_model())

    atp = _row(registry, "atp_e")
    assert atp["candidate_type"] == "currency_or_cofactor"
    assert atp["priority"] == "P5"
    assert bool(atp["currency_or_cofactor"]) is True
    assert bool(atp["source_allowed"]) is False
    assert bool(atp["sink_allowed"]) is False
    assert atp["source_penalty_factor"] == 1000.0
    assert "energy/redox" in atp["reason"]


def test_exchange_registry_keeps_environmental_phosphate_as_source_candidate() -> None:
    model = build_exchange_registry_toy_model()
    phosphate_e = cobra.Metabolite(
        "pi_e",
        name="inorganic phosphate",
        compartment="e",
    )
    phosphate_exchange = cobra.Reaction("EX_pi_e")
    phosphate_exchange.add_metabolites({phosphate_e: -1.0})
    phosphate_exchange.bounds = (-10.0, 1000.0)
    model.add_reactions([phosphate_exchange])

    phosphate = _row(build_exchange_metabolite_registry(model), "pi_e")

    assert phosphate["candidate_type"] == "environmental_currency"
    assert phosphate["supply_class"] == "environmental_currency"
    assert phosphate["topology_role"] == "high_degree_environmental"
    assert phosphate["source_policy"] == "allowed"
    assert phosphate["priority"] == "P1"
    assert bool(phosphate["source_allowed"]) is True


def test_exchange_registry_blocks_artificial_pool_metabolites() -> None:
    model = build_exchange_registry_toy_model()
    pool_e = cobra.Metabolite("ps_ld_pool_e", name="PS-LD pool", compartment="e")
    pool_exchange = cobra.Reaction("EX_ps_ld_pool_e")
    pool_exchange.add_metabolites({pool_e: -1.0})
    pool_exchange.bounds = (-10.0, 1000.0)
    model.add_reactions([pool_exchange])

    registry = build_exchange_metabolite_registry(model)

    pool = _row(registry, "ps_ld_pool_e")
    assert pool["candidate_type"] == "artificial_or_pool_metabolite"
    assert pool["priority"] == "P5"
    assert bool(pool["artificial_or_pool_metabolite"]) is True
    assert bool(pool["source_allowed"]) is False
    assert bool(pool["sink_allowed"]) is False
    assert "Artificial/pool" in pool["reason"]


def test_exchange_registry_blocks_generic_r_group_metabolites() -> None:
    model = build_exchange_registry_toy_model()
    ganglioside_e = cobra.Metabolite(
        "gd2_e",
        name="GD2",
        compartment="e",
        formula="C60H101N4O33RCO",
        charge=-2,
    )
    ganglioside_exchange = cobra.Reaction("EX_gd2_e")
    ganglioside_exchange.add_metabolites({ganglioside_e: -1.0})
    ganglioside_exchange.bounds = (-10.0, 1000.0)
    model.add_reactions([ganglioside_exchange])

    registry = build_exchange_metabolite_registry(model)

    ganglioside = _row(registry, "gd2_e")
    assert ganglioside["candidate_type"] == "artificial_or_pool_metabolite"
    assert ganglioside["priority"] == "P5"
    assert bool(ganglioside["artificial_or_pool_metabolite"]) is True
    assert bool(ganglioside["source_allowed"]) is False
    assert bool(ganglioside["sink_allowed"]) is False
    assert "Generic R/X-placeholder" in ganglioside["reason"]


def test_exchange_registry_blocks_generic_family_names_without_formula() -> None:
    model = build_exchange_registry_toy_model()
    heparan_e = cobra.Metabolite(
        "heparan_sulfate_e",
        name="heparan sulfate proteoglycan",
        compartment="e",
    )
    heparan_exchange = cobra.Reaction("EX_heparan_sulfate_e")
    heparan_exchange.add_metabolites({heparan_e: -1.0})
    heparan_exchange.bounds = (-10.0, 1000.0)
    model.add_reactions([heparan_exchange])

    registry = build_exchange_metabolite_registry(model)

    heparan = _row(registry, "heparan_sulfate_e")
    assert heparan["candidate_type"] == "artificial_or_pool_metabolite"
    assert heparan["priority"] == "P5"
    assert bool(heparan["artificial_or_pool_metabolite"]) is True
    assert bool(heparan["source_allowed"]) is False
    assert "Artificial/pool" in heparan["reason"]


def test_exchange_registry_can_penalize_artificial_pool_metabolites() -> None:
    model = build_exchange_registry_toy_model()
    pool_e = cobra.Metabolite("ps_ld_pool_e", name="PS-LD pool", compartment="e")
    pool_exchange = cobra.Reaction("EX_ps_ld_pool_e")
    pool_exchange.add_metabolites({pool_e: -1.0})
    pool_exchange.bounds = (-10.0, 1000.0)
    model.add_reactions([pool_exchange])

    registry = build_exchange_metabolite_registry(
        model,
        config=ExchangeCandidateConfig(
            artificial_exchange_policy=ARTIFICIAL_EXCHANGE_PENALIZE,
        ),
    )

    pool = _row(registry, "ps_ld_pool_e")
    assert pool["candidate_type"] == "existing_exchange"
    assert pool["priority"] == "P4"
    assert bool(pool["artificial_or_pool_metabolite"]) is True
    assert bool(pool["source_allowed"]) is True
    assert bool(pool["sink_allowed"]) is True
    assert pool["source_penalty_factor"] == 100.0
    assert "policy=penalize" in pool["reason"]


def test_exchange_registry_can_allow_artificial_pool_metabolites() -> None:
    model = build_exchange_registry_toy_model()
    pool_e = cobra.Metabolite("ps_ld_pool_e", name="PS-LD pool", compartment="e")
    pool_exchange = cobra.Reaction("EX_ps_ld_pool_e")
    pool_exchange.add_metabolites({pool_e: -1.0})
    pool_exchange.bounds = (-10.0, 1000.0)
    model.add_reactions([pool_exchange])

    registry = build_exchange_metabolite_registry(
        model,
        config=ExchangeCandidateConfig(
            artificial_exchange_policy=ARTIFICIAL_EXCHANGE_ALLOW,
        ),
    )

    pool = _row(registry, "ps_ld_pool_e")
    assert pool["candidate_type"] == "existing_exchange"
    assert pool["priority"] == "P1"
    assert bool(pool["artificial_or_pool_metabolite"]) is True
    assert bool(pool["source_allowed"]) is True
    assert bool(pool["sink_allowed"]) is True
    assert pool["source_penalty_factor"] == 1.0
    assert "policy=allow" in pool["reason"]


def test_exchange_registry_groups_lipoprotein_pool_gateways() -> None:
    model = build_exchange_registry_toy_model()
    chylomicron_e = cobra.Metabolite(
        "chylomicron_e",
        name="chylomicron",
        compartment="e",
    )
    chylomicron_remnant_e = cobra.Metabolite(
        "chylomicron_remnant_e",
        name="chylomicron remnant",
        compartment="e",
    )
    tag_pool_e = cobra.Metabolite(
        "tag_chylomicron_pool_e",
        name="TAG-chylomicron pool",
        compartment="e",
    )
    oleate_e = cobra.Metabolite(
        "oleate_e",
        name="Oleate",
        compartment="e",
    )
    chylomicron_exchange = cobra.Reaction("EX_chylomicron_e")
    chylomicron_exchange.add_metabolites({chylomicron_e: -1.0})
    chylomicron_exchange.bounds = (-10.0, 1000.0)
    pool_gateway = cobra.Reaction("CHYLOMICRON_pool_gateway")
    pool_gateway.add_metabolites(
        {
            chylomicron_e: -1.0,
            chylomicron_remnant_e: 1.0,
            tag_pool_e: 10.0,
            oleate_e: 2.0,
        }
    )
    pool_gateway.bounds = (0.0, 1000.0)
    model.add_reactions([chylomicron_exchange, pool_gateway])

    registry = build_exchange_metabolite_registry(model)

    chylomicron = _row(registry, "chylomicron_e")
    assert chylomicron["metabolite_group_id"] == "lipoprotein_lipid_carrier"
    assert bool(chylomicron["artificial_or_pool_metabolite"]) is False
    assert bool(chylomicron["aggregate_or_pool_gateway"]) is True
    assert chylomicron["pool_gateway_reaction_ids"] == ("CHYLOMICRON_pool_gateway",)
    assert chylomicron["pool_gateway_metabolite_ids"] == (
        "chylomicron_remnant_e",
        "tag_chylomicron_pool_e",
    )
    assert chylomicron["candidate_type"] == "aggregate_or_pool_gateway"
    assert chylomicron["priority"] == "P5"
    assert bool(chylomicron["source_allowed"]) is False
    assert bool(chylomicron["sink_allowed"]) is False
    assert "individual downstream extracellular metabolite" in chylomicron["reason"]

    tag_pool = _row(registry, "tag_chylomicron_pool_e")
    assert tag_pool["candidate_type"] == "artificial_or_pool_metabolite"
    assert bool(tag_pool["source_allowed"]) is False

    oleate = _row(registry, "oleate_e")
    assert bool(oleate["artificial_or_pool_metabolite"]) is False
    assert bool(oleate["aggregate_or_pool_gateway"]) is False
    assert oleate["existing_exchange_reaction_ids"] == ()
    assert bool(oleate["source_allowed"]) is True


def test_exchange_registry_keeps_legitimate_metabolite_but_marks_pool_edge() -> None:
    model = build_exchange_registry_toy_model()
    linolenate_e = cobra.Metabolite(
        "linolenate_e",
        name="linolenate",
        compartment="e",
    )
    lipid_pool_e = cobra.Metabolite(
        "lipid_pool_e",
        name="lipid pool",
        compartment="e",
    )
    exchange = cobra.Reaction("EX_linolenate_e")
    exchange.add_metabolites({linolenate_e: -1.0})
    exchange.bounds = (-10.0, 1000.0)
    gateway = cobra.Reaction("LINO_TO_POOL")
    gateway.add_metabolites({linolenate_e: -1.0, lipid_pool_e: 1.0})
    gateway.bounds = (0.0, 1000.0)
    model.add_reactions([exchange, gateway])

    linolenate = _row(build_exchange_metabolite_registry(model), "linolenate_e")

    assert bool(linolenate["source_allowed"]) is True
    assert linolenate["priority"] == "P1"
    assert bool(linolenate["aggregate_or_pool_gateway"]) is False
    assert linolenate["downstream_gateway_risk"] == "high"
    assert linolenate["artificial_gateway_reaction_ids"] == ("LINO_TO_POOL",)


def test_exchange_registry_does_not_split_gene_associated_gateways() -> None:
    model = build_exchange_registry_toy_model()
    carrier_e = cobra.Metabolite(
        "carrier_e",
        name="specific carrier",
        compartment="e",
    )
    pool_e = cobra.Metabolite(
        "carrier_pool_e",
        name="carrier pool",
        compartment="e",
    )
    carrier_exchange = cobra.Reaction("EX_carrier_e")
    carrier_exchange.add_metabolites({carrier_e: -1.0})
    carrier_exchange.bounds = (-10.0, 1000.0)
    gene_gateway = cobra.Reaction("GENE_GATEWAY")
    gene_gateway.add_metabolites({carrier_e: -1.0, pool_e: 1.0})
    gene_gateway.bounds = (0.0, 1000.0)
    gene_gateway.gene_reaction_rule = "GENE1"
    model.add_reactions([carrier_exchange, gene_gateway])

    registry = build_exchange_metabolite_registry(model)

    carrier = _row(registry, "carrier_e")
    assert bool(carrier["aggregate_or_pool_gateway"]) is False
    assert carrier["pool_gateway_reaction_ids"] == ()
    assert carrier["pool_gateway_metabolite_ids"] == ()
    assert carrier["candidate_type"] == "existing_exchange"
    assert bool(carrier["source_allowed"]) is True


def test_exchange_registry_can_penalize_lipoprotein_pool_gateways() -> None:
    model = build_exchange_registry_toy_model()
    chylomicron_e = cobra.Metabolite(
        "chylomicron_e",
        name="chylomicron",
        compartment="e",
    )
    tag_pool_e = cobra.Metabolite(
        "tag_chylomicron_pool_e",
        name="TAG-chylomicron pool",
        compartment="e",
    )
    chylomicron_exchange = cobra.Reaction("EX_chylomicron_e")
    chylomicron_exchange.add_metabolites({chylomicron_e: -1.0})
    chylomicron_exchange.bounds = (-10.0, 1000.0)
    pool_gateway = cobra.Reaction("CHYLOMICRON_pool_gateway")
    pool_gateway.add_metabolites({chylomicron_e: -1.0, tag_pool_e: 1.0})
    pool_gateway.bounds = (0.0, 1000.0)
    model.add_reactions([chylomicron_exchange, pool_gateway])

    registry = build_exchange_metabolite_registry(
        model,
        config=ExchangeCandidateConfig(
            artificial_exchange_policy=ARTIFICIAL_EXCHANGE_PENALIZE,
        ),
    )

    chylomicron = _row(registry, "chylomicron_e")
    assert chylomicron["candidate_type"] == "existing_exchange"
    assert chylomicron["priority"] == "P4"
    assert bool(chylomicron["artificial_or_pool_metabolite"]) is False
    assert bool(chylomicron["aggregate_or_pool_gateway"]) is True
    assert bool(chylomicron["source_allowed"]) is True
    assert bool(chylomicron["sink_allowed"]) is True
    assert chylomicron["source_penalty_factor"] == 100.0


def test_exchange_registry_internal_emergency_candidates_are_disabled_by_default() -> None:
    model = build_exchange_registry_toy_model()

    default_registry = build_exchange_metabolite_registry(model)
    assert "pyr_c" not in set(default_registry["metabolite_id"])

    emergency_registry = build_exchange_metabolite_registry(
        model,
        config=ExchangeCandidateConfig(include_internal_emergency=True),
    )
    pyruvate = _row(emergency_registry, "pyr_c")
    assert pyruvate["candidate_type"] == "internal_emergency_disabled"
    assert pyruvate["priority"] == "P4"
    assert bool(pyruvate["source_allowed"]) is False
    assert bool(pyruvate["sink_allowed"]) is False


def test_exchange_registry_export_writes_delimited_table(tmp_path) -> None:
    output_path = tmp_path / "exchange_registry.tsv"

    registry = export_exchange_metabolite_registry(
        build_exchange_registry_toy_model(),
        output_path,
    )

    loaded = pd.read_csv(output_path, sep="\t")
    assert len(loaded) == len(registry)
    assert "metabolite_id" in loaded.columns
