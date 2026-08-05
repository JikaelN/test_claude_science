from __future__ import annotations

import pytest
from cobra import Metabolite, Model, Reaction
import pandas as pd

from forward.io import temporary_solver
from forward.reaction_expansion import (
    expand_artificial_reaction_coefficients,
    expand_reaction_coefficients_to_proxy_reactions,
    expand_reaction_table_to_proxy_reactions,
    expand_reaction_to_proxy_reactions,
)


def build_pseudo_reaction_model() -> Model:
    with temporary_solver("glpk"):
        model = Model("pseudo_reaction_toy")
    external = Metabolite("x_e")
    internal = Metabolite("x_c")
    biomass = Metabolite("biomass_s")

    exchange = Reaction("EX_x")
    exchange.add_metabolites({external: -1.0})
    exchange.bounds = (-10.0, 1000.0)

    transport = Reaction("T_x")
    transport.add_metabolites({external: -1.0, internal: 1.0})
    transport.bounds = (0.0, 1000.0)

    biomass_synthesis = Reaction("biomass_synthesis")
    biomass_synthesis.subsystem = "Objective-function"
    biomass_synthesis.add_metabolites({internal: -1.0, biomass: 1.0})
    biomass_synthesis.bounds = (0.0, 1000.0)

    biomass_exchange = Reaction("EX_biomass")
    biomass_exchange.add_metabolites({biomass: -1.0})
    biomass_exchange.bounds = (0.0, 1000.0)

    model.add_reactions([exchange, transport, biomass_synthesis, biomass_exchange])
    return model


def test_exchange_objective_expands_to_transport_proxy_with_sign() -> None:
    model = build_pseudo_reaction_model()

    proxies = expand_reaction_to_proxy_reactions(model, "EX_x", coefficient=2.0)

    assert [(proxy.reaction_id, proxy.coefficient) for proxy in proxies] == [
        ("T_x", pytest.approx(-2.0)),
    ]


def test_biomass_exchange_expands_to_internal_biomass_synthesis() -> None:
    model = build_pseudo_reaction_model()

    coefficients = expand_reaction_coefficients_to_proxy_reactions(
        model,
        {"EX_biomass": 1.0},
    )

    assert coefficients == {"biomass_synthesis": pytest.approx(1.0)}


def test_artificial_objective_expands_recursively_to_real_producers() -> None:
    model = build_pseudo_reaction_model()
    pool = Metabolite("pool_biomass")

    pool_reaction = Reaction("pool_reaction")
    pool_reaction.subsystem = "Artificial reactions"
    pool_reaction.add_metabolites({model.metabolites.get_by_id("x_c"): -2.0, pool: 1.0})
    pool_reaction.bounds = (0.0, 1000.0)

    biomass = Reaction("biomass_artificial")
    biomass.subsystem = "Artificial reactions"
    biomass.add_metabolites({pool: -3.0})
    biomass.bounds = (0.0, 1000.0)
    model.add_reactions([pool_reaction, biomass])

    expanded = expand_artificial_reaction_coefficients(model, {"biomass_artificial": 1.0})

    assert expanded.expanded_artificial_reactions == ("biomass_artificial", "pool_reaction")
    assert expanded.coefficients_by_reaction == {"T_x": pytest.approx(6.0)}


def test_artificial_objective_keeps_environmental_phosphate_requirement() -> None:
    model = build_pseudo_reaction_model()
    phosphate = Metabolite("MAM02751c", name="Phosphate", compartment="c")
    phosphate_production = Reaction("phosphate_production")
    phosphate_production.add_metabolites(
        {
            model.metabolites.get_by_id("x_c"): -1.0,
            phosphate: 1.0,
        }
    )
    phosphate_production.bounds = (0.0, 1000.0)
    biomass = Reaction("phosphate_biomass_artificial")
    biomass.subsystem = "Artificial reactions"
    biomass.add_metabolites({phosphate: -1.0})
    biomass.bounds = (0.0, 1000.0)
    model.add_reactions([phosphate_production, biomass])

    expanded = expand_artificial_reaction_coefficients(
        model,
        {"phosphate_biomass_artificial": 1.0},
    )

    assert expanded.coefficients_by_reaction == {
        "phosphate_production": pytest.approx(1.0)
    }
    assert "MAM02751c" not in expanded.skipped_metabolites


def test_regular_reaction_is_not_expanded() -> None:
    model = build_pseudo_reaction_model()

    coefficients = expand_reaction_coefficients_to_proxy_reactions(
        model,
        {"T_x": 1.0},
    )

    assert coefficients == {"T_x": pytest.approx(1.0)}


def test_reaction_metric_table_expands_to_proxy_index() -> None:
    model = build_pseudo_reaction_model()
    fluxes = pd.Series({"EX_x": -4.0, "T_x": 4.0})
    table = pd.DataFrame(
        {
            "projected_flux": [-4.0],
            "penalty_contribution": [0.5],
        },
        index=pd.Index(["EX_x"], name="reaction_id"),
    )

    expanded = expand_reaction_table_to_proxy_reactions(model, table, fluxes=fluxes)

    assert list(expanded.index) == ["T_x"]
    assert expanded.loc["T_x", "source_reaction_id"] == "EX_x"
    assert expanded.loc["T_x", "projected_flux"] == pytest.approx(4.0)
    assert expanded.loc["T_x", "penalty_contribution"] == pytest.approx(0.5)
