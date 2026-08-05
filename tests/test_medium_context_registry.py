from __future__ import annotations

import pandas as pd
import pytest

from mediums import context_registry


def _ranked_row(score: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "exchange_reaction_id": "EX_m_e",
                "model_metabolite_id": "m_e",
                "model_metabolite_name": "test metabolite",
                "source_prior_score": score,
                "source_priority_label": "medium",
                "sink_prior_score": score / 2.0,
                "sink_priority_label": "low",
                "source_probability": 0.7,
                "source_evidence_confidence": 0.6,
                "source_selection_prior": score,
                "legacy_source_prior_score": 0.81,
                "gene_supported_transport": False,
                "source_transport_evidence_class": "route_without_gene_evidence",
                "source_gateway_risk_score": 0.65,
            }
        ]
    )


@pytest.mark.parametrize(
    ("score_method", "expected_version", "expected_score"),
    [
        ("evidence_v2", "evidence_v2.0", 0.23),
        ("legacy", "legacy_additive", 0.81),
    ],
)
def test_merge_context_exchange_priors_is_idempotent(
    monkeypatch,
    tmp_path,
    score_method: str,
    expected_version: str,
    expected_score: float,
) -> None:
    static_path = tmp_path / "evidence.tsv"
    pd.DataFrame([{"placeholder": 1}]).to_csv(static_path, sep="\t", index=False)
    registry = pd.DataFrame(
        [
            {
                "metabolite_id": "m_e",
                "existing_exchange_reaction_ids": ("EX_m_e",),
            }
        ]
    )
    monkeypatch.setattr(
        context_registry,
        "rank_exchange_evidence_v2",
        lambda *_args, **_kwargs: _ranked_row(0.23).assign(
            evidence_score_version="evidence_v2.0"
        ),
    )
    monkeypatch.setattr(
        context_registry,
        "rank_exchange_evidence",
        lambda *_args, **_kwargs: _ranked_row(0.81),
    )

    enriched, message = context_registry.merge_context_exchange_priors(
        registry,
        gem_key="human-gem",
        organ="blood",
        state="healthy",
        score_method=score_method,
        static_path=static_path,
    )
    enriched_again, _ = context_registry.merge_context_exchange_priors(
        enriched,
        gem_key="human-gem",
        organ="blood",
        state="healthy",
        score_method=score_method,
        static_path=static_path,
    )

    assert enriched.loc[0, "evidence_score_version"] == expected_version
    assert enriched.loc[0, "source_prior_score"] == pytest.approx(expected_score)
    assert enriched.loc[0, "source_gateway_risk_score"] == pytest.approx(0.65)
    assert f"method={score_method}" in message
    assert not any(
        column.endswith(("_x", "_y")) for column in enriched_again.columns
    )


def test_merge_exchange_blacklist_preserves_user_penalty(tmp_path) -> None:
    blacklist_path = tmp_path / "blacklist.tsv"
    pd.DataFrame(
        [
            {
                "exchange_reaction_id": "EX_m_e",
                "model_metabolite_id": "m_e",
                "active": True,
                "penalty_multiplier": 0.002,
                "reason": "reviewed test compound",
            }
        ]
    ).to_csv(blacklist_path, sep="\t", index=False)
    registry = pd.DataFrame(
        [
            {
                "metabolite_id": "m_e",
                "existing_exchange_reaction_ids": ("EX_m_e",),
            }
        ]
    )

    enriched, message = context_registry.merge_exchange_blacklist(
        registry,
        gem_key="human-gem",
        blacklist_path=blacklist_path,
    )

    assert bool(enriched.loc[0, "blacklist_active"])
    assert enriched.loc[0, "blacklist_penalty_multiplier"] == pytest.approx(0.002)
    assert enriched.loc[0, "blacklist_reason"] == "reviewed test compound"
    assert "active=1" in message
