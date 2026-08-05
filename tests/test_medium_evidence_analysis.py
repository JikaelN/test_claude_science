from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from mediums.evidence_analysis import (
    add_exchange_ranking_comparison_columns,
    healthy_blood_benchmark_table,
    render_exchange_ranking_markdown,
    summarize_exchange_ranking,
)


def _comparison_ranking() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_metabolite_id": "glc_e",
                "model_metabolite_name": "D-Glucose",
                "exchange_reaction_id": "EX_glc_e",
                "mapping_confidence": 1.0,
                "evidence_score_version": "evidence_v2.0",
                "source_prior_score": 0.80,
                "source_selection_prior": 0.80,
                "source_probability": 0.92,
                "source_evidence_confidence": 0.85,
                "sink_selection_prior": 0.50,
                "legacy_source_prior_score": 0.70,
                "legacy_sink_prior_score": 0.60,
                "source_cell_entry_providers": "gem_transport|uniprot",
                "gene_associated_transport": True,
            },
            {
                "model_metabolite_id": "ser_e",
                "model_metabolite_name": "L-Serine",
                "exchange_reaction_id": "EX_ser_e",
                "mapping_confidence": 1.0,
                "evidence_score_version": "evidence_v2.0",
                "source_prior_score": 0.35,
                "source_selection_prior": 0.35,
                "source_probability": 0.60,
                "source_evidence_confidence": 0.55,
                "sink_selection_prior": 0.40,
                "legacy_source_prior_score": 0.85,
                "legacy_sink_prior_score": 0.55,
                "source_cell_entry_providers": "gem_transport",
                "gene_associated_transport": True,
            },
            {
                "model_metabolite_id": "atp_c",
                "model_metabolite_name": "ATP",
                "exchange_reaction_id": "UNPOOLED_EX_atp_c",
                "mapping_confidence": 0.8,
                "evidence_score_version": "evidence_v2.0",
                "source_prior_score": 0.004,
                "source_selection_prior": 0.004,
                "source_probability": 0.002,
                "source_evidence_confidence": 0.75,
                "sink_selection_prior": 0.20,
                "legacy_source_prior_score": 0.65,
                "legacy_sink_prior_score": 0.50,
                "source_cell_entry_providers": "",
                "is_intracellular_nucleotide": True,
            },
        ]
    )


def _load_ranking_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "rank_exchange_metabolites.py"
    spec = importlib.util.spec_from_file_location("rank_exchange_metabolites", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load ranking script from {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ranking_comparison_adds_directional_rank_gain() -> None:
    compared = add_exchange_ranking_comparison_columns(_comparison_ranking()).set_index(
        "model_metabolite_id"
    )

    assert compared.loc["glc_e", "source_rank_v2"] == 1
    assert compared.loc["ser_e", "source_rank_legacy"] == 1
    assert compared.loc["glc_e", "source_rank_gain_v2_vs_legacy"] == 1
    assert compared.loc["atp_c", "source_rank_gain_v2_vs_legacy"] == 0


def test_ranking_summary_quantifies_benchmark_and_provider_coverage() -> None:
    compared = add_exchange_ranking_comparison_columns(_comparison_ranking())
    benchmark = healthy_blood_benchmark_table(compared)
    summary = summarize_exchange_ranking(
        compared,
        organ="blood",
        state="healthy",
        method="compare",
        benchmark=benchmark,
    )

    benchmark_summary = summary["healthy_blood_benchmark"]
    assert benchmark_summary["matched"] == 3
    assert benchmark_summary["v2_pairwise_accuracy"] == pytest.approx(1.0)
    assert benchmark_summary["legacy_pairwise_accuracy"] < 1.0
    assert summary["provider_candidate_coverage"]["gem_transport"] == 2
    assert summary["provider_candidate_coverage"]["uniprot"] == 1
    assert (
        summary["biological_class_diagnostics"]["intracellular_nucleotide"][
            "at_or_above_threshold"
        ]
        == 0
    )
    assert (
        summary["biological_class_diagnostics"]["gene_associated_transport"][
            "count"
        ]
        == 2
    )
    assert (
        summary["score_distributions"]["source_selection_prior"][
            "at_or_above_threshold"
        ]
        == 2
    )
    markdown = render_exchange_ranking_markdown(summary, benchmark=benchmark)
    assert "Healthy-blood benchmark" in markdown
    assert "gem_transport" in markdown


def test_ranking_diagnostics_accept_non_numeric_index_and_missing_mapping() -> None:
    ranked = _comparison_ranking().drop(columns="mapping_confidence")
    ranked.index = ["glucose", "serine", "atp"]
    ranked.loc["glucose", "source_evidence_summary"] = float("nan")

    benchmark = healthy_blood_benchmark_table(ranked)
    summary = summarize_exchange_ranking(
        ranked,
        organ="blood",
        state="healthy",
        method="compare",
        benchmark=benchmark,
    )

    assert summary["provider_candidate_coverage"]["gem_transport"] == 2
    assert summary["top_source_candidates"][0]["source_evidence_summary"] is None


def test_ranking_script_compare_mode_writes_reproducible_diagnostics(
    monkeypatch,
    tmp_path,
) -> None:
    module = _load_ranking_script()
    evidence_path = tmp_path / "static.tsv"
    output_path = tmp_path / "ranked.tsv"
    pd.DataFrame([{"placeholder": 1}]).to_csv(
        evidence_path,
        sep="\t",
        index=False,
    )
    monkeypatch.setattr(
        module,
        "rank_exchange_evidence_v2",
        lambda *_args, **_kwargs: _comparison_ranking(),
    )

    exit_code = module.main(
        [
            "--evidence",
            str(evidence_path),
            "--output",
            str(output_path),
            "--score-method",
            "compare",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()
    summary_path = tmp_path / "ranked_summary.json"
    report_path = tmp_path / "ranked_summary.md"
    benchmark_path = tmp_path / "ranked_benchmark.tsv"
    assert summary_path.exists()
    assert report_path.exists()
    assert benchmark_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["method"] == "compare"
    assert summary["candidate_count"] == 3
    output = pd.read_csv(output_path, sep="\t")
    assert "source_rank_gain_v2_vs_legacy" in output.columns
