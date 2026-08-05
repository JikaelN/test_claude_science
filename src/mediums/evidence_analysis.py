"""Diagnostics for comparing exchange-evidence ranking models."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
import re
import unicodedata

import pandas as pd


HEALTHY_BLOOD_BENCHMARK: Mapping[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "high": (
        ("Glucose", ("glucose", "d glucose")),
        ("Lactate", ("lactate", "l lactic acid", "l lactate")),
        ("Glutamine", ("glutamine", "l glutamine")),
        ("Alanine", ("alanine", "l alanine")),
        ("Leucine", ("leucine", "l leucine")),
        ("Isoleucine", ("isoleucine", "l isoleucine")),
        ("Valine", ("valine", "l valine")),
        ("Lysine", ("lysine", "l lysine")),
        ("Methionine", ("methionine", "l methionine")),
        ("Phenylalanine", ("phenylalanine", "l phenylalanine")),
    ),
    "medium": (
        ("Serine", ("serine", "l serine")),
        ("Glycine", ("glycine",)),
        ("Asparagine", ("asparagine", "l asparagine")),
        ("Proline", ("proline", "l proline")),
        ("Arginine", ("arginine", "l arginine")),
        ("Ornithine", ("ornithine", "l ornithine")),
        ("Citrulline", ("citrulline", "l citrulline")),
        ("Pyruvate", ("pyruvate", "pyruvic acid")),
        ("Acetate", ("acetate", "acetic acid")),
        ("Citrate", ("citrate", "citric acid")),
        ("Cystine", ("cystine", "l cystine")),
        ("Choline", ("choline",)),
        ("Uridine", ("uridine",)),
        ("Inosine", ("inosine",)),
        ("Hypoxanthine", ("hypoxanthine",)),
    ),
    "low": (
        ("ATP", ("atp", "adenosine triphosphate")),
        ("NADH", ("nadh",)),
        ("NADPH", ("nadph",)),
        ("CoA", ("coa", "coenzyme a")),
        ("Acetyl-CoA", ("acetyl coa", "acetyl coenzyme a")),
        ("Malonyl-CoA", ("malonyl coa", "malonyl coenzyme a")),
        (
            "PRPP",
            (
                "prpp",
                "phosphoribosyl pyrophosphate",
                "5 phosphoribosyl 1 pyrophosphate",
            ),
        ),
        ("UDP-glucose", ("udp glucose", "uridine diphosphate glucose")),
        ("SAM", ("sam", "s adenosylmethionine", "s adenosyl l methionine")),
        ("Glucose-6-phosphate", ("glucose 6 phosphate", "d glucose 6 phosphate")),
        (
            "Fructose-1,6-bisphosphate",
            ("fructose 1 6 bisphosphate", "d fructose 1 6 bisphosphate"),
        ),
        ("Phosphoenolpyruvate", ("phosphoenolpyruvate",)),
        ("Cardiolipin", ("cardiolipin",)),
        ("Glycogen", ("glycogen",)),
        ("Cyclosporine", ("cyclosporine", "ciclosporin")),
    ),
}

_NAME_COLUMNS = ("model_metabolite_name", "hmdb_name", "chebi_label")
_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)


def add_exchange_ranking_comparison_columns(ranked: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic ranks and v2-versus-legacy rank shifts."""

    result = ranked.copy()
    score_columns = {
        "source_rank_v2": "source_selection_prior",
        "sink_rank_v2": "sink_selection_prior",
        "source_rank_legacy": "legacy_source_prior_score",
        "sink_rank_legacy": "legacy_sink_prior_score",
    }
    if "evidence_score_version" not in result.columns:
        score_columns = {
            "source_rank_legacy": "source_prior_score",
            "sink_rank_legacy": "sink_prior_score",
        }
    for rank_column, score_column in score_columns.items():
        if score_column not in result.columns:
            continue
        scores = pd.to_numeric(result[score_column], errors="coerce")
        result[rank_column] = scores.rank(
            method="min",
            ascending=False,
            na_option="bottom",
        ).astype("Int64")

    for direction in ("source", "sink"):
        v2_column = f"{direction}_rank_v2"
        legacy_column = f"{direction}_rank_legacy"
        if v2_column in result.columns and legacy_column in result.columns:
            result[f"{direction}_rank_gain_v2_vs_legacy"] = (
                result[legacy_column] - result[v2_column]
            ).astype("Int64")
    return result


def healthy_blood_benchmark_table(
    ranked: pd.DataFrame,
    *,
    benchmark: Mapping[
        str,
        Sequence[tuple[str, Sequence[str]]],
    ] = HEALTHY_BLOOD_BENCHMARK,
) -> pd.DataFrame:
    """Match the compact healthy-blood benchmark to ranked GEM metabolites."""

    names_by_row = [
        {
            _normalize_name(row.get(column))
            for column in _NAME_COLUMNS
            if _normalize_name(row.get(column))
        }
        for row in ranked.to_dict(orient="records")
    ]
    rows: list[dict[str, object]] = []
    for tier, compounds in benchmark.items():
        for benchmark_name, aliases in compounds:
            normalized_aliases = {_normalize_name(alias) for alias in aliases}
            matched_indices = [
                index
                for index, names in enumerate(names_by_row)
                if names & normalized_aliases
            ]
            if not matched_indices:
                rows.append(
                    {
                        "expected_tier": tier,
                        "benchmark_name": benchmark_name,
                        "found": False,
                    }
                )
                continue
            candidates = ranked.iloc[matched_indices].copy()
            score_column = _primary_source_score_column(candidates)
            candidates["_benchmark_score"] = pd.to_numeric(
                candidates[score_column],
                errors="coerce",
            )
            candidates["_benchmark_mapping_confidence"] = pd.to_numeric(
                candidates.get(
                    "mapping_confidence",
                    pd.Series(0.0, index=candidates.index),
                ),
                errors="coerce",
            ).fillna(0.0)
            selected = candidates.sort_values(
                ["_benchmark_score", "_benchmark_mapping_confidence"],
                ascending=[False, False],
                kind="mergesort",
            ).iloc[0]
            rows.append(
                {
                    "expected_tier": tier,
                    "benchmark_name": benchmark_name,
                    "found": True,
                    "model_metabolite_id": selected.get("model_metabolite_id"),
                    "model_metabolite_name": selected.get("model_metabolite_name"),
                    "hmdb_id": selected.get("hmdb_id"),
                    "chebi_id": selected.get("chebi_id"),
                    "source_prior_score": _finite_or_none(
                        selected.get("source_prior_score")
                    ),
                    "source_probability": _finite_or_none(
                        selected.get("source_probability")
                    ),
                    "source_evidence_confidence": _finite_or_none(
                        selected.get("source_evidence_confidence")
                    ),
                    "legacy_source_prior_score": _finite_or_none(
                        selected.get("legacy_source_prior_score")
                    ),
                    "source_rank_v2": _integer_or_none(
                        selected.get("source_rank_v2")
                    ),
                    "source_rank_legacy": _integer_or_none(
                        selected.get("source_rank_legacy")
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_exchange_ranking(
    ranked: pd.DataFrame,
    *,
    organ: str,
    state: str,
    method: str,
    threshold: float = 0.01,
    top_n: int = 20,
    benchmark: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Build a JSON-serializable systematic ranking summary."""

    compared = add_exchange_ranking_comparison_columns(ranked)
    benchmark = (
        healthy_blood_benchmark_table(compared)
        if benchmark is None and organ.strip().lower() == "blood"
        else benchmark
    )
    summary: dict[str, object] = {
        "context": {"organ": organ, "state": state},
        "method": method,
        "candidate_count": int(len(compared)),
        "selection_threshold": float(threshold),
        "mapping_coverage": _mapping_coverage(compared),
        "score_distributions": {},
        "provider_candidate_coverage": _provider_candidate_coverage(compared),
        "axis_status_counts": _axis_status_counts(compared),
        "biological_class_diagnostics": _biological_class_diagnostics(
            compared,
            threshold=threshold,
        ),
    }
    distribution_columns = (
        "source_probability",
        "source_evidence_confidence",
        "source_selection_prior",
        "sink_probability",
        "sink_evidence_confidence",
        "sink_selection_prior",
        "legacy_source_prior_score",
        "legacy_sink_prior_score",
    )
    if "evidence_score_version" not in compared.columns:
        distribution_columns = ("source_prior_score", "sink_prior_score")
    distributions = summary["score_distributions"]
    assert isinstance(distributions, dict)
    for column in distribution_columns:
        if column in compared.columns:
            distributions[column] = _score_distribution(
                compared[column],
                threshold=threshold,
            )

    if {
        "source_selection_prior",
        "legacy_source_prior_score",
    }.issubset(compared.columns):
        summary["source_score_spearman_v2_vs_legacy"] = _finite_or_none(
            pd.to_numeric(
                compared["source_selection_prior"],
                errors="coerce",
            ).corr(
                pd.to_numeric(
                    compared["legacy_source_prior_score"],
                    errors="coerce",
                ),
                method="spearman",
            )
        )
    summary["top_source_candidates"] = _top_candidate_records(compared, top_n=top_n)
    summary["largest_v2_promotions"] = _rank_shift_records(
        compared,
        top_n=top_n,
        ascending=False,
    )
    summary["largest_v2_demotions"] = _rank_shift_records(
        compared,
        top_n=top_n,
        ascending=True,
    )
    if benchmark is not None:
        summary["healthy_blood_benchmark"] = _benchmark_summary(benchmark)
    return summary


def render_exchange_ranking_markdown(
    summary: Mapping[str, object],
    *,
    benchmark: pd.DataFrame | None = None,
) -> str:
    """Render a compact human-readable validation report."""

    context = summary.get("context", {})
    organ = context.get("organ", "") if isinstance(context, Mapping) else ""
    state = context.get("state", "") if isinstance(context, Mapping) else ""
    lines = [
        "# Exchange evidence ranking validation",
        "",
        f"- Method: `{summary.get('method', '')}`",
        f"- Context: `{state} {organ}`",
        f"- Candidates: {summary.get('candidate_count', 0)}",
        f"- Selection threshold: {summary.get('selection_threshold', 0)}",
        "",
        "## Score distributions",
        "",
        "| Score | Median | P90 | P99 | >= threshold |",
        "|---|---:|---:|---:|---:|",
    ]
    distributions = summary.get("score_distributions", {})
    if isinstance(distributions, Mapping):
        for column, values in distributions.items():
            if not isinstance(values, Mapping):
                continue
            quantiles = values.get("quantiles", {})
            lines.append(
                f"| {column} | {_format_number(quantiles.get('p50'))} | "
                f"{_format_number(quantiles.get('p90'))} | "
                f"{_format_number(quantiles.get('p99'))} | "
                f"{values.get('at_or_above_threshold', 0)} |"
            )

    benchmark_summary = summary.get("healthy_blood_benchmark")
    if isinstance(benchmark_summary, Mapping):
        lines.extend(
            [
                "",
                "## Healthy-blood benchmark",
                "",
                f"- Matched: {benchmark_summary.get('matched', 0)}/"
                f"{benchmark_summary.get('total', 0)}",
                "- V2 tier-order accuracy: "
                f"{_format_number(benchmark_summary.get('v2_pairwise_accuracy'))}",
                "- Legacy tier-order accuracy: "
                f"{_format_number(benchmark_summary.get('legacy_pairwise_accuracy'))}",
                "",
                "| Tier | V2 median | Legacy median |",
                "|---|---:|---:|",
            ]
        )
        v2_medians = benchmark_summary.get("v2_median_by_tier", {})
        legacy_medians = benchmark_summary.get("legacy_median_by_tier", {})
        for tier in ("high", "medium", "low"):
            lines.append(
                f"| {tier} | {_format_number(v2_medians.get(tier))} | "
                f"{_format_number(legacy_medians.get(tier))} |"
            )

    lines.extend(
        [
            "",
            "## Provider coverage",
            "",
            "| Provider | Candidates with observed claims |",
            "|---|---:|",
        ]
    )
    providers = summary.get("provider_candidate_coverage", {})
    if isinstance(providers, Mapping):
        for provider, count in sorted(
            providers.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        ):
            lines.append(f"| {provider} | {count} |")

    lines.extend(
        [
            "",
            "## Biological-class diagnostics",
            "",
            "| Class | Count | Median | P90 | Maximum | >= threshold |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    classes = summary.get("biological_class_diagnostics", {})
    if isinstance(classes, Mapping):
        for class_name, values in classes.items():
            if not isinstance(values, Mapping):
                continue
            lines.append(
                f"| {class_name} | {values.get('count', 0)} | "
                f"{_format_number(values.get('median'))} | "
                f"{_format_number(values.get('p90'))} | "
                f"{_format_number(values.get('maximum'))} | "
                f"{values.get('at_or_above_threshold', 0)} |"
            )

    lines.extend(
        [
            "",
            "## Largest v2 rank changes",
            "",
            "### Promotions",
            "",
            *_candidate_markdown_rows(summary.get("largest_v2_promotions", [])),
            "",
            "### Demotions",
            "",
            *_candidate_markdown_rows(summary.get("largest_v2_demotions", [])),
        ]
    )
    if benchmark is not None and not benchmark.empty:
        lines.extend(
            [
                "",
                "## Benchmark details",
                "",
                "| Expected | Compound | Match | V2 prior | Legacy prior |",
                "|---|---|---|---:|---:|",
            ]
        )
        for row in benchmark.to_dict(orient="records"):
            match = (
                str(row.get("model_metabolite_name") or row.get("model_metabolite_id"))
                if row.get("found")
                else "not found"
            )
            lines.append(
                f"| {row.get('expected_tier', '')} | {row.get('benchmark_name', '')} | "
                f"{match} | {_format_number(row.get('source_prior_score'))} | "
                f"{_format_number(row.get('legacy_source_prior_score'))} |"
            )
    return "\n".join(lines).rstrip() + "\n"


def _normalize_name(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


def _primary_source_score_column(frame: pd.DataFrame) -> str:
    for column in ("source_selection_prior", "source_prior_score"):
        if column in frame.columns:
            return column
    raise ValueError("Ranking table has no source score column.")


def _score_distribution(
    values: pd.Series,
    *,
    threshold: float,
) -> dict[str, object]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    quantiles = numeric.quantile(_QUANTILES) if not numeric.empty else pd.Series()
    return {
        "count": int(len(numeric)),
        "mean": _finite_or_none(numeric.mean()),
        "at_or_above_threshold": int((numeric >= threshold).sum()),
        "quantiles": {
            f"p{int(round(quantile * 100)):02d}": _finite_or_none(
                quantiles.get(quantile)
            )
            for quantile in _QUANTILES
        },
    }


def _mapping_coverage(ranked: pd.DataFrame) -> dict[str, object]:
    confidence = pd.to_numeric(
        ranked.get("mapping_confidence", pd.Series(0.0, index=ranked.index)),
        errors="coerce",
    ).fillna(0.0)
    mapped = confidence > 0.0
    return {
        "mapped_candidates": int(mapped.sum()),
        "unmapped_candidates": int((~mapped).sum()),
        "mapped_fraction": float(mapped.mean()) if len(mapped) else 0.0,
    }


def _provider_candidate_coverage(ranked: pd.DataFrame) -> dict[str, int]:
    provider_columns = [
        column for column in ranked.columns if column.endswith("_providers")
    ]
    candidates_by_provider: dict[str, set[int]] = defaultdict(set)
    for column in provider_columns:
        for position, value in enumerate(ranked[column].array):
            for provider in str(value or "").split("|"):
                provider = provider.strip()
                if provider and provider.lower() != "nan":
                    candidates_by_provider[provider].add(position)
    return {
        provider: len(candidate_indices)
        for provider, candidate_indices in sorted(candidates_by_provider.items())
    }


def _axis_status_counts(ranked: pd.DataFrame) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    status_columns = [
        column
        for column in ranked.columns
        if column.startswith(("source_", "sink_")) and column.endswith("_status")
    ]
    for column in status_columns:
        counts[column] = {
            str(status): int(count)
            for status, count in ranked[column].fillna("missing").value_counts().items()
        }
    return counts


def _biological_class_diagnostics(
    ranked: pd.DataFrame,
    *,
    threshold: float,
) -> dict[str, dict[str, object]]:
    score_column = _primary_source_score_column(ranked)
    scores = pd.to_numeric(ranked[score_column], errors="coerce")
    undesired = _boolean_column(
        ranked,
        "is_chebi_undesired_exogenous",
    ) | _boolean_column(ranked, "is_inferred_undesired_exogenous")
    masks = {
        "undesired_exogenous": undesired,
        "drug_or_xenobiotic": _boolean_column(
            ranked,
            "is_drug_or_xenobiotic",
        ),
        "cofactor_or_carrier": _boolean_column(
            ranked,
            "is_cofactor_or_carrier",
        ),
        "importable_vitamin_precursor": _boolean_column(
            ranked,
            "is_importable_vitamin_precursor",
        ),
        "intracellular_nucleotide": _boolean_column(
            ranked,
            "is_intracellular_nucleotide",
        ),
        "protein_or_large_molecule": (
            _boolean_column(ranked, "is_protein_or_peptide")
            | _boolean_column(ranked, "is_large_molecule")
        ),
        "unmapped": pd.to_numeric(
            ranked.get(
                "mapping_confidence",
                pd.Series(0.0, index=ranked.index),
            ),
            errors="coerce",
        )
        .fillna(0.0)
        .eq(0.0),
        "gene_associated_transport": _boolean_column(
            ranked,
            "gene_associated_transport",
        ),
    }
    diagnostics: dict[str, dict[str, object]] = {}
    for class_name, mask in masks.items():
        selected = scores.loc[mask].dropna()
        diagnostics[class_name] = {
            "count": int(len(selected)),
            "median": _finite_or_none(selected.median()),
            "p90": _finite_or_none(selected.quantile(0.9)),
            "maximum": _finite_or_none(selected.max()),
            "at_or_above_threshold": int((selected >= threshold).sum()),
        }
    return diagnostics


def _boolean_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    return frame[column].map(_boolean_value).astype(bool)


def _boolean_value(value: object) -> bool:
    if value is None or (
        pd.api.types.is_scalar(value) and bool(pd.isna(value))
    ):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _top_candidate_records(ranked: pd.DataFrame, *, top_n: int) -> list[dict[str, object]]:
    score_column = _primary_source_score_column(ranked)
    top = ranked.sort_values(score_column, ascending=False).head(max(0, int(top_n)))
    return [_candidate_record(row) for row in top.to_dict(orient="records")]


def _rank_shift_records(
    ranked: pd.DataFrame,
    *,
    top_n: int,
    ascending: bool,
) -> list[dict[str, object]]:
    gain_column = "source_rank_gain_v2_vs_legacy"
    if gain_column not in ranked.columns:
        return []
    ordered = ranked.sort_values(gain_column, ascending=ascending).head(
        max(0, int(top_n))
    )
    return [_candidate_record(row) for row in ordered.to_dict(orient="records")]


def _candidate_record(row: Mapping[str, object]) -> dict[str, object]:
    fields = (
        "model_metabolite_id",
        "model_metabolite_name",
        "exchange_reaction_id",
        "source_prior_score",
        "source_probability",
        "source_evidence_confidence",
        "legacy_source_prior_score",
        "source_rank_v2",
        "source_rank_legacy",
        "source_rank_gain_v2_vs_legacy",
        "source_evidence_summary",
    )
    return {field: _plain_value(row.get(field)) for field in fields if field in row}


def _benchmark_summary(benchmark: pd.DataFrame) -> dict[str, object]:
    found = benchmark.loc[benchmark["found"].fillna(False)].copy()
    return {
        "total": int(len(benchmark)),
        "matched": int(len(found)),
        "v2_median_by_tier": _median_by_tier(found, "source_prior_score"),
        "legacy_median_by_tier": _median_by_tier(
            found,
            "legacy_source_prior_score",
        ),
        "v2_pairwise_accuracy": _tier_pairwise_accuracy(
            found,
            "source_prior_score",
        ),
        "legacy_pairwise_accuracy": _tier_pairwise_accuracy(
            found,
            "legacy_source_prior_score",
        ),
    }


def _median_by_tier(frame: pd.DataFrame, score_column: str) -> dict[str, float | None]:
    if score_column not in frame.columns:
        return {}
    medians = frame.groupby("expected_tier", observed=True)[score_column].median()
    return {
        tier: _finite_or_none(medians.get(tier))
        for tier in ("high", "medium", "low")
    }


def _tier_pairwise_accuracy(
    frame: pd.DataFrame,
    score_column: str,
) -> float | None:
    if score_column not in frame.columns:
        return None
    scores = {
        tier: pd.to_numeric(
            frame.loc[frame["expected_tier"].eq(tier), score_column],
            errors="coerce",
        ).dropna()
        for tier in ("high", "medium", "low")
    }
    correct = 0.0
    comparisons = 0
    for higher, lower in (("high", "medium"), ("high", "low"), ("medium", "low")):
        for high_score in scores[higher]:
            for low_score in scores[lower]:
                comparisons += 1
                correct += float(high_score > low_score)
                correct += 0.5 * float(high_score == low_score)
    return correct / comparisons if comparisons else None


def _candidate_markdown_rows(value: object) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return ["No comparison available."]
    rows = []
    for item in value[:10]:
        if not isinstance(item, Mapping):
            continue
        name = item.get("model_metabolite_name") or item.get("model_metabolite_id")
        rows.append(
            f"- {name}: v2={_format_number(item.get('source_prior_score'))}, "
            f"legacy={_format_number(item.get('legacy_source_prior_score'))}, "
            f"rank gain={item.get('source_rank_gain_v2_vs_legacy', 'NA')}"
        )
    return rows or ["No comparison available."]


def _plain_value(value: object) -> object:
    if value is None or (
        pd.api.types.is_scalar(value) and bool(pd.isna(value))
    ):
        return None
    if isinstance(value, bool | str | int):
        return value
    integer = _integer_or_none(value)
    if integer is not None and float(value) == integer:
        return integer
    finite = _finite_or_none(value)
    return finite if finite is not None else str(value)


def _integer_or_none(value: object) -> int | None:
    try:
        if value is None or pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _finite_or_none(value: object) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _format_number(value: object) -> str:
    numeric = _finite_or_none(value)
    return "NA" if numeric is None else f"{numeric:.4g}"
