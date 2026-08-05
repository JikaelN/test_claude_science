#!/usr/bin/env python
"""Rank exchange metabolites for a user-selected context."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mediums.exchange_evidence import (  # noqa: E402
    DEFAULT_CHEBI_JSON,
    EvidenceRankingContext,
    enrich_static_evidence_with_chebi,
    rank_exchange_evidence,
    rank_exchange_evidence_v2,
)
from mediums.evidence_analysis import (  # noqa: E402
    add_exchange_ranking_comparison_columns,
    healthy_blood_benchmark_table,
    render_exchange_ranking_markdown,
    summarize_exchange_ranking,
)


SCORE_METHODS = ("compare", "evidence_v2", "legacy")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Apply context-dependent source/sink prior scoring to a static "
            "exchange evidence table."
        )
    )
    parser.add_argument(
        "--evidence",
        default=str(
            ROOT
            / "mediums/human-gem/exchange_evidence/"
            "human_gem_exchange_evidence_static.tsv"
        ),
        help="Static exchange evidence TSV produced by build_exchange_evidence_registry.py.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Ranked output TSV. Defaults beside the input file.",
    )
    parser.add_argument(
        "--score-method",
        default="compare",
        choices=SCORE_METHODS,
        help=(
            "Scoring model. 'compare' emits evidence-v2 with legacy scores and "
            "rank shifts; evidence_v2 omits legacy columns."
        ),
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Machine-readable validation summary. Defaults beside the ranked output.",
    )
    parser.add_argument(
        "--summary-markdown",
        default=None,
        help="Readable validation report. Defaults beside the ranked output.",
    )
    parser.add_argument(
        "--benchmark-output",
        default=None,
        help="Healthy-blood benchmark TSV. Defaults beside the ranked output for blood.",
    )
    parser.add_argument(
        "--selection-threshold",
        type=float,
        default=0.01,
        help="Prior threshold reported in diagnostics; it does not filter output rows.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of top and rank-shifted candidates retained in the summary.",
    )
    parser.add_argument(
        "--chebi-json",
        default="",
        help=(
            "Optional local ChEBI OWL/JSON export. When provided, the static "
            "table is enriched in memory before ranking. Use "
            f"{DEFAULT_CHEBI_JSON} for the default local download."
        ),
    )
    parser.add_argument(
        "--organ",
        default="blood",
        help="Organ/fluid context. Blood matches blood, serum, and plasma evidence.",
    )
    parser.add_argument(
        "--state",
        default="healthy",
        choices=["healthy", "sick", "cancerous"],
        help="Healthy uses normal concentrations; sick/cancerous can use abnormal/disease evidence.",
    )
    args = parser.parse_args(argv)

    evidence_path = Path(args.evidence)
    static = pd.read_csv(evidence_path, sep="\t")
    if args.chebi_json:
        static = enrich_static_evidence_with_chebi(
            static,
            chebi_json_path=Path(args.chebi_json),
            progress_callback=lambda message: print(f"[exchange ranking] {message}", flush=True),
        )
    context = EvidenceRankingContext(organ=args.organ, state=args.state)
    if args.score_method == "legacy":
        ranked = rank_exchange_evidence(static, context=context)
    else:
        ranked = rank_exchange_evidence_v2(
            static,
            context=context,
            include_legacy=args.score_method == "compare",
        )
    ranked = add_exchange_ranking_comparison_columns(ranked)
    output = (
        Path(args.output)
        if args.output
        else evidence_path.with_name(
            evidence_path.name.replace(
                "_static.tsv",
                f"_{args.state}_{args.organ}_{args.score_method}_ranked.tsv",
            )
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(output, sep="\t", index=False)

    benchmark = (
        healthy_blood_benchmark_table(ranked)
        if args.organ.strip().lower() == "blood"
        else None
    )
    summary = summarize_exchange_ranking(
        ranked,
        organ=args.organ,
        state=args.state,
        method=args.score_method,
        threshold=args.selection_threshold,
        top_n=args.top_n,
        benchmark=benchmark,
    )
    summary_json = (
        Path(args.summary_json)
        if args.summary_json
        else output.with_name(f"{output.stem}_summary.json")
    )
    summary_markdown = (
        Path(args.summary_markdown)
        if args.summary_markdown
        else output.with_name(f"{output.stem}_summary.md")
    )
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_markdown.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary_markdown.write_text(
        render_exchange_ranking_markdown(summary, benchmark=benchmark),
        encoding="utf-8",
    )
    benchmark_output = None
    if benchmark is not None:
        benchmark_output = (
            Path(args.benchmark_output)
            if args.benchmark_output
            else output.with_name(f"{output.stem}_benchmark.tsv")
        )
        benchmark_output.parent.mkdir(parents=True, exist_ok=True)
        benchmark.to_csv(benchmark_output, sep="\t", index=False)
    print(
        "[exchange ranking] "
        f"rows={len(ranked)}, method={args.score_method}, organ={args.organ}, "
        f"state={args.state}, output={output}, summary={summary_markdown}"
        + (f", benchmark={benchmark_output}" if benchmark_output is not None else ""),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
