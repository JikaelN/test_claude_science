#!/usr/bin/env python
"""Build static HMDB/GEM evidence for exchange metabolites."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from forward.io import load_model  # noqa: E402
from mediums.evidence_analysis import (  # noqa: E402
    add_exchange_ranking_comparison_columns,
)
from mediums.exchange_evidence import (  # noqa: E402
    DEFAULT_CHEBI_JSON,
    DEFAULT_HMDB_XML,
    DEFAULT_HUMAN_GEM_METABOLITES_TABLE,
    EvidenceBuildConfig,
    EvidenceRankingContext,
    build_static_exchange_evidence,
    rank_exchange_evidence_v2,
    write_exchange_evidence_outputs,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract static external evidence for preprocessed GEM exchange "
            "candidates and write a default healthy-blood ranking."
        )
    )
    parser.add_argument("--gem", default="data/Human-GEM.xml", help="Path to the SBML GEM.")
    parser.add_argument(
        "--hmdb-xml",
        default=str(DEFAULT_HMDB_XML),
        help=(
            "HMDB XML export used for identifier mapping and context evidence. "
            "Defaults to the full HMDB export when available."
        ),
    )
    parser.add_argument(
        "--metabolite-table",
        default=str(DEFAULT_HUMAN_GEM_METABOLITES_TABLE),
        help="Human-GEM metabolite identifier TSV.",
    )
    parser.add_argument(
        "--chebi-json",
        default=str(DEFAULT_CHEBI_JSON) if DEFAULT_CHEBI_JSON.exists() else "",
        help=(
            "Optional local ChEBI OWL/JSON export used to add ontology-derived "
            "role flags. Leave empty to skip ChEBI enrichment."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="mediums/human-gem/exchange_evidence",
        help="Directory for static/ranked exchange evidence TSV files.",
    )
    parser.add_argument(
        "--prefix",
        default="human_gem",
        help="Output filename prefix.",
    )
    parser.add_argument(
        "--organ",
        default="blood",
        help="Context organ/fluid used for the companion ranking.",
    )
    parser.add_argument(
        "--state",
        default="healthy",
        choices=["healthy", "sick", "cancerous"],
        help="Context state used for the companion ranking.",
    )
    parser.add_argument(
        "--no-evidence-added-candidates",
        action="store_true",
        help=(
            "Do not add diagnostic evidence_added_exchange_candidate rows for "
            "fluid-observed GEM metabolites without native exchange candidates."
        ),
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    print(f"[exchange evidence] loading GEM: {args.gem}", flush=True)
    model = load_model(args.gem)
    print(
        "[exchange evidence] loaded: "
        f"model={model.id}, reactions={len(model.reactions)}, metabolites={len(model.metabolites)}",
        flush=True,
    )
    static = build_static_exchange_evidence(
        model,
        config=EvidenceBuildConfig(
            hmdb_xml_path=Path(args.hmdb_xml),
            metabolite_table_path=Path(args.metabolite_table) if args.metabolite_table else None,
            chebi_json_path=Path(args.chebi_json) if args.chebi_json else None,
            include_evidence_added_exchange_candidates=not args.no_evidence_added_candidates,
        ),
        progress_callback=lambda message: print(f"[exchange evidence] {message}", flush=True),
    )
    ranked = rank_exchange_evidence_v2(
        static,
        context=EvidenceRankingContext(organ=args.organ, state=args.state),
        include_legacy=True,
    )
    ranked = add_exchange_ranking_comparison_columns(ranked)
    paths = write_exchange_evidence_outputs(
        static,
        ranked,
        args.output_dir,
        prefix=args.prefix,
        ranked_filename=f"{args.prefix}_{args.state}_{args.organ}_ranked.tsv",
    )
    for label, path in paths.items():
        print(f"[exchange evidence] wrote {label}: {path}", flush=True)
    print(
        "[exchange evidence] done: "
        f"rows={len(static)}, elapsed={time.perf_counter() - started:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
