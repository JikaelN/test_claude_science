#!/usr/bin/env python
"""Build Human-GEM metabolite inventories for agent evidence curation."""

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
from mediums.prior_agent_inventory import (  # noqa: E402
    build_prior_agent_inventory,
    build_prior_agent_worklist,
    write_prior_agent_inventory,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export every GEM metabolite occurrence and a compartment-collapsed "
            "worklist for agent-assisted prior evidence collection."
        )
    )
    parser.add_argument("--gem", default="data/Human-GEM.xml")
    parser.add_argument("--metabolite-table", default="data/metabolites.tsv")
    parser.add_argument(
        "--static-evidence",
        default=(
            "mediums/human-gem/exchange_evidence/"
            "human_gem_exchange_evidence_static.tsv"
        ),
        help="Existing static evidence TSV to link, without recomputing it.",
    )
    parser.add_argument(
        "--output-dir",
        default="mediums/human-gem/exchange_evidence",
    )
    parser.add_argument("--prefix", default="human_gem")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    print(f"[prior-agent inventory] loading GEM: {args.gem}", flush=True)
    model = load_model(args.gem)
    print(
        "[prior-agent inventory] loaded: "
        f"model={model.id}, metabolites={len(model.metabolites)}, "
        f"reactions={len(model.reactions)}, genes={len(model.genes)}",
        flush=True,
    )
    inventory = build_prior_agent_inventory(
        model,
        metabolite_table=args.metabolite_table or None,
        static_evidence=args.static_evidence or None,
    )
    worklist = build_prior_agent_worklist(inventory)
    paths = write_prior_agent_inventory(
        inventory,
        worklist,
        args.output_dir,
        prefix=args.prefix,
        input_paths={
            "gem": args.gem,
            "metabolite_table": args.metabolite_table or None,
            "static_evidence": args.static_evidence or None,
        },
    )
    for label, path in paths.items():
        print(f"[prior-agent inventory] wrote {label}: {path}", flush=True)
    print(
        "[prior-agent inventory] complete: "
        f"occurrences={len(inventory)}, canonical={len(worklist)}, "
        f"elapsed={time.perf_counter() - started:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
