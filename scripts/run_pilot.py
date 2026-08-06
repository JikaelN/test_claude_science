#!/usr/bin/env python
"""Run the deterministic providers over the pilot cohort and score the claims.

Deterministic-first (plan section 9 / field spec ``llm_policy``): every provider
here reads from the pre-populated response cache; the literature agent is invoked
separately and only for axes these leave unresolved. Writing to the append-only
claim store and projecting onto the vendored evidence-v2 scorer are the two
integration points with the existing RYC stack.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mediums.evidence_claims import EvidenceContext  # noqa: E402
from prior_agent.claim_schema import claims_to_frame  # noqa: E402
from prior_agent.claim_store import ClaimStore  # noqa: E402
from prior_agent.providers.base import MetaboliteTask, ResponseCache  # noqa: E402
from prior_agent.providers.chemistry import (  # noqa: E402
    IdentityProvider, MolecularPropertyProvider, RoleSafetyProvider,
)
from prior_agent.providers.hmdb import HMDBProvider  # noqa: E402
from prior_agent.providers.physiology import (  # noqa: E402
    GEMTransportProvider, RheaTransportProvider, ExpressionProvider,
)
from prior_agent.providers.metabolomics_workbench import MetabolomicsWorkbenchProvider  # noqa: E402


def build_providers(cache: ResponseCache):
    return [
        IdentityProvider(cache),
        MolecularPropertyProvider(cache),
        RoleSafetyProvider(cache),
        HMDBProvider(cache),
        GEMTransportProvider(cache),
        RheaTransportProvider(cache),
        ExpressionProvider(cache),
        MetabolomicsWorkbenchProvider(cache),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", default=str(ROOT / "config/pilot_cohort.tsv"))
    parser.add_argument("--cache", default=str(ROOT / "registry/cache"))
    parser.add_argument("--registry", default=str(ROOT / "registry"))
    parser.add_argument("--static-evidence", default=str(
        ROOT / "mediums/human-gem/exchange_evidence/human_gem_exchange_evidence_static.tsv"))
    parser.add_argument("--organ", default="blood")
    parser.add_argument("--state", default="healthy")
    args = parser.parse_args(argv)

    cache = ResponseCache(args.cache)
    context = EvidenceContext(organ=args.organ, state=args.state)
    providers = build_providers(cache)
    store = ClaimStore(args.registry)

    rows = list(csv.DictReader(open(args.cohort), delimiter="\t"))
    all_claims = []
    per_provider: dict[str, int] = {}
    for row in rows:
        task = MetaboliteTask.from_worklist_row(row)
        for provider in providers:
            claims = provider.collect(task, context=context)
            all_claims.extend(claims)
            per_provider[provider.name] = per_provider.get(provider.name, 0) + len(claims)

    frame = claims_to_frame(all_claims)

    # The vendored scorer keys on (model_metabolite_id, exchange_reaction_id).
    # The static evidence is the authority on that pairing, so stamp each claim's
    # exchange id from it before storing — a deterministic join, not a guess.
    import pandas as pd
    static_path = Path(args.static_evidence)
    static = pd.read_csv(static_path, sep="\t", dtype=str, keep_default_na=False, low_memory=False)
    ex_map = (static.drop_duplicates("model_metabolite_id")
                     .set_index("model_metabolite_id")["exchange_reaction_id"].to_dict())
    filled = frame["model_metabolite_id"].map(ex_map).fillna("")
    frame["exchange_reaction_id"] = frame["exchange_reaction_id"].where(
        frame["exchange_reaction_id"].astype(str).str.strip() != "", filled)

    report = store.write_claims(frame)
    queue = store.queue_for_review()

    # Score through the vendored evidence-v2 aggregator (Milestone 1 integration).
    from mediums.evidence_scoring import score_exchange_evidence_claims
    scored = score_exchange_evidence_claims(static, store.evidence_v2_frame())
    scored_path = Path(args.registry) / "processed" / "scored_evidence_v2.parquet"
    scored.to_parquet(scored_path, index=False)

    print(f"[pilot] cohort={len(rows)} compounds, context={args.organ}/{args.state}")
    print(f"[pilot] claims emitted={len(frame)}  stored_total={report['claims_total']}")
    print(f"[pilot] validation problems={report['validation_problems']}")
    print(f"[pilot] review queue={len(queue)}")
    print(f"[pilot] scored rows={len(scored)} -> {scored_path.name}")
    for name, count in sorted(per_provider.items(), key=lambda kv: -kv[1]):
        print(f"    {name:26s} {count:>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
