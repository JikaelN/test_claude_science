# Context Integration Guide

## Data Flow

The independent work should extend one existing path instead of creating a
parallel prior implementation:

```text
Human-GEM + identifier tables
  -> exchange_registry.build_exchange_metabolite_registry()
  -> exchange_evidence.build_static_exchange_evidence()
  -> evidence_claims providers
  -> evidence_scoring.score_exchange_evidence_claims()
  -> exchange_evidence.rank_exchange_evidence_v2()
  -> context_registry.merge_context_exchange_priors()
  -> downstream medium-selection code
```

The agent belongs between static evidence and deterministic scoring. It should
emit normalized evidence claims; it must not open exchanges or directly write a
final prior.

## Context Contract

The currently supported runtime context is:

- `organ`: normalized free text, with blood/serum/plasma aliases;
- `state`: exactly `healthy`, `sick`, or `cancerous`.

`EvidenceContext` in `evidence_claims.py` is the provider-facing form.
`EvidenceRankingContext` in `exchange_evidence.py` is the ranking-facing form.
The agent plan extends this to stable organ, fluid, tissue, cell-type, disease,
population, and treatment identifiers without breaking these two fields.

## Provider Contract

A provider implements `ExchangeEvidenceClaimProvider.collect_claims()` and
returns the columns in `EVIDENCE_CLAIM_COLUMNS`. Missingness is semantic:

- `not_queried`: provider or snapshot unavailable;
- `unmapped`: candidate identity or gene could not be resolved;
- `not_found`: the resolved entity was searched but no record matched;
- `not_applicable`: the provider cannot answer this context;
- `observed_positive` or `observed_negative`: explicit evidence exists;
- `failed`: a provider request or parser failed.

These states must never be collapsed into a zero score before deterministic
aggregation. Evidence strength and confidence are separate fields.

## Consumer Contract

`merge_context_exchange_priors()` loads the static snapshot, overlays current
GEM preprocessing, optionally checks internal cofactor producibility, ranks for
the selected context, and joins results to the live exchange registry using:

- `exchange_reaction_id`; and
- `model_metabolite_id` to live `metabolite_id`.

Important downstream columns include:

- `source_prior_score` and `sink_prior_score`;
- `source_probability` and `sink_probability`;
- `source_evidence_confidence` and `sink_evidence_confidence`;
- `source_selection_prior` and `sink_selection_prior`;
- per-axis probability/status columns;
- source/sink evidence summaries; and
- safety, transport, role, representation, and internal-producibility fields.

The `*_prior_score` fields remain compatibility aliases for existing consumers.
New work should preserve probability, confidence, and conservative selection
prior separately so uncertainty is not hidden inside one scalar.

## Blacklist Policy

`merge_exchange_blacklist()` overlays the included editable TSV after evidence
ranking. A blacklist row is a policy decision, not a database observation. It
must retain a human-readable reason, active flag, and explicit multiplier. Agent
evidence may propose a review item but must not silently activate a blacklist.

## Files Outside This Bundle

The dashboard and medium-selection engines consume the columns above but are
intentionally omitted: the plan defines evidence gathering as independent from
opening exchanges. Their stable boundary is the enriched exchange-registry
table returned by `merge_context_exchange_priors()`.
