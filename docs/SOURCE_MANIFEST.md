# Source Manifest

Snapshot origin: RYC commit `ee043e8cf19b`.

All paths in the first column are relative to the parent RYC repository. They
are copied to the same relative path under `prior_agent_handoff/` unless noted.

| Source | Purpose |
|---|---|
| `prior_agent_plan.md` | Authoritative architecture, schemas, provider roadmap, review policy, and implementation milestones. |
| `src/mediums/paths.py` | Bundle-relative `data`, `cache`, and `mediums` path contract. |
| `src/mediums/exchange_evidence.py` | Static GEM/HMDB/ChEBI extraction, identity mapping, context features, legacy ranking, and evidence-v2 integration. |
| `src/mediums/evidence_claims.py` | Normalized claim schema and deterministic provider implementations, including HPA and UniProt transport support. |
| `src/mediums/evidence_scoring.py` | Evidence probability, confidence, conservative prior, and conflict-aware deterministic aggregation. |
| `src/mediums/evidence_analysis.py` | Ranking comparisons, benchmark summaries, and readable validation reports. |
| `src/mediums/context_registry.py` | Runtime context selection and conversion of ranked evidence into source/sink priors. |
| `src/mediums/prior_agent_inventory.py` | Complete Human-GEM occurrence inventory, canonical worklist, provenance, hashes, and work-queue fields. |
| `src/mediums/medium.py` | Typed medium profile used when internal producibility is evaluated under an explicit context. |
| `src/mediums/apply.py` | Applies a medium profile while preserving COBRA exchange sign conventions. |
| `src/gem/exchange_registry.py` | Exchange candidate generation and artificial/pool/currency preprocessing used before evidence enrichment. |
| `src/forward/base.py` | Shared array validation used by the copied exchange-constraint component. |
| `src/forward/constraints.py` | Exchange discovery and medium-bound constraint representation. |
| `src/forward/io.py` | SBML loading, solver selection, and isolated solver helpers used by scripts and tests. |
| `src/forward/reaction_expansion.py` | Artificial objective/pool reaction classification used by the internal cofactor producibility check. |
| `scripts/build_exchange_evidence_registry.py` | Reproducible static evidence build entry point. |
| `scripts/rank_exchange_metabolites.py` | Context ranking and benchmark-report entry point. |
| `scripts/build_prior_agent_inventory.py` | Agent inventory/worklist build entry point. |
| `tests/test_medium_exchange_evidence.py` | Static registry, HMDB, ChEBI, mapping, and ranking behavior. |
| `tests/test_medium_evidence_claims.py` | Provider contract, missingness, context, HPA, UniProt, and claim validation. |
| `tests/test_medium_evidence_scoring.py` | Evidence aggregation and uncertainty semantics. |
| `tests/test_medium_evidence_analysis.py` | Ranking QA and benchmark-report behavior. |
| `tests/test_medium_context_registry.py` | Context prior loading and policy behavior. |
| `tests/test_medium_prior_agent_inventory.py` | Full-GEM inventory and canonical worklist behavior on toy fixtures. |
| `tests/test_gem_exchange_registry.py` | Exchange candidate and preprocessing behavior. |
| `tests/test_reaction_expansion.py` | Artificial objective and biological-reaction classification behavior. |
| `mediums/human-gem/exchange_evidence/human_gem_exchange_blacklist.tsv` | Human-reviewable scoring policy and compound exclusions; configuration rather than database content. |

The three package `__init__.py` files, `README.md`, `INTEGRATION_GUIDE.md`,
`pyproject.toml`, `requirements.txt`, `.gitignore`, and
`database_requirements.yaml` are handoff-specific files and were not copied
from the parent package.

## Deliberately Omitted

- `scripts/dashboard.py` and all viewer code: consumers of priors, not part of
  evidence collection or context integration.
- structural and LP/MILP medium-selection engines: downstream consumers of the
  source/sink prior.
- generated TSV/JSON/Parquet outputs: reproducible build products.
- `data/`, `cache/`, and result directories: external or generated artifacts.
- original package initializers: they import unrelated modules absent from this
  handoff.
