# prior_agent_registry

A context-aware, agent-assisted evidence registry for Human-GEM metabolite
priors. Given a Human-GEM metabolite and a biological context (organ, fluid,
health state), it gathers normalised evidence — presence in a fluid, normal
concentration, exogenous type, disease modulation, molecular size, transporters
and their tissue expression, model representation — each with component-wise
confidence and full provenance, then scores it through the existing evidence-v2
prior.

The design principle (and the answer to "how do you see this?") is in
[`ARCHITECTURE.md`](ARCHITECTURE.md). The plan it implements is
[`docs/prior_agent_plan.md`](docs/prior_agent_plan.md).

## Status

Milestone-1 pilot complete: 8 deterministic providers + a literature agent, run
over a 60-compound Section-17 cohort (6,519 claims), scored through the vendored
evidence-v2 aggregator. See [`docs/pilot_report.md`](docs/pilot_report.md) and
[`docs/PILOT_FINDINGS.md`](docs/PILOT_FINDINGS.md).

## Layout

```
config/
  fields.yaml               # field spec: 10 fields; 19 providers in the registry
                            #   (18 wired into field chains + llm_knowledge)
  pilot_cohort.tsv          # the 60-compound Section-17 cohort
src/
  mediums/ gem/ forward/    # vendored RYC core (imports unchanged)
  prior_agent/
    claim_schema.py         # rich 74-column claim + evidence-v2 projection
    claim_store.py          # append-only parquet store + normalised tables
    providers/              # chemistry, hmdb, physiology, literature, MW
    fetch/                  # network/MCP fetch layer (populates the cache)
scripts/
  build_prior_agent_inventory.py     # GEM occurrence inventory + worklist
  build_exchange_evidence_registry.py# static HMDB/GEM evidence
  run_pilot.py              # run providers → claim store → evidence-v2 score
tests/                      # 109 tests (vendored + provider semantics + corpus)
metadata/snapshot_manifest.json      # pinned source hashes
docs/                       # plan, integration guide, reports
```

## Setup

Python ≥ 3.11.

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q          # 109 tests, offline
```

`requirements.lock.txt` pins the exact versions the pilot was built with.

## Data (not in git)

Large or licensed inputs are gitignored and reproduced from
`metadata/snapshot_manifest.json`:

- **Human-GEM v2.0.0** (commit `635f533152dc`) — fetchable from the manifest.
- **HMDB 5.0 full metabolome** — user-supplied under HMDB terms; place at
  `data/metabolites/hmdb_metabolites/hmdb_metabolites.xml`. Not redistributable,
  so not in this repository.

See [`docs/database_requirements.yaml`](docs/database_requirements.yaml) for
every path, source URL, and required column.

## Reproduce the pilot

```bash
# 1. inventory + static evidence (needs the pinned Human-GEM and HMDB in data/)
python scripts/build_prior_agent_inventory.py --static-evidence ""
python scripts/build_exchange_evidence_registry.py

# 2. populate the provider cache (network/MCP; see src/prior_agent/fetch/)
#    then run the pilot
python scripts/run_pilot.py --organ blood --state healthy
```

Outputs land in `registry/processed/` (claim store, evidence-v2 scores) and
`registry/review/` (the review queue). Rebuilding from the pinned cache and
manifest reproduces the same claims.

## Reachable providers

Verified reachable and used in the pilot: PubChem, ChEBI, Rhea, UniProt, Human
Protein Atlas, Metabolomics Workbench/RefMet, PubMed, Europe PMC, and the local
Human-GEM and HMDB snapshots. Each provider returns a defined missingness state
rather than raising, so an unavailable source widens uncertainty instead of
creating a false negative.

## The field specification

`config/fields.yaml` is the contract. Each field declares its question, evidence
axis, ordered provider chain, LLM policy (`never` / `gap_only`), closed answer
vocabulary, `absence_means` rule, confidence ceiling, and extraction prompt.
Adding an extractable characteristic is a YAML edit.

## License / provenance

Vendored RYC code retains its original terms. HMDB content is not redistributed.
Source snapshots are pinned by SHA-256 in `metadata/snapshot_manifest.json`.
