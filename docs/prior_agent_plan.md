# Agent-Based Metabolite Prior Registry Plan

## 1. Objective

Build a reproducible, context-aware evidence registry that estimates whether a
Human-GEM metabolite is a biologically plausible source or sink for a specified
human context.

The context must be explicit. At minimum it contains:

- species;
- organ or tissue;
- biological fluid or extracellular compartment;
- health state: healthy, sick, or cancerous;
- disease name and subtype when applicable;
- optional population qualifiers such as age, sex, fasting state, treatment,
  and disease stage.

The registry should answer questions such as:

- Is this exact chemical entity measured in healthy human plasma?
- Is the detected form the same stereoisomer, conjugate, salt, or lipid species
  represented in the GEM?
- Can cells in the selected organ import it, and what supports that claim?
- Is it a nutrient, endogenous circulating metabolite, drug, toxin, pollutant,
  biomarker, or intracellular cofactor?
- Does its availability change in a specific disease or cancer?
- Is absence of evidence a true negative or simply missing information?
- Which sources support each conclusion, how context-specific are they, and how
  uncertain is the conclusion?

The agent gathers and normalizes evidence. It does **not** directly decide the
medium, open exchanges, or write the final prior score. A deterministic scoring
layer consumes reviewed evidence claims afterward.

## 2. Non-Goals and Safety Boundaries

- Do not let an LLM overwrite GEM facts, database identifiers, or downloaded
  source records.
- Do not treat a missing database match as evidence that a metabolite is absent.
- Do not treat detection in blood as proof of cellular uptake.
- Do not treat transporter expression as proof of transport for this substrate.
- Do not merge parent compounds, stereoisomers, conjugates, salts, or lipid
  pools without an explicit identity relation and confidence.
- Do not transfer animal, cell-line, pharmacological, or disease evidence into
  healthy human physiology without an explicit, penalized inference.
- Do not allow an uncited LLM assertion to create a hard blacklist entry or a
  high-confidence nutrient prior.
- Do not use publisher full text outside its access and reuse conditions.

## 3. Existing Code and Data to Reuse

The agent registry should extend the current implementation instead of creating
a second scoring stack.

Current reusable components:

- `src/mediums/exchange_evidence.py`: static Human-GEM, HMDB, and ChEBI
  enrichment.
- `src/mediums/evidence_claims.py`: normalized provider interface and evidence
  claim schema.
- `src/mediums/evidence_scoring.py`: separate evidence probability,
  confidence, and conservative selection prior.
- `src/mediums/context_registry.py`: context-specific prior loading.
- `src/gem/exchange_registry.py`: exchange, transport, pool, currency, and
  artificial-reaction preprocessing.
- `mediums/human-gem/exchange_evidence/human_gem_exchange_evidence_static.tsv`:
  the current static evidence snapshot.
- The local HGNC, UniProt, HPA, Human-GEM, HMDB, ChEBI, pathway, and identifier
  mapping resources already used elsewhere in the repository.

The current evidence axes are:

1. `identity`
2. `extracellular_availability`
3. `cell_entry`
4. `source_role`
5. `model_representation`
6. `safety`

The agent layer should emit compatible normalized claims for these axes first.
A later evidence-v3 scorer may add explicit concentration, endogenous
producibility, directionality, and context-modulation axes.

## 4. Human-GEM Agent Intake Inventory

The repository now contains two generated intake files:

- `mediums/human-gem/exchange_evidence/human_gem_prior_agent_metabolite_inventory.tsv`
  contains one row for every compartment-specific Human-GEM metabolite.
- `mediums/human-gem/exchange_evidence/human_gem_prior_agent_worklist.tsv`
  contains one agent task per canonical Human-GEM base metabolite and links all
  compartment occurrences.

Current inventory coverage:

- 8,461 compartment-specific model metabolites;
- 4,165 canonical Human-GEM base metabolites;
- 1,660 canonical metabolites with native exchange reactions;
- 2,027 associated with at least one cross-compartment transport reaction;
- 1,002 with gene-supported transport reactions;
- 1,950 already linked to the static exchange-evidence registry.

The files are regenerated without querying HMDB or ChEBI:

```bash
python scripts/build_prior_agent_inventory.py
```

The accompanying JSON summary records source paths, sizes, and SHA-256 hashes.
The occurrence table is authoritative for GEM facts. The canonical worklist is
the preferred unit of agent research so that compartment copies do not trigger
duplicate literature searches.

### 4.1 Existing inventory fields

| Field group | Fields | Agent use |
|---|---|---|
| Identity | `canonical_metabolite_key`, `base_metabolite_id`, `model_metabolite_id`, names, formula, charge, InChI, InChIKey, HMDB, ChEBI, KEGG, PubChem, LIPID MAPS, BiGG, VMH, MetaNetX | Resolve the exact chemical entity before collecting biological evidence. |
| Compartments | `compartment_id`, `compartment_name`, all model occurrences | Distinguish an extracellular candidate from an intracellular representation of the same entity. |
| GEM topology | reaction, producer, consumer, and boundary reaction IDs and counts | Establish model representation without inferring physiological availability. |
| Genes | associated genes and gene-supported reaction IDs | Connect reactions to the existing robust gene mapping. |
| Exchanges | exchange IDs and source/sink-capable bounds | Identify native model openings and their permitted directions. |
| Transport | transport reactions, exact-identity transports, GPRs, and transporter genes | Seed cell-entry evidence and tissue-expression queries. |
| Objective | objective reaction IDs | Flag possible artificial coupling to a model objective. |
| Existing evidence | current candidate type, mapping method, HMDB/ChEBI IDs, HMDB status/source/role and FooDB provenance, normal-blood record and numeric counts, HMDB transporter gene/UniProt associations, TCDB IDs, and static labels | Reuse existing claims, distinguish database transport from GEM transport, and identify quantitative/context gaps rather than rerunning all sources. |
| Work queue | review tier, priority, and status | Research native exchanges first while retaining every Human-GEM metabolite. |

Review tiers are ordering hints only: native exchange, same-identity transport,
other extracellular, other transport-associated, and internal. Internal
metabolites remain in scope because external evidence may justify a future
evidence-added exchange candidate.

## 5. Registry Storage Model

Use normalized tables rather than adding hundreds of mutable columns to one
wide TSV. Parquet is preferred for processed tables; JSONL is useful for raw
agent outputs and append-only audit logs.

Suggested layout:

```text
mediums/prior_agent/
  config/
    providers.yaml
    contexts.yaml
    evidence_policy.yaml
    confidence_calibration.yaml
  raw/
    <provider>/<version-or-access-date>/
  cache/
    http_cache.sqlite
    literature_cache.sqlite
    agent_cache.sqlite
  processed/
    metabolites.parquet
    gem_metabolite_occurrences.parquet
    contexts.parquet
    evidence_claims.parquet
    publications.parquet
    source_records.parquet
    identity_relations.parquet
    evidence_conflicts.parquet
    agent_runs.parquet
    context_priors.parquet
  review/
    unresolved_identity.tsv
    conflicting_claims.tsv
    high_impact_low_confidence.tsv
    agent_review_queue.tsv
  metadata/
    registry_manifest.json
    provider_versions.json
    build_report.json
```

Downloaded source records should be immutable and content-addressed. Rebuilding
processed tables from a fixed manifest must reproduce the same claims.

## 6. Core Schemas

### 6.1 Canonical metabolite table

| Field | Description and agent instruction |
|---|---|
| `metabolite_id_internal` | Stable registry identifier. Never use a display name as a primary key. |
| `canonical_metabolite_key` | Human-GEM base key linking compartment occurrences. |
| `preferred_name` | Best exact chemical name after identity resolution. |
| `synonyms` | Source-attributed synonyms used to construct searches. |
| `formula`, `formal_charge` | Identity checks, not sufficient identifiers by themselves. |
| `inchi`, `inchikey`, `smiles` | Structure identifiers with provider and version. Preserve stereochemistry. |
| `hmdb_ids`, `chebi_ids`, `pubchem_ids`, `kegg_ids`, `lipidmaps_ids`, `metanetx_ids`, `bigg_ids`, `vmh_ids` | External mappings. Store one-to-many mappings and ambiguity. |
| `chemical_form` | Free acid/base, ion, salt, conjugate, stereoisomer, isotope, lipid species, or unresolved pool. |
| `parent_metabolite_id` | Explicit relation to a parent chemical; never silently substitute the parent. |
| `identity_status` | `resolved_exact`, `resolved_parent`, `ambiguous`, `conflicting`, or `unmapped`. |
| `identity_confidence` | Confidence in exact identity, separate from biological evidence. |
| `identity_reason` | Concise explanation of the selected mapping and rejected alternatives. |

### 6.2 Context table

| Field | Description and agent instruction |
|---|---|
| `context_id` | Stable identifier used by every claim and score. |
| `species_taxid` | Default `9606`; evidence from other species must retain its own taxon. |
| `organ_id`, `organ_name` | Prefer Uberon or another stable anatomy identifier where available. |
| `tissue_id`, `tissue_name` | Optional finer anatomical level. |
| `fluid_id`, `fluid_name` | Plasma, serum, whole blood, interstitial fluid, CSF, bile, urine, and so on. |
| `cell_type_id`, `cell_type_name` | Optional Cell Ontology identity. |
| `state` | `healthy`, `sick`, or `cancerous`. |
| `disease_id`, `disease_name` | Prefer MONDO/DOID/EFO identifiers. Empty for healthy context. |
| `disease_subtype`, `stage`, `grade` | Preserve study specificity. |
| `treatment_status` | Untreated, treated, drug name, or unknown. |
| `population` | Age, sex, ancestry, fasting state, and other cohort qualifiers. |
| `context_parent_id` | Supports inheritance from plasma to blood or a disease subtype to an organ, with an explicit specificity penalty. |

### 6.3 Evidence claim table

Retain all current `EVIDENCE_CLAIM_COLUMNS` and add the fields below. One row is
one atomic assertion, not a summary of several papers.

| Field | Description and agent instruction |
|---|---|
| `claim_id` | Content-derived stable identifier. |
| `metabolite_id_internal` | Resolved exact entity. Do not emit a biological claim while identity remains ambiguous. |
| `model_metabolite_id`, `exchange_reaction_id` | Links back to current scoring and visualization. |
| `context_id` | Exact context to which the claim applies. |
| `direction` | `source`, `sink`, or `both`. |
| `evidence_axis` | Current axis or approved evidence-v3 axis. |
| `claim_type` | Controlled vocabulary listed in Section 7. |
| `status` | Current values: positive, negative, not found, unmapped, not queried, failed, or not applicable. |
| `polarity` | Supports, contradicts, unknown, or not applicable. |
| `strength` | Magnitude of support/contradiction in `[0,1]`; not confidence. |
| `confidence` | Combined evidence reliability in `[0,1]`. Keep its components below. |
| `identity_confidence` | Confidence that the source refers to the exact modeled chemical. |
| `source_quality` | Curated database or study-design quality. |
| `context_specificity` | Match to species, organ/fluid, health state, disease, and population. |
| `extraction_confidence` | Confidence that the structured value was correctly extracted. |
| `directness` | Direct measurement, curated assertion, mechanistic inference, model inference, or LLM hypothesis. |
| `species_taxid` | Species used by the evidence itself. |
| `biospecimen`, `organ`, `tissue`, `cell_type` | Evidence-side context, even when it differs from the requested context. |
| `disease_id`, `disease_name`, `disease_subtype` | Evidence-side disease context. |
| `study_design` | Cohort, case-control, intervention, tracer, in vitro transport, animal, review, or database curation. |
| `sample_count` | Number of independent biological samples when reported. |
| `measurement_method` | LC-MS, GC-MS, NMR, immunoassay, tracer, transport assay, and so on. |
| `measured_value`, `value_unit`, `reference_low`, `reference_high` | Quantitative result in source units. Do not silently convert units. |
| `normalized_value`, `normalized_unit`, `normalization_method` | Optional deterministic unit conversion with provenance. |
| `detection_frequency` | Fraction detected, if available. Detection in one study is not universal availability. |
| `effect_direction`, `effect_size`, `effect_uncertainty`, `p_value` | Disease or treatment contrast. |
| `chemical_form_reported` | Exact analyte name/form used by the source. |
| `transport_mode` | Carrier-mediated, passive, channel, vesicular, unknown. |
| `transport_gene_ids`, `transport_protein_ids` | Mapped transport support. |
| `membrane_side`, `transport_direction` | Localization and direction when known. |
| `source_provider`, `provider_version` | Stable provider name and release. Existing `provider` can alias this initially. |
| `source_record_id`, `source_url` | Exact database or publication record. |
| `pmid`, `pmcid`, `doi` | Publication identifiers when applicable. |
| `citation` | Human-readable citation. |
| `supporting_text` | Short, legally permissible excerpt or structured source field supporting the claim. |
| `source_locator` | Table, figure, section, page, XML path, or JSON path. |
| `source_record_hash` | Hash of the retrieved source payload. |
| `retrieved_at`, `accessed_at` | Retrieval timestamps. |
| `extraction_method` | `deterministic_parser`, `llm_structured_extraction`, `manual`, or `llm_knowledge`. |
| `agent_model`, `agent_prompt_version`, `agent_run_id` | Full extraction provenance. |
| `independence_group_id` | Groups duplicated claims copied across databases or derived from one publication. |
| `review_status`, `reviewer`, `reviewed_at` | Pending, accepted, rejected, or needs adjudication. |
| `reason` | Concise interpretation with no unsupported facts. |

### 6.4 Publication and source-record table

Store each retrieved record once and link claims to it.

Required fields include provider, provider version, record ID, PMID/PMCID/DOI,
title, abstract, publication type, journal, year, authors, open-access status,
retraction/correction status, species, study context, URL, retrieval timestamp,
payload hash, local cache path, and license/reuse notes.

### 6.5 Agent-run table

Record `agent_run_id`, task ID, input metabolite/context, tool calls, query
strings, retrieved record IDs, model name/version, prompt hash, code commit,
start/end time, token/cost accounting when available, validation result,
failure reason, and output claim IDs.

This table makes a claim reproducible even if a hosted LLM later changes.

## 7. Controlled Claim Types

Initial claim types should include:

- exact external identifier mapping;
- parent/derivative identity relation;
- healthy-fluid presence or explicit non-detection;
- tissue or interstitial-fluid presence;
- quantitative normal concentration;
- disease-associated concentration or detection change;
- dietary occurrence and oral exposure;
- endogenous synthesis or degradation;
- essential nutrient or vitamin role;
- intracellular cofactor, prosthetic group, or currency role;
- direct cellular uptake;
- direct secretion or excretion;
- transporter substrate relationship;
- transporter tissue/cell expression;
- passive permeability;
- native GEM exchange representation;
- GEM transport-path representation;
- internal producibility;
- drug or pharmaceutical role;
- toxin, pollutant, pesticide, carcinogen, or other undesirable exposure;
- physiological versus pharmacological concentration;
- artificial pool/gateway representation;
- evidence of an unresolved or contradictory identity.

## 8. Evidence Providers and How to Use Them

### 8.1 Tier 0: local deterministic sources

1. **Human-GEM and local Human-GEM annotation tables**
   - Extract exact model IDs, compartments, reaction associations, bounds,
     exchanges, transport reactions, GPRs, TCDB annotations, and objective use.
   - These are authoritative for model representation, not physiology.

2. **Current static exchange-evidence registry**
   - Import existing HMDB, ChEBI, transport, mapping, safety, role, pool, and
     producibility fields as normalized claims.
   - Preserve their current provider/version and mapping confidence.

3. **Local gene and pathway registry**
   - Resolve Human-GEM gene IDs through HGNC, Ensembl, and UniProt.
   - Use pathway and GO annotations to interpret transport or metabolism, but
     do not convert pathway membership into transport evidence.

### 8.2 Tier 1: structured chemical and physiological sources

1. **HMDB local XML**
   - Use exact HMDB ID, InChIKey, and validated synonym mapping.
   - Extract biospecimen, tissue and cellular locations, normal/abnormal
     concentrations, disease links, pathways, taxonomy, and reported roles.
   - Keep each concentration record as a claim with biospecimen and unit.
   - Snapshot the HMDB release and obey its redistribution terms.
   - Official downloads: https://www.hmdb.ca/downloads

2. **ChEBI local release or web service**
   - Use ontology ancestry and roles for nutrient, vitamin, cofactor, drug,
     toxin, pesticide, pollutant, and chemical-class evidence.
   - Keep ontology-derived evidence separate from name-based inference.
   - Snapshot monthly releases from https://www.ebi.ac.uk/chebi/downloads/

3. **PubChem PUG REST or bulk files**
   - Resolve identity and synonyms using CID, InChIKey, and structure.
   - Extract molecular properties and source-attributed classifications.
   - PubChem aggregates sources, so retain the original depositor/source when
     using safety or biological-role assertions.
   - Respect the documented request limit and prefer bulk access for the full
     worklist: https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest

4. **LIPID MAPS**
   - Resolve exact lipid species, class, shorthand, and parent relationships.
   - Do not promote a lipid class or pool measurement to every molecular
     species without explicit resolution.

5. **Metabolomics Workbench and RefMet**
   - Use RefMet to standardize study analyte names.
   - Query studies by human species, sample source, disease, KEGG ID, or RefMet
     name; retain study and analysis IDs.
   - Extract study design, sample source, disease, named metabolites, and
     quantitative tables where available.
   - Official REST documentation:
     https://www.metabolomicsworkbench.org/tools/mw_rest.php

6. **MetaboLights and BioSamples**
   - Search public human metabolomics studies by organ, fluid, disease, and
     analyte identity.
   - Use BioSamples metadata to normalize specimen and disease context.
   - Store study and assay identifiers and distinguish targeted identification
     from untargeted feature annotation.

### 8.3 Tier 2: transport, tissue, disease, and safety sources

1. **UniProtKB REST and local human snapshot**
   - Confirm transporter function, subcellular localization, catalytic role,
     substrate comments, and reviewed status.
   - Use exact protein and gene mappings; generic `transporter activity` is not
     proof for a specific metabolite.
   - Official API: https://www.uniprot.org/help/api/queries

2. **Human Protein Atlas and GTEx-derived tissue expression**
   - Quantify whether mapped transporter genes/proteins are expressed in the
     selected organ, tissue, cell type, or cancer.
   - Expression modifies confidence in an already supported transporter; it
     does not establish the substrate relationship by itself.
   - Use versioned bulk downloads:
     https://www.proteinatlas.org/about/download

3. **TCDB, Reactome, Rhea, GO, and curated transporter literature**
   - Use TCDB or curated protein annotations for mechanism and substrate class.
   - Use Rhea and reaction databases for chemical direction and exact
     participants.
   - Use Reactome/GO only as supporting functional context.

4. **ChEMBL, DrugCentral, IUPHAR/BPS Guide to Pharmacology**
   - Identify pharmaceuticals, administered metabolites, targets, and
     pharmacological-only exposure.
   - Preserve licensing and distinguish an endogenous metabolite used as a drug
     from a purely exogenous drug.

5. **EPA CompTox and CTD**
   - Add pollutant, toxicant, exposure, carcinogenicity, and disease-context
     evidence.
   - A detected xenobiotic can be present in blood while remaining an
     undesirable nutrient source; availability and safety are separate axes.

6. **Food and exposure resources**
   - FooDB, USDA food-composition resources, Exposome-Explorer, or equivalent
     sources can support dietary exposure.
   - Treat these as optional providers until access and redistribution terms
     are recorded in `providers.yaml`.

### 8.4 Tier 3: publications

1. **PubMed through NCBI E-utilities**
   - Search and retrieve citation/abstract metadata with rate limiting, an API
     key when configured, retries, and a local cache.
   - Official API documentation: https://www.ncbi.nlm.nih.gov/home/develop/api/

2. **Europe PMC REST**
   - Use for broader publication search, citations, annotations, and available
     open-access full text.
   - Official service: https://dev.europepmc.org/RestfulWebService

3. **PubMed Central open-access full text**
   - Prefer structured XML when available. Store section/table locators and
     avoid retaining copyrighted full text unnecessarily.

4. **Crossref and publisher pages**
   - Use for DOI and bibliographic resolution. Publisher text is used only when
     access permits it.

5. **General web search**
   - Use only after structured databases and publication indexes leave an
     important gap.
   - Prefer government, database, standards, and primary-publication pages.
   - Save the URL, retrieval date, quoted support, and page hash. A search-result
     snippet alone is not evidence.

## 9. Agent Workflow

### Step 1: select a task

Read one canonical metabolite and one requested context. Prioritize:

1. native source-capable exchanges;
2. transport-supported extracellular metabolites;
3. evidence-added extracellular candidates;
4. high-impact internal metabolites lacking external evidence;
5. remaining Human-GEM metabolites.

Within a tier, prioritize uncertain compounds that materially affect selected
media or score sensitivity.

### Step 2: resolve identity

1. Gather GEM identifiers and names.
2. Resolve exact structure through InChIKey or curated IDs.
3. Check formula, charge, stereochemistry, conjugation, and lipid resolution.
4. Record all candidates and why one mapping was selected.
5. If identity remains ambiguous, emit identity claims and stop biological
   propagation. Do not research an arbitrary synonym as though it were exact.

### Step 3: import deterministic claims

Query local cached HMDB, ChEBI, Human-GEM, UniProt, HPA, and existing claim
providers. Build a gap matrix for each evidence axis and context.

### Step 4: construct context-specific literature queries

Use exact names, accepted synonyms, and identifiers. Example query families:

```text
("<name>" OR "<synonym>" OR <HMDB>) AND (plasma OR serum OR blood) AND human
("<name>" OR <InChIKey>) AND (<organ> OR <tissue>) AND metabolomics
("<name>") AND (uptake OR transport OR permeability) AND (<organ> OR <cell type>)
("<name>") AND (<disease> OR <cancer subtype>) AND (plasma OR tissue)
("<transporter>") AND (substrate OR transport) AND "<name>"
```

Negative evidence requires targeted searches and explicit source statements;
zero search hits are `not_found`, not `observed_negative`.

### Step 5: retrieve and triage records

Rank publications by:

- exact identity match;
- human and requested context match;
- direct quantitative measurement or transport assay;
- primary study over unsourced review assertion;
- cohort/sample size and analytical confidence;
- open structured data availability;
- recency only when methods and relevance are otherwise comparable.

Deduplicate PubMed, Europe PMC, DOI, and database records into an independence
group so copied evidence is not counted repeatedly.

### Step 6: LLM structured extraction

Supply the agent only the relevant source record plus schema instructions. It
must return schema-valid JSON containing:

- exact claim;
- exact metabolite/form identity;
- evidence context and study design;
- direction and evidence axis;
- quantitative value and original units when available;
- short supporting text and locator;
- source identifiers;
- separate identity, source-quality, context-specificity, and extraction
  confidence estimates;
- explicit unknown fields rather than guessed values.

Run deterministic validation after extraction. Reject claims with missing
source IDs, invalid vocabularies, out-of-range confidence, context leakage, or
an identity mismatch.

### Step 7: verification and contradiction search

For high-impact claims, use a second verification pass that sees the source and
the extracted JSON, not the first agent's reasoning. It checks entailment,
units, chemical identity, context, and polarity. Search explicitly for
contradictory evidence when a source would cross a hard eligibility threshold.

### Step 8: human review

Require review for:

- ambiguous identity or parent-compound inheritance;
- hard safety exclusion;
- a large score change supported mainly by literature extraction;
- contradictory direct human studies;
- low-prior metabolites selected by the medium algorithm;
- any claim sourced only from LLM knowledge;
- evidence transferred across species, organs, fluids, or disease states.

### Step 9: publish a versioned snapshot

Freeze source hashes, claims, provider versions, agent model/prompt versions,
review decisions, code commit, and score configuration. Never silently update a
prior when an upstream database changes.

## 10. Use of Pure LLM Knowledge

Pure model knowledge may fill a research queue or provide a provisional
hypothesis when all searchable sources fail. It must use:

- `provider = "llm_knowledge"`;
- `extraction_method = "llm_knowledge"`;
- `status = "not_queried"` or a dedicated `hypothesis` status in a future
  schema version;
- `polarity = "unknown"` until supported;
- confidence capped at a low configured value, initially `0.20`;
- no fabricated PMID, DOI, quote, concentration, transporter, or database ID;
- mandatory review before contributing to a final prior.

LLM knowledge may guide which queries to run. By default it should contribute
zero weight to hard safety gates and only a very small amount to a probabilistic
unknown prior.

## 11. Confidence and Uncertainty

Do not store one opaque confidence number alone. Compute claim confidence from
separate components:

```text
claim_confidence =
    identity_confidence
  * source_quality
  * context_specificity
  * extraction_confidence
  * directness_factor
```

Suggested initial directness factors:

| Evidence | Factor |
|---|---:|
| Direct quantitative human measurement in the exact context | 1.00 |
| Direct human transport experiment for the exact compound | 0.95 |
| Curated database assertion linked to a primary source | 0.90 |
| Direct human measurement in a parent context | 0.80 |
| Human tissue/cell evidence outside the exact context | 0.65 |
| Animal evidence | 0.45 |
| Cell-line-only evidence | 0.35 |
| Mechanistic or structure-based inference | 0.25 |
| LLM knowledge without a retrieved source | at most 0.20 |

These are starting values and must be calibrated against a reviewed benchmark.

### 11.1 Context specificity

Compute context specificity from explicit matches rather than free-text
similarity alone:

- species match;
- organ/tissue match;
- fluid match;
- healthy/disease match;
- disease subtype/stage match;
- population/treatment match.

Parent contexts may contribute with a configured penalty. For example, plasma
evidence can support blood availability more strongly than urine evidence;
breast-cancer tissue evidence should not become healthy-breast evidence.

### 11.2 Posterior uncertainty

For each direction, axis, metabolite, and context, retain:

- posterior probability mean;
- lower and upper credible bounds;
- effective independent positive/negative claim counts;
- evidence confidence;
- heterogeneity/conflict indicator;
- missing-provider count;
- identity uncertainty;
- dominant providers and claims.

A Beta or log-odds evidence model can be used initially. Claims from the same
paper or copied database record must share an independence group and cannot
inflate confidence as independent observations.

Missing evidence should widen uncertainty and pull the conservative selection
prior toward the configured unknown prior; it should not act as a negative
claim. Explicit non-detection, failed transport, or a curated contraindication
can act as negative evidence when identity and context are exact.

## 12. Prior Scoring Integration

### 12.1 Evidence-v2 compatible first milestone

1. Convert deterministic and accepted agent claims to the current
   `EVIDENCE_CLAIM_COLUMNS`.
2. Add agent providers through `ExchangeEvidenceClaimProvider`.
3. Aggregate claims with the existing evidence-v2 scorer.
4. Add diagnostics for agent claim count, agent-only support, literature
   conflicts, and context specificity.
5. Keep the existing blacklist as an explicit reviewed policy layer, not as an
   LLM output.

### 12.2 Evidence-v3 target

Return, for source and sink separately:

- `probability_mean`;
- `probability_q05` and `probability_q95`;
- `evidence_confidence`;
- `selection_prior_mean`;
- `selection_prior_conservative`, preferably a lower credible bound blended
  with the unknown prior;
- per-axis probabilities and uncertainty;
- safety gate status;
- context specificity;
- dominant supporting and contradicting claims;
- score version and registry snapshot ID.

The medium-selection algorithm should consume a configured prior statistic,
not an LLM recommendation. Exploratory runs may use the mean; conservative
production runs should use the lower credible bound or a risk-adjusted value.

## 13. Agent Orchestration and Performance

- Work by canonical metabolite, then broadcast accepted identity-level claims
  to model occurrences while keeping compartment-specific GEM claims separate.
- Batch deterministic API calls by identifier and cache responses.
- Use provider-specific rate limits, retries, exponential backoff, and failure
  statuses.
- Run agents only for evidence gaps; do not send fields already populated by a
  deterministic parser back through an LLM.
- Cache literature search results by normalized query and source release.
- Cache extraction by source-record hash, schema version, model, and prompt
  hash.
- Allow parallel research tasks, but serialize writes through an append-only
  claim store and deterministic merge.
- Enforce per-metabolite publication and token budgets. Expand the search only
  for high-impact unresolved cases.
- Resume interrupted runs from task status without repeating downloads.

## 14. Quality Control and Tests

### 14.1 Deterministic tests

- Every Human-GEM metabolite occurrence appears exactly once in the inventory.
- Every occurrence maps to exactly one canonical Human-GEM key.
- Exchange directions agree with stoichiometric coefficients and bounds.
- Transport/GPR fields reproduce known Human-GEM examples.
- Exact IDs do not collapse stereoisomers or parent compounds.
- Source payload hashes and provider versions are always present.
- Unknown, not-found, query-failed, and explicit-negative states remain
  distinct.

### 14.2 Agent extraction tests

Create a fixed corpus of abstracts, tables, and database records covering:

- exact positive healthy-plasma measurement;
- explicit non-detection;
- disease-only evidence;
- mouse evidence;
- cell-line uptake;
- ambiguous synonym;
- parent drug and metabolite conjugate;
- transporter expression without substrate proof;
- conflicting studies;
- concentration unit conversion;
- retracted or corrected publication.

Expected structured claims should be reviewed and checked into tests. Agent
upgrades must be evaluated against this corpus before rebuilding the registry.

### 14.3 Biological benchmark

Retain the current healthy-blood benchmark and extend it with reviewed examples
for:

- common nutrients and amino acids;
- vitamins and trace cofactors;
- intracellular currency metabolites;
- phosphorylated intermediates;
- lipids and lipid pools;
- endogenous circulating conjugates;
- drugs, toxins, pollutants, and pesticides;
- organ-specific metabolites;
- cancer-associated but not healthy-context metabolites;
- legitimate compounds with sparse database coverage.

Evaluate identity accuracy, claim precision/recall, calibration, uncertainty
coverage, rank quality, hard-safety false negatives, and stability across agent
models.

## 15. Implementation Milestones

### Milestone 0: completed intake foundation

- GEM-wide occurrence inventory;
- canonical Human-GEM worklist;
- source hashes and summary;
- reusable generator and unit tests.

### Milestone 1: normalized deterministic migration

- Materialize current static fields as atomic claims.
- Add canonical metabolite, context, source-record, and agent-run tables.
- Preserve evidence-v2 score parity.

### Milestone 2: publication retrieval and extraction pilot

- Implement PubMed and Europe PMC providers with caching.
- Pilot on 30 reviewed healthy-blood metabolites and 20 difficult compounds.
- Add structured LLM extraction, verification, and review queues.

### Milestone 3: context-aware structured providers

- Add Metabolomics Workbench, MetaboLights/BioSamples, PubChem, LIPID MAPS,
  HPA, and expanded UniProt claims.
- Normalize organ/fluid/disease ontologies.
- Add concentration and disease-modulation claims.

### Milestone 4: uncertainty-aware scoring

- Implement evidence-v3 posterior and credible intervals.
- Calibrate confidence and context-transfer penalties.
- Compare evidence-v2 and evidence-v3 against reviewed rankings and medium
  selection outcomes.

### Milestone 5: full Human-GEM run

- Process all 4,165 canonical metabolites using deterministic providers.
- Use agents only for prioritized gaps.
- Review high-impact and conflicting cases.
- Publish a versioned registry snapshot and dashboard viewer.

## 16. Acceptance Criteria

- All 8,461 Human-GEM metabolite occurrences remain represented.
- Every score can be traced to claims, source records, versions, and context.
- LLM-only knowledge is visibly labeled and cannot silently become high
  confidence.
- Missing information increases uncertainty rather than creating false
  negatives.
- Disease evidence never leaks into healthy context without an explicit
  context-transfer claim and penalty.
- Duplicate database/publication evidence does not inflate confidence.
- Exact chemical form and identity ambiguity are visible in the dashboard.
- Rebuilding from a fixed manifest is deterministic apart from explicitly
  versioned agent outputs.
- The current PathwayManager and medium-selection interfaces remain compatible.
- Prior probability, confidence, uncertainty interval, and the main supporting
  and contradicting sources are available to users separately.

## 17. Recommended First Agent Pilot

Start with 50 compounds rather than the full GEM:

- the 30-compound healthy-blood benchmark;
- current low-prior selected nutrients such as aquacob(III)alamin and
  gamma-tocopherol;
- known drugs/toxins from the blacklist;
- five ambiguous lipid or pool compounds;
- five evidence-added candidates without native Human-GEM exchanges.

For each compound, run deterministic providers first, then PubMed/Europe PMC
only for unresolved axes. Manually review the resulting claims and calibrate
identity, context-specificity, source-quality, and extraction-confidence rules
before scaling to all 4,165 canonical metabolites.
