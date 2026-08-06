# Pilot Findings

What the 60-compound pilot established, where coverage is thin, and the
recommended path from here to all 4,165 canonical Human-GEM metabolites.

## What worked

1. **The field-spec-driven design runs end to end.** `config/fields.yaml`
   declares 10 fields; eight deterministic providers plus a literature agent
   emit 6,519 claims with zero schema violations, and the vendored evidence-v2
   scorer consumes them unchanged. The plan's "agent gathers evidence, a
   deterministic layer scores it" separation is real in code, not just in the
   document.

2. **The benchmark's coarse biology is mostly recovered.** Circulating nutrients
   (glucose, amino acids, choline, pyruvate) rank at the top of the source
   prior; most intracellular currency metabolites, cofactors, toxins, and
   ambiguous lipid pools rank at the bottom. Healthy-blood mean selection prior
   0.246 vs 0.007–0.017 for the other strata. **The exception is ATP**, an
   expected-low currency metabolite that scores highest of all 60 — a false
   positive traced to HMDB's abundant (largely intracellular) ATP concentration
   records and the absence of an intracellular-vs-extracellular penalty. It is
   the headline calibration defect, detailed in the coverage-gaps table below.

3. **Every anti-leak invariant held on real data.** Missingness never became a
   zero score; concentration units were preserved verbatim; disease evidence
   stayed in the sick context; expression was `not_applicable` in blood. These
   are the failures the plan most wanted to prevent, and they were checked on
   the live claim store, not only in unit tests.

4. **Identity resolution behaves like a gatekeeper.** 42/60 resolved exact,
   7 parent-only (first-InChIKey-block match, stereochemistry unconfirmed), 6
   ambiguous (the lipid pools — correctly refused a single-species identity), 2
   conflicting, 3 unmapped. Nothing biological was asserted on an unresolved
   identity.

5. **The validation gate catches real agent failures.** Live extraction on
   PubMed abstracts was rejected when the model paraphrased its supporting quote
   — the fabrication guard firing exactly as intended.

## Coverage gaps (measured, not estimated)

| Gap | Extent | Cause | Fix |
|---|---|---|---|
| Concentration / disease fields | 50 % / 48 % of cohort | only compounds with an HMDB accession get a record; 26/60 have none | literature agent for the gap; PubChem/MW for the rest |
| Exogenous type | 38 % | ChEBI `has role` ancestry is sparse for lipids and CoA species | ChEBI class ancestry + literature |
| Human-GEM carries **no InChIKey** | 0/4,165 | not present in v2.0.0; only 444 legacy InChI | acquire InChIKey from ChEBI/PubChem during identity resolution (already done in the pilot) |
| PubChem CID unresolved | 9/60 | pools, generic classes, and one metal | expected — these are `ambiguous`/`unmapped` by design |
| Not in static evidence snapshot | 6/60 | acyl-CoA candidates without native exchanges | evidence-added candidate path (plan Section 9 tier 3) |
| High-vs-medium calibration | — | directness factors are uncalibrated starting values | fit against this reviewed benchmark (see below) |
| ATP false positive | 1 compound | HMDB has abundant ATP concentration records; scorer rewards measured presence without an intracellular-vs-extracellular penalty | add a context-specificity penalty for currency metabolites; calibrate on this benchmark |

## Two design findings from the literature agent

1. **A prose prompt does not enforce a controlled vocabulary.** The reasoning
   model repeatedly returned free-text `claim_type` values (`"measurement"`,
   `"concentration"`) even when the allowed set was enumerated in the prompt.
   The robust fix is the deterministic `coerce_vocabulary()` layer plus, in
   production, tool/structured output rather than free-form JSON.

2. **The fabrication guard is strict by design and shapes the prompt.**
   Non-verbatim supporting quotes are rejected. Extraction prompts must instruct
   the model to copy the quote exactly; otherwise good claims are lost. This is
   the correct trade-off — a fabricated quote is worse than a missed claim — but
   it must be designed for.

## Recommended path to 4,165 metabolites

1. **Deterministic-first, always.** The pilot shows the deterministic layer
   alone fills identity, size, model representation, transport, and (where HMDB
   has records) presence/concentration/disease. Run all 4,165 through the
   deterministic providers before any LLM call. Estimated cost: bounded by
   PubChem/ChEBI/Rhea rate limits and one HMDB pass; no per-compound LLM spend.

2. **Calibrate confidence on this pilot before scaling.** The 40-compound
   healthy-blood benchmark is the reviewed set the plan's Section 11 needs.
   Fit the directness factors and context-specificity penalties so the
   high/medium/low tiers order correctly, then freeze them in
   `config/confidence_calibration.yaml`. Do this before the full run so 4,165
   compounds inherit calibrated weights.

3. **Spend the LLM budget only on gaps and high-impact cases.** Route the
   literature agent to the axes the deterministic layer left `not_found` or
   `not_queried`, prioritised by the plan's Step-1 tiers (native exchanges
   first). With a per-metabolite publication budget of ~8, the literature pass
   is a few thousand LLM calls, not 4,165 × every axis.

4. **Human review where the plan says.** The 1,648-item pilot review queue is
   dominated by safety-axis observations and low-confidence claims. At full
   scale, gate review to: hard safety exclusions, conflicting direct human
   studies, any claim sourced only from LLM knowledge, and low-prior compounds
   the medium-selection algorithm actually selects.

5. **Publish a versioned snapshot.** Freeze source hashes, provider versions,
   the agent model/prompt versions, and the calibration config together, so a
   score is reproducible even after an upstream database or the hosted model
   changes.

## Honest limitations

- Confidence weights are the plan's uncalibrated starting values; the
  high/medium benchmark tiers are not yet separated.
- Metabolomics Workbench contributes identity standardisation only in this
  build; quantitative study-table extraction is a documented extension.
- The literature agent was demonstrated on a handful of records, not run across
  the cohort; scaling it is Milestone 2 work.
- 6 acyl-CoA candidates are not in the static exchange snapshot and so are
  unscored, though their claims are collected.
