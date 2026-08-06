# Pilot Report — 60-Compound Section-17 Run

**Context:** healthy human blood. **Model:** Human-GEM v2.0.0 (commit
`635f533152dc`). **HMDB:** 5.0 full metabolome (217,920 records). **Date of
run:** regenerated deterministically from the pinned cache and manifest.

This report covers the deterministic-provider pilot the plan's Section 17 asks
for, plus a small live literature-extraction demonstration. All numbers below
are produced by `scripts/run_pilot.py` and the analysis in
`docs/pilot_report.md`'s companion notebook cells; the figures are regenerated
from the claim store, not hand-edited.

## 1. What was run

Eight deterministic providers over 60 canonical Human-GEM metabolites drawn from
the five Section-17 strata (40 healthy-blood benchmark, 8 blacklist drugs/toxins,
5 ambiguous lipid pools, 5 evidence-added acyl-CoA candidates, 2 named low-prior
nutrients). Each provider reads a pinned response cache; the literature agent is
invoked separately and only for axes the deterministic layer leaves unresolved.

**On the cohort size (60, not 50):** the plan's Section 17 sketches "50
compounds" as *30 benchmark + low-prior + blacklist + 5 lipid + 5 evidence-added*.
That "30" was the plan's estimate of the healthy-blood benchmark; the vendored
`HEALTHY_BLOOD_BENCHMARK` actually holds **40** compounds (10 high / 15 medium /
15 low). Using the real benchmark plus the other four strata as specified gives
40 + 2 + 8 + 5 + 5 = 60. The cohort is therefore the plan's five strata applied
to the real benchmark, not a departure from it; the discrepancy and its cause
are recorded in `config/pilot_cohort_provenance.json`.

**Claims emitted:** 6,519 (0 validation problems). **Scored through the vendored
evidence-v2 aggregator:** 54/60 compounds (the 6 unscored have no row in the
static exchange-evidence snapshot). **Review queue:** 1,648 claims flagged.

| Provider | Claims | Notes |
|---|---:|---|
| hmdb | 5,594 | one claim per concentration / disease / protein record |
| chem_properties (PubChem) | 444 | 8 molecular descriptors per resolved compound |
| chem_roles (ChEBI + GHS) | 127 | ontology roles + hazard classes |
| gem_transport (Human-GEM) | 104 | model-representation + gene-supported transport |
| rhea_transport | 70 | transport reactions with the compound as participant |
| chem_identity | 60 | one identity resolution per compound |
| hpa_expression | 60 | all `not_applicable` in a blood context (see §4) |
| metabolomics_workbench / RefMet | 60 | analyte-name standardisation |

![Per-field coverage, provider contribution, and calibration](../results/pilot_coverage.png)

## 2. Per-field coverage

Fraction of the 60 compounds with at least one *observed* claim on each field:

| Field | Coverage | Reading |
|---|---:|---|
| extracellular presence | 100 % | every compound resolved a biospecimen or a RefMet standardisation |
| chemical identity | 85 % | 42 resolved exact, 7 parent-only, 6 ambiguous pools, 3 unmapped, 2 conflicting |
| molecular size | 85 % | PubChem descriptors for every compound with a CID |
| model representation | 73 % | native exchange or gene-supported transport in Human-GEM |
| transporter substrate | 73 % | GEM + Rhea evidence |
| safety class | 52 % | GHS present for 31/60 |
| normal concentration | 50 % | HMDB quantitative records for 30/60 |
| disease modulation | 48 % | HMDB disease links for 29/60 |
| exogenous type | 38 % | ChEBI role ancestry |
| transporter expression | 0 % | `not_applicable` in blood by design (§4) |

![Best evidence state per compound, per field](../results/pilot_missingness.png)

The missingness figure collapses to one representative state per compound per
field (best available wins). The two short bars — normal concentration (50 %)
and disease modulation (48 %) — are the honest gap: those fields are only as
complete as HMDB's per-compound records, and 26 of the 60 compounds carry no
HMDB accession at all (mostly the acyl-CoA and lipid-pool strata).

## 3. Calibration against the benchmark

The scored evidence-v2 source-selection prior separates the benchmark's biology
cleanly at the coarse level and imperfectly at the fine level:

| Benchmark tier | Median source selection prior | Median evidence confidence |
|---|---:|---:|
| high (glucose, amino acids, …) | 0.254 | 0.761 |
| medium | 0.323 | 0.795 |
| low (NADH, NADPH, CoA, malonyl-CoA, …) | 0.014 | 0.228 |

The **low tier is suppressed at the median** (0.014 vs 0.25–0.32) —
phosphorylated intermediates and cofactors (NADH, NADPH, CoA, PRPP,
malonyl-CoA, glucose-6-phosphate) correctly rank far below circulating
nutrients. Per-stratum means tell the same story: healthy-blood benchmark 0.246
vs blacklist toxins 0.015, ambiguous pools 0.017, and low-prior nutrients 0.007.

**Two calibration problems the pilot exposes — this is the point of running it:**

1. **High vs medium is inverted.** The medium tier's median (0.32) sits
   marginally *above* the high tier's (0.25). The scorer separates plausible
   sources from implausible ones but does not yet order the two "present" tiers
   correctly.
2. **ATP is a false positive.** ATP is an *expected*-low compound (intracellular
   currency, a weak blood source) yet **scores highest of all 60** (source
   probability 0.80, selection prior 0.74) — it is the single outlier dragging
   against the low tier, whose other members all score ≤0.28. The cause is
   direct: HMDB carries abundant quantitative ATP records, and the current
   scorer rewards measured presence without penalising that ATP's measured
   presence is largely intracellular rather than a circulating source pool.

Both are miscalibrations of the plan's Section-11 directness and
context-specificity weights, which are uncalibrated starting values. The pilot
is exactly the reviewed benchmark needed to fit them — the fix is calibration
(and an intracellular-vs-extracellular context penalty for currency metabolites
like ATP), not a redesign of the pipeline.

Top-scored healthy-blood-benchmark compounds: ATP 0.80 (the false positive
above), choline 0.75, pyruvate 0.75, uridine 0.74, glycine 0.68, glutamine 0.64.
Aside from ATP these are chemically sensible circulating metabolites; ATP's
rank is the headline calibration defect to fix before scaling.

## 4. Semantics that held

Three plan invariants were checked on the real claim store, not just in unit
tests:

- **Missingness stayed distinct from zero.** The 6,519 claims split into 3,743
  observed, 2,610 `not_applicable`, 111 `not_found`, 46 `not_queried`, 9
  `unmapped`. No path collapsed a missing lookup into a zero score.
- **Concentration units were preserved verbatim** — `uM`, `umol/mmol
  creatinine`, `nmol/g wet feces` all appear exactly as HMDB reported them,
  never converted. Ranges kept `reference_low`/`reference_high` separate from a
  point value.
- **Disease evidence never leaked into the healthy prior.** All 801
  disease-modulation claims carry `context_state = sick`; none entered the
  healthy scoring context.
- **Transporter expression is `not_applicable` for all 60 compounds** because a
  fluid has no tissue expression — matching the field spec's fluid-context rule
  and the vendored HPA provider's behaviour. Expression contributes only in an
  organ/tissue context, and only as a modifier on an existing substrate claim.

## 5. Live literature extraction

Six real PubMed abstracts (gamma-tocopherol, citrulline, choline) were run
through the full extraction → verification → validation path with the platform
reasoning model. Result: **3 accepted, 3 rejected by the fabrication guard.**

The three accepted claims are not equal, and the distinction matters. Only
**one** — choline, PMID 41905546 — is a substantive positive extraction: it
carried a real component-wise confidence of 0.276 and passed the second-pass
verifier. The other two (citrulline 42079629, choline 42314769) are `not_found`
records that carry zero support and were normalised through the coercion layer's
default for absent claims; they add nothing to any prior. So the coercion layer's
paraphrase-mapping logic is genuinely exercised on the one positive case, while
the two `not_found` passes are just the absent-claim default working. The three
rejections are the guard working as designed: the model paraphrased the
supporting quote rather than copying it verbatim, so `supporting_text_not_in_
source` fired.

Two findings for the design (see PILOT_FINDINGS.md): the reasoning model does
**not** honour an enumerated `claim_type` vocabulary from a prose prompt — a
deterministic coercion layer is required — and extraction prompts must demand a
verbatim quote or the fabrication guard rejects otherwise-good claims.

## 6. What the reader gets

Every score traces to claims; every claim to a source record, a provider
version, and a context. The rich claim store (74 columns) is at
`registry/processed/evidence_claims.parquet`; the evidence-v2 projection scores
through the unmodified vendored aggregator; the review queue is at
`registry/review/agent_review_queue.tsv`. Rebuilding from the pinned cache and
manifest reproduces the same claims.
