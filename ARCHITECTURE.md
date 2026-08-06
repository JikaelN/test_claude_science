# Architecture — Agent-Based Metabolite Evidence Registry

*How I see it, after building and running a pilot.*

This document answers the design question directly, and everything in it is
backed by code that runs: a 60-compound pilot over real Human-GEM v2.0.0 and
HMDB 5.0 produced 6,519 evidence claims scored through the existing evidence-v2
layer. Where I make a claim about what works, it is because the pilot showed it.

## The one idea

**Separate evidence *gathering* from evidence *scoring*, and drive the gathering
from a declarative per-field specification.** The agent's job is to find and
normalise atomic evidence claims, each with its own provenance and a
component-wise confidence. It never decides the answer, never overwrites a
database fact, and never writes a final prior. A deterministic layer aggregates
reviewed claims into a score afterward.

This is the plan's own principle; the contribution here is showing it holds up
in code and naming the three things that make or break it.

## Field specification as the contract

The extractable characteristics your colleague listed — présent dans le sang,
type exogène, concentration normale, plus présent en cas de cancer, taille de la
molécule, transporteurs associés, dans quels organes — are not hard-coded. Each
is one entry in `config/fields.yaml` carrying:

- the **question** in plain language;
- the **evidence axis** it scores on (binding it to the existing scorer);
- an ordered **provider chain** — which databases may answer it, deterministic
  first;
- an **`llm_policy`** — `never` for the five fields a parser answers exactly,
  `gap_only` for the five where literature may add precision;
- a **closed answer vocabulary** and an **`absence_means`** rule — so a missing
  lookup produces a defined missingness state, never a silent zero;
- a **confidence ceiling** and, per the plan, a **per-field extraction prompt**.

This is the "un descriptif (prompt) par champ" your colleague asked for, made
executable. Adding a field is a YAML edit, not a code change. The spec is also
the documentation: a reviewer reads one file to see exactly what each field
means and how strongly any single source is allowed to speak.

## Provider tiers — deterministic first, always

```
Human-GEM (pinned SBML)  ─┐
HMDB 5.0 XML             ─┤ Tier 0-1: deterministic parsers
ChEBI / PubChem / RefMet ─┤  → identity, size, roles, safety,
Rhea / UniProt / HPA     ─┘    presence, concentration, transport
                              (no LLM; ~exact answers)
        │  gap matrix per (compound, axis)
        ▼
PubMed / Europe PMC      ─── Tier 3: LLM structured extraction
                              ONLY for axes left not_found / not_queried
        │  claims (+ verification pass)
        ▼
append-only claim store  ─── rich 74-column claims, one atomic assertion each
        │  projection to 17-column contract
        ▼
evidence-v2 scorer (vendored, unchanged)
        │
        ▼
source / sink priors  →  medium-selection code (unchanged interface)
```

The pilot confirms the deterministic layer does most of the work: it fully
fills identity, size, model representation, and transport, and fills
presence/concentration/disease wherever HMDB has a record. The LLM is a gap-
filler, not the engine. That ordering is what makes the full 4,165-metabolite
run affordable — the expensive path runs only where the cheap path was silent.

## What the agent may and may not decide

| The agent MAY | The agent MAY NOT |
|---|---|
| emit a normalised evidence claim | open an exchange or write a final prior |
| propose a review item | activate a blacklist entry |
| assign component-wise confidence | overwrite a GEM fact or a database ID |
| use model knowledge, labelled and capped at 0.20 | let LLM knowledge become high confidence |
| flag an identity as ambiguous | research a synonym as if identity were resolved |

These are enforced in code: `RichClaim` forces an unobserved status to zero
support and caps `llm_knowledge` confidence; the validation gate rejects a
biological claim made on an unresolved identity; the safety field is marked
`may_not_be_set_by: [llm_knowledge, literature]`.

## Confidence is never one number

```
confidence = identity_confidence      # is this the exact modelled chemical?
           × source_quality           # curated DB vs unsourced review?
           × context_specificity      # right species / fluid / health state?
           × extraction_confidence     # was the value read correctly?
           × directness_factor        # direct human measurement … → LLM guess
```

Every component is stored. A weak link is visible rather than averaged away, and
the aggregator can widen its interval instead of hiding uncertainty in a scalar.
The directness factors are the plan's starting values — the pilot shows they
separate plausible from implausible sources but do **not** yet order the
high/medium benchmark tiers, which is precisely the calibration the reviewed
pilot benchmark exists to do.

## The three things that actually make this work

Building the pilot surfaced three points that a design document alone would
miss:

1. **Missingness is the whole game.** Seven distinct states — `not_queried`,
   `unmapped`, `not_found`, `not_applicable`, `observed_positive`,
   `observed_negative`, `query_failed` — must never collapse to zero. "We didn't
   look" and "we looked and it's absent" are different facts, and the difference
   is what keeps a sparsely-studied legitimate metabolite from being scored like
   a toxin. The pilot's 6,519 claims preserve all seven.

2. **The controlled vocabulary needs deterministic enforcement.** A reasoning
   model does not honour an enumerated `claim_type` from a prose prompt, even
   when the list is given explicitly. The fix is a coercion layer that maps
   paraphrases into the vocabulary and rejects the genuinely unmappable — plus,
   in production, tool/structured output rather than free JSON.

3. **The fabrication guard shapes the prompt.** Rejecting any supporting quote
   not present verbatim in the source is the right default, but it means
   extraction prompts must demand a verbatim quote. Getting this wrong loses
   good claims to the guard; the pilot's 3/6 live rejections were all this.

## Reproducibility

Everything is content-addressed and pinned. Human-GEM v2.0.0 at a fixed commit;
HMDB 5.0 hashed; every provider response cached with a payload hash; every claim
carries the hash of the record it came from. `metadata/snapshot_manifest.json`
records release, retrieval date, byte size, and SHA-256 for each source.
Rebuilding from the pinned cache reproduces the same claims. HMDB is not
redistributed in the repository — its terms don't allow it — so the manifest
plus the user's own copy is the reproduction path.

## Fit with Claude Science

This is well aligned with what the platform does, and your colleague's instinct
is right that it isn't a classical bioinformatics pipeline. It is a
retrieval-and-normalisation problem with a deterministic scoring core: the
connectors (PubChem, ChEBI, Rhea, HPA, PubMed/Europe PMC) supply the evidence,
`host.llm` does structured extraction only in the gaps, and the whole thing is
version-pinned and testable. The agent adds judgement where databases are
silent; it does not replace the databases or the model's existing scorer.

## Where to take it next

The path to all 4,165 metabolites is in `docs/PILOT_FINDINGS.md`: run the
deterministic providers over the full worklist, calibrate the confidence weights
on the pilot benchmark first, spend the LLM budget only on prioritised gaps,
gate human review to safety and high-impact cases, and publish a versioned
snapshot. The pilot is the calibration set that makes the full run trustworthy.
