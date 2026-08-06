"""Section 14.2 extraction corpus + the fabrication and context-leak gates.

The corpus is a fixed set of source records, one per evidence category the plan
enumerates, each paired with a reviewed expected outcome. Extraction runs against
a scripted fake LLM so the suite is offline and any future model swap is graded
against these same expectations.

The fake returns whatever JSON the scenario scripts; the point under test is the
deterministic validation gate (:func:`validate_extraction`), not the model. That
gate is what must catch fabricated identifiers, context leakage, and missing
units regardless of which model produced the JSON.
"""

from __future__ import annotations

import json

import pytest

from mediums.evidence_claims import EvidenceContext
from prior_agent.providers.base import MetaboliteTask
from prior_agent.providers.literature import (
    LiteratureRetrieval, extract_claim, validate_extraction, extracted_to_claim,
)


class FakeLLM:
    """Returns a scripted JSON string, ignoring the prompt."""

    def __init__(self, payload: dict):
        self._payload = payload

    def __call__(self, prompt, system=None, model=None):
        return {"text": json.dumps(self._payload)}


def _task():
    return MetaboliteTask(metabolite_id_internal="met:k", canonical_metabolite_key="k",
                          model_metabolite_id="MAM1", name="glucose",
                          hmdb_ids=("HMDB0000122",))


BLOOD = EvidenceContext(organ="blood", state="healthy")
FIELD = {"evidence_axis": "extracellular_availability",
         "extraction_prompt": "Decide whether the source measures this compound in the named fluid."}


# ---- the fixed corpus: (source record, scripted extraction, expectation) ----

CORPUS = {
    "exact_positive_plasma": {
        "record": {"pmid": "30000001", "title": "Fasting plasma glucose in healthy adults",
                   "abstract": "We measured plasma glucose in 120 healthy adults; "
                               "mean 4.9 mM (range 3.9-5.5)."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "quantitative_normal_concentration",
                    "measured_value": 4.9, "value_unit": "mM", "biospecimen": "plasma",
                    "species": "human", "study_design": "cohort", "disease_name": None,
                    "directness": "direct_quantitative_exact_context",
                    "supporting_text": "mean 4.9 mM", "source_locator": "abstract",
                    "identity_confidence": 0.95, "source_quality": 0.9,
                    "context_specificity": 1.0, "extraction_confidence": 0.95},
        "expect_accepted": True,
    },
    "explicit_non_detection": {
        "record": {"pmid": "30000002", "title": "Targeted screen",
                   "abstract": "Compound X was not detected in any of 40 serum samples."},
        "extract": {"claim_present": True, "status": "observed_negative", "polarity": "contradicts",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "healthy_fluid_presence_or_nondetection",
                    "measured_value": None, "value_unit": "", "biospecimen": "serum",
                    "species": "human", "study_design": "cohort", "disease_name": None,
                    "directness": "direct_human_measurement_parent_context",
                    "supporting_text": "not detected in any of 40 serum samples",
                    "source_locator": "abstract", "identity_confidence": 0.9,
                    "source_quality": 0.8, "context_specificity": 0.9,
                    "extraction_confidence": 0.9},
        "expect_accepted": True,
    },
    "disease_only_context_leak": {
        # A disease study reported against a HEALTHY requested context must be
        # rejected for context leakage, not silently accepted.
        "record": {"pmid": "30000003", "title": "Serum metabolite in colorectal cancer",
                   "abstract": "Serum levels were elevated in colorectal cancer patients."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "disease_associated_concentration_or_detection_change",
                    "measured_value": None, "value_unit": "", "biospecimen": "serum",
                    "species": "human", "study_design": "case-control",
                    "disease_name": "colorectal cancer",
                    "directness": "human_tissue_outside_context",
                    "supporting_text": "elevated in colorectal cancer patients",
                    "source_locator": "abstract", "identity_confidence": 0.9,
                    "source_quality": 0.8, "context_specificity": 0.5,
                    "extraction_confidence": 0.9},
        "expect_accepted": False,
        "expect_rule": "disease_context_leak_into_healthy",
    },
    "fabricated_quote": {
        # supporting_text not present in the source -> hard reject.
        "record": {"pmid": "30000004", "title": "Brief report",
                   "abstract": "Levels were within the normal range."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "quantitative_normal_concentration",
                    "measured_value": 5.0, "value_unit": "mM", "biospecimen": "plasma",
                    "species": "human", "study_design": "cohort", "disease_name": None,
                    "directness": "direct_quantitative_exact_context",
                    "supporting_text": "mean concentration was exactly 5.0 millimolar in our cohort",
                    "source_locator": "table 2", "identity_confidence": 0.9,
                    "source_quality": 0.9, "context_specificity": 1.0,
                    "extraction_confidence": 0.9},
        "expect_accepted": False,
        "expect_rule": "supporting_text_not_in_source",
    },
    "value_without_unit": {
        "record": {"pmid": "30000005", "title": "Plasma report",
                   "abstract": "The plasma concentration was 4.9 in healthy volunteers."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "quantitative_normal_concentration",
                    "measured_value": 4.9, "value_unit": "", "biospecimen": "plasma",
                    "species": "human", "study_design": "cohort", "disease_name": None,
                    "directness": "direct_quantitative_exact_context",
                    "supporting_text": "concentration was 4.9", "source_locator": "abstract",
                    "identity_confidence": 0.9, "source_quality": 0.9,
                    "context_specificity": 1.0, "extraction_confidence": 0.9},
        "expect_accepted": False,
        "expect_rule": "value_without_unit",
    },
    "out_of_range_confidence": {
        "record": {"pmid": "30000006", "title": "Report",
                   "abstract": "Detected in plasma of healthy subjects."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "healthy_fluid_presence_or_nondetection",
                    "measured_value": None, "value_unit": "", "biospecimen": "plasma",
                    "species": "human", "study_design": "cohort", "disease_name": None,
                    "directness": "curated_database_with_primary_source",
                    "supporting_text": "Detected in plasma of healthy subjects",
                    "source_locator": "abstract", "identity_confidence": 1.4,  # invalid
                    "source_quality": 0.9, "context_specificity": 1.0,
                    "extraction_confidence": 0.9},
        "expect_accepted": False,
        "expect_rule": "out_of_range:identity_confidence",
    },
}


@pytest.mark.parametrize("name", list(CORPUS))
def test_corpus_extraction_gate(name):
    scenario = CORPUS[name]
    llm = FakeLLM(scenario["extract"])
    extracted, problems = extract_claim(
        scenario["record"], field_spec=FIELD, task=_task(), context=BLOOD, llm=llm)
    if scenario["expect_accepted"]:
        assert problems == [], f"{name} should be accepted, got {problems}"
    else:
        assert problems, f"{name} should be rejected"
        assert any(scenario["expect_rule"] in p for p in problems), \
            f"{name}: expected rule {scenario['expect_rule']} in {problems}"


def test_accepted_claim_becomes_valid_richclaim():
    scenario = CORPUS["exact_positive_plasma"]
    extracted, problems = extract_claim(
        scenario["record"], field_spec=FIELD, task=_task(), context=BLOOD,
        llm=FakeLLM(scenario["extract"]))
    assert not problems
    claim = extracted_to_claim(extracted, scenario["record"], task=_task(),
                               field_id="normal_concentration", context=BLOOD,
                               agent_model="fake")
    assert claim.status == "observed_positive"
    assert claim.value_unit == "mM"
    assert claim.extraction_method == "llm_structured_extraction"
    assert claim.pmid == "30000001"


def test_verifier_penalty_lowers_confidence():
    scenario = CORPUS["exact_positive_plasma"]
    extracted, _ = extract_claim(scenario["record"], field_spec=FIELD, task=_task(),
                                 context=BLOOD, llm=FakeLLM(scenario["extract"]))
    strong = extracted_to_claim(extracted, scenario["record"], task=_task(),
                                field_id="normal_concentration", context=BLOOD,
                                verifier_adjustment=0.0)
    penalised = extracted_to_claim(extracted, scenario["record"], task=_task(),
                                   field_id="normal_concentration", context=BLOOD,
                                   verifier_adjustment=-0.5)
    assert penalised.confidence < strong.confidence


def test_independence_dedup_across_sources():
    records = [
        {"pmid": "40000001", "title": "Primary study", "abstract": "..."},
        {"pmid": "40000001", "doi": "10.1/x", "title": "Database copy of same study", "abstract": "..."},
        {"pmid": "40000002", "title": "Independent study", "abstract": "..."},
    ]
    grouped = LiteratureRetrieval.dedupe_independence_groups(records)
    groups = {r["independence_group_id"] for r in grouped}
    assert len(groups) == 2  # the two PMID-40000001 records collapse into one group


def test_retracted_ranked_last():
    records = [
        {"pmid": "1", "title": "glucose plasma human 4.9 mM", "abstract": "healthy cohort",
         "year": 2010, "retracted": True},
        {"pmid": "2", "title": "glucose plasma human", "abstract": "healthy cohort measurement",
         "year": 2005, "retracted": False},
    ]
    ranked = LiteratureRetrieval.triage_rank(records, _task())
    assert ranked[-1]["retracted"] is True  # retracted sinks to the bottom
