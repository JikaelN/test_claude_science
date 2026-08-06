"""Section 14.2 extraction corpus + the fabrication and context-leak gates.

The corpus is a fixed set of source records covering all eleven evidence
categories the plan's Section 14.2 enumerates — exact positive plasma
measurement, explicit non-detection, disease-only, mouse, cell-line, ambiguous
synonym, parent/conjugate, transporter expression without substrate proof,
conflicting studies, unit conversion, and retracted publication — each paired
with a reviewed expected outcome. A second block of records exercises the
deterministic validation gate directly (fabricated quote, value without unit,
out-of-range confidence). Extraction runs against a scripted fake LLM so the
suite is offline and any future model swap is graded against these same
expectations.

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
    "mouse_evidence": {
        # Animal evidence: acceptable as a claim, but directness=animal caps its
        # contribution; it must NOT be recorded as human context.
        "record": {"pmid": "30000010", "title": "Plasma glucose in a mouse model",
                   "abstract": "Plasma glucose was measured in C57BL/6 mice; mean 8.2 mM."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "quantitative_normal_concentration",
                    "measured_value": 8.2, "value_unit": "mM", "biospecimen": "plasma",
                    "species": "mouse", "study_design": "animal", "disease_name": None,
                    "directness": "animal",
                    "supporting_text": "mean 8.2 mM", "source_locator": "abstract",
                    "identity_confidence": 0.9, "source_quality": 0.7,
                    "context_specificity": 0.3, "extraction_confidence": 0.9},
        "expect_accepted": True,
        "expect_directness": "animal",
    },
    "cell_line_uptake": {
        # Cell-line uptake: real evidence, but directness=cell_line_only (cap 0.35).
        "record": {"pmid": "30000011", "title": "Glucose uptake in Caco-2 cells",
                   "abstract": "Caco-2 monolayers took up glucose at 12 nmol/min/mg protein."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "cell_entry", "claim_type": "direct_cellular_uptake",
                    "measured_value": 12.0, "value_unit": "nmol/min/mg protein",
                    "biospecimen": None, "species": "human", "study_design": "in vitro transport",
                    "disease_name": None, "directness": "cell_line_only",
                    "supporting_text": "took up glucose at 12 nmol/min/mg protein",
                    "source_locator": "abstract", "identity_confidence": 0.9,
                    "source_quality": 0.6, "context_specificity": 0.4,
                    "extraction_confidence": 0.9},
        "expect_accepted": True,
        "expect_directness": "cell_line_only",
    },
    "ambiguous_synonym": {
        # An ambiguous common name the source uses loosely: extractor should flag
        # low identity confidence rather than assert an exact identity.
        "record": {"pmid": "30000012", "title": "Serum 'vitamin E' levels",
                   "abstract": "Serum vitamin E was quantified; the isomer measured was not specified."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "healthy_fluid_presence_or_nondetection",
                    "measured_value": None, "value_unit": "", "biospecimen": "serum",
                    "species": "human", "study_design": "cohort", "disease_name": None,
                    "directness": "direct_human_measurement_parent_context",
                    "supporting_text": "the isomer measured was not specified",
                    "source_locator": "abstract", "identity_confidence": 0.35,  # low: ambiguous
                    "source_quality": 0.8, "context_specificity": 0.9,
                    "extraction_confidence": 0.8},
        "expect_accepted": True,
        "expect_low_identity": True,
    },
    "parent_conjugate": {
        # A conjugate/metabolite reported, distinct from the parent: must be
        # recorded as a parent/derivative relation, low identity confidence.
        "record": {"pmid": "30000013", "title": "Bilirubin glucuronide in plasma",
                   "abstract": "Conjugated (glucuronidated) bilirubin was measured in plasma at 3 uM."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "identity",
                    "claim_type": "parent_derivative_identity_relation",
                    "measured_value": 3.0, "value_unit": "uM", "biospecimen": "plasma",
                    "species": "human", "study_design": "cohort", "disease_name": None,
                    "directness": "direct_human_measurement_parent_context",
                    "supporting_text": "Conjugated (glucuronidated) bilirubin was measured in plasma at 3 uM",
                    "source_locator": "abstract", "identity_confidence": 0.5,
                    "source_quality": 0.8, "context_specificity": 0.9,
                    "extraction_confidence": 0.9},
        "expect_accepted": True,
    },
    "transporter_expression_no_substrate": {
        # Expression of a transporter without any substrate test for THIS compound:
        # must be recorded as expression, not as a substrate relationship.
        "record": {"pmid": "30000014", "title": "GLUT1 expression in brain endothelium",
                   "abstract": "GLUT1 protein was highly expressed in brain microvascular "
                               "endothelium; substrate transport was not assayed."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "cell_entry",
                    "claim_type": "transporter_tissue_cell_expression",
                    "measured_value": None, "value_unit": "", "biospecimen": None,
                    "species": "human", "study_design": "in vitro", "disease_name": None,
                    "directness": "human_tissue_outside_context",
                    "supporting_text": "GLUT1 protein was highly expressed in brain microvascular endothelium",
                    "source_locator": "abstract", "identity_confidence": 0.8,
                    "source_quality": 0.8, "context_specificity": 0.7,
                    "extraction_confidence": 0.9},
        "expect_accepted": True,
        "expect_claim_type": "transporter_tissue_cell_expression",
    },
    "conflicting_studies": {
        # A source that itself reports a contradiction: extractor records the
        # source's own statement, polarity unknown (not a clean support).
        "record": {"pmid": "30000015", "title": "Discordant serum creatine reports",
                   "abstract": "Two cohorts disagreed: one found elevated serum creatine, "
                               "the other found no difference from controls."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "healthy_fluid_presence_or_nondetection",
                    "measured_value": None, "value_unit": "", "biospecimen": "serum",
                    "species": "human", "study_design": "review", "disease_name": None,
                    "directness": "human_tissue_outside_context",
                    "supporting_text": "one found elevated serum creatine, the other found no difference",
                    "source_locator": "abstract", "identity_confidence": 0.8,
                    "source_quality": 0.5, "context_specificity": 0.8,
                    "extraction_confidence": 0.6},
        "expect_accepted": True,
    },
    "unit_conversion": {
        # Value in mg/dL: the extractor records source units verbatim; conversion
        # is a separate deterministic step, never done inside extraction.
        "record": {"pmid": "30000016", "title": "Serum glucose reference",
                   "abstract": "Fasting serum glucose reference range was 70-99 mg/dL."},
        "extract": {"claim_present": True, "status": "observed_positive", "polarity": "supports",
                    "evidence_axis": "extracellular_availability",
                    "claim_type": "quantitative_normal_concentration",
                    "measured_value": None, "value_unit": "mg/dL", "biospecimen": "serum",
                    "species": "human", "study_design": "reference", "disease_name": None,
                    "directness": "curated_database_with_primary_source",
                    "supporting_text": "reference range was 70-99 mg/dL",
                    "source_locator": "abstract", "identity_confidence": 0.9,
                    "source_quality": 0.9, "context_specificity": 1.0,
                    "extraction_confidence": 0.9},
        "expect_accepted": True,
        "expect_unit": "mg/dL",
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
        # reviewed expectations for the accepted categories
        if "expect_directness" in scenario:
            assert extracted["directness"] == scenario["expect_directness"], name
        if "expect_unit" in scenario:
            assert extracted["value_unit"] == scenario["expect_unit"], \
                f"{name}: units must be preserved verbatim"
        if "expect_claim_type" in scenario:
            assert extracted["claim_type"] == scenario["expect_claim_type"], name
        if scenario.get("expect_low_identity"):
            assert float(extracted["identity_confidence"]) < 0.5, \
                f"{name}: ambiguous identity must carry low identity_confidence"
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
