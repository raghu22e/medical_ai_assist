"""Tests for the grounded explanation and follow-up layers.

The property that matters most here is negative: when the knowledge base
has nothing to say, the app must say so rather than producing fluent text
about a condition it has no source for.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services import knowledge_base as kb
from services.explainer import detect_emergency, explain_image_analysis, explain_report
from services.followup_service import answer_followup, classify_intent, is_followup


def _image_analysis(predicted, labels_verified=False, confidence=0.9):
    return {
        "detection": {"modality": "eye_image", "confidence": 0.9, "looks_medical": True},
        "modality_known": True,
        "selected_modality": "eye_image",
        "selected_modality_label": "Eye / retinal photograph",
        "primary": {
            "model_name": "Eye Model",
            "predicted_class": predicted,
            "confidence": confidence,
            "labels_verified": labels_verified,
        },
        "results": [],
        "models_agree": None,
        "any_model_ran": True,
    }


# --- Knowledge base --------------------------------------------------------


def test_condition_lookup_is_tolerant_of_label_formatting():
    assert kb.get_condition("glioma_tumor") is not None
    assert kb.get_condition("Diabetic Retinopathy") is not None
    assert kb.get_condition("CATARACT") is not None


def test_placeholder_class_labels_have_no_knowledge_entry():
    """'class_5' is an index, not a condition - it must never resolve."""
    assert kb.get_condition("class_5") is None
    assert kb.get_condition("class_0") is None


def test_analyte_lookup_handles_ocr_style_names():
    assert kb.get_analyte("S. Creatinine (serum)")["_key"] == "creatinine"
    assert kb.get_analyte("Glucose Fasting")["_key"] == "glucose"


def test_unknown_names_return_nothing():
    assert kb.get_condition("Sparkling Widget Disease") is None
    assert kb.get_analyte("Widgetase") is None


# --- Image explanation -----------------------------------------------------


def test_known_condition_produces_a_grounded_explanation():
    narrative = explain_image_analysis(_image_analysis("Diabetic Retinopathy"))
    assert narrative["knowledge_available"] is True
    assert narrative["why_it_happens"]
    assert narrative["questions_for_clinician"]
    assert narrative["urgency"]["level"] in ("routine", "prompt", "urgent")


def test_unnamed_class_is_not_described_as_a_condition():
    """The skin model returns class_0..class_8 until its labels are filled
    in. The app must refuse to invent meaning for those."""
    narrative = explain_image_analysis(_image_analysis("class_5"))
    assert narrative["knowledge_available"] is False
    assert not narrative["why_it_happens"]
    assert "no background information" in narrative["what_it_means"].lower()


def test_low_confidence_is_called_out_in_the_explanation():
    narrative = explain_image_analysis(_image_analysis("Cataract", confidence=0.3))
    assert "low" in narrative["what_we_found"].lower()


def test_unidentified_image_explains_why_nothing_ran():
    analysis = {
        "detection": {"modality": "unknown", "looks_medical": True},
        "modality_known": False,
        "primary": None,
        "results": [],
    }
    narrative = explain_image_analysis(analysis)
    assert "could not be confidently identified" in narrative["what_we_found"]
    assert narrative["what_to_do"]


def test_detected_modality_with_no_model_is_explained_as_such():
    analysis = {
        "detection": {"modality": "brain_image", "looks_medical": True},
        "modality_known": True,
        "modality_unsupported": True,
        "selected_modality_label": "Brain MRI / CT scan",
        "primary": None,
        "results": [],
    }
    narrative = explain_image_analysis(analysis)
    assert "no model" in narrative["what_we_found"].lower()


# --- Report explanation ----------------------------------------------------

SAMPLE_STRUCTURED = {
    "findings": [
        {"test_name": "Creatinine", "value": 1.8, "unit": "mg/dL", "reference_range": "0.6 - 1.3", "flag": "high"},
        {"test_name": "Hemoglobin", "value": 10.2, "unit": "g/dL", "reference_range": "13.0 - 17.0", "flag": "low"},
    ],
    "abnormal_values": [
        {"test_name": "Creatinine", "flag": "high"},
        {"test_name": "Hemoglobin", "flag": "low"},
    ],
}


def test_report_explanation_covers_each_recognised_value():
    narrative = explain_report(SAMPLE_STRUCTURED)
    names = {v["test_name"] for v in narrative["explained_values"]}
    assert names == {"Creatinine", "Hemoglobin"}


def test_report_explanation_matches_direction_to_the_flag():
    narrative = explain_report(SAMPLE_STRUCTURED)
    by_name = {v["test_name"]: v for v in narrative["explained_values"]}
    assert by_name["Creatinine"]["common_causes"]
    assert by_name["Hemoglobin"]["common_causes"]
    assert "anaemia" in by_name["Hemoglobin"]["what_this_direction_means"].lower()


def test_report_never_states_a_diagnosis():
    narrative = explain_report(SAMPLE_STRUCTURED)
    assert "not a diagnosis" in narrative["what_it_means"].lower()


def test_unrecognised_tests_are_listed_not_invented():
    structured = {
        "findings": [{"test_name": "Widgetase", "value": 5, "unit": "U/L", "reference_range": "1 - 3", "flag": "high"}],
        "abnormal_values": [{"test_name": "Widgetase", "flag": "high"}],
    }
    narrative = explain_report(structured)
    assert narrative["explained_values"] == []
    assert "Widgetase" in narrative["unrecognised_tests"]


def test_empty_report_explains_the_failure():
    narrative = explain_report({"findings": [], "abnormal_values": []})
    assert "no recognisable" in narrative["what_we_found"].lower()


# --- Emergency detection ---------------------------------------------------


def test_emergency_phrases_are_detected():
    assert detect_emergency("I have crushing chest pain right now")
    assert detect_emergency("my face is drooping and speech is slurred")


def test_ordinary_text_is_not_flagged_as_an_emergency():
    assert detect_emergency("I have had a mild cough for a few days") == []
    assert detect_emergency("routine annual blood test results") == []


def test_recorded_negatives_do_not_trigger_the_emergency_banner():
    """Clinical documents are full of 'no chest pain' / 'denies seizures'.
    Firing on those would train the user to ignore the banner."""
    assert detect_emergency("no chest pain reported") == []
    assert detect_emergency("Patient denies chest pain and seizures.") == []
    assert detect_emergency("Negative for stroke.") == []


def test_a_real_symptom_after_a_negated_one_still_fires():
    assert detect_emergency("No shortness of breath at rest. Chest pain since morning.")
    assert detect_emergency("History: no seizures. Currently having a seizure.")


# --- Follow-up questions ---------------------------------------------------


def test_intent_classification():
    assert classify_intent("what caused this?") == "cause"
    assert classify_intent("is this serious?") == "urgency"
    assert classify_intent("what should I do now?") == "next_steps"
    assert classify_intent("what are the symptoms?") == "symptoms"
    assert classify_intent("what happened?") == "what_happened"
    assert classify_intent("who won the cricket match") is None


def _history_with_analysis(condition="Diabetic Retinopathy"):
    return [
        {"role": "user", "content": "[uploaded file: eye.png]", "metadata": {"input_type": "upload"}},
        {
            "role": "assistant",
            "content": "found something",
            "metadata": {
                "input_type": "medical_image",
                "analysis": {"narrative": explain_image_analysis(_image_analysis(condition))},
            },
        },
    ]


def test_followup_is_answered_from_the_previous_analysis():
    answer = answer_followup("what caused this?", _history_with_analysis())
    assert answer is not None
    assert "retinopathy" in answer["heading"].lower()
    assert answer["intent"] == "cause"


def test_followup_requires_a_previous_analysis():
    assert answer_followup("what caused this?", []) is None


def test_general_question_is_not_hijacked_as_a_followup():
    """A standalone question must still go through the normal pipeline."""
    history = _history_with_analysis()
    assert is_followup("what causes high blood pressure in older adults generally?", history) is False


def test_followup_declines_when_no_background_exists():
    """After an unnamed-class result there is nothing to ground an answer
    in, so the app must say so rather than improvise."""
    answer = answer_followup("what caused this?", _history_with_analysis(condition="class_5"))
    assert answer is not None
    assert "no background" in answer["heading"].lower()
