"""
Grounded explanation layer.

Turns a completed analysis into the narrative the user actually reads:
what was found, what it means, why it happens, what to do next, and what
to ask a clinician. It also answers follow-up questions about an analysis
that has already run ("what caused this?", "is it serious?").



Every sentence of medical content here comes from one of exactly three
places:

  1. the analysis itself (a class label, a confidence, an extracted value)
  2. knowledge/*.json, a fixed reviewable corpus (services/knowledge_base.py)
  3. the RAG store, quoted as retrieved reference material

Nothing is generated freely. When the knowledge base has no entry for a
predicted class, the app says so plainly instead of producing fluent text
about a condition it knows nothing about. That trade - less fluency, no
fabrication - is the right one for medical content, and it is what lets
the app run with no API key at all.

If a real LLM provider is configured, services/llm_service.py still runs
and its prose is shown alongside this; this layer remains the factual
backbone either way.
"""

import re

from services import knowledge_base as kb
from utils.constants import LOW_CONFIDENCE_THRESHOLD
from utils.logger import get_logger

logger = get_logger(__name__)

URGENCY_LABELS = {
    "routine": "Routine - worth raising at a planned appointment",
    "prompt": "Prompt - arrange a medical review soon rather than waiting",
    "urgent": "Urgent - this needs specialist assessment quickly",
}


_GAP = r"\W+(?:\w+\W+){0,2}"

EMERGENCY_PATTERNS = [
    (rf"chest{_GAP}pain", "chest pain"),
    (rf"crushing{_GAP}chest", "chest pain"),
    (r"can(?:'|no)?t\s+breathe", "severe breathing difficulty"),
    (rf"(?:difficulty|trouble|struggling){_GAP}breath", "breathing difficulty"),
    (r"short(?:ness)? of breath at rest", "breathlessness at rest"),
    (r"\bunconscious\b", "loss of consciousness"),
    (r"\bpassed out\b", "loss of consciousness"),
    (r"\bfainted\b", "loss of consciousness"),
    (r"\bseizures?\b", "a seizure"),
    (r"\bconvulsion", "a seizure"),
    (r"\bstroke\b", "stroke symptoms"),
    (rf"face{_GAP}droop", "stroke symptoms"),
    (rf"(?:speech{_GAP}slurred|slurred{_GAP}speech)", "stroke symptoms"),
    (rf"sudden{_GAP}weakness", "sudden weakness"),
    (rf"(?:severe|worst|sudden){_GAP}headache", "a severe or sudden headache"),
    (rf"(?:coughing|cough)(?:ing)?{_GAP}blood", "coughing up blood"),
    (rf"vomit(?:ing)?{_GAP}blood", "vomiting blood"),
    (rf"sudden{_GAP}(?:vision loss|loss of vision|blind)", "sudden loss of vision"),
    (rf"curtain{_GAP}(?:over|across)", "a curtain across the vision"),
    (r"\bsuicidal\b", "thoughts of self-harm"),
]

_EMERGENCY_COMPILED = [(re.compile(p, re.IGNORECASE), d) for p, d in EMERGENCY_PATTERNS]

# Clinical documents are full of recorded negatives - "no chest pain",
# "denies seizures", "patient reports no shortness of breath". Firing the
# emergency banner on those would be both wrong and, repeated often
# enough, would teach the user to ignore the banner entirely.
_NEGATION = re.compile(
    r"\b(?:no|not|non|never|denies|denied|denying|without|nil|absent|negative for|free from|ruled out|rules out)\b",
    re.IGNORECASE,
)

# How far back from a match to look for a negation word.
_NEGATION_WINDOW = 40


def _is_negated(text: str, start: int) -> bool:
    window = text[max(0, start - _NEGATION_WINDOW) : start]
    # Don't look across sentence or clause boundaries.
    for boundary in (".", ";", "\n", ","):
        cut = window.rfind(boundary)
        if cut != -1:
            window = window[cut + 1 :]
    return bool(_NEGATION.search(window))


def detect_emergency(*texts: str | None) -> list[str]:
    """Emergency phrases found in any of the supplied text, skipping ones
    that are explicitly negated. Returns the human-readable descriptions,
    not the raw patterns."""
    found: list[str] = []
    for text in texts:
        if not text:
            continue
        for pattern, description in _EMERGENCY_COMPILED:
            if description in found:
                continue
            for match in pattern.finditer(text):
                if not _is_negated(text, match.start()):
                    found.append(description)
                    break
    return found


# ----------------------------------------------------------------------
# Image analysis
# ----------------------------------------------------------------------


def _confidence_phrase(confidence: float | None) -> str:
    if confidence is None:
        return "with no confidence score available"
    pct = round(confidence * 100)
    if confidence >= 0.85:
        return f"with high model confidence ({pct}%)"
    if confidence >= LOW_CONFIDENCE_THRESHOLD:
        return f"with moderate model confidence ({pct}%)"
    return f"with low model confidence ({pct}%), which is weak evidence"


def explain_image_analysis(image_analysis: dict, user_description: str | None = None) -> dict:
    """Narrative for a completed image analysis.

    image_analysis is the dict returned by
    services/model_service.py::predict_image().
    """
    detection = image_analysis.get("detection") or {}
    primary = image_analysis.get("primary")
    modality_label = image_analysis.get("selected_modality_label") or "medical image"

    narrative = {
        "what_we_found": "",
        "what_it_means": "",
        "why_it_happens": "",
        "what_to_do": [],
        "questions_for_clinician": [],
        "urgency": {"level": "routine", "note": ""},
        "knowledge_available": False,
        "condition_key": None,
    }

    # --- No usable result -------------------------------------------------
    if not primary:
        if image_analysis.get("modality_unsupported"):
            narrative["what_we_found"] = (
                f"The image was identified as {modality_label.lower()}, but no model for that "
                f"type of image is currently loaded, so it could not be analyzed."
            )
            narrative["what_it_means"] = (
                "The identification step worked - the system recognised what kind of image this is. "
                "It then deliberately stopped rather than passing it to a model built for a "
                "different part of the body, which would have produced a confident-looking but "
                "meaningless result."
            )
            narrative["what_to_do"] = [
                "Have this image reviewed by a qualified clinician.",
                "To enable this modality in the prototype, add its model file and turn it on in "
                "config/models_config.json.",
            ]
            return narrative

        if detection.get("modality") == "unknown":
            narrative["what_we_found"] = (
                "The uploaded image could not be confidently identified as an eye photograph, "
                "a skin photograph, or a brain scan, so no classifier was treated as applicable."
            )
            narrative["what_it_means"] = (
                "Rather than guess, the system declined to present any model's output as a finding. "
                "Running a model outside the image type it was trained on produces numbers that look "
                "confident but mean nothing."
            )
            narrative["what_to_do"] = [
                "Upload a clearer, well-lit, close-up image of the area of concern.",
                "Make sure the image shows only the relevant area, filling most of the frame.",
                "If this is a report or prescription rather than a photograph, choose 'Medical report' instead.",
            ]
        else:
            narrative["what_we_found"] = (
                f"This was identified as {modality_label.lower()}, but no model was able to analyze it."
            )
            narrative["what_it_means"] = (
                "The relevant model is either not loaded or failed to run. This is a setup issue "
                "with the prototype, not a finding about the image."
            )
            narrative["what_to_do"] = ["Check the Models panel to see which models are currently loaded."]
        return narrative

    predicted = primary.get("predicted_class")
    confidence = primary.get("confidence")
    model_name = primary.get("model_name", "the model")
    entry = kb.get_condition(predicted)

    # --- Found something, but the label is a placeholder ------------------
    if entry is None and primary.get("labels_verified") is False:
        narrative["what_we_found"] = (
            f"{model_name} identified this as {modality_label.lower()} and returned the class "
            f"'{predicted}' {_confidence_phrase(confidence)}."
        )
        narrative["what_it_means"] = (
            f"No background information is available for '{predicted}'. This model's class labels "
            f"have not been mapped to real condition names yet, so the label itself carries no "
            f"medical meaning - it is only an index into the model's output."
        )
        narrative["what_to_do"] = [
            "Have the image looked at by a qualified clinician, who can assess it properly.",
            "This prototype cannot tell you what this class corresponds to until its label file is completed.",
        ]
        narrative["questions_for_clinician"] = [
            "What does this area look like on examination?",
            "Is any further investigation needed?",
        ]
        return narrative

    # --- Found something with no knowledge entry --------------------------
    if entry is None:
        narrative["what_we_found"] = (
            f"{model_name} suggested '{predicted}' from {modality_label.lower()}, "
            f"{_confidence_phrase(confidence)}."
        )
        narrative["what_it_means"] = (
            f"This prototype does not hold background information about '{predicted}', so it will not "
            f"attempt to describe it. Describing a condition it has no reviewed source for would risk "
            f"stating something inaccurate."
        )
        narrative["what_to_do"] = [
            "Discuss this result with a qualified clinician, who can interpret it in context.",
        ]
        return narrative

    # --- Full grounded explanation ---------------------------------------
    narrative["knowledge_available"] = True
    narrative["condition_key"] = entry["_key"]

    narrative["what_we_found"] = (
        f"The image was automatically identified as {modality_label.lower()}, and {model_name} "
        f"then suggested a pattern consistent with {entry['_key'].title()}, {_confidence_phrase(confidence)}."
    )

    narrative["what_it_means"] = entry.get("what_it_is", "")
    if confidence is not None and confidence < LOW_CONFIDENCE_THRESHOLD:
        narrative["what_it_means"] += (
            " Because the model's confidence here is low, treat this as a prompt to get the image "
            "looked at properly rather than as an indication that this condition is present."
        )

    narrative["why_it_happens"] = entry.get("why_it_happens", "")

    what_to_do = []
    if entry.get("what_happens_next"):
        what_to_do.append(entry["what_happens_next"])
    what_to_do.append(
        "Take the original image, and this result, to a qualified clinician - an automated result "
        "is a prompt to get checked, not a substitute for being examined."
    )
    narrative["what_to_do"] = what_to_do

    narrative["questions_for_clinician"] = entry.get("questions_for_clinician", [])

    urgency = entry.get("urgency", "routine")
    narrative["urgency"] = {
        "level": urgency,
        "label": URGENCY_LABELS.get(urgency, URGENCY_LABELS["routine"]),
        "note": entry.get("urgency_note", ""),
    }

    # Risk factors and symptoms are useful context but only when we have them.
    narrative["risk_factors"] = entry.get("risk_factors", [])
    narrative["common_symptoms"] = entry.get("common_symptoms", [])

    return narrative


# ----------------------------------------------------------------------
# Report analysis
# ----------------------------------------------------------------------


def explain_report(structured: dict, user_description: str | None = None) -> dict:
    """Narrative for an OCR'd report. No model is involved anywhere here."""
    findings = structured.get("findings") or []
    abnormal = structured.get("abnormal_values") or []

    narrative = {
        "what_we_found": "",
        "what_it_means": "",
        "why_it_happens": "",
        "what_to_do": [],
        "questions_for_clinician": [],
        "urgency": {"level": "routine", "note": ""},
        "explained_values": [],
        "unrecognised_tests": [],
        "knowledge_available": False,
    }

    if not findings:
        narrative["what_we_found"] = (
            "Text was extracted from the document, but no recognisable test-name-and-value pairs were found."
        )
        narrative["what_it_means"] = (
            "This can happen with handwritten prescriptions, low-resolution photographs, unusual "
            "layouts, or documents that are not laboratory reports. The raw extracted text is shown "
            "above so you can check what was actually read."
        )
        narrative["what_to_do"] = [
            "Try a straight-on, well-lit photograph, or a PDF or scan if you have one.",
            "If this is a handwritten prescription, automated reading is unreliable - ask the pharmacy or prescriber to clarify.",
        ]
        return narrative

    narrative["knowledge_available"] = True
    plural = "value" if len(findings) == 1 else "values"

    if abnormal:
        names = ", ".join(sorted({f["test_name"] for f in abnormal}))
        narrative["what_we_found"] = (
            f"{len(findings)} test {plural} were read from this document. "
            f"{len(abnormal)} sat outside the reference range printed on the report itself: {names}."
        )
    else:
        narrative["what_we_found"] = (
            f"{len(findings)} test {plural} were read from this document. None of them fell outside "
            f"the reference range printed on the report."
        )

    # Per-value background, drawn only from the knowledge base.
    explained, unrecognised = [], []
    for finding in findings:
        name = finding.get("test_name", "")
        entry = kb.get_analyte(name)
        if entry is None:
            unrecognised.append(name)
            continue

        flag = (finding.get("flag") or "unknown").lower()
        if flag in ("high", "elevated"):
            meaning = entry.get("high_means", "")
            causes = entry.get("common_causes_high", [])
        elif flag in ("low", "decreased"):
            meaning = entry.get("low_means", "")
            causes = entry.get("common_causes_low", [])
        else:
            meaning = ""
            causes = []

        explained.append(
            {
                "test_name": name,
                "value": finding.get("value"),
                "unit": finding.get("unit", ""),
                "reference_range": finding.get("reference_range", ""),
                "flag": flag,
                "what_it_measures": entry.get("what_it_measures", ""),
                "what_this_direction_means": meaning,
                "common_causes": causes,
                "related_tests": entry.get("related_tests", []),
                "urgency_note": entry.get("urgency_note", ""),
            }
        )

    narrative["explained_values"] = explained
    narrative["unrecognised_tests"] = unrecognised

    if abnormal:
        narrative["what_it_means"] = (
            "A value outside the printed range is a flag to look at, not a diagnosis. Reference ranges "
            "are statistical - a proportion of entirely healthy people fall outside them - and a single "
            "result is interpreted against the person's history, symptoms, medicines and previous results. "
            "Only the clinician who requested these tests can do that."
        )
        narrative["why_it_happens"] = (
            "The section below sets out, for each flagged test, what that test measures and what commonly "
            "moves it in that direction. These are general possibilities, not conclusions about this person."
        )
    else:
        narrative["what_it_means"] = (
            "Values sitting inside the reference range are reassuring for the specific tests that were "
            "performed, but they say nothing about anything that was not tested. If you have symptoms, "
            "they still need assessing."
        )

    what_to_do = [
        "Go through this report with the clinician who requested it - they have the context these numbers need.",
    ]
    if narrative["unrecognised_tests"]:
        what_to_do.append(
            "Some test names were not recognised by this prototype, so no background is shown for them. "
            "Check the original document for those."
        )
    what_to_do.append(
        "Do not start, stop, or change any medication based on this summary."
    )
    narrative["what_to_do"] = what_to_do

    questions = [
        "What do these results mean in my particular case?",
        "Do any of these need repeating, and if so when?",
    ]
    if abnormal:
        questions.insert(0, f"What is causing the {'values' if len(abnormal) > 1 else 'value'} that came back outside the range?")
        questions.append("Do these results change anything about my current treatment or follow-up?")
    narrative["questions_for_clinician"] = questions

    # Urgency is taken from the knowledge base for the flagged tests only.
    urgency_notes = [
        e["urgency_note"] for e in explained if e["flag"] in ("high", "low", "abnormal") and e["urgency_note"]
    ]
    if urgency_notes:
        narrative["urgency"] = {
            "level": "prompt",
            "label": URGENCY_LABELS["prompt"],
            "note": " ".join(dict.fromkeys(urgency_notes)),
        }
    else:
        narrative["urgency"] = {
            "level": "routine",
            "label": URGENCY_LABELS["routine"],
            "note": "Nothing here indicates urgency, but this summary is not a clinical review.",
        }

    return narrative
