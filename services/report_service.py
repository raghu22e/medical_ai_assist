"""
Turns raw OCR text from a medical report into structured findings.

Medical reports vary wildly in layout, so this uses tolerant regex
patterns rather than assuming one fixed format. It intentionally does
NOT attempt a diagnosis - it only extracts what's plausibly a test
result line, flags whether it looks out of range, and leaves
interpretation to the RAG + LLM stage.
"""

import re

from utils.logger import get_logger

logger = get_logger(__name__)

# Matches lines roughly like:
#   "Creatinine   1.4   mg/dL   0.6-1.3   High"
#   "Hemoglobin: 11.2 g/dL (Normal: 13.0-17.0)"
_RESULT_LINE = re.compile(
    r"""
    (?P<name>[A-Za-z][A-Za-z0-9 /\-\(\)]{2,40}?)\s*[:\-]?\s+
    (?P<value>-?\d+(?:\.\d+)?)\s*
    (?P<unit>%|mg/dL|g/dL|mmol/L|IU/L|U/L|cells/mcL|mL/min|ng/mL|mEq/L|/uL|bpm|mmHg)?\s*
    (?:\(?\s*(?:ref(?:erence)?(?:\s*range)?:?\s*)?(?P<range>\d+(?:\.\d+)?\s*[-to]{1,3}\s*\d+(?:\.\d+)?)\s*\)?)?
    \s*(?P<flag>high|low|abnormal|normal|elevated|decreased)?
    """,
    re.IGNORECASE | re.VERBOSE,
)


# Lines that match the "name + number" shape but are demographics, dates or
# admin fields rather than test results. Without this, "Age: 45" is reported
# as a lab value with an unknown reference range.
_NON_TEST_FIELDS = {
    "age",
    "sex",
    "gender",
    "date",
    "report date",
    "collection date",
    "sample date",
    "dob",
    "date of birth",
    "phone",
    "mobile",
    "contact",
    "patient id",
    "lab id",
    "uhid",
    "mrn",
    "reg no",
    "registration no",
    "bill no",
    "invoice",
    "page",
    "pin",
    "pincode",
    "room",
    "ward",
    "bed",
    "years",
    "yrs",
}


# Free-text lines that often contain a number ("review in 2 weeks",
# "method: immunoassay") and would otherwise be read as a test result.
_PROSE_PREFIXES = (
    "advice",
    "note",
    "notes",
    "comment",
    "comments",
    "remark",
    "remarks",
    "impression",
    "interpretation",
    "method",
    "instruction",
    "instructions",
    "please",
    "repeat",
    "review",
    "follow up",
    "followup",
    "suggested",
    "recommendation",
    "printed",
    "verified",
    "authorized",
)

# Real analyte names are short. "Repeat renal function test after" is prose.
_MAX_TEST_NAME_WORDS = 5


def _is_test_name(name: str) -> bool:
    cleaned = name.strip().lower().strip(":-. ")
    if not cleaned or cleaned in _NON_TEST_FIELDS:
        return False
    if len(cleaned.split()) > _MAX_TEST_NAME_WORDS:
        return False
    if cleaned.startswith(_PROSE_PREFIXES):
        return False
    # "Patient Age", "Sample Collection Date" etc.
    return not any(
        cleaned.endswith(f" {field}") or cleaned.startswith(f"{field} ")
        for field in _NON_TEST_FIELDS
    )


# OCR reliably confuses the "/" in unit strings with "l", "I" or "1", and
# sprinkles stray commas into decimal numbers. Left uncorrected, "mgldL"
# simply fails the unit pattern and the value is reported with no unit.
_OCR_UNIT_FIXES = [
    (re.compile(r"\bmg[lI1|]d[lI1L]\b", re.IGNORECASE), "mg/dL"),
    (re.compile(r"\bg[lI1|]d[lI1L]\b", re.IGNORECASE), "g/dL"),
    (re.compile(r"\bmEq[lI1|]L\b", re.IGNORECASE), "mEq/L"),
    (re.compile(r"\bmmol[lI1|]L\b", re.IGNORECASE), "mmol/L"),
    (re.compile(r"\bIU[lI1|]L\b"), "IU/L"),
    (re.compile(r"\bng[lI1|]mL\b", re.IGNORECASE), "ng/mL"),
    (re.compile(r"\bmL[lI1|]min\b", re.IGNORECASE), "mL/min"),
    (re.compile(r"\bcells[lI1|]mcL\b", re.IGNORECASE), "cells/mcL"),
    # "0.6 - 1,.3" / "13,0" -> strip a comma that sits against a decimal point
    # or between digits in what is clearly one number.
    (re.compile(r"(?<=\d),(?=\.\d)"), ""),
    (re.compile(r"(?<=\d),(?=\d)"), "."),
]


def normalize_ocr_text(raw_text: str) -> str:
    """Repairs the small, predictable character confusions OCR makes in
    clinical units and numbers. Deliberately conservative - it only rewrites
    strings that already look like a known unit, never arbitrary words, so
    it cannot invent a measurement that wasn't on the page."""
    text = raw_text
    for pattern, replacement in _OCR_UNIT_FIXES:
        text = pattern.sub(replacement, text)
    return text


def _infer_flag(value: float, range_str: str | None, explicit_flag: str | None) -> str:
    if explicit_flag:
        return explicit_flag.lower()
    if not range_str:
        return "unknown"
    try:
        parts = re.split(r"[-to]{1,3}", range_str)
        low, high = float(parts[0]), float(parts[1])
        if value < low:
            return "low"
        if value > high:
            return "high"
        return "normal"
    except (ValueError, IndexError):
        return "unknown"


def structure_report_text(raw_text: str) -> dict:
    """Best-effort extraction. Never claims completeness or certainty -
    downstream RAG/LLM stages must treat this as a partial structured hint,
    not ground truth, and must not diagnose from a single value."""
    findings = []
    text = normalize_ocr_text(raw_text)
    for match in _RESULT_LINE.finditer(text):
        name = match.group("name").strip()
        if len(name) < 3 or not _is_test_name(name):
            continue
        try:
            value = float(match.group("value"))
        except (TypeError, ValueError):
            continue

        range_str = match.group("range")
        unit = match.group("unit")
        # A bare "word + number" with neither a unit nor a reference range is
        # far more likely to be prose than a measurement. Requiring one of
        # the two is what keeps sentences out of the results table.
        if not unit and not range_str and not match.group("flag"):
            continue
        flag = _infer_flag(value, range_str, match.group("flag"))
        findings.append(
            {
                "test_name": name,
                "value": value,
                "unit": unit or "",
                "reference_range": range_str or "",
                "flag": flag,
            }
        )

    abnormal_values = [f for f in findings if f.get("flag") in ("high", "low", "abnormal")]

    return {
        "raw_text": raw_text,
        "findings": findings,
        "tests": findings,  # alias matching the spec's "tests" field name
        "abnormal_values": abnormal_values,
        "extraction_confidence": "low" if len(findings) == 0 else "partial",
        "note": (
            "Automated extraction from an image is imperfect and may miss or "
            "misread values. This structuring is a best-effort aid, not a "
            "verified transcription of the original report."
        ),
    }
