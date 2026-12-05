"""Tests for report structuring logic (pure Python - no OCR engine required)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.ocr_service import _group_boxes_into_lines
from services.report_service import structure_report_text, normalize_ocr_text

# Shaped like real EasyOCR output: one line per detected text box.
SAMPLE_REPORT = """CITY DIAGNOSTIC LABORATORY
Patient: Ravi Kumar
Age: 45 Years
Report Date: 12/09/2026
Patient ID: 88213
Creatinine 1.8 mg/dL 0.6 - 1.3
Urea 56 mg/dL 15 - 40
Sodium 138 mEq/L 135 - 145
Hemoglobin 10.2 g/dL 13.0 - 17.0"""


def _by_name(result):
    return {f["test_name"]: f for f in result["findings"]}


def test_structures_a_simple_report_line():
    result = structure_report_text("Creatinine 1.4 mg/dL 0.6-1.3 High")
    assert isinstance(result["findings"], list)


def test_empty_text_returns_no_findings():
    result = structure_report_text("")
    assert result["findings"] == []
    assert result["extraction_confidence"] == "low"


def test_flags_values_against_their_reference_range():
    found = _by_name(structure_report_text(SAMPLE_REPORT))
    assert found["Creatinine"]["flag"] == "high"
    assert found["Hemoglobin"]["flag"] == "low"
    assert found["Sodium"]["flag"] == "normal"


def test_demographics_are_not_reported_as_lab_values():
    """'Age: 45' matches the name+number shape but is not a test result."""
    names = _by_name(structure_report_text(SAMPLE_REPORT))
    for field in ("Age", "Patient ID", "Report Date"):
        assert field not in names


def test_abnormal_values_are_collected():
    result = structure_report_text(SAMPLE_REPORT)
    abnormal = {f["test_name"] for f in result["abnormal_values"]}
    assert "Creatinine" in abnormal
    assert "Hemoglobin" in abnormal
    assert "Sodium" not in abnormal


def test_units_are_captured():
    found = _by_name(structure_report_text(SAMPLE_REPORT))
    assert found["Creatinine"]["unit"] == "mg/dL"
    assert found["Hemoglobin"]["unit"] == "g/dL"


def test_prose_lines_are_not_reported_as_lab_values():
    """Advice text containing a number must not become a finding."""
    result = structure_report_text("Advice: Repeat renal function test after 2 weeks")
    assert result["findings"] == []


def test_value_with_neither_unit_nor_range_is_ignored():
    assert structure_report_text("Bed 12")["findings"] == []


# --- OCR character-confusion repair ---------------------------------------


def test_slash_confusion_in_units_is_repaired():
    """OCR reads the '/' in mg/dL as an 'l'; uncorrected, the unit is lost."""
    assert "mg/dL" in normalize_ocr_text("Creatinine 1.8 mgldL")
    assert "g/dL" in normalize_ocr_text("Hemoglobin 10.2 gldL")


def test_stray_comma_in_a_decimal_is_repaired():
    assert "1.3" in normalize_ocr_text("0.6 - 1,.3")


def test_repaired_unit_survives_into_the_finding():
    found = _by_name(structure_report_text("Creatinine 1.8 mgldL 0.6 - 1,.3"))
    assert found["Creatinine"]["unit"] == "mg/dL"
    assert found["Creatinine"]["flag"] == "high"


# --- Row reconstruction from OCR bounding boxes ---------------------------


def _box(x0, y0, x1, y1, text):
    return ([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, 0.99)


def test_boxes_on_the_same_visual_row_are_joined_left_to_right():
    """Detection OCR returns one box per table cell. Without regrouping them
    into rows, report_service sees 'Creatinine' and '1.8' on separate lines
    and finds nothing."""
    boxes = [
        _box(300, 100, 340, 124, "1.8"),      # deliberately out of order
        _box(40, 100, 180, 124, "Creatinine"),
        _box(450, 100, 520, 124, "mg/dL"),
        _box(40, 150, 180, 174, "Urea"),
        _box(300, 150, 340, 174, "56"),
    ]
    lines = _group_boxes_into_lines(boxes).split("\n")
    assert lines[0] == "Creatinine 1.8 mg/dL"
    assert lines[1] == "Urea 56"


def test_reconstructed_rows_parse_into_findings():
    boxes = [
        _box(40, 100, 180, 124, "Creatinine"),
        _box(300, 100, 340, 124, "1.8"),
        _box(450, 100, 520, 124, "mg/dL"),
        _box(600, 100, 700, 124, "0.6 - 1.3"),
    ]
    found = _by_name(structure_report_text(_group_boxes_into_lines(boxes)))
    assert found["Creatinine"]["flag"] == "high"


def test_empty_box_list_is_safe():
    assert _group_boxes_into_lines([]) == ""
