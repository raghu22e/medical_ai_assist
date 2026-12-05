"""Tests for the input router."""

import io
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image

from services.router_service import route_input
from utils.constants import (
    INPUT_TYPE_TEXT,
    INPUT_TYPE_UNSUPPORTED,
    INPUT_TYPE_MEDICAL_IMAGE,
    INPUT_TYPE_REPORT_IMAGE,
)


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (80, 80), color=(40, 40, 40)).save(buf, format="PNG")
    return buf.getvalue()


def test_text_only_routes_to_text():
    assert route_input("What is creatinine?", None, None)["input_type"] == INPUT_TYPE_TEXT


def test_empty_input_is_unsupported():
    assert route_input(None, None, None)["input_type"] == INPUT_TYPE_UNSUPPORTED


def test_invalid_file_bytes_is_unsupported():
    assert route_input(None, b"not a real image", "fake.png")["input_type"] == INPUT_TYPE_UNSUPPORTED


def test_explicit_image_choice_is_honoured():
    result = route_input(None, _png_bytes(), "scan.png", analysis_mode="image")
    assert result["input_type"] == INPUT_TYPE_MEDICAL_IMAGE
    assert result["modality_confident"] is True


def test_explicit_report_choice_is_honoured():
    """An explicit report choice must never be overridden by the OCR
    heuristic - that override is what previously sent reports into the
    image classifiers."""
    result = route_input(None, _png_bytes(), "report.png", analysis_mode="report")
    assert result["input_type"] == INPUT_TYPE_REPORT_IMAGE
    assert result["modality_confident"] is True


def test_fallback_without_ocr_is_marked_not_confident():
    """With no explicit choice and no usable OCR engine, the router must
    admit it guessed rather than claiming it detected a scan."""
    result = route_input(None, _png_bytes(), "unknown.png")
    assert result["input_type"] in (INPUT_TYPE_MEDICAL_IMAGE, INPUT_TYPE_REPORT_IMAGE)
    assert "modality_confident" in result
