"""
Input router.

Decides which pipeline a request goes through. This is purely
structural/content-based routing - it must NEVER consult the RAG vector
database (that's for knowledge retrieval only, see rag/).

DESIGN NOTE - why the user's choice wins:

An earlier version of this router tried to guess "report vs. medical scan"
purely from an OCR text-density probe. That guess is unreliable, and worse,
it fails silently: if the OCR engine isn't installed the probe returns an
empty string, which looks exactly like a clean MRI, so every report got
routed into the image models. The UI now asks the user what they are
uploading, and an explicit choice is always honoured. The heuristic below
only runs as a fallback when no choice was made.

Routing outcomes (see utils/constants.py):
    text           - no file, just a question
    medical_image  - run the image classifiers
    report_image   - OCR + rule-based extraction, NO model
    unsupported    - we could not read the file at all
"""

import io
import re

from PIL import Image

from utils.constants import (
    INPUT_TYPE_TEXT,
    INPUT_TYPE_REPORT_IMAGE,
    INPUT_TYPE_MEDICAL_IMAGE,
    INPUT_TYPE_UNSUPPORTED,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Heuristic thresholds for the no-choice fallback only.
MIN_TEXT_CHARS_FOR_REPORT = 40
MIN_DIGIT_RATIO_FOR_REPORT = 0.03

# What the frontend may send as an explicit choice.
MODE_IMAGE = "image"
MODE_REPORT = "report"
VALID_MODES = (MODE_IMAGE, MODE_REPORT)


def route_input(
    text: str | None,
    file_bytes: bytes | None,
    filename: str | None,
    analysis_mode: str | None = None,
) -> dict:
    """Returns {"input_type": ..., "reason": ..., "modality_confident": bool}.

    analysis_mode is the user's explicit choice from the UI ("image" or
    "report"). When present it is always honoured.
    """
    has_text = bool(text and text.strip())
    has_file = bool(file_bytes)

    if not has_file:
        if has_text:
            return {
                "input_type": INPUT_TYPE_TEXT,
                "reason": "Text-only question.",
                "modality_confident": True,
            }
        return {
            "input_type": INPUT_TYPE_UNSUPPORTED,
            "reason": "Nothing was submitted. Type a question or attach a file.",
            "modality_confident": False,
        }

    # The file must at minimum be a readable image before we do anything else.
    try:
        Image.open(io.BytesIO(file_bytes)).verify()
    except Exception:  # noqa: BLE001
        return {
            "input_type": INPUT_TYPE_UNSUPPORTED,
            "reason": (
                "That file could not be opened as an image. Please upload a "
                "JPG, PNG, WEBP, BMP or TIFF file."
            ),
            "modality_confident": False,
        }

    if analysis_mode == MODE_REPORT:
        return {
            "input_type": INPUT_TYPE_REPORT_IMAGE,
            "reason": "You chose to analyze this as a medical report.",
            "modality_confident": True,
        }

    if analysis_mode == MODE_IMAGE:
        return {
            "input_type": INPUT_TYPE_MEDICAL_IMAGE,
            "reason": "You chose to analyze this as a medical image.",
            "modality_confident": True,
        }

    return _guess_image_kind(file_bytes)


def _guess_image_kind(file_bytes: bytes) -> dict:
    """Fallback used only when the UI didn't send an explicit choice.

    Unlike the previous version, an unavailable OCR engine is reported as
    'not confident' rather than being treated as evidence that the image is
    a scan - an empty probe means we learned nothing, not that we learned
    something.
    """
    probe_available = True
    try:
        from services.ocr_service import quick_text_probe

        probe = quick_text_probe(file_bytes)
        probe_available = probe["engine_available"]
        probe_text = probe["text"]
    except Exception as exc:  # noqa: BLE001
        logger.warning("OCR probe unavailable: %s", exc)
        probe_available, probe_text = False, ""

    if not probe_available:
        # No text signal at all. Default to the image pipeline (it is the
        # one that can run without extra dependencies), but say plainly
        # that this was a default, not a detection.
        return {
            "input_type": INPUT_TYPE_MEDICAL_IMAGE,
            "reason": (
                "Text extraction is unavailable, so this was analyzed as a medical "
                "image by default. If it is a report, choose 'Medical report' and upload again."
            ),
            "modality_confident": False,
        }

    text_len = len(probe_text.strip())
    digits = len(re.findall(r"\d", probe_text))
    digit_ratio = digits / max(text_len, 1)

    if text_len >= MIN_TEXT_CHARS_FOR_REPORT and digit_ratio >= MIN_DIGIT_RATIO_FOR_REPORT:
        return {
            "input_type": INPUT_TYPE_REPORT_IMAGE,
            "reason": f"Found {text_len} characters of text with numeric values - treated as a report.",
            "modality_confident": True,
        }

    if text_len < 10:
        return {
            "input_type": INPUT_TYPE_MEDICAL_IMAGE,
            "reason": "Almost no readable text - treated as a medical image.",
            "modality_confident": True,
        }

    return {
        "input_type": INPUT_TYPE_MEDICAL_IMAGE,
        "reason": (
            "Some text was found but not enough to be sure this is a report. "
            "Analyzed as a medical image - if it is a report, choose 'Medical report' and upload again."
        ),
        "modality_confident": False,
    }
