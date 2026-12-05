"""
Direct, single-purpose analysis endpoints. These bypass the router and
call one pipeline explicitly - useful for testing/demoing each pipeline
in isolation, separately from the full /api/chat conversational flow.
"""

from flask import Blueprint, request, session

from services.text_service import process_text_query
from services.ocr_service import extract_text
from services.report_service import structure_report_text
from services.image_service import load_and_validate, basic_quality_check
from services.model_service import predict_image
from services.rag_service import get_relevant_context
from services.llm_service import generate_response
from services.firebase_service import get_firebase_service
from utils.auth import login_required_api
from utils.validators import allowed_image_file
from utils.api_response import ok, err
from utils.logger import get_logger

logger = get_logger(__name__)
analysis_bp = Blueprint("analysis", __name__)


def _current_language() -> str:
    service = get_firebase_service()
    user = service.get_user_by_id(session["user_id"])
    return (user or {}).get("preferred_language", "English")


@analysis_bp.route("/api/analyze/text", methods=["POST"])
@login_required_api
def analyze_text():
    data = request.get_json(silent=True) or {}
    result = process_text_query(data.get("text", ""))
    if not result["valid"]:
        return err("EMPTY_TEXT", result["error"], 400)

    language = _current_language()
    rag_context = get_relevant_context(result["cleaned_text"])
    llm_result = generate_response(
        {
            "question": result["cleaned_text"],
            "history": [],
            "input_type": "text",
            "prediction": None,
            "report_findings": [],
            "rag_context": rag_context,
            "language": language,
        }
    )
    return ok({"text": llm_result["text"], "provider": llm_result["provider"], "rag_context": rag_context})


@analysis_bp.route("/api/analyze/report", methods=["POST"])
@login_required_api
def analyze_report():
    if "file" not in request.files or not request.files["file"].filename:
        return err("MISSING_FILE", "A report image file is required.", 400)
    file = request.files["file"]
    if not allowed_image_file(file.filename):
        return err("UNSUPPORTED_FILE_TYPE", "Unsupported file type.", 400)

    file_bytes = file.read()
    ocr_result = extract_text(file_bytes)
    if not ocr_result["success"]:
        return err("OCR_FAILED", ocr_result["error"], 422)

    structured = structure_report_text(ocr_result["text"])

    # No model runs on a report. Reports are OCR + rule-based extraction
    # only - see services/model_service.py for why there is no report model.
    return ok(
        {
            "extracted_text": structured["raw_text"],
            "analysis": structured,
            "ocr_engine": ocr_result["engine"],
            "model_used": None,
        }
    )


@analysis_bp.route("/api/analyze/image", methods=["POST"])
@login_required_api
def analyze_image():
    if "file" not in request.files or not request.files["file"].filename:
        return err("MISSING_FILE", "A medical image file is required.", 400)
    file = request.files["file"]
    if not allowed_image_file(file.filename):
        return err("UNSUPPORTED_FILE_TYPE", "Unsupported file type.", 400)

    image, error = load_and_validate(file.read())
    if error:
        return err("INVALID_IMAGE", error, 422)

    subtype = request.form.get("image_subtype") or None
    quality = basic_quality_check(image)
    analysis = predict_image(image, subtype=subtype)
    return ok({"analysis": analysis, "quality": quality})


@analysis_bp.route("/api/models", methods=["GET"])
@login_required_api
def api_models():
    """What the UI uses to build the modality picker, so it never offers a
    modality that has no working model behind it."""
    from services.model_service import get_model_info
    from services.ocr_service import engine_status
    from services.modality_detector import detector_status

    from config.config import config as cfg

    info = get_model_info()
    return ok(
        {
            "models": info["models"],
            "modalities": info["available_modalities"],
            "ocr": engine_status(),
            "detection": detector_status(),
            "youtube": {"configured": cfg.YOUTUBE_CONFIGURED},
        }
    )
