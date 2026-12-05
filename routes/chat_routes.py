"""
Central chat controller.

Implements the full workflow:
  INPUT -> ROUTER -> PIPELINE (text/report/image) -> RAG -> LLM -> YOUTUBE -> RESPONSE
"""

from flask import Blueprint, render_template, request, session

from services.router_service import route_input
from services.text_service import process_text_query
from services.ocr_service import extract_text
from services.report_service import structure_report_text
from services.image_service import load_and_validate, basic_quality_check
from services.model_service import predict_image
from services.explainer import explain_image_analysis, explain_report, detect_emergency
from services.followup_service import answer_followup
from services.rag_service import get_relevant_context
from services.llm_service import generate_response
from services.youtube_service import get_recommended_videos
from services.firebase_service import get_firebase_service
from config.config import config
from schemas.chat_schema import chat_response
from utils.auth import login_required_page, login_required_api
from utils.validators import allowed_image_file
from utils.api_response import ok, err
from utils.constants import (
    INPUT_TYPE_TEXT,
    INPUT_TYPE_REPORT_IMAGE,
    INPUT_TYPE_MEDICAL_IMAGE,
    INPUT_TYPE_UNSUPPORTED,
    MEDICAL_DISCLAIMER,
)
from utils.logger import get_logger

logger = get_logger(__name__)
chat_bp = Blueprint("chat", __name__)

# How far back to look for the most recent analysis when resolving a
# follow-up question. Generous, because a user may ask several questions
# about one result before uploading anything else.
ANALYSIS_LOOKBACK = 60


@chat_bp.route("/chat", methods=["GET"])
@login_required_page
def chat_page():
    from services.i18n_service import available_languages, language_code, strings_for

    service = get_firebase_service()
    user = service.get_user_by_id(session["user_id"]) or {}
    language = user.get("preferred_language", "English")

    # Strings are rendered into the page AND handed to the frontend, so the
    # first paint is already translated - no flash of English before the
    # JavaScript catches up.
    return render_template(
        "chat.html",
        t=strings_for(language),
        lang=language,
        lang_code=language_code(language),
        languages=available_languages(),
    )


@chat_bp.route("/api/i18n/<language>", methods=["GET"])
@login_required_api
def api_i18n(language: str):
    """Interface strings for a language. Fetched when the user switches,
    so every already-rendered message can be redrawn in the new language
    without a page reload."""
    from services.i18n_service import language_code, strings_for

    return ok({"language": language, "code": language_code(language), "strings": strings_for(language)})


def _parse_llm_sections(text: str) -> dict:
    """Splits the LLM's labeled-section output into parts for the UI.
    Falls back gracefully if the model didn't follow the exact format."""
    sections = {"summary": "", "explanation": "", "precautions": "", "professional_care": ""}
    labels = [
        ("summary", "Summary:"),
        ("explanation", "Explanation:"),
        ("precautions", "Precautions:"),
        ("professional_care", "When to Seek Professional Care:"),
    ]
    remaining = text
    for i, (key, label) in enumerate(labels):
        if label in remaining:
            _, _, remaining_after = remaining.partition(label)
            next_label = labels[i + 1][1] if i + 1 < len(labels) else None
            if next_label and next_label in remaining_after:
                value, _, remaining = remaining_after.partition(next_label)
                remaining = next_label + remaining
            else:
                value = remaining_after
            sections[key] = value.strip()
    if not any(sections.values()):
        sections["summary"] = text.strip()
    return sections


def run_pipeline(
    text: str | None,
    file_bytes: bytes | None,
    filename: str | None,
    language: str,
    history: list[dict],
    image_subtype: str | None = None,
    analysis_mode: str | None = None,
    analysis_history: list[dict] | None = None,
) -> dict:
    """Shared by /api/chat and the individual /api/analyze/* endpoints.

    analysis_mode is the user's explicit "image" vs "report" choice - the
    only thing they are asked. Which KIND of medical image it is (eye, skin
    or brain) is worked out automatically by services/modality_detector.py;
    image_subtype only exists as an override for the direct API and tests.
    """
    routing = route_input(text, file_bytes, filename, analysis_mode=analysis_mode)
    input_type = routing["input_type"]

    prediction = None
    experimental_predictions = []
    report_findings = []
    analysis_for_response = {}
    extracted_text = None
    question_for_llm = text

    # A question with no file that refers back to the last analysis
    # ("what caused this?") is answered from that analysis rather than
    # restarting the pipeline from scratch.
    if input_type == INPUT_TYPE_TEXT and not file_bytes:
        followup = answer_followup(text, analysis_history if analysis_history is not None else history)
        if followup:
            return chat_response(
                input_type=INPUT_TYPE_TEXT,
                analysis={"followup": followup},
                summary=followup["heading"],
                explanation=followup["body"],
                precautions=[],
                professional_care=[MEDICAL_DISCLAIMER],
                youtube=[],
                language=language,
            )

    if input_type == INPUT_TYPE_UNSUPPORTED:
        return chat_response(
            input_type=input_type,
            analysis={"reason": routing["reason"]},
            summary="This input couldn't be processed.",
            explanation=routing["reason"],
            precautions=[],
            professional_care=[MEDICAL_DISCLAIMER],
            youtube=[],
            language=language,
        )

    if input_type == INPUT_TYPE_TEXT:
        result = process_text_query(text, history)
        if not result["valid"]:
            return chat_response(
                input_type=input_type,
                analysis={},
                summary=result["error"],
                explanation="",
                precautions=[],
                professional_care=[],
                youtube=[],
                language=language,
            )
        question_for_llm = result["cleaned_text"]

    elif input_type == INPUT_TYPE_REPORT_IMAGE:
        # NOTE: no classification model is involved here, by design. A report
        # is read with OCR and parsed with rules - nothing predicts from it.
        ocr_result = extract_text(file_bytes)
        if not ocr_result["success"]:
            return chat_response(
                input_type=input_type,
                analysis={"ocr_engine_available": ocr_result["engine_available"]},
                summary=(
                    "Text extraction isn't set up yet."
                    if not ocr_result["engine_available"]
                    else "This document couldn't be read reliably."
                ),
                explanation=ocr_result["error"] or "Text extraction failed.",
                precautions=[],
                professional_care=[MEDICAL_DISCLAIMER],
                youtube=[],
                language=language,
            )

        structured = structure_report_text(ocr_result["text"])
        report_findings = structured["findings"]
        extracted_text = structured["raw_text"]

        if len((extracted_text or "").strip()) < 25:
            return chat_response(
                input_type=input_type,
                analysis={"extraction_confidence": "none"},
                summary="This document couldn't be read reliably.",
                explanation=(
                    "Almost no text could be extracted. Please upload a clearer, "
                    "well-lit, straight-on photo or a higher-resolution scan."
                ),
                precautions=[],
                professional_care=[MEDICAL_DISCLAIMER],
                youtube=[],
                language=language,
                extracted_text=extracted_text,
            )

        analysis_for_response = {
            "tests": structured["tests"],
            "findings": report_findings,
            "abnormal_values": structured["abnormal_values"],
            "extraction_confidence": structured["extraction_confidence"],
            "note": structured["note"],
            "ocr_engine": ocr_result["engine"],
            "narrative": explain_report(structured, user_description=text),
        }
        question_for_llm = text or "Please explain my uploaded medical report."

    elif input_type == INPUT_TYPE_MEDICAL_IMAGE:
        image, error = load_and_validate(file_bytes)
        if error:
            return chat_response(
                input_type=input_type,
                analysis={},
                summary="This image couldn't be processed.",
                explanation=error,
                precautions=[],
                professional_care=[MEDICAL_DISCLAIMER],
                youtube=[],
                language=language,
            )

        quality = basic_quality_check(image)
        image_analysis = predict_image(image, subtype=image_subtype)
        prediction = image_analysis["primary"]
        experimental_predictions = [
            r for r in image_analysis["results"] if r["status"] == "experimental" and r["success"]
        ]

        analysis_for_response = {
            # Ranked, standardized results - the UI renders these directly.
            "results": image_analysis["results"],
            "detection": image_analysis.get("detection"),
            "modality_known": image_analysis["modality_known"],
            "selected_modality": image_analysis["selected_modality"],
            "selected_modality_label": image_analysis.get("selected_modality_label"),
            "models_agree": image_analysis["models_agree"],
            "any_model_ran": image_analysis["any_model_ran"],
            "narrative": explain_image_analysis(image_analysis, user_description=text),
            # Flat aliases for the primary applicable result.
            "condition": prediction.get("predicted_class") if prediction else None,
            "confidence": prediction.get("confidence") if prediction else None,
            "model_id": prediction.get("model_id") if prediction else None,
            "model_name": prediction.get("model_name") if prediction else None,
            "findings": [],
            "quality_warnings": quality["warnings"],
            "model_available": bool(prediction),
            "disclaimer": (
                "Prototype model output for research and education. This is not a "
                "medical diagnosis."
            ),
        }
        question_for_llm = text or "Please explain this medical image analysis."

    rag_query = question_for_llm or (
        prediction.get("predicted_class") if prediction else ""
    ) or " ".join(f["test_name"] for f in report_findings)
    rag_context = get_relevant_context(rag_query)

    llm_result = generate_response(
        {
            "question": question_for_llm,
            "history": history,
            "input_type": input_type,
            "prediction": prediction,
            "experimental_predictions": experimental_predictions,
            "report_findings": report_findings,
            "rag_context": rag_context,
            "language": language,
        }
    )
    sections = _parse_llm_sections(llm_result["text"])

    # `text`, not question_for_llm: the latter falls back to an internal
    # placeholder ("Please explain this medical image analysis.") when the
    # user typed nothing, and searching YouTube for that returns comedy
    # clips. Only what the user actually wrote is a real search topic.
    videos = get_recommended_videos(
        question=text,
        prediction=prediction,
        report_findings=report_findings,
        rag_context=rag_context,
        language=language,
    )

    precautions_list = [p.strip("- ").strip() for p in sections["precautions"].split("\n") if p.strip()]
    professional_care_list = [
        p.strip("- ").strip() for p in sections["professional_care"].split("\n") if p.strip()
    ] or [MEDICAL_DISCLAIMER]

    # The grounded narrative (services/explainer.py) is the primary answer
    # whenever there is one: every sentence of it traces back to the
    # analysis or to knowledge/*.json. The generative provider only leads
    # when a real one is configured - the built-in mock emits placeholder
    # text, which would be strictly worse than the grounded version.
    narrative = analysis_for_response.get("narrative")
    if narrative and narrative.get("what_we_found"):
        summary = narrative["what_we_found"]
        explanation = narrative.get("what_it_means", "")
        precautions_list = list(narrative.get("what_to_do") or []) or precautions_list

        urgency = narrative.get("urgency") or {}
        care = [note for note in (urgency.get("note"),) if note]
        care.append(MEDICAL_DISCLAIMER)
        professional_care_list = care

        if config.LLM_PROVIDER != "mock" and sections.get("explanation"):
            analysis_for_response["generated_commentary"] = sections["explanation"]
    else:
        summary = sections["summary"]
        explanation = sections["explanation"]

    # Emergency phrases in what the user typed, or in the report text, take
    # priority over everything else on the page.
    emergencies = detect_emergency(text, extracted_text)
    if emergencies:
        analysis_for_response["emergency"] = {
            "detected": emergencies,
            "message": (
                "You mentioned " + ", ".join(emergencies) + ". If this is happening now, "
                "seek emergency medical care immediately - call your local emergency number "
                "or go to an emergency department. Do not wait for anything on this page."
            ),
        }

    # Tell the user how their upload was interpreted, and whether that was a
    # confident determination or a fallback default.
    analysis_for_response["routing_note"] = routing["reason"]
    analysis_for_response["routing_confident"] = routing.get("modality_confident", True)

    return chat_response(
        input_type=input_type,
        analysis=analysis_for_response,
        summary=summary,
        explanation=explanation,
        precautions=precautions_list,
        professional_care=professional_care_list,
        youtube=videos,
        language=language,
        extracted_text=extracted_text,
    )


@chat_bp.route("/api/chat", methods=["POST"])
@login_required_api
def api_chat():
    user_id = session["user_id"]
    service = get_firebase_service()
    user = service.get_user_by_id(user_id)
    language = (user or {}).get("preferred_language", "English")

    json_body = request.get_json(silent=True) or {}
    text = request.form.get("message") or json_body.get("message")
    image_subtype = request.form.get("image_subtype") or json_body.get("image_subtype")
    analysis_mode = request.form.get("analysis_mode") or json_body.get("analysis_mode")
    conversation_id = request.form.get("conversation_id") or json_body.get("conversation_id")

    file_bytes, filename = None, None
    if "file" in request.files and request.files["file"].filename:
        file = request.files["file"]
        filename = file.filename
        if not allowed_image_file(filename):
            return err(
                "UNSUPPORTED_FILE_TYPE",
                "Unsupported file type. Please upload a JPG, PNG, WEBP, BMP or TIFF image.",
                400,
            )
        file_bytes = file.read()

    if not text and not file_bytes:
        return err("EMPTY_INPUT", "Please type a question or attach a file.", 400)

    conversation = service.get_or_create_conversation(user_id, conversation_id)
    conversation_id = conversation["id"]

    # Two windows, deliberately different sizes, both scoped to THIS
    # conversation. The LLM only needs recent turns for context, but
    # resolving "what caused this?" has to reach back to whichever turn
    # carried an analysis - with a 10-message window that scrolls out
    # after about five follow-up questions and the reference breaks.
    messages = service.get_messages(user_id, conversation_id, limit=ANALYSIS_LOOKBACK)
    history = messages[-10:]
    analysis_history = messages

    if text:
        service.append_message(user_id, conversation_id, "user", text, metadata={"input_type": "text"})
    elif filename:
        service.append_message(
            user_id,
            conversation_id,
            "user",
            f"[uploaded file: {filename}]",
            metadata={"input_type": "upload"},
        )

    # Name the conversation after whatever started it, so the sidebar is
    # scannable instead of a column of "New conversation".
    if not messages:
        service.rename_conversation(user_id, conversation_id, _conversation_title(text, filename))

    try:
        response_payload = run_pipeline(
            text,
            file_bytes,
            filename,
            language,
            history,
            image_subtype=image_subtype,
            analysis_mode=analysis_mode,
            analysis_history=analysis_history,
        )
    except Exception:  # noqa: BLE001
        # Full traceback to the server log; a plain sentence to the user.
        logger.exception("Pipeline failed for user %s", user_id)
        return err(
            "PIPELINE_ERROR",
            "Something went wrong while analyzing this. Please try again.",
            500,
        )

    service.append_message(
        user_id,
        conversation_id,
        "assistant",
        response_payload["summary"],
        metadata={
            "input_type": response_payload["input_type"],
            "analysis": response_payload.get("analysis", {}),
            "youtube": response_payload.get("youtube", []),
            "explanation": response_payload.get("explanation", ""),
            "precautions": response_payload.get("precautions", []),
            "when_to_seek_professional_care": response_payload.get(
                "when_to_seek_professional_care", []
            ),
            "extracted_text": response_payload.get("extracted_text"),
        },
    )

    response_payload["conversation_id"] = conversation_id
    return ok(response_payload)


def _conversation_title(text: str | None, filename: str | None) -> str:
    """A short, human-readable label derived from how the chat started."""
    if text and text.strip():
        cleaned = " ".join(text.strip().split())
        return cleaned[:60] + ("…" if len(cleaned) > 60 else "")
    if filename:
        return f"Analysis of {filename}"
    return "New conversation"


# ----------------------------------------------------------------------
# Conversation management
# ----------------------------------------------------------------------


@chat_bp.route("/api/conversations", methods=["GET"])
@login_required_api
def api_list_conversations():
    service = get_firebase_service()
    return ok({"conversations": service.list_conversations(session["user_id"])})


@chat_bp.route("/api/conversations", methods=["POST"])
@login_required_api
def api_create_conversation():
    service = get_firebase_service()
    conversation = service.create_conversation(session["user_id"])
    return ok({"conversation": conversation}, 201)


@chat_bp.route("/api/conversations/<conversation_id>/messages", methods=["GET"])
@login_required_api
def api_conversation_messages(conversation_id: str):
    user_id = session["user_id"]
    service = get_firebase_service()
    if service.get_conversation(user_id, conversation_id) is None:
        return err("NOT_FOUND", "That conversation no longer exists.", 404)
    return ok(
        {
            "conversation_id": conversation_id,
            "messages": service.get_messages(user_id, conversation_id, limit=200),
        }
    )


@chat_bp.route("/api/conversations/<conversation_id>", methods=["DELETE"])
@login_required_api
def api_delete_conversation(conversation_id: str):
    service = get_firebase_service()
    if not service.delete_conversation(session["user_id"], conversation_id):
        return err("NOT_FOUND", "That conversation no longer exists.", 404)
    return ok({"deleted": conversation_id})


@chat_bp.route("/api/chat/history", methods=["GET"])
@login_required_api
def api_chat_history():
    """Kept for backward compatibility: returns the most recent
    conversation's messages."""
    user_id = session["user_id"]
    service = get_firebase_service()
    conversations = service.list_conversations(user_id)
    if not conversations:
        return ok({"history": []})
    return ok({"history": service.get_messages(user_id, conversations[0]["id"], limit=50)})
