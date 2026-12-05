from flask import Blueprint, request, session

from services.youtube_service import get_recommended_videos
from services.firebase_service import get_firebase_service
from utils.auth import login_required_api
from utils.api_response import ok, err

youtube_bp = Blueprint("youtube", __name__)


@youtube_bp.route("/api/youtube/search", methods=["POST"])
@login_required_api
def api_youtube_search():
    data = request.get_json(silent=True) or {}
    question = data.get("query", "")
    if not question.strip():
        return err("MISSING_QUERY", "A query is required.", 400)

    service = get_firebase_service()
    user = service.get_user_by_id(session["user_id"])
    language = data.get("language") or (user or {}).get("preferred_language", "English")

    try:
        videos = get_recommended_videos(question=question, language=language)
    except Exception:  # noqa: BLE001
        return err("YOUTUBE_UNAVAILABLE", "Educational video search is temporarily unavailable.", 502)

    return ok({"videos": videos, "language": language})
