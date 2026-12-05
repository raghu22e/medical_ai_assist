"""
Facade the rest of the app calls into for YouTube recommendations. Wires
together youtube/query_generator.py -> youtube/youtube_service.py (actual
API) -> youtube/video_ranker.py.

This function must be called for ANY meaningful medical context, not just
disease-model predictions - see analysis_routes.py / chat_routes.py.
"""

from youtube.query_generator import generate_queries
from youtube.video_ranker import rank_videos
from youtube.youtube_service import search_videos
from utils.logger import get_logger

logger = get_logger(__name__)


def get_recommended_videos(
    question: str | None = None,
    prediction: dict | None = None,
    report_findings: list[dict] | None = None,
    rag_context: list[dict] | None = None,
    language: str = "English",
    max_results: int = 4,
) -> list[dict]:
    from config.config import config

    # Each query is a separate 100-unit API call, so the cap matters - see
    # the quota note in youtube/youtube_service.py.
    queries = generate_queries(
        question=question,
        prediction=prediction,
        report_findings=report_findings,
        rag_context=rag_context,
        language=language,
        max_queries=config.YOUTUBE_MAX_QUERIES,
    )
    if not queries:
        return []

    all_videos = []
    seen_ids = set()
    for query in queries:
        try:
            for video in search_videos(query, language=language, max_results=max_results):
                if video["video_id"] not in seen_ids:
                    seen_ids.add(video["video_id"])
                    all_videos.append(video)
        except Exception as exc:  # noqa: BLE001
            # YouTube being down must never break the rest of the response.
            logger.error("YouTube lookup failed for query '%s': %s", query, exc)
            continue

    return rank_videos(all_videos, language=language, max_results=max_results)
