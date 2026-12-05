"""Ranks raw YouTube API search results. Never fabricates channel info,
ratings, or medical claims - only reorders/trims real API results."""

from youtube.language_filter import language_relevance_score


def rank_videos(videos: list[dict], language: str, max_results: int = 4) -> list[dict]:
    def score(video: dict) -> float:
        title_desc = f"{video.get('title', '')} {video.get('description', '')}"
        lang_score = language_relevance_score(title_desc, language)
        # position_score rewards results the API itself ranked highly,
        # since YouTube's own relevance ranking is a meaningful signal too.
        position_score = 1.0 / (1 + video.get("_api_rank", 0))
        return 0.6 * lang_score + 0.4 * position_score

    ranked = sorted(videos, key=score, reverse=True)
    return ranked[:max_results]
