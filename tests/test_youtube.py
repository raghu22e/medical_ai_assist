"""Tests for YouTube query generation, ranking and caching.

The searches are never executed here - only the strings that would be
sent. That matters, because each real `search.list` call costs 100 of a
10,000-unit daily quota, so a bad query is expensive as well as useless.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from youtube.language_filter import language_relevance_score
from youtube.query_generator import generate_queries
from youtube.video_ranker import rank_videos


def _prediction(label):
    return {"success": True, "predicted_class": label}


# --- What should produce a query ------------------------------------------


def test_predicted_condition_becomes_a_query():
    assert generate_queries(prediction=_prediction("Diabetic Retinopathy")) == [
        "Diabetic Retinopathy explained"
    ]


def test_abnormal_report_values_become_queries():
    queries = generate_queries(
        report_findings=[
            {"test_name": "Creatinine", "flag": "high"},
            {"test_name": "Hemoglobin", "flag": "low"},
        ],
        max_queries=2,
    )
    assert queries == ["Creatinine explained", "Hemoglobin explained"]


def test_in_range_values_do_not_generate_queries():
    assert generate_queries(report_findings=[{"test_name": "Sodium", "flag": "normal"}]) == []


def test_non_english_language_is_appended():
    assert generate_queries(prediction=_prediction("Glaucoma"), language="Telugu") == [
        "Glaucoma explained Telugu"
    ]


# --- What must NOT produce a query ----------------------------------------


def test_internal_placeholder_question_does_not_leak_into_a_search():
    """Regression: the internal placeholder 'Please explain this medical
    image analysis.' became the search `explain explained`, which returned
    comedy clips alongside the real medical result."""
    queries = generate_queries(
        question="Please explain this medical image analysis.",
        prediction=_prediction("Diabetic Retinopathy"),
        max_queries=2,
    )
    assert queries == ["Diabetic Retinopathy explained"]
    assert all("explain explained" not in q for q in queries)


def test_a_question_becomes_one_query_not_one_per_word():
    """Regression: key terms were each turned into their own query, so a
    three-word question fired three separate 100-unit API calls for
    meaningless single-word searches."""
    queries = generate_queries(question="persistent blurry vision and floaters", max_queries=4)
    assert len(queries) == 1
    assert queries[0].startswith("persistent blurry vision")


def test_filler_only_question_produces_nothing():
    assert generate_queries(question="what does this result mean") == []
    assert generate_queries(question="please explain my report") == []


def test_placeholder_class_label_is_not_searched():
    """'class_5' is a model output index, not a medical topic."""
    assert generate_queries(prediction=_prediction("class_5")) == []


def test_failed_prediction_is_not_searched():
    assert generate_queries(prediction={"success": False, "predicted_class": None}) == []


def test_nothing_at_all_produces_nothing():
    assert generate_queries() == []


def test_query_count_is_capped():
    queries = generate_queries(
        report_findings=[{"test_name": n, "flag": "high"} for n in ("Creatinine", "Urea", "Potassium", "Glucose")],
        max_queries=2,
    )
    assert len(queries) == 2


def test_duplicate_topics_are_collapsed():
    queries = generate_queries(
        prediction=_prediction("Cataract"),
        report_findings=[{"test_name": "cataract", "flag": "high"}],
        max_queries=4,
    )
    assert len(queries) == 1


# --- Ranking ---------------------------------------------------------------


def test_ranking_preserves_api_order_for_english():
    videos = [
        {"title": "A", "description": "", "_api_rank": 0},
        {"title": "B", "description": "", "_api_rank": 1},
        {"title": "C", "description": "", "_api_rank": 2},
    ]
    assert [v["title"] for v in rank_videos(videos, "English")] == ["A", "B", "C"]


def test_ranking_trims_to_max_results():
    videos = [{"title": str(i), "description": "", "_api_rank": i} for i in range(10)]
    assert len(rank_videos(videos, "English", max_results=3)) == 3


def test_telugu_script_scores_above_latin_text():
    assert language_relevance_score("కంటి వ్యాధి గురించి", "Telugu") > language_relevance_score(
        "eye disease explained", "Telugu"
    )


# --- Caching ---------------------------------------------------------------


def test_cache_key_is_case_and_whitespace_insensitive():
    from youtube.youtube_service import _cache_key

    assert _cache_key("  Cataract Explained ", "English", 4) == _cache_key(
        "cataract explained", "English", 4
    )


def test_cache_key_separates_languages():
    from youtube.youtube_service import _cache_key

    assert _cache_key("cataract", "English", 4) != _cache_key("cataract", "Telugu", 4)


def test_quota_errors_are_recognised():
    from youtube.youtube_service import _is_quota_error

    assert _is_quota_error(Exception("quotaExceeded: The request cannot be completed"))
    assert _is_quota_error(Exception("dailyLimitExceeded"))
    assert not _is_quota_error(Exception("connection reset by peer"))


def test_terse_class_labels_are_expanded_to_the_canonical_name():
    """The brain model emits "Pituitary"; searching that alone returns
    anatomy lectures rather than the condition. The knowledge base's
    canonical name is a better query and the lookup is local/free."""
    assert generate_queries(prediction=_prediction("Pituitary")) == ["Pituitary Tumor explained"]


def test_labels_without_a_knowledge_entry_are_used_as_is():
    assert generate_queries(prediction=_prediction("Sparkling Widget Disease")) == [
        "Sparkling Widget Disease explained"
    ]
