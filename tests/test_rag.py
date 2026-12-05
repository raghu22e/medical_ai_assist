"""Tests for RAG retrieval - should return [] gracefully if no index exists yet."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.rag_service import get_relevant_context


def test_empty_query_returns_empty_list():
    assert get_relevant_context("") == []


def test_missing_index_does_not_crash():
    # Even if no index has been built yet, this must return [] not raise.
    result = get_relevant_context("what is creatinine")
    assert isinstance(result, list)
