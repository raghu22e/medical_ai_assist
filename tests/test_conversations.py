"""Tests for persistent multi-conversation chat.

The behaviour being protected: a user can hold several separate chats,
come back to any of them, and have follow-up questions resolve against
the right one. Before this, every message went into a single flat list
per user, so "what caused this?" could latch onto an analysis from an
unrelated chat - and a second follow-up in a row lost the subject
entirely and fell through to generic placeholder text.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from app import app as flask_app


@pytest.fixture()
def client():
    """A logged-in client. Storage isolation and the guarantee that this
    never reaches the real Firestore come from tests/conftest.py."""
    flask_app.config["TESTING"] = True
    test_client = flask_app.test_client()
    test_client.post(
        "/api/auth/signup",
        json={
            "email": "conv-test@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    return test_client


def _say(client, message, conversation_id=None):
    data = {"message": message}
    if conversation_id:
        data["conversation_id"] = conversation_id
    return client.post("/api/chat", data=data).get_json()


# --- Lifecycle -------------------------------------------------------------


def test_a_new_account_has_no_conversations(client):
    assert client.get("/api/conversations").get_json()["conversations"] == []


def test_first_message_creates_a_conversation(client):
    reply = _say(client, "what is melanoma")
    assert reply["conversation_id"]
    assert len(client.get("/api/conversations").get_json()["conversations"]) == 1


def test_conversation_is_titled_from_its_first_message(client):
    _say(client, "what is psoriasis")
    title = client.get("/api/conversations").get_json()["conversations"][0]["title"]
    assert "psoriasis" in title.lower()


def test_messages_persist_and_can_be_reloaded(client):
    conversation_id = _say(client, "what is melanoma")["conversation_id"]
    messages = client.get(f"/api/conversations/{conversation_id}/messages").get_json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "what is melanoma"


def test_stored_assistant_message_can_rebuild_its_card(client):
    """The UI re-renders full result cards from storage, so the metadata
    needed for that must actually be saved."""
    conversation_id = _say(client, "what is melanoma")["conversation_id"]
    messages = client.get(f"/api/conversations/{conversation_id}/messages").get_json()["messages"]
    metadata = messages[-1]["metadata"]
    for key in ("input_type", "analysis", "explanation", "when_to_seek_professional_care"):
        assert key in metadata


def test_conversations_can_be_deleted(client):
    conversation_id = _say(client, "what is melanoma")["conversation_id"]
    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 200
    assert client.get("/api/conversations").get_json()["conversations"] == []


def test_deleting_an_unknown_conversation_is_a_404(client):
    assert client.delete("/api/conversations/does-not-exist").status_code == 404


def test_messages_of_an_unknown_conversation_is_a_404(client):
    assert client.get("/api/conversations/nope/messages").status_code == 404


def test_a_stale_conversation_id_starts_a_new_one_instead_of_failing(client):
    """A tab left open after the chat was deleted must not be stuck."""
    reply = _say(client, "hello", conversation_id="long-gone")
    assert reply["conversation_id"] != "long-gone"


# --- Isolation between chats ----------------------------------------------


def test_two_conversations_keep_separate_messages(client):
    first = _say(client, "what is melanoma")["conversation_id"]
    second = client.post("/api/conversations").get_json()["conversation"]["id"]
    _say(client, "what is psoriasis", conversation_id=second)

    first_messages = client.get(f"/api/conversations/{first}/messages").get_json()["messages"]
    second_messages = client.get(f"/api/conversations/{second}/messages").get_json()["messages"]

    assert all("psoriasis" not in m["content"].lower() for m in first_messages)
    assert all("melanoma" not in m["content"].lower() for m in second_messages)


def test_followup_does_not_leak_across_conversations(client):
    """The core reason messages are scoped to a conversation: a fresh chat
    must not answer "what caused this?" using another chat's analysis."""
    _say(client, "what is melanoma")
    fresh = client.post("/api/conversations").get_json()["conversation"]["id"]
    reply = _say(client, "what caused this?", conversation_id=fresh)
    assert (reply.get("analysis") or {}).get("followup") is None


# --- Continuity within a chat ---------------------------------------------


def test_topic_carries_across_several_follow_ups(client):
    """Regression: only the first follow-up worked. The second lost the
    subject and returned generic placeholder text."""
    conversation_id = _say(client, "what is melanoma")["conversation_id"]

    for question in ("give more information about this disease", "what caused it", "is it serious"):
        reply = _say(client, question, conversation_id=conversation_id)
        assert (reply.get("analysis") or {}).get("followup"), f"{question!r} was not treated as a follow-up"
        assert "melanoma" in reply["summary"].lower(), f"{question!r} lost the subject"


def test_naming_a_condition_works_without_any_prior_analysis(client):
    reply = _say(client, "what is basal cell carcinoma")
    assert "basal cell carcinoma" in reply["summary"].lower()


def test_unrelated_question_is_not_forced_into_a_followup(client):
    conversation_id = _say(client, "what is melanoma")["conversation_id"]
    reply = _say(client, "who won the cricket match", conversation_id=conversation_id)
    assert (reply.get("analysis") or {}).get("followup") is None


# --- Comparing two uploads in one chat ------------------------------------


def _fake_image_turn(modality_label, modality, predicted):
    """An assistant turn shaped like a completed image analysis."""
    return {
        "role": "assistant",
        "content": f"found {predicted}",
        "metadata": {
            "input_type": "medical_image",
            "analysis": {
                "selected_modality": modality,
                "selected_modality_label": modality_label,
                "results": [
                    {
                        "status": "applicable",
                        "success": True,
                        "model_name": "Test Model",
                        "predicted_class": predicted,
                        "confidence": 0.9,
                    }
                ],
            },
        },
    }


def test_all_analyses_in_a_conversation_are_found():
    from services.followup_service import find_analyses

    history = [
        _fake_image_turn("Chest X-ray", "chest_xray", "Pneumonia"),
        {"role": "user", "content": "and this one"},
        _fake_image_turn("Brain MRI / CT scan", "brain_image", "Glioma"),
    ]
    assert len(find_analyses(history)) == 2


def test_comparison_mentions_both_uploads():
    """Regression: a second upload in the same chat was ignored, so asking
    about 'the difference between both' answered about only the latest."""
    from services.followup_service import answer_followup

    history = [
        _fake_image_turn("Chest X-ray", "chest_xray", "Pneumonia"),
        _fake_image_turn("Brain MRI / CT scan", "brain_image", "Glioma"),
    ]
    answer = answer_followup("what is the difference between both", history)
    assert answer is not None and answer["intent"] == "compare"
    assert "Pneumonia" in answer["body"]
    assert "Glioma" in answer["body"]


def test_comparison_flags_different_modalities_as_not_comparable():
    from services.followup_service import answer_followup

    history = [
        _fake_image_turn("Chest X-ray", "chest_xray", "Pneumonia"),
        _fake_image_turn("Brain MRI / CT scan", "brain_image", "Glioma"),
    ]
    body = answer_followup("compare these two", history)["body"]
    assert "not directly comparable" in body


def test_identical_predictions_are_not_called_confirmation():
    from services.followup_service import answer_followup

    history = [
        _fake_image_turn("Chest X-ray", "chest_xray", "Pneumonia"),
        _fake_image_turn("Chest X-ray", "chest_xray", "Pneumonia"),
    ]
    body = answer_followup("what is the difference between both", history)["body"]
    assert "not confirmation" in body


def test_comparison_with_only_one_analysis_says_so():
    from services.followup_service import answer_followup

    history = [_fake_image_turn("Chest X-ray", "chest_xray", "Pneumonia")]
    answer = answer_followup("what is the difference between both", history)
    assert "one analysis" in answer["body"].lower()


def test_comparison_beats_the_single_analysis_path():
    """'difference' also matches the overview patterns; the comparison
    reading has to win or the question is answered about one result."""
    from services.followup_service import classify_intent

    assert classify_intent("what is the difference between both") == "compare"
    assert classify_intent("compare these two images") == "compare"


def test_tests_never_touch_the_real_firestore():
    """conftest.py forces local storage. If this ever fails, the suite is
    writing accounts and conversations into the live project."""
    from services.firebase_service import get_firebase_service

    assert get_firebase_service().mock_mode is True


# --- Firestore's 1 MiB document limit -------------------------------------


def test_normal_metadata_is_left_alone():
    from services.firebase_service import _fit_document

    meta = {"input_type": "medical_image", "analysis": {"results": [{"alternatives": [1, 2]}]}}
    assert _fit_document(meta) == meta


def test_oversized_extracted_text_is_trimmed_first():
    """A long OCR'd report would otherwise exceed the document limit and
    fail the write, losing the turn entirely."""
    from services.firebase_service import _document_size, _fit_document

    meta = {"input_type": "report_image", "extracted_text": "x" * 2_000_000, "analysis": {}}
    fitted = _fit_document(meta)
    assert _document_size(fitted) < 1_000_000
    assert "trimmed" in fitted["extracted_text"]


def test_a_trimmed_message_still_supports_follow_ups():
    """Whatever else is dropped, the condition key must survive - it is
    what "what caused this?" resolves against."""
    from services.firebase_service import _document_size, _fit_document

    meta = {
        "input_type": "medical_image",
        "extracted_text": "x" * 1_000_000,
        "youtube": [{"title": "y" * 1000} for _ in range(500)],
        "analysis": {
            "narrative": {"condition_key": "melanoma", "what_we_found": "found it"},
            "results": [{"alternatives": ["z" * 10000]} for _ in range(100)],
        },
    }
    fitted = _fit_document(meta)
    assert _document_size(fitted) < 1_000_000
    assert fitted["analysis"]["narrative"]["condition_key"] == "melanoma"
