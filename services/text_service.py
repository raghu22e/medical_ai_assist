"""Text-query pipeline: light preprocessing + conversation context assembly.
Deliberately does not touch any image model."""

from utils.validators import is_non_empty_text


def process_text_query(text: str, conversation_history: list[dict] | None = None) -> dict:
    if not is_non_empty_text(text):
        return {"valid": False, "cleaned_text": "", "error": "Please enter a question."}

    cleaned = " ".join(text.strip().split())
    return {
        "valid": True,
        "cleaned_text": cleaned,
        "history": conversation_history or [],
    }
