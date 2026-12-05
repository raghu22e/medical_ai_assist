"""Response shaping for /api/chat and /api/analyze/* - matches the schema:

{
  "success": true,
  "input_type": "...",
  "analysis": {...},
  "extracted_text": "...",       # only present for report input
  "summary": "...",
  "explanation": "...",
  "precautions": [...],
  "when_to_seek_professional_care": [...],
  "youtube": [...],
  "language": "..."
}
"""

from utils.constants import MEDICAL_DISCLAIMER


def chat_response(
    input_type: str,
    analysis: dict | None,
    summary: str,
    explanation: str,
    precautions: list[str],
    professional_care: list[str],
    youtube: list[dict],
    language: str,
    extracted_text: str | None = None,
) -> dict:
    payload = {
        "input_type": input_type,
        "analysis": analysis or {},
        "summary": summary,
        "explanation": explanation,
        "precautions": precautions,
        "when_to_seek_professional_care": professional_care or [MEDICAL_DISCLAIMER],
        "youtube": youtube or [],
        "language": language,
    }
    if extracted_text is not None:
        payload["extracted_text"] = extracted_text
    return payload
