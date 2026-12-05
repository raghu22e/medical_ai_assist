"""
Generative response service, behind an explicit provider-class abstraction
so the app is never tightly coupled to one vendor. Switch providers purely
via LLM_PROVIDER in .env - no code changes required elsewhere.

    LLMProvider (abstract base)
     ├── MockLLMProvider      - no API key needed, deterministic placeholder text
     ├── SravanaProvider      - see "About the Sravana integration" below
     ├── AnthropicProvider    - optional extra, Claude via the Anthropic API
     └── OpenAIProvider       - optional extra, OpenAI-compatible chat API

------------------------------------------------------------------------
ABOUT THE SRAVANA INTEGRATION (please read before relying on this):

This project's spec calls for a "Sravana API" as the generative provider.
I was not able to identify an official, documented API by that exact name
- it may be a misremembered name (e.g. Sarvam AI, an Indic-language LLM
platform, is a plausible near-match), an internal/unreleased product, or a
typo. Per the spec's own instruction not to invent API details, this
SravanaProvider implementation is a best-effort placeholder:

  - It sends a generic JSON POST (endpoint from SRAVANA_API_URL, bearer
    auth from SRAVANA_API_KEY, model name from SRAVANA_MODEL) and expects
    a `{"text": "..."}` or `{"response": "..."}`-shaped JSON reply.
  - It has NOT been tested against a real Sravana endpoint.

If you have official docs or an SDK for the real Sravana API, update ONLY
this class's `generate()` method to match - nothing else in the app needs
to change, since everything else talks to this file through
`generate_response()`.
------------------------------------------------------------------------

The prompt always includes: user question, conversation history, input
type, model prediction + confidence, report/OCR findings, RAG context, and
preferred language. Every provider is instructed to ground its answer in
that evidence, avoid inventing facts, avoid presenting predictions as
confirmed diagnoses, and never invent medications.
"""

from abc import ABC, abstractmethod

from config.config import config
from utils.constants import MEDICAL_DISCLAIMER, LOW_CONFIDENCE_THRESHOLD
from utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_INSTRUCTIONS = """You are a medical information assistant embedded in an \
educational health app. You are given structured evidence (model predictions, \
report findings, retrieved reference material) plus the user's question. Rules:

1. Ground your answer in the provided evidence. Do not invent facts, lab values, \
   or citations that are not present in the evidence.
2. Never state an AI prediction as a confirmed diagnosis. Use language like \
   "may suggest", "is consistent with", "an AI model flagged".
3. Never invent, suggest, or imply specific medications, dosages, or prescriptions.
4. If the evidence is thin, low-confidence, or absent, say so plainly rather than \
   filling the gap with confident-sounding text.
5. Always include practical, general precautions where relevant, and always include \
   guidance on when to seek professional medical care.
6. Respond in the user's preferred language.
7. Keep the tone clear, calm, and supportive - this may be a moment of worry for the user.

Return your answer as four short labeled sections: Summary, Explanation, \
Precautions, and When to Seek Professional Care.
"""


def _build_user_prompt(payload: dict) -> str:
    lines = [
        f"User question: {payload.get('question') or '(no direct question - see analysis below)'}",
        f"Preferred language: {payload.get('language', 'English')}",
        f"Input type: {payload.get('input_type', 'text')}",
    ]

    prediction = payload.get("prediction")
    if prediction and prediction.get("success"):
        lines.append(
            f"Model prediction ({prediction.get('model_name')}, modality "
            f"{prediction.get('modality')}): {prediction.get('predicted_class')} "
            f"(confidence: {prediction.get('confidence')})"
        )
        if prediction.get("confidence") is not None and prediction["confidence"] < LOW_CONFIDENCE_THRESHOLD:
            lines.append("Note: this prediction has LOW confidence - communicate uncertainty clearly.")
        if not prediction.get("labels_verified", True):
            lines.append(
                "Note: this model's class labels have NOT been verified against its training data. "
                "Refer to the finding cautiously and mention that the label may be mislabelled."
            )
    elif prediction is not None and not prediction.get("success"):
        lines.append("Model prediction: not available (model not loaded / inference failed).")

    # Out-of-domain runs are given to the model only so it can explicitly
    # decline to treat them as findings - never as supporting evidence.
    experimental = payload.get("experimental_predictions") or []
    if experimental:
        lines.append(
            "The following models were run OUTSIDE the modality they were trained on. "
            "Their outputs are NOT evidence and must NOT be described as findings:"
        )
        for other in experimental:
            lines.append(
                f"  - {other.get('model_name')} (trained for {other.get('modality')}): "
                f"{other.get('predicted_class')} (confidence: {other.get('confidence')})"
            )

    findings = payload.get("report_findings")
    if findings:
        lines.append("Report findings extracted from OCR:")
        for f in findings:
            lines.append(
                f"  - {f.get('test_name')}: {f.get('value')} {f.get('unit')} "
                f"(range {f.get('reference_range') or 'unknown'}, flag: {f.get('flag')})"
            )

    rag_context = payload.get("rag_context")
    if rag_context:
        lines.append("Retrieved reference material:")
        for chunk in rag_context:
            lines.append(f"  - ({chunk.get('source')}): {chunk.get('text')}")
    else:
        lines.append("Retrieved reference material: none available.")

    history = payload.get("history")
    if history:
        lines.append("Recent conversation history:")
        for turn in history[-6:]:
            lines.append(f"  - {turn.get('role')}: {turn.get('content')}")

    return "\n".join(lines)


class LLMProvider(ABC):
    """Base interface every generative provider must implement."""

    name = "base"

    @abstractmethod
    def generate(self, system: str, user_prompt: str, payload: dict) -> str:
        raise NotImplementedError


class MockLLMProvider(LLMProvider):
    """Deterministic, clearly-labeled placeholder so the full pipeline is
    demonstrable and testable before a real LLM_API_KEY/SRAVANA_API_KEY is
    configured."""

    name = "mock"

    def generate(self, system: str, user_prompt: str, payload: dict) -> str:
        language = payload.get("language", "English")
        q = payload.get("question") or "your uploaded content"
        prediction = payload.get("prediction") or {}
        findings = payload.get("report_findings") or []
        rag_context = payload.get("rag_context") or []

        summary_bits = []
        if prediction.get("success") and prediction.get("predicted_class"):
            summary_bits.append(
                f"the {prediction.get('model_name', 'AI')} flagged a possible finding of "
                f"'{prediction['predicted_class']}'"
            )
        if findings:
            flagged = [f for f in findings if f.get("flag") in ("high", "low", "abnormal")]
            if flagged:
                summary_bits.append(
                    f"{len(flagged)} value(s) outside the typical range were detected in the report"
                )
        if not summary_bits:
            summary_bits.append(f"here is general information related to: {q}")

        context_note = (
            f" Reference material from {len(rag_context)} source(s) was used to ground this answer."
            if rag_context
            else " No reference material was available for this query yet - consider running `python -m rag.build_index`."
        )

        return (
            f"[MOCK LLM RESPONSE - configure LLM_PROVIDER and the matching API key in .env for real generation]\n\n"
            f"Summary: Based on the available evidence, {', '.join(summary_bits)}.{context_note}\n\n"
            f"Explanation: This is placeholder text generated without a live LLM provider. "
            f"In production, this section would explain the finding(s) using the retrieved "
            f"reference material and any report/model evidence, in {language}.\n\n"
            f"Precautions: Stay hydrated, monitor symptoms, avoid self-medicating, and keep "
            f"a record of any changes.\n\n"
            f"When to Seek Professional Care: {MEDICAL_DISCLAIMER}"
        )


class SravanaProvider(LLMProvider):
    """Best-effort Sravana integration - see the module docstring above.
    Uses a generic REST JSON call; update this class if/when the real
    Sravana API documentation becomes available."""

    name = "sravana"

    def generate(self, system: str, user_prompt: str, payload: dict) -> str:
        if not config.SRAVANA_API_URL:
            raise RuntimeError(
                "SRAVANA_API_URL is not configured. The Sravana API's real endpoint "
                "has not been verified for this project - set SRAVANA_API_URL, "
                "SRAVANA_API_KEY, and SRAVANA_MODEL in .env once you have official "
                "documentation, or use LLM_PROVIDER=mock in the meantime."
            )

        import requests

        response = requests.post(
            config.SRAVANA_API_URL,
            headers={
                "Authorization": f"Bearer {config.SRAVANA_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.SRAVANA_MODEL,
                "system": system,
                "prompt": user_prompt,
            },
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        # Best-guess response parsing - adjust to match the real schema.
        return data.get("text") or data.get("response") or data.get("output") or str(data)


class AnthropicProvider(LLMProvider):
    """Optional extra provider (not part of the original spec) kept available
    in case you'd rather use Claude while Sravana access/docs are sorted out."""

    name = "anthropic"

    def generate(self, system: str, user_prompt: str, payload: dict) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=config.LLM_API_KEY)
        model = config.LLM_MODEL_NAME or "claude-sonnet-4-6"
        response = client.messages.create(
            model=model,
            max_tokens=800,
            system=system,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAIProvider(LLMProvider):
    """Optional extra provider (not part of the original spec)."""

    name = "openai"

    def generate(self, system: str, user_prompt: str, payload: dict) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=config.LLM_API_KEY)
        model = config.LLM_MODEL_NAME or "gpt-4o-mini"
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=800,
        )
        return response.choices[0].message.content


_PROVIDERS: dict[str, LLMProvider] = {
    "mock": MockLLMProvider(),
    "sravana": SravanaProvider(),
    "anthropic": AnthropicProvider(),
    "openai": OpenAIProvider(),
}

_REQUIRES_KEY = {"sravana": "SRAVANA_API_KEY", "anthropic": "LLM_API_KEY", "openai": "LLM_API_KEY"}


def generate_response(payload: dict) -> dict:
    """payload keys: question, history, input_type, prediction, report_findings,
    rag_context, language. Returns {"text": str, "provider": str, "error": str|None}."""
    provider_name = config.LLM_PROVIDER if config.LLM_PROVIDER in _PROVIDERS else "mock"

    required_key_attr = _REQUIRES_KEY.get(provider_name)
    if required_key_attr and not getattr(config, required_key_attr, ""):
        logger.warning(
            "LLM_PROVIDER='%s' but %s is not set - falling back to mock.", provider_name, required_key_attr
        )
        provider_name = "mock"

    user_prompt = _build_user_prompt(payload)
    provider = _PROVIDERS[provider_name]

    try:
        text = provider.generate(SYSTEM_INSTRUCTIONS, user_prompt, payload)
        return {"text": text, "provider": provider_name, "error": None}
    except Exception as exc:  # noqa: BLE001
        logger.error("LLM provider '%s' failed: %s", provider_name, exc)
        fallback_text = MockLLMProvider().generate(SYSTEM_INSTRUCTIONS, user_prompt, payload)
        return {"text": fallback_text, "provider": "mock-fallback", "error": str(exc)}
