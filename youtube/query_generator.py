"""
Builds concise YouTube search queries from whatever meaningful medical
context is available (model prediction, report findings, the user's own
question) in their preferred language. The YouTube Data API performs the
actual search - this module never invents a URL, only search strings.

A BAD QUERY IS WORSE THAN NO QUERY

An earlier version turned each key word of the question into its own
query, so the internal placeholder "Please explain this medical image
analysis." became the search `explain explained` - which returned comedy
clips and anime shorts next to a retinopathy result. Two rules follow
from that:

  * A whole question collapses into ONE query, never one query per word.
  * A topic has to look like a medical subject. Generic filler and
    one-word fragments are dropped rather than searched, because every
    query also costs 100 units of a 10,000-unit daily quota.
"""

import re

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "why", "how",
    "should", "i", "my", "me", "do", "does", "did", "to", "of", "in",
    "on", "for", "and", "or", "please", "can", "you", "tell", "about",
    "this", "that", "it", "these", "those", "have", "has", "had", "be",
    "been", "with", "from", "get", "got", "am", "was", "will", "would",
}

# Words that are real English but say nothing about a medical subject.
# A query built only from these retrieves noise.
_NON_TOPICAL = {
    "explain", "explained", "explanation", "analysis", "analyse", "analyze",
    "image", "images", "picture", "photo", "photograph", "scan", "report",
    "result", "results", "test", "tests", "medical", "doctor", "hospital",
    "patient", "please", "help", "question", "information", "detail",
    "details", "upload", "uploaded", "file", "value", "values", "number",
    "reading", "readings", "level", "levels", "normal", "high", "low",
    "mean", "means", "meaning", "know", "need", "want", "find", "show",
}

# A placeholder label like "class_3" is an index, not a searchable topic.
_PLACEHOLDER_CLASS = re.compile(r"^class[_ ]?\d+$", re.IGNORECASE)


def _key_terms(text: str, max_terms: int = 4) -> list[str]:
    """Content words from a free-text question, in order, minus filler."""
    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
    kept: list[str] = []
    for word in words:
        if word in _STOPWORDS or word in _NON_TOPICAL or word in kept:
            continue
        kept.append(word)
        if len(kept) >= max_terms:
            break
    return kept


def _is_searchable_topic(topic: str) -> bool:
    """Is this worth spending a 100-unit API call on?"""
    cleaned = (topic or "").strip()
    if len(cleaned) < 4:
        return False
    if _PLACEHOLDER_CLASS.match(cleaned):
        return False
    words = [w for w in re.split(r"\s+", cleaned.lower()) if w]
    if not words:
        return False
    # Every word being generic means the topic carries no medical subject.
    return any(w not in _NON_TOPICAL and w not in _STOPWORDS for w in words)


def generate_queries(
    question: str | None = None,
    prediction: dict | None = None,
    report_findings: list[dict] | None = None,
    rag_context: list[dict] | None = None,
    language: str = "English",
    max_queries: int = 2,
) -> list[str]:
    """Returns a short list of search-ready query strings, best first."""
    topics: list[str] = []

    # 1. The model's predicted condition is the strongest signal.
    predicted = (prediction or {}).get("predicted_class") or (prediction or {}).get("prediction")
    if prediction and prediction.get("success") and predicted:
        # Prefer the knowledge base's canonical name over the raw class
        # label. A model may emit a terse label like "Pituitary"; the
        # canonical "pituitary tumor" is a far better search term, and
        # costs nothing since the lookup is local.
        try:
            from services import knowledge_base as kb

            entry = kb.get_condition(predicted)
            # Title-cased: canonical keys are stored lowercase, and
            # "Pituitary Tumor" reads better than "pituitary tumor" if a
            # query ever surfaces in the UI.
            topics.append(entry["_key"].title() if entry else predicted)
        except Exception:  # noqa: BLE001
            topics.append(predicted)

    # 2. Then any out-of-range test names, which are real medical terms.
    if report_findings:
        topics.extend(
            f["test_name"]
            for f in report_findings
            if f.get("flag") in ("high", "low", "abnormal")
        )

    # 3. Then the user's own question, collapsed into ONE topic - never one
    #    query per word.
    if question:
        terms = _key_terms(question, max_terms=4)
        if terms:
            topics.append(" ".join(terms))

    # 4. Only if nothing else survived, fall back to the retrieved context.
    if not any(_is_searchable_topic(t) for t in topics) and rag_context:
        terms = _key_terms(rag_context[0].get("text", ""), max_terms=3)
        if terms:
            topics.append(" ".join(terms))

    # De-duplicate case-insensitively, preserving order, dropping anything
    # not worth an API call.
    seen: list[str] = []
    lowered: set[str] = set()
    for topic in topics:
        topic = (topic or "").strip()
        if not _is_searchable_topic(topic) or topic.lower() in lowered:
            continue
        lowered.add(topic.lower())
        seen.append(topic)

    if not seen:
        return []

    lang_suffix = "" if language.lower() == "english" else f" {language}"
    return [f"{topic} explained{lang_suffix}".strip() for topic in seen[:max_queries]]
