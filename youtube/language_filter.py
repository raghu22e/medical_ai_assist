"""Best-effort language relevance scoring for YouTube search results.
YouTube's `relevanceLanguage` search param already biases the API results,
but this gives a secondary text-based signal for ranking."""

# Minimal script-based hints - good enough as a secondary signal, not a
# full language detector.
_SCRIPT_RANGES = {
    "Telugu": [(0x0C00, 0x0C7F)],
    "Tamil": [(0x0B80, 0x0BFF)],
}


def language_relevance_score(text: str, language: str) -> float:
    """Returns 0.0-1.0. English gets a neutral baseline since it's the
    default/fallback language across YouTube regardless of script."""
    if not text:
        return 0.0
    if language.lower() == "english":
        return 0.5

    ranges = _SCRIPT_RANGES.get(language)
    if not ranges:
        return 0.5  # unknown language - don't penalize

    matches = sum(1 for ch in text if any(lo <= ord(ch) <= hi for lo, hi in ranges))
    return min(1.0, matches / max(len(text), 1) * 5)
