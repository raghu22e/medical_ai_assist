"""
Interface translation.

WHAT IS AND ISN'T TRANSLATED

Translated: every piece of interface text - sidebar, buttons, section
headings, table headers, status pills, notices, error messages.

NOT translated: medical content. Condition names ("Melanoma"), model class
labels, and the knowledge-base explanations stay in English deliberately.
A mistranslated clinical term is worse than an untranslated one, and none
of these translations could be clinically reviewed. The interface says so
explicitly rather than leaving it to look like a bug.

Strings live in i18n/<code>.json. English is the reference file; any key
missing from a translation falls back to the English text, so adding a new
string never produces a blank label in another language.
"""

import json
import os
import threading

from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_cache: dict[str, dict] = {}

_I18N_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "i18n")

DEFAULT_LANGUAGE = "English"

# UI language name (as stored on the user profile) -> file code.
LANGUAGE_CODES = {
    "English": "en",
    "Telugu": "te",
    "Tamil": "ta",
}


def language_code(language: str | None) -> str:
    return LANGUAGE_CODES.get(language or DEFAULT_LANGUAGE, "en")


def _load_file(code: str) -> dict:
    if code in _cache:
        return _cache[code]

    with _lock:
        if code in _cache:
            return _cache[code]

        path = os.path.join(_I18N_DIR, f"{code}.json")
        if not os.path.exists(path):
            logger.warning("No translation file for '%s' - falling back to English.", code)
            _cache[code] = {}
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not parse i18n/%s.json: %s", code, exc)
            _cache[code] = {}
            return {}

        strings = {k: v for k, v in raw.items() if not k.startswith("_")}
        _cache[code] = strings
        logger.info("Loaded %d interface strings for '%s'.", len(strings), code)
        return strings


def strings_for(language: str | None) -> dict:
    """Complete string map for a language, with English filling any gaps.

    Always returns every key English defines, so the frontend never has to
    handle a missing one.
    """
    english = _load_file("en")
    code = language_code(language)
    if code == "en":
        return dict(english)

    merged = dict(english)
    merged.update(_load_file(code))
    return merged


def translate(key: str, language: str | None = None, **params) -> str:
    """One string, with {placeholder} substitution."""
    text = strings_for(language).get(key, key)
    if params:
        try:
            return text.format(**params)
        except (KeyError, IndexError):
            # A translation with a malformed placeholder should degrade to
            # the raw text, not raise in the middle of rendering a page.
            return text
    return text


def available_languages() -> list[dict]:
    """What the language picker may offer. Only languages we actually have
    a file for, so the picker can't select something that renders as keys."""
    from config.config import config

    options = []
    for name in config.SUPPORTED_LANGUAGES:
        code = LANGUAGE_CODES.get(name)
        if code and (code == "en" or os.path.exists(os.path.join(_I18N_DIR, f"{code}.json"))):
            options.append({"name": name, "code": code})
    return options or [{"name": "English", "code": "en"}]


def reload_strings() -> None:
    """Drop the cache so edits to i18n/*.json show up without a restart."""
    with _lock:
        _cache.clear()
