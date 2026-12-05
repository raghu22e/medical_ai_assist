"""Tests for interface translation.

The design decision being protected: the INTERFACE is translated, medical
content is not. Condition names and knowledge-base explanations stay in
English because none of these translations could be clinically reviewed,
and a mistranslated clinical term is worse than an untranslated one.
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from services import i18n_service
from services.i18n_service import (
    available_languages,
    language_code,
    strings_for,
    translate,
)

I18N_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "i18n")
TRANSLATED = ("te", "ta")


def _raw(code):
    with open(os.path.join(I18N_DIR, f"{code}.json"), encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


# --- Coverage --------------------------------------------------------------


@pytest.mark.parametrize("code", TRANSLATED)
def test_every_english_key_exists_in_each_translation(code):
    missing = set(_raw("en")) - set(_raw(code))
    assert not missing, f"{code}.json is missing: {sorted(missing)}"


@pytest.mark.parametrize("code", TRANSLATED)
def test_no_translation_has_stray_keys(code):
    """A key that exists only in a translation is dead weight, and usually
    a typo of a real one."""
    extra = set(_raw(code)) - set(_raw("en"))
    assert not extra, f"{code}.json has keys English doesn't: {sorted(extra)}"


@pytest.mark.parametrize("code", TRANSLATED)
def test_strings_are_actually_translated(code):
    """Guards against a file that was copied from English and never
    translated. The brand name is deliberately identical."""
    english, other = _raw("en"), _raw(code)
    identical = [k for k in english if english[k] == other.get(k)]
    assert identical == ["app.name"], f"{code}.json left untranslated: {identical}"


@pytest.mark.parametrize("code", TRANSLATED)
def test_placeholders_survive_translation(code):
    """A translation that drops {confidence} would render a sentence with
    the number missing."""
    english, other = _raw("en"), _raw(code)
    import re

    for key, text in english.items():
        expected = set(re.findall(r"\{(\w+)\}", text))
        actual = set(re.findall(r"\{(\w+)\}", other.get(key, "")))
        assert expected == actual, f"{code}.json '{key}': expected {expected}, found {actual}"


# --- Lookup behaviour ------------------------------------------------------


def test_language_codes():
    assert language_code("English") == "en"
    assert language_code("Telugu") == "te"
    assert language_code("Tamil") == "ta"
    assert language_code(None) == "en"
    assert language_code("Klingon") == "en"


def test_strings_for_returns_every_key_regardless_of_language():
    keys = set(strings_for("English"))
    assert set(strings_for("Telugu")) == keys
    assert set(strings_for("Tamil")) == keys


def test_unknown_language_falls_back_to_english():
    assert strings_for("Klingon") == strings_for("English")


def test_missing_key_falls_back_to_english(monkeypatch):
    """Adding a new English string must never leave a blank label in
    another language."""
    i18n_service.reload_strings()
    monkeypatch.setitem(i18n_service._cache, "te", {"nav.chats": "only this one"})
    merged = strings_for("Telugu")
    assert merged["nav.chats"] == "only this one"
    assert merged["nav.logout"] == strings_for("English")["nav.logout"]
    i18n_service.reload_strings()


def test_placeholder_substitution():
    assert "87" in translate("detection.identified", "English", confidence=87)
    assert "87" in translate("detection.identified", "Telugu", confidence=87)


def test_unknown_key_returns_the_key_itself():
    """Visible in the UI rather than silently blank."""
    assert translate("no.such.key", "English") == "no.such.key"


def test_available_languages_are_all_loadable():
    for option in available_languages():
        assert strings_for(option["name"])


# --- The boundary that matters --------------------------------------------


@pytest.mark.parametrize("code", TRANSLATED)
def test_no_condition_names_leaked_into_the_interface_strings(code):
    """Interface strings must not contain condition names. If a clinical
    term ever appears here it would be translated, which is exactly what
    this project decided not to do."""
    from services import knowledge_base as kb

    conditions = kb._load("conditions.json", "conditions")
    names = {n for n in conditions if len(n) > 6}
    blob = " ".join(_raw("en").values()).lower()
    leaked = [n for n in names if n in blob]
    assert not leaked, f"clinical terms found in interface strings: {leaked}"


def test_medical_knowledge_is_not_translated():
    """The knowledge base has no per-language variants, by design."""
    knowledge_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge"
    )
    files = os.listdir(knowledge_dir)
    for code in TRANSLATED:
        assert f"conditions.{code}.json" not in files
        assert f"analytes.{code}.json" not in files
