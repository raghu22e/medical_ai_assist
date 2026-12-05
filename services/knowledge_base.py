"""
Lookup layer over knowledge/*.json.

This is the only source of medical background the app is allowed to state
as fact. If a condition or a lab test isn't in here, the app says it
doesn't have information on it rather than improvising - that is the whole
point of routing everything through a fixed, reviewable corpus instead of
letting a language model fill the gap.

Matching is deliberately forgiving, because the text being matched comes
from two unreliable sources: a model's class label (arbitrary casing,
underscores, "Glioma Tumor" vs "glioma") and OCR output from a photograph
of a report (stray punctuation, wrong case, partial words).
"""

import json
import os
import re
import threading

from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_cache: dict[str, dict] = {}

_KNOWLEDGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge"
)


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace - so 'Glioma_Tumor',
    'glioma tumour' and 'GLIOMA  TUMOR:' all land on the same key."""
    text = (text or "").lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _load(filename: str, top_key: str) -> dict:
    """Load one knowledge file and build a normalized alias -> entry index."""
    if filename in _cache:
        return _cache[filename]

    with _lock:
        if filename in _cache:
            return _cache[filename]

        path = os.path.join(_KNOWLEDGE_DIR, filename)
        if not os.path.exists(path):
            logger.warning("Knowledge file missing: %s - explanations will be limited.", path)
            _cache[filename] = {}
            return {}

        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not parse %s: %s", path, exc)
            _cache[filename] = {}
            return {}

        index: dict[str, dict] = {}
        for key, entry in (raw.get(top_key) or {}).items():
            entry = dict(entry)
            entry["_key"] = key
            for alias in [key, *(entry.get("aliases") or [])]:
                index[_normalize(alias)] = entry

        _cache[filename] = index
        logger.info("Loaded %d entries from knowledge/%s.", len(raw.get(top_key) or {}), filename)
        return index


def _lookup(index: dict, name: str) -> dict | None:
    """Exact normalized match first, then a contained-phrase match.

    The containment pass is what lets an OCR'd 'S. Creatinine (serum)' find
    the 'creatinine' entry. Longer aliases are tried first so 'diabetic
    retinopathy' wins over a bare 'retinopathy'.
    """
    if not name:
        return None

    key = _normalize(name)
    if key in index:
        return index[key]

    for alias in sorted(index, key=len, reverse=True):
        if len(alias) < 3:
            continue
        if re.search(rf"\b{re.escape(alias)}\b", key):
            return index[alias]
    return None


def get_condition(class_label: str) -> dict | None:
    """Background for a model's predicted class, or None if we have none.

    Placeholder labels like 'class_5' are rejected outright - they carry no
    meaning until the corresponding config/*_classes.json is filled in.
    """
    if not class_label or re.fullmatch(r"class[_ ]?\d+", _normalize(class_label)):
        return None
    return _lookup(_load("conditions.json", "conditions"), class_label)


def get_analyte(test_name: str) -> dict | None:
    """Background for a laboratory test name found in a report."""
    return _lookup(_load("analytes.json", "analytes"), test_name)


def has_condition(class_label: str) -> bool:
    return get_condition(class_label) is not None


# Aliases too short or too generic to match safely inside a free-text
# question - "dr" would fire on "doctor", "normal" on almost anything.
_UNSAFE_IN_FREE_TEXT = {"dr", "bcc", "scc", "normal", "none", "negative", "healthy", "no finding"}

_MIN_FREE_TEXT_ALIAS = 5


def find_condition_in_text(text: str) -> dict | None:
    """Find a condition the user named in a free-text question, so
    "tell me about melanoma" can be answered even with no prior analysis.

    Stricter than get_condition(): it requires a whole-word match of a
    reasonably long alias, and prefers the longest match so "diabetic
    retinopathy" beats a bare "retinopathy".
    """
    if not text:
        return None

    normalized = _normalize(text)
    index = _load("conditions.json", "conditions")

    for alias in sorted(index, key=len, reverse=True):
        if len(alias) < _MIN_FREE_TEXT_ALIAS or alias in _UNSAFE_IN_FREE_TEXT:
            continue
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            return index[alias]
    return None


def find_analyte_in_text(text: str) -> dict | None:
    """Same idea for laboratory tests - "what is creatinine?"."""
    if not text:
        return None

    normalized = _normalize(text)
    index = _load("analytes.json", "analytes")

    for alias in sorted(index, key=len, reverse=True):
        if len(alias) < _MIN_FREE_TEXT_ALIAS or alias in _UNSAFE_IN_FREE_TEXT:
            continue
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            return index[alias]
    return None


def stats() -> dict:
    """Coverage counts, surfaced on /api/health."""
    conditions = _load("conditions.json", "conditions")
    analytes = _load("analytes.json", "analytes")
    return {
        "conditions": len({id(v) for v in conditions.values()}),
        "analytes": len({id(v) for v in analytes.values()}),
    }
