"""Tests for the multi-format (Keras + scikit-learn) model loader/service.

These check the contract - standardized result objects, applicability
tagging, graceful degradation when a weights file is missing - not the
medical quality of any prediction.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image

from models.model_loader import get_registry
from services import model_service


def _img():
    return Image.new("RGB", (64, 64), color=(120, 100, 90))


def test_registry_loads_every_entry_from_models_config():
    status = get_registry().status()
    assert "eye_model" in status
    assert "skin_model" in status
    assert "brain_model" in status
    assert status["eye_model"]["format"] == "keras"
    assert status["skin_model"]["format"] == "sklearn"


def test_a_disabled_model_is_registered_but_never_loaded():
    """Written against whatever happens to be disabled, so enabling a
    model doesn't break the test - the invariant is that 'disabled' and
    'loaded' can never both be true."""
    status = get_registry().status()
    for model_id, info in status.items():
        if not info["enabled"]:
            assert info["loaded"] is False, f"{model_id} is disabled but reports loaded"


def test_available_categories_only_include_loaded_models():
    registry = get_registry()
    status = registry.status()
    available = set(registry.list_available_categories())

    for model_id, info in status.items():
        if not info["loaded"] and info["used_for"] in available:
            # Only acceptable if some OTHER model covers that category.
            covering = [
                other
                for other, o in status.items()
                if o["used_for"] == info["used_for"] and o["loaded"]
            ]
            assert covering, f"{info['used_for']} is offered but nothing serving it is loaded"


def test_no_report_model_is_registered():
    """Reports are OCR-only by design - a report classifier must never
    creep back into the registry."""
    assert "report_image" not in get_registry().list_categories()


def test_explicit_subtype_marks_that_category_applicable():
    result = model_service.predict_image(_img(), subtype="eye_image")
    assert result["modality_known"] is True
    eye = [r for r in result["results"] if r["used_for"] == "eye_image"]
    assert eye and eye[0]["status"] == "applicable"


def test_other_models_are_experimental_not_applicable():
    result = model_service.predict_image(_img(), subtype="eye_image")
    others = [r for r in result["results"] if r["used_for"] != "eye_image"]
    assert all(r["status"] != "applicable" for r in others)


def test_modality_is_detected_when_no_subtype_is_given():
    """The user is never asked which kind of image this is - the app works
    it out. The result must carry the detection that drove the routing."""
    result = model_service.predict_image(_img())
    assert "detection" in result and result["detection"] is not None
    assert "modality" in result["detection"]
    assert "evidence" in result["detection"]


def test_at_most_one_category_is_ever_applicable():
    """Applicability follows the detected modality, so two different
    modalities can never both be 'applicable' for one image."""
    result = model_service.predict_image(_img())
    applicable = {r["used_for"] for r in result["results"] if r["status"] == "applicable"}
    assert len(applicable) <= 1


def test_results_carry_the_standardized_fields():
    result = model_service.predict_image(_img(), subtype="skin_image")
    for r in result["results"]:
        for key in ("model_name", "modality", "predicted_class", "confidence", "status", "processing_time"):
            assert key in r


def test_unknown_model_id_fails_gracefully():
    result = model_service.predict("nonexistent_model_xyz", _img())
    assert result["success"] is False
    assert result["status"] == "unavailable"


def test_get_model_info_reports_no_report_model():
    info = model_service.get_model_info()
    assert info["report_model"] is None
    assert "eye_model" in info["models"]


def test_registry_is_safe_under_concurrent_first_access():
    """Regression: the singleton used to set its initialized flag BEFORE
    loading, so a second thread arriving during the multi-second load saw
    an empty registry and reported that no models exist. Flask is
    threaded, so a page-load request racing an upload hit this."""
    import threading

    from models import model_loader

    with model_loader._lock:
        model_loader.ModelRegistry._instance = None

    seen: list[int] = []
    barrier = threading.Barrier(6)

    def worker():
        barrier.wait()
        seen.append(len(get_registry().bundles))

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Every thread must observe the fully-populated registry.
    assert seen, "no thread recorded a result"
    assert all(count == seen[0] for count in seen), f"inconsistent registry sizes: {seen}"
    assert seen[0] >= 3, f"expected all configured models, saw {seen[0]}"
