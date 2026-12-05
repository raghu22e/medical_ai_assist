"""
Model service - the ONLY interface the rest of the application uses to talk
to any loaded model, regardless of whether it's a Keras network or a
scikit-learn classifier sitting on top of extracted CNN features.

Public interface:
    load_models()                   -> forces a (re)load of every configured model
    predict(model_id, image)        -> run one specific model by id
    predict_for_category(cat, img)  -> run every model registered under that
                                       'used_for' category
    predict_image(image, subtype)   -> the main entry point. Returns a ranked
                                       list of standardized results, each
                                       tagged with an applicability status.
    available_modalities()          -> what the UI is allowed to offer
    get_model_info()                -> status/metadata for /api/health

------------------------------------------------------------------------
THERE IS NO REPORT MODEL HERE, BY DESIGN.

Uploaded medical reports and prescriptions are handled entirely by OCR +
rule-based text extraction (services/ocr_service.py, services/report_service.py).
No classifier is ever run on a report image. Do not add one.
------------------------------------------------------------------------

ABOUT APPLICABILITY:

A model trained on retinal photographs will still happily return a
confident-looking softmax vector for a photo of a cat, a chest X-ray, or a
skin lesion. That number is meaningless. So every result carries a status:

    "applicable"   - the user told us this image is of this modality
    "experimental" - the model ran, but on a modality it wasn't trained for,
                     or the user didn't tell us what the image is
    "unavailable"  - the model could not run at all (weights missing,
                     disabled, or inference raised)

Only "applicable" results are ranked as primary. Everything else is shown
separately and explicitly labelled as out-of-domain research output.

ABOUT SKLEARN MODELS AND FEATURE EXTRACTORS:

A scikit-learn classifier (SVC, RandomForest, ...) trained on image data
does not take a raw image - it takes a FIXED-LENGTH FEATURE VECTOR that
some other process (usually a pretrained CNN with its classification head
removed) computed beforehand. To reproduce a prediction correctly this
service must run the EXACT SAME feature extractor used at training time.
That is set per-model via 'feature_extractor' in config/models_config.json.
A wrong extractor produces confident-looking garbage.
------------------------------------------------------------------------
"""

import threading
import time

import numpy as np
from PIL import Image

from models.model_loader import get_registry, reload_registry, ModelBundle
from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_feature_extractor_cache: dict[str, object] = {}

STATUS_APPLICABLE = "applicable"
STATUS_EXPERIMENTAL = "experimental"
STATUS_UNAVAILABLE = "unavailable"

# Human-readable modality names for the UI, keyed by the 'used_for' value
# in config/models_config.json.
MODALITY_LABELS = {
    "eye_image": "Eye / retinal photograph",
    "skin_image": "Skin lesion photograph",
    "brain_image": "Brain MRI / CT scan",
    "chest_xray": "Chest X-ray",
}

# name -> output dim. Dim is a sanity-check hint for humans reading this
# file, not something the code enforces.
FEATURE_EXTRACTORS = {
    "mobilenet_v2": {"dim": 1280},
    "resnet50": {"dim": 2048},
    "vgg16": {"dim": 512},
    "efficientnet_b0": {"dim": 1280},
}


def modality_label(category: str) -> str:
    return MODALITY_LABELS.get(category, category.replace("_", " ").title())


# ----------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------


def _build_feature_extractor(name: str, input_size: tuple):
    """Lazily builds and caches a pretrained-CNN feature extractor (ImageNet
    weights, classification head removed, global-average-pooled output)."""
    cache_key = f"{name}:{input_size[0]}x{input_size[1]}"
    if cache_key in _feature_extractor_cache:
        return _feature_extractor_cache[cache_key]

    with _lock:
        if cache_key in _feature_extractor_cache:
            return _feature_extractor_cache[cache_key]

        import tensorflow as tf

        h, w = input_size
        builders = {
            "mobilenet_v2": tf.keras.applications.MobileNetV2,
            "resnet50": tf.keras.applications.ResNet50,
            "vgg16": tf.keras.applications.VGG16,
            "efficientnet_b0": tf.keras.applications.EfficientNetB0,
        }
        if name not in builders:
            raise ValueError(
                f"Unknown feature_extractor '{name}'. Supported: {list(FEATURE_EXTRACTORS)}. "
                f"Add a branch in _build_feature_extractor() if you need another one."
            )

        base = builders[name](weights="imagenet", include_top=False, pooling="avg", input_shape=(h, w, 3))
        _feature_extractor_cache[cache_key] = base
        return base


def _preprocess_for_extractor(pil_image: Image.Image, name: str, input_size: tuple) -> np.ndarray:
    """Each pretrained network expects its own normalization - using the
    wrong one silently degrades feature quality."""
    import tensorflow as tf

    img = pil_image.convert("RGB").resize(input_size)
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)

    fns = {
        "mobilenet_v2": tf.keras.applications.mobilenet_v2.preprocess_input,
        "resnet50": tf.keras.applications.resnet50.preprocess_input,
        "vgg16": tf.keras.applications.vgg16.preprocess_input,
        "efficientnet_b0": tf.keras.applications.efficientnet.preprocess_input,
    }
    fn = fns.get(name)
    return fn(arr) if fn else arr / 255.0


def _preprocess_for_keras_model(pil_image: Image.Image, preprocessing: str, input_size: tuple) -> np.ndarray:
    """Preprocessing for a model that IS the classifier (format == 'keras')."""
    import tensorflow as tf

    img = pil_image.convert("RGB").resize(input_size)
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)

    fns = {
        "vgg16": tf.keras.applications.vgg16.preprocess_input,
        "resnet50": tf.keras.applications.resnet50.preprocess_input,
        "mobilenet_v2": tf.keras.applications.mobilenet_v2.preprocess_input,
        "efficientnet_b0": tf.keras.applications.efficientnet.preprocess_input,
    }
    if preprocessing in fns:
        return fns[preprocessing](arr)
    if preprocessing == "none":
        return arr
    # "rescale_0_1" (default) - matches ImageDataGenerator(rescale=1./255),
    # the most common preprocessing for custom-trained CNNs.
    return arr / 255.0


# ----------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------


def _softmax_result(probs: np.ndarray) -> tuple[int, float, list[float]]:
    class_index = int(np.argmax(probs))
    return class_index, float(probs[class_index]), [float(p) for p in probs]


def _binary_sigmoid_result(raw: np.ndarray, threshold: float) -> tuple[int, float, list[float]]:
    """Interpret a single sigmoid output.

    The value is P(class 1), so P(class 0) is its complement. Running
    argmax over a one-element vector - which is what the softmax path does
    - would return class 0 every single time and report the model's raw
    output as that class's confidence, i.e. a confidently wrong negative
    for every image. Hence the separate path.
    """
    probability_of_positive = float(np.ravel(raw)[0])
    probabilities = [1.0 - probability_of_positive, probability_of_positive]
    class_index = 1 if probability_of_positive >= threshold else 0
    return class_index, probabilities[class_index], probabilities


def _predict_keras(bundle: ModelBundle, pil_image: Image.Image):
    batch = _preprocess_for_keras_model(pil_image, bundle.preprocessing, bundle.input_size)
    raw = bundle.model.predict(batch, verbose=0)[0]

    if bundle.output == "binary_sigmoid":
        if np.size(raw) != 1:
            raise RuntimeError(
                f"Model '{bundle.id}' is configured as output=binary_sigmoid but produced "
                f"{np.size(raw)} values. Set 'output' correctly in config/models_config.json."
            )
        return _binary_sigmoid_result(raw, bundle.binary_threshold)

    if np.size(raw) == 1:
        raise RuntimeError(
            f"Model '{bundle.id}' produced a single output but is configured as softmax. "
            f"A one-value output is a binary sigmoid - set \"output\": \"binary_sigmoid\" "
            f"in config/models_config.json, otherwise every image is reported as class 0."
        )
    return _softmax_result(raw)


def _predict_sklearn(bundle: ModelBundle, pil_image: Image.Image):
    if bundle.feature_extractor == "none":
        raise RuntimeError(
            f"Model '{bundle.id}' is format=sklearn but has no 'feature_extractor' set in "
            f"config/models_config.json - a scikit-learn image classifier cannot take a raw image."
        )
    batch = _preprocess_for_extractor(pil_image, bundle.feature_extractor, bundle.input_size)
    extractor = _build_feature_extractor(bundle.feature_extractor, bundle.input_size)
    feature_vector = extractor.predict(batch, verbose=0)

    expected = getattr(bundle.model, "n_features_in_", None)
    if expected is not None and feature_vector.shape[1] != expected:
        raise RuntimeError(
            f"Feature size mismatch for '{bundle.id}': extractor "
            f"'{bundle.feature_extractor}' produced {feature_vector.shape[1]} features but the "
            f"model expects {expected}. The 'feature_extractor' in config/models_config.json "
            f"does not match the one used at training time."
        )

    if hasattr(bundle.model, "predict_proba"):
        return _softmax_result(bundle.model.predict_proba(feature_vector)[0])

    class_index = int(bundle.model.predict(feature_vector)[0])
    return class_index, None, []


def _unavailable_result(bundle: ModelBundle, status_reason: str) -> dict:
    return {
        "model_id": bundle.id,
        "model_name": bundle.display_name,
        "modality": modality_label(bundle.used_for),
        "used_for": bundle.used_for,
        "predicted_class": None,
        "prediction": None,
        "confidence": None,
        "class_index": None,
        "labels_verified": bundle.labels_verified,
        "status": STATUS_UNAVAILABLE,
        "success": False,
        "processing_time": 0.0,
        "message": status_reason,
    }


def _predict_with_bundle(bundle: ModelBundle, pil_image: Image.Image, status: str) -> dict:
    """Runs one model and returns a standardized result object. `status` is
    the applicability the CALLER determined - it is not something the model
    can know about itself."""
    if not bundle.enabled:
        return _unavailable_result(
            bundle, f"'{bundle.display_name}' is disabled in config/models_config.json."
        )
    if not bundle.loaded:
        return _unavailable_result(
            bundle,
            bundle.load_error
            or f"'{bundle.display_name}' could not be loaded from '{bundle.path}'.",
        )

    started = time.perf_counter()
    try:
        if bundle.format == "sklearn":
            class_index, confidence, all_probs = _predict_sklearn(bundle, pil_image)
        else:
            class_index, confidence, all_probs = _predict_keras(bundle, pil_image)
    except Exception as exc:  # noqa: BLE001
        logger.error("Model '%s' inference failed: %s", bundle.id, exc)
        result = _unavailable_result(bundle, "This model could not analyze the image.")
        result["processing_time"] = round(time.perf_counter() - started, 3)
        return result

    elapsed = round(time.perf_counter() - started, 3)
    label = bundle.class_names.get(class_index, f"class_{class_index}")

    # Top-3 alternatives from the same model, so the UI can show that a
    # 41%-vs-39% call is not the same thing as a 98% call.
    alternatives = []
    if all_probs:
        ranked = sorted(range(len(all_probs)), key=lambda i: all_probs[i], reverse=True)[:3]
        alternatives = [
            {"label": bundle.class_names.get(i, f"class_{i}"), "probability": all_probs[i]}
            for i in ranked
        ]

    return {
        "model_id": bundle.id,
        "model_name": bundle.display_name,
        "modality": modality_label(bundle.used_for),
        "used_for": bundle.used_for,
        "predicted_class": label,
        "prediction": label,  # alias kept for existing callers/templates
        "confidence": confidence,
        "class_index": class_index,
        "labels_verified": bundle.labels_verified,
        "alternatives": alternatives,
        "status": status,
        "success": True,
        "processing_time": elapsed,
        "message": None,
    }


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def load_models() -> dict:
    """Forces a (re)load of every model in config/models_config.json."""
    return reload_registry().status()


def predict(model_id: str, pil_image: Image.Image, status: str = STATUS_EXPERIMENTAL) -> dict:
    """Run exactly one named model."""
    bundle = get_registry().get(model_id)
    if bundle is None:
        return {
            "model_id": model_id,
            "model_name": model_id,
            "modality": "unknown",
            "predicted_class": None,
            "prediction": None,
            "confidence": None,
            "status": STATUS_UNAVAILABLE,
            "success": False,
            "processing_time": 0.0,
            "message": f"No model registered with id '{model_id}'. Check config/models_config.json.",
        }
    return _predict_with_bundle(bundle, pil_image, status)


def predict_for_category(category: str, pil_image: Image.Image, status: str = STATUS_APPLICABLE) -> list[dict]:
    """Runs every model registered with used_for == category. Returns a list
    of standardized results (empty list if nothing is registered)."""
    bundles = get_registry().get_by_category(category)
    return [_predict_with_bundle(b, pil_image, status) for b in bundles]


def available_modalities() -> list[dict]:
    """The modality choices the UI is allowed to offer - only categories
    that actually have a loaded model behind them."""
    registry = get_registry()
    return [
        {"value": cat, "label": modality_label(cat)}
        for cat in registry.list_available_categories()
    ]


def predict_image(pil_image: Image.Image, subtype: str | None = None) -> dict:
    """Main image-analysis entry point.

    The modality is worked out automatically by services/modality_detector.py
    - the user only says "this is a medical image" and the app decides
    whether it's an eye, skin or brain image and routes it accordingly.

    `subtype` is an optional override used by the direct API endpoint and by
    tests. When supplied it short-circuits detection.

    Applicability still comes from the detector rather than from softmax
    scores: a model is "applicable" only when the image was independently
    identified as its modality.

    Returns:
        {
          "detection":      {...modality_detector output...},
          "modality_known": bool,
          "selected_modality": str|None,
          "primary":        result|None,   # best applicable result
          "results":        [result, ...], # ranked, applicable first
          "models_agree":   bool|None,
          "any_model_ran":  bool,
        }
    """
    from services.modality_detector import detect_modality, MODALITY_UNKNOWN

    registry = get_registry()
    all_categories = registry.list_categories()
    available = registry.list_available_categories()

    if not all_categories:
        return {
            "detection": None,
            "modality_known": False,
            "selected_modality": None,
            "selected_modality_label": None,
            "primary": None,
            "results": [],
            "models_agree": None,
            "any_model_ran": False,
            "message": "No image models are registered in config/models_config.json.",
        }

    if subtype and subtype in all_categories:
        detection = {
            "modality": subtype,
            "best_guess": subtype,
            "confidence": 1.0,
            "ambiguous": False,
            "runner_up": None,
            "scores": {},
            "evidence": ["Modality was supplied explicitly by the caller."],
            "method": "explicit",
            "looks_medical": True,
        }
        detected = subtype
    else:
        detection = detect_modality(pil_image)
        detected = detection["modality"]

    # A picture of a document, a landscape or a pet is not something any of
    # these classifiers should be pointed at. Say so instead of producing
    # three meaningless numbers.
    if not detection.get("looks_medical", True):
        return {
            "detection": detection,
            "modality_known": False,
            "selected_modality": None,
            "selected_modality_label": None,
            "primary": None,
            "results": [],
            "models_agree": None,
            "any_model_ran": False,
            "message": "This does not appear to be a medical image.",
        }

    modality_known = detected != MODALITY_UNKNOWN

    # The image was identified, but nothing is loaded that can analyze it -
    # e.g. a brain MRI while the brain model is disabled. Say exactly that,
    # rather than silently handing it to a model built for something else.
    if modality_known and detected not in available:
        return {
            "detection": detection,
            "modality_known": True,
            "modality_unsupported": True,
            "selected_modality": detected,
            "selected_modality_label": modality_label(detected),
            "primary": None,
            "results": [_unavailable_result(b, f"No loaded model covers {modality_label(detected)}.")
                        for b in registry.get_by_category(detected)],
            "models_agree": None,
            "any_model_ran": False,
            "message": (
                f"This looks like {modality_label(detected).lower()}, but no model for that "
                f"modality is currently loaded."
            ),
        }

    results: list[dict] = []
    for category in all_categories:
        if modality_known and category == detected:
            status = STATUS_APPLICABLE
        else:
            # Every other model still runs, because comparing them is useful
            # for a research prototype - but out-of-domain output is never
            # ranked and never presented as a finding.
            status = STATUS_EXPERIMENTAL
        results.extend(predict_for_category(category, pil_image, status=status))

    rank_order = {STATUS_APPLICABLE: 0, STATUS_EXPERIMENTAL: 1, STATUS_UNAVAILABLE: 2}
    results.sort(key=lambda r: (rank_order.get(r["status"], 3), -(r.get("confidence") or 0.0)))

    applicable_ok = [r for r in results if r["status"] == STATUS_APPLICABLE and r["success"]]
    primary = applicable_ok[0] if applicable_ok else None

    models_agree = None
    if len(applicable_ok) > 1:
        models_agree = len({r["predicted_class"] for r in applicable_ok}) == 1

    return {
        "detection": detection,
        "modality_known": modality_known,
        "selected_modality": detected if modality_known else None,
        "selected_modality_label": modality_label(detected) if modality_known else None,
        "primary": primary,
        "results": results,
        "models_agree": models_agree,
        "any_model_ran": any(r["success"] for r in results),
    }


def warm_up() -> None:
    """Load every registered model on a background thread at startup.

    Models load lazily on first access, and with four registered - two of
    them VGG16-based, one a 215MB file - that first access costs roughly
    twenty seconds. Paying it at startup instead means the first upload
    responds immediately.
    """

    def _warm():
        try:
            status = get_registry().status()
            loaded = [m["label"] for m in status.values() if m["loaded"]]
            logger.info("Models warmed up and ready: %s.", ", ".join(loaded) or "none")
        except Exception as exc:  # noqa: BLE001
            # Warm-up is an optimization; a failure here must not stop the
            # app starting. The real request will surface any error.
            logger.warning("Model warm-up failed (will load on first use): %s", exc)

    threading.Thread(target=_warm, name="model-warmup", daemon=True).start()


def get_model_info() -> dict:
    registry = get_registry()
    return {
        "models": registry.status(),
        "categories": registry.list_categories(),
        "available_modalities": available_modalities(),
        "report_model": None,  # by design - reports are OCR-only
    }
